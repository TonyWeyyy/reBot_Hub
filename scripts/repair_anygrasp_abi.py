#!/usr/bin/env python3
"""Idempotent ELF64 ABI repair for MinkowskiEngineBackend/_C.cpython-310-x86_64-linux-gnu.so.

Aligns a GCC-14/conda-built MinkowskiEngine extension with Ubuntu 22.04 system libstdc++.so.6
(max CXXABI_1.3.13) inside `.envs/hub` without overriding `LD_LIBRARY_PATH` (which would break
Pinocchio) or touching `conda` environments:
1. Clears symbol version on `__cxa_call_terminate` so it binds to `Base` in `libme_cxxabi_shim.so`.
2. Adds `NEEDED libme_cxxabi_shim.so` and sets self-contained `$ORIGIN`/`.envs/hub` RUNPATH.
3. Rewrites `CXXABI_1.3.15` -> `CXXABI_1.3.13` in `.dynstr` and updates `Elf64_Vernaux.vna_hash`
   in `.gnu.version_r` (`SHT_GNU_verneed`).
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
from pathlib import Path

SHT_GNU_VERNEED = 0x6FFFFFFE
OLD_VER = b"CXXABI_1.3.15"
NEW_VER = b"CXXABI_1.3.13"


def elf_hash(name: bytes) -> int:
    """Compute SysV ELF hash (`elf_hash`) for an ASCII symbol/version string."""
    h = 0
    for b in name:
        h = ((h << 4) + b) & 0xFFFFFFFF
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g & 0xFFFFFFFF
    return h


def default_target_so() -> Path:
    hub_root = Path(__file__).resolve().parent.parent
    return (
        hub_root
        / ".envs"
        / "hub"
        / "lib"
        / "python3.10"
        / "site-packages"
        / "MinkowskiEngine-0.5.4-py3.10-linux-x86_64.egg"
        / "MinkowskiEngineBackend"
        / "_C.cpython-310-x86_64-linux-gnu.so"
    )


def _find_hub_site_packages(target_so: Path) -> Path:
    for parent in target_so.parents:
        if parent.name == "site-packages":
            return parent
    return Path(__file__).resolve().parent.parent / ".envs" / "hub" / "lib" / "python3.10" / "site-packages"


def _read_cstr(buf: bytes, offset: int) -> bytes:
    end = buf.find(b"\x00", offset)
    if end < 0:
        return b""
    return buf[offset:end]


def _inspect_verneed_old_entries(raw: bytes) -> list[tuple[int, int]]:
    """Return list of `(vernaux_file_offset, dynstr_name_file_offset)` whose name == OLD_VER."""
    if len(raw) < 64 or raw[:4] != b"\x7fELF" or raw[4] != 2 or raw[5] != 1:
        raise ValueError("Target is not an ELF64 little-endian binary")
    e_shoff = struct.unpack_from("<Q", raw, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", raw, 58)
    if e_shoff == 0 or e_shnum == 0:
        raise ValueError("ELF binary has no section header table")

    sections: list[tuple[int, int, int, int]] = []  # (sh_type, sh_offset, sh_size, sh_link)
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_type = struct.unpack_from("<I", raw, off + 4)[0]
        sh_offset, sh_size = struct.unpack_from("<QQ", raw, off + 24)
        sh_link = struct.unpack_from("<I", raw, off + 40)[0]
        sections.append((sh_type, sh_offset, sh_size, sh_link))

    hits: list[tuple[int, int]] = []
    for sh_type, sh_off, sh_size, sh_link in sections:
        if sh_type != SHT_GNU_VERNEED:
            continue
        if sh_link >= len(sections):
            raise ValueError(f"Invalid SHT_GNU_verneed sh_link={sh_link}")
        _, str_off, str_size, _ = sections[sh_link]
        pos = sh_off
        end = sh_off + sh_size
        while pos + 16 <= end:
            vn_cnt = struct.unpack_from("<H", raw, pos + 2)[0]
            vn_aux = struct.unpack_from("<I", raw, pos + 8)[0]
            vn_next = struct.unpack_from("<I", raw, pos + 12)[0]
            aux_pos = pos + vn_aux
            for _ in range(vn_cnt):
                if aux_pos + 16 > end:
                    break
                vna_name = struct.unpack_from("<I", raw, aux_pos + 8)[0]
                vna_next = struct.unpack_from("<I", raw, aux_pos + 12)[0]
                if vna_name < str_size:
                    name = _read_cstr(raw, str_off + vna_name)
                    if name == OLD_VER:
                        hits.append((aux_pos, str_off + vna_name))
                if vna_next == 0:
                    break
                aux_pos += vna_next
            if vn_next == 0:
                break
            pos += vn_next
    return hits


def _run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout


def check_status(target_so: Path) -> tuple[bool, list[str]]:
    """Return `(is_repaired, diagnostics)` for `target_so`."""
    issues: list[str] = []
    if not target_so.is_file():
        return False, [f"missing target: {target_so}"]

    shim_path = target_so.parent / "libme_cxxabi_shim.so"
    if not shim_path.is_file():
        issues.append(f"missing shim beside target: {shim_path}")

    dyn_out = _run(["readelf", "-d", str(target_so)])
    if "libme_cxxabi_shim.so" not in dyn_out:
        issues.append("NEEDED missing libme_cxxabi_shim.so")
    if "rebotarm" in dyn_out:
        issues.append("RPATH/RUNPATH still references conda rebotarm")
    if "$ORIGIN" not in dyn_out:
        issues.append("RPATH/RUNPATH missing $ORIGIN")

    sym_out = _run(["objdump", "-T", str(target_so)])
    for line in sym_out.splitlines():
        if "__cxa_call_terminate" in line and "CXXABI_1.3.15" in line:
            issues.append("__cxa_call_terminate still versioned as CXXABI_1.3.15")

    hits = _inspect_verneed_old_entries(target_so.read_bytes())
    if hits:
        issues.append(f"verneed still references {OLD_VER.decode()} ({len(hits)} entry)")

    return len(issues) == 0, issues


def repair_so(target_so: Path, *, check_only: bool = False) -> int:
    if not target_so.is_file():
        print(f"[ERROR] Target .so not found: {target_so}", file=sys.stderr)
        return 1

    ok, issues = check_status(target_so)
    if check_only:
        if ok:
            print(f"[OK] {target_so} is already ABI-repaired and self-contained.")
            return 0
        print(f"[NEEDS_REPAIR] {target_so}: " + "; ".join(issues))
        return 1

    if ok:
        print(f"[OK] {target_so} is already ABI-repaired and self-contained.")
        return 0

    site_pkgs = _find_hub_site_packages(target_so)
    shim_path = target_so.parent / "libme_cxxabi_shim.so"
    if not shim_path.is_file():
        fallback_shim = site_pkgs / "pointnet2" / "libme_cxxabi_shim.so"
        if not fallback_shim.is_file():
            print(f"[ERROR] Missing {shim_path} and fallback {fallback_shim}", file=sys.stderr)
            return 1
        shutil.copy2(fallback_shim, shim_path)
        print(f"[COPY] {fallback_shim} -> {shim_path}")

    bak_path = target_so.with_suffix(target_so.suffix + ".bak")
    if not bak_path.exists():
        shutil.copy2(target_so, bak_path)
        print(f"[BACKUP] Saved original binary to {bak_path}")

    patchelf = shutil.which("patchelf")
    if not patchelf:
        print("[ERROR] `patchelf` is required on PATH to patch ELF headers.", file=sys.stderr)
        return 1

    # 1. Clear version requirement on __cxa_call_terminate if currently versioned
    sym_out = _run(["objdump", "-T", str(target_so)])
    if any("__cxa_call_terminate" in ln and "CXXABI_1.3.15" in ln for ln in sym_out.splitlines()):
        _run([patchelf, "--clear-symbol-version", "__cxa_call_terminate", str(target_so)])
        print("[PATCHELF] Cleared symbol version on __cxa_call_terminate")

    # 2. Ensure NEEDED libme_cxxabi_shim.so and clean hub-local RUNPATH with literal $ORIGIN
    dyn_out = _run(["readelf", "-d", str(target_so)])
    if "libme_cxxabi_shim.so" not in dyn_out:
        _run([patchelf, "--add-needed", "libme_cxxabi_shim.so", str(target_so)])
        print("[PATCHELF] Added DT_NEEDED libme_cxxabi_shim.so")

    desired_rpath = ":".join(
        [
            "$ORIGIN",
            str((site_pkgs / "torch" / "lib").resolve()),
            str((site_pkgs / "nvidia" / "cu13" / "lib").resolve()),
            "/usr/lib/x86_64-linux-gnu",
        ]
    )
    _run([patchelf, "--set-rpath", desired_rpath, str(target_so)])
    print(f"[PATCHELF] Set RPATH={desired_rpath}")

    # 3. Downgrade verneed string & hash from CXXABI_1.3.15 -> CXXABI_1.3.13 after patchelf
    data = bytearray(target_so.read_bytes())
    hits = _inspect_verneed_old_entries(bytes(data))
    if hits:
        new_hash = elf_hash(NEW_VER)
        for aux_pos, name_pos in hits:
            assert len(OLD_VER) == len(NEW_VER)
            if data[name_pos : name_pos + len(OLD_VER)] != OLD_VER:
                raise RuntimeError(f"Unexpected .dynstr slice at 0x{name_pos:x}")
            data[name_pos : name_pos + len(NEW_VER)] = NEW_VER
            struct.pack_into("<I", data, aux_pos, new_hash)
        target_so.write_bytes(bytes(data))
        print(f"[ELF64] Patched {len(hits)} verneed entry(s) {OLD_VER.decode()} -> {NEW_VER.decode()} (hash=0x{new_hash:08x})")

    ok_after, issues_after = check_status(target_so)
    if not ok_after:
        print(f"[ERROR] Verification after patch failed: {'; '.join(issues_after)}", file=sys.stderr)
        return 1
    print(f"[DONE] Verified {target_so} is cleanly patched.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=default_target_so(), help="Path to MinkowskiEngine _C .so")
    parser.add_argument("--check-only", action="store_true", help="Exit 0 iff already cleanly patched")
    args = parser.parse_args()
    return repair_so(args.target, check_only=args.check_only)


if __name__ == "__main__":
    raise SystemExit(main())
