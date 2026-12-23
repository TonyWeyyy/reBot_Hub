"""Reviewed local development jobs with SQLite persistence, per-file conflict checks, and Bubblewrap sandbox."""
from __future__ import annotations

import difflib
import fnmatch
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from rebot_contracts import get_assets_root, get_hub_root

ALLOWED = {"apps", "packages", "plugins", "skills", "tests", "scripts", "docs", "workers"}
TEXT = {".py", ".tsx", ".ts", ".css", ".md", ".yaml", ".json", ".toml", ".html", ".js"}
RISK = re.compile("rt_daemon|gateway|sensor_daemon|rebot_contracts|hardware|safety|driver|guard|motor|calib|rebot_core|development.py")
PYTHON = "/env/bin/python"
CHECKS: dict[str, list[str]] = {
    "python": [PYTHON, "-m", "compileall", "-q", "packages", "plugins", "tests", "scripts"],
    "typecheck": ["node", "apps/node_modules/typescript/bin/tsc", "--noEmit", "-p", "apps/web"],
    "mobile_typecheck": ["node", "apps/node_modules/typescript/bin/tsc", "--noEmit", "-p", "apps/mobile-capacitor"],
    "web": ["node", "../node_modules/vite/bin/vite.js", "build", "--configLoader", "runner", "--outDir", "/tmp/web"],
    "skills": [PYTHON, "-c", """from pathlib import Path
from rebot_contracts import HybridTaskGraphSpec
import yaml
for path in Path("skills").glob("*/SKILL.md"):
    source=path.read_text()
    assert source.startswith("---"),path
    assert yaml.safe_load(source.split("---",2)[1])["name"]==path.parent.name,path
    spec=HybridTaskGraphSpec.model_validate(yaml.safe_load(path.with_name("workflow.yaml").read_text()))
    ids={n.id for n in spec.nodes}
    assert ids and len(ids)==len(spec.nodes) and all(ref is None or ref in ids for n in spec.nodes for ref in (n.next,n.on_success,n.on_failure)),path
"""],
    "mujoco": [PYTHON, "-c", "import mujoco as m;a=m.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type=\"sphere\" size=\".02\"/></body></worldbody></mujoco>');m.mj_step(a,m.MjData(a))"],
}


def checked_path(root: Path, rel: str) -> Path:
    p = Path(rel)
    if (not p.parts or p.parts[0] not in ALLOWED or p.suffix not in TEXT
            or any(s.startswith(".") or s in ("node_modules", "dist", "build", "target", "__pycache__") for s in p.parts)
            or not re.fullmatch(r"[\w./-]+", rel) or (root / p).resolve() != root / p):
        raise ValueError(f"工作区不支持该路径 {rel}")
    return root / p


def _file_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def snapshot(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for folder in ALLOWED:
        base_dir = root / folder
        if not base_dir.is_dir():
            continue
        for parent, dirs, names in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in ("dist", "build", "node_modules", "target", "__pycache__") and not d.startswith(".")]
            for name in names:
                path = Path(parent) / name
                rel = str(path.relative_to(root))
                if path.suffix not in TEXT or path.is_symlink() or path.stat().st_size > 2_000_000:
                    continue
                try:
                    files[rel] = checked_path(root, rel).read_text(encoding="utf-8")
                except (ValueError, UnicodeError, OSError):
                    continue
    return files


def version(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def run_check(root: Path, folder: Path, check: str, cancel: threading.Event) -> dict[str, Any]:
    if check.startswith("tests/"):
        checked_path(folder, check)
        cmd = [PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", check]
    else:
        cmd = CHECKS[check]
    if not shutil.which("bwrap"):
        raise RuntimeError("Bubblewrap 不可用，拒绝在主机直接执行")
    pythonpath = ":".join("/repo/" + str(p.relative_to(folder)) for p in folder.glob("*/*/src"))
    (folder / "apps/node_modules").mkdir(parents=True, exist_ok=True)
    args = [
        "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--ro-bind", str(root / ".envs/hub"), "/env", "--ro-bind", str(folder), "/repo",
        "--ro-bind", str(root / "apps/node_modules"), "/repo/apps/node_modules",
        "--chdir", "/repo/apps/web" if check == "web" else "/repo",
    ]
    for k, v in dict(
        PATH="/env/bin:/usr/bin", HOME="/tmp", PYTHONPATH=pythonpath, LANG="C.UTF-8",
        REBOT_HUB_ROOT="/repo", REBOT_ASSETS_ROOT="/tmp/assets", OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1", NODE_OPTIONS="--max-old-space-size=2048",
        PYTHONPYCACHEPREFIX="/tmp/cache", GOMAXPROCS="2",
    ).items():
        args += ["--setenv", k, v]
    args += ["--", "/usr/bin/prlimit"]
    if cmd[0] == PYTHON:
        args += ["--as=4294967296"]
    args += ["--cpu=75", "--fsize=20971520", "--nofile=4096", "--core=0", "--", "/usr/bin/nice", "-n", "15", *cmd]
    with tempfile.TemporaryFile() as out:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 120
        while proc.poll() is None:
            if cancel.wait(0.1) or time.monotonic() > deadline or out.tell() > 2_000_000:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise RuntimeError("检查已取消、超时或输出过大")
        out.seek(max(0, out.tell() - 5000))
        return {"check": check, "ok": proc.returncode == 0, "output": out.read().decode(errors="replace")}


def _infer_checks(changed: dict[str, str], requested: list[str] | None = None) -> set[str]:
    checks = {c for c in (requested or []) if c in CHECKS or c.startswith("tests/")}
    checks.update(k for k in changed if k.startswith("tests/test_") and k.endswith(".py"))
    checks.add("python")
    if any(k.startswith("skills/") for k in changed):
        checks.add("skills")
    if any(k.startswith(("apps/web/", "apps/packages/")) for k in changed):
        checks.update(("typecheck", "web"))
    if any(k.startswith("apps/mobile-capacitor/") for k in changed):
        checks.add("mobile_typecheck")
    if any("mujoco" in k or "urdf" in k for k in changed):
        checks.add("mujoco")
    return checks


class DevJobs:
    def __init__(self, router: Any, storage: Path | None = None):
        self.router = router
        self.root = get_hub_root().resolve()
        self.storage = Path(storage or (get_assets_root() / "hub_agent"))
        self.storage.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db_path = self.storage / "dev_jobs.sqlite"
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()
        self._init_db()
        self._load_persisted()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=15)

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS dev_jobs (
                    id TEXT PRIMARY KEY,
                    goal TEXT,
                    state TEXT,
                    created REAL,
                    updated REAL,
                    plan_json TEXT,
                    events_json TEXT,
                    checks_json TEXT,
                    diff TEXT,
                    risk_json TEXT,
                    dependencies_json TEXT,
                    changes_json TEXT,
                    base_hashes_json TEXT,
                    revision TEXT,
                    summary TEXT
                )
            """)

    def _persist(self, job: dict[str, Any], key: str = "") -> None:
        job_id = str(job.get("id") or key)
        if not job_id:
            return
        job.setdefault("id", job_id)
        job["updated"] = time.time()
        with self._connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO dev_jobs
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    job_id,
                    job.get("goal", ""),
                    job.get("state", "failed"),
                    float(job.get("created") or time.time()),
                    float(job["updated"]),
                    json.dumps(job.get("plan", []), ensure_ascii=False),
                    json.dumps(job.get("events", []), ensure_ascii=False),
                    json.dumps(job.get("checks", []), ensure_ascii=False),
                    job.get("diff", ""),
                    json.dumps(job.get("risk", []), ensure_ascii=False),
                    json.dumps(job.get("dependencies", []), ensure_ascii=False),
                    json.dumps(job.get("changes", {}), ensure_ascii=False),
                    json.dumps(job.get("base_hashes", {}), ensure_ascii=False),
                    job.get("revision", ""),
                    job.get("summary", ""),
                ),
            )

    def _load_persisted(self) -> None:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM dev_jobs ORDER BY updated DESC LIMIT 50").fetchall()
        for row in rows:
            (key, goal, state, created, updated, plan_j, events_j, checks_j, diff,
             risk_j, deps_j, changes_j, base_hashes_j, revision, summary) = row
            events = json.loads(events_j or "[]")
            if state == "running":
                state = "failed"
                events.append("网关重启，任务已中断")
            job: dict[str, Any] = {
                "id": key,
                "goal": goal,
                "state": state,
                "created": created,
                "updated": updated,
                "plan": json.loads(plan_j or "[]"),
                "events": events,
                "checks": json.loads(checks_j or "[]"),
                "diff": diff or "",
                "risk": json.loads(risk_j or "[]"),
                "dependencies": json.loads(deps_j or "[]"),
                "changes": json.loads(changes_j or "{}"),
                "base_hashes": json.loads(base_hashes_j or "{}"),
                "revision": revision or "",
                "summary": summary or "",
                "cancel": threading.Event(),
            }
            self.jobs[key] = job
            if row[2] == "running":
                self._persist(job)

    def start(self, goal: str, context: str = "", *, cloud: bool = False) -> str:
        with self.lock:
            if any(j["state"] == "running" for j in self.jobs.values()):
                raise ValueError("已有开发任务运行中")
            key = secrets.token_hex(12)
            now = time.time()
            job: dict[str, Any] = {
                "id": key,
                "goal": goal,
                "state": "running",
                "created": now,
                "updated": now,
                "plan": [],
                "events": ["已创建任务，准备隔离快照"],
                "checks": [],
                "diff": "",
                "risk": [],
                "dependencies": [],
                "changes": {},
                "base_hashes": {},
                "revision": "",
                "summary": "",
                "cancel": threading.Event(),
            }
            self.jobs[key] = job
            self._persist(job)
            threading.Thread(target=self.work, args=(job, context, cloud), daemon=True).start()
            return key

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            ordered = sorted(self.jobs.values(), key=lambda x: x.get("updated", 0), reverse=True)
            return [self.status(j["id"]) for j in ordered[:30]]

    def status(self, key: str) -> dict[str, Any]:
        job = self.jobs[key].copy()
        review = job.pop("changes", None)
        job.pop("base", None)
        job.pop("base_hashes", None)
        job.pop("cancel", None)
        if job["state"] == "review" and not review:
            raise ValueError("补丁不存在")
        return job

    def _record_event(self, job: dict[str, Any], text: str) -> None:
        job["events"].append(text)
        self._persist(job)

    def work(self, j: dict[str, Any], context: str, cloud: bool) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix="hub_dev_") as tmp:
                folder = Path(tmp)
                self._record_event(j, "创建独立项目快照")
                base = snapshot(self.root)
                j["base"] = version(base)
                for path, text in base.items():
                    dest = folder / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(text, encoding="utf-8")
                prompt = """You are the ReBot Hub engineer. Output ONE JSON object only, no markdown. /no_think
Use one action per turn:
1) {"plan":["step 1","step 2",...]} to outline your plan before editing.
2) {"list_files":"dir_prefix","glob":"*.py"} to browse repository files.
3) {"search":"literal","path":"optional_prefix"} to search across snapshot+edits.
4) {"read":"path","start":1,"lines":120} to read numbered lines of a file.
5) {"edits":[{"path":"tests/test_a.py","new":"..."}],"checks":["tests/test_a.py"]} to create/edit files.
   For existing files, each edit MUST include a unique exact 'old' substring to replace with 'new'.
6) {"run_check":"tests/test_a.py"|"python"|"typecheck"|"mobile_typecheck"|"web"|"skills"|"mujoco"} to run a check directly.
7) {"finish":"concise Chinese summary"} when all required checks pass and patch is ready for review.
You may edit apps/web/src, apps/packages, packages, plugins, skills, tests, scripts, docs.
Each new skill requires skills/<id>/SKILL.md (YAML frontmatter with name matching directory) and workflow.yaml (graph_id, nodes with id, kind: action, plugin).
Write pytest functions named test_* with assertions. Never request host access or change runtime data."""
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": j["goal"] + "\n" + context[:3400] + "\n/no_think"},
                ]
                changed: dict[str, str] = {}
                checks: set[str] = set()
                last_checks_passed = False
                deadline = time.monotonic() + 900
                for step in range(24):
                    if time.monotonic() > deadline or j["cancel"].is_set():
                        raise RuntimeError("任务取消或超时")
                    self._record_event(j, f"步骤 {step + 1} · 分析与修改")
                    # Preserve system, goal, plan summary, changed file list, and recent 10 turns.
                    pin_ctx = f"计划: {j['plan']} | 已改动文件: {sorted(changed.keys())}"
                    window = messages[:2] + ([{"role": "system", "content": pin_ctx}] if j["plan"] or changed else []) + messages[2:][-10:]
                    res = self.router.chat_with_tools_stream(
                        messages=window, tools=[], cloud=cloud,
                        temperature=0.15, max_tokens=4096, timeout_s=120, structured=True,
                    )
                    if not res.content:
                        raise RuntimeError("没有可用的开发模型，请检查本地模型连接或授权")
                    if j["cancel"].is_set():
                        raise RuntimeError("已取消")
                    messages.append({"role": "assistant", "content": res.content})
                    try:
                        raw = res.content
                        op = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
                        if "plan" in op and isinstance(op["plan"], list):
                            j["plan"] = [str(s)[:160] for s in op["plan"][:10]]
                            self._record_event(j, "已制定计划：" + " → ".join(j["plan"][:4]))
                            feedback = "Plan recorded. Now inspect relevant files with list_files/search/read or proceed to edits."
                        elif "list_files" in op:
                            prefix = str(op.get("list_files") or "").strip().lstrip("./")
                            pattern = str(op.get("glob") or "*")
                            pool = sorted((base | changed).keys())
                            matches = [
                                p for p in pool
                                if (not prefix or p.startswith(prefix))
                                and (fnmatch.fnmatch(Path(p).name, pattern) or fnmatch.fnmatch(p, pattern))
                            ][:100]
                            self._record_event(j, f"浏览目录 {prefix or '.'} ({len(matches)})")
                            feedback = "\n".join(matches) or "No matching files"
                        elif "read" in op:
                            p = checked_path(folder, op["read"])
                            start_ln = max(int(op.get("start", 1)), 1)
                            count = max(1, min(200, int(op.get("lines", 140))))
                            lines = p.read_text(encoding="utf-8").splitlines()
                            sliced = lines[start_ln - 1:start_ln - 1 + count]
                            self._record_event(j, f"读取 {op['read']}:{start_ln}")
                            feedback = "\n".join(f"{start_ln + i}: {ln}" for i, ln in enumerate(sliced))[:7000]
                        elif "search" in op:
                            needle = str(op["search"]).lower()
                            path_filter = str(op.get("path") or "").strip().lstrip("./")
                            self._record_event(j, "搜索 " + needle[:80])
                            feedback = "\n".join(
                                f"{p}:{n} {line[:180]}"
                                for p, t in (base | changed).items()
                                if not path_filter or p.startswith(path_filter)
                                for n, line in enumerate(t.splitlines(), 1)
                                if needle in line.lower() or (n == 1 and needle in p.lower())
                            )[:4500]
                        elif "run_check" in op:
                            ck = str(op["run_check"]).strip()
                            if ck not in CHECKS and not ck.startswith("tests/"):
                                raise ValueError(f"Unsupported check: {ck}")
                            checks.add(ck)
                            self._record_event(j, "单独执行检查 " + ck)
                            row = run_check(self.root, folder, ck, j["cancel"])
                            j["checks"] = [r for r in j["checks"] if r["check"] != ck] + [row]
                            self._persist(j)
                            feedback = json.dumps(row, ensure_ascii=False)
                        elif "finish" in op:
                            if not changed:
                                raise ValueError("No edits made yet. Create or edit files before finishing.")
                            j["summary"] = str(op.get("finish") or "")[:500]
                            required = _infer_checks(changed, list(checks))
                            if not last_checks_passed or any(c not in {r["check"] for r in j["checks"] if r["ok"]} for c in required):
                                j["checks"] = []
                                for c in sorted(required):
                                    if j["cancel"].is_set() or time.monotonic() > deadline:
                                        raise RuntimeError("任务取消或超时")
                                    self._record_event(j, "隔离检查 " + c)
                                    row = run_check(self.root, folder, c, j["cancel"])
                                    j["checks"].append(row)
                                    self._persist(j)
                                    if not row["ok"]:
                                        break
                                last_checks_passed = all(r["ok"] for r in j["checks"])
                            if last_checks_passed:
                                j["changes"] = changed
                                j["base_hashes"] = {k: (_file_sha(base[k]) if k in base else None) for k in changed}
                                j["revision"] = version(changed)
                                j["state"] = "cancelled" if j["cancel"].is_set() else "review"
                                self._persist(j)
                                return
                            feedback = "Finish blocked by failing check: " + str(j["checks"][-1])
                        else:
                            staged = changed.copy()
                            for edit in op["edits"]:
                                key = edit["path"]
                                checked_path(folder, key)
                                text = staged.get(key, base.get(key, ""))
                                old = edit.get("old", "")
                                if not text and key not in base:
                                    old = ""
                                if (text and key in base and not old) or (old and text.count(old) != 1):
                                    raise ValueError(f"Read {key} first. Old text missing or ambiguous")
                                staged[key] = text.replace(old, edit["new"], 1) if old else edit["new"]
                            if not staged or len(staged) > 30:
                                raise ValueError("Expected 1..30 edits")
                            changed = staged
                            for key, text in changed.items():
                                dest = checked_path(folder, key)
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                dest.write_text(text, encoding="utf-8")
                            j["diff"] = "".join(
                                "".join(difflib.unified_diff(base.get(k, "").splitlines(True), v.splitlines(True), "a/" + k, "b/" + k))
                                for k, v in changed.items()
                            )
                            j["risk"] = [k for k in changed if RISK.search(k)]
                            j["dependencies"] = [k for k in changed if Path(k).name in ("package.json", "pyproject.toml", "package-lock.json")]
                            if not j["diff"]:
                                raise ValueError("No changes")
                            checks = _infer_checks(changed, list(checks) + list(op.get("checks", [])))
                            j["checks"] = []
                            for c in sorted(checks):
                                if j["cancel"].is_set() or time.monotonic() > deadline:
                                    raise RuntimeError("任务取消或超时")
                                self._record_event(j, "隔离检查 " + c)
                                row = run_check(self.root, folder, c, j["cancel"])
                                j["checks"].append(row)
                                self._persist(j)
                                if not row["ok"]:
                                    break
                            last_checks_passed = all(r["ok"] for r in j["checks"])
                            if last_checks_passed:
                                j["changes"] = changed
                                j["base_hashes"] = {k: (_file_sha(base[k]) if k in base else None) for k in changed}
                                j["revision"] = version(changed)
                                j["state"] = "cancelled" if j["cancel"].is_set() else "review"
                                self._persist(j)
                                return
                            feedback = "Fix failing check. For NEW files use new containing corrected complete file, omit old. " + str(j["checks"][-1])
                            if "no tests ran" in feedback:
                                feedback += " Pytest collected zero tests. Write a top-level def test_behavior(): with an assert."
                    except (ValueError, TypeError, KeyError, OSError, AttributeError) as exc:
                        feedback = "Invalid action. " + str(exc)[:400]
                        self._record_event(j, feedback)
                    messages.append({"role": "user", "content": (feedback or "No matches") + "/no_think"})
                raise RuntimeError("达到步骤上限，未通过检查")
        except Exception as exc:
            j["events"].append(str(exc))
            j["state"] = "cancelled" if j["cancel"].is_set() else "failed"
            self._persist(j)

    def decide(self, key: str, action: str, revision: str) -> None:
        with self.lock:
            job = self.jobs[key]
            if action == "cancel" and job["state"] in ("running", "review", "failed"):
                job["cancel"].set()
                job["state"] = "cancelled"
                self._persist(job, key)
                return
            if action != "apply" or job["state"] != "review" or revision != job["revision"]:
                raise ValueError("需要重新审查当前修改")
            changes: dict[str, str] = job.get("changes", {})
            base_hashes: dict[str, str | None] = job.get("base_hashes") or {}
            # Per-file conflict check: unrelated host changes do NOT block merging.
            conflicts: list[str] = []
            originals: dict[str, str | None] = {}
            for rel in changes:
                p = checked_path(self.root, rel)
                exists = p.exists()
                orig_text = p.read_text(encoding="utf-8") if exists else None
                originals[rel] = orig_text
                if base_hashes:
                    expected = base_hashes.get(rel)
                    actual = _file_sha(orig_text) if orig_text is not None else None
                    if actual != expected:
                        conflicts.append(rel)
                else:
                    # Fallback for legacy in-memory jobs without base_hashes.
                    current_snap = snapshot(self.root)
                    if version(current_snap) != job.get("base"):
                        raise ValueError("项目已变化，保留差异，未合入。请基于最新版本重新开发")
            if conflicts:
                raise ValueError(f"目标文件已发生变化，保留差异未合入：{', '.join(conflicts)}")
            written: list[str] = []
            try:
                for rel, content in changes.items():
                    p = checked_path(self.root, rel)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=p.parent, mode="w", encoding="utf-8", delete=False) as f:
                        f.write(content)
                        tmp_name = f.name
                    os.chmod(tmp_name, p.stat().st_mode if p.exists() else 0o644)
                    os.replace(tmp_name, p)
                    written.append(rel)
            except Exception:
                for rel in reversed(written):
                    p = self.root / rel
                    orig = originals.get(rel)
                    if orig is not None:
                        p.write_text(orig, encoding="utf-8")
                    elif p.exists():
                        p.unlink()
                raise
            job["state"] = "applied"
            self._persist(job, key)
