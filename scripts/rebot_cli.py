#!/usr/bin/env python3
"""Unified `rebot` CLI entrypoint for Phase 0 + Phase 1 full-stack ReBot Hub operations."""

from __future__ import annotations

import shutil
import signal
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

from rebot_contracts import (
    ExecutionMode,
    get_hub_root,
    init_hub_logging,
    list_log_sessions,
    load_profile,
    load_yaml_expanded,
    log_hub_event,
    read_log_tail,
    sanitize_ros_env,
    shutdown_hub_logging,
)

sanitize_ros_env()

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(name="rebot", help="ReBot Hub B601-RS Embodied AI Unified Platform CLI")
assets_app = typer.Typer(help="Manage /home/tony/wey/rebot_assets external symlink hub")
urdf_app = typer.Typer(help="Modular URDF/MJCF auto-assembler and parity verifier")
rt_app = typer.Typer(help="L0 hard real-time safety daemon")
sensor_app = typer.Typer(help="L1 multi-camera and SEN0705 tactile SHM daemon")
calib_app = typer.Typer(help="Calibration, SysID, and MIT kp/kd auto-tuner")
plugin_app = typer.Typer(help="Inspect composable ReBot Hub plugins")
skill_app = typer.Typer(help="Inspect progressive-disclosure ReBot Hub skills")
graph_app = typer.Typer(help="Run HybridTaskGraph workflows from CLI")
voice_app = typer.Typer(help="D11 dual-source voice pipeline and <50ms safety keyword tester")
mlops_app = typer.Typer(help="Phase 3 D13 version-immune Canonical MCAP -> LeRobot exporter & BC trainer")
rl_app = typer.Typer(help="Phase 3 D18 RL training, T0-T3 Sim2Real Gauntlet, and PolicyPlugin registrar")
worker_app = typer.Typer(help="Isolated .envs/workers/* sandbox inspector")
logs_app = typer.Typer(help="Inspect ReBot Hub runtime diagnostic logs in hub_log/")

app.add_typer(assets_app, name="assets")
app.add_typer(urdf_app, name="urdf")
app.add_typer(rt_app, name="rt")
app.add_typer(sensor_app, name="sensor")
app.add_typer(calib_app, name="calib")
app.add_typer(plugin_app, name="plugin")
app.add_typer(skill_app, name="skill")
app.add_typer(graph_app, name="graph")
app.add_typer(voice_app, name="voice")
app.add_typer(mlops_app, name="mlops")
app.add_typer(rl_app, name="rl")
app.add_typer(worker_app, name="worker")
app.add_typer(logs_app, name="logs")

console = Console()
DEFAULT_PROFILE = load_yaml_expanded(get_hub_root() / "configs" / "hub.yaml")["hub"]["default_profile"]


def _resolve_profile(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.exists():
        return p.resolve()
    cand = get_hub_root() / "configs" / "profiles" / f"{name_or_path}.yaml"
    if cand.exists():
        return cand.resolve()
    raise typer.BadParameter(f"Profile not found: {name_or_path}")


@app.command()
def doctor(
    check: bool = typer.Option(True, "--check/--no-check", help="Run read-only environment & asset checks"),
    probe_mit: bool = typer.Option(False, "--probe-mit", help="Probe live CAN0 motors 1..7 (read-only)"),
) -> None:
    """Run full workstation & B601-RS diagnostics."""
    from rebot_calib_plugins import run_doctor

    report = run_doctor(probe_mit=probe_mit)
    table = Table(title="ReBot Hub Doctor Diagnostics")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Detail")
    table.add_column("Hint", style="dim")

    color_map = {"OK": "green", "WARN": "yellow", "FAIL": "red"}
    for item in report.items:
        c = color_map.get(item.status, "white")
        table.add_row(item.name, f"[{c}]{item.status}[/{c}]", item.detail, item.hint)
    console.print(table)
    counts = report.summary_counts
    console.print(f"Summary: OK={counts['OK']} WARN={counts['WARN']} FAIL={counts['FAIL']}")
    if report.has_failures:
        raise typer.Exit(code=1)


def _check_port_available(host: str, port: int, *, wait_s: float = 2.5) -> None:
    """Fail fast BEFORE ctx.start() so a second `rebot up` never unlinks live SHM/sockets of a running robot."""
    import socket

    bind_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    deadline = time.monotonic() + max(0.0, wait_s)
    last_exc: OSError | None = None
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((bind_host, int(port)))
                return
            except OSError as exc:
                last_exc = exc
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Port {port} is already in use ({last_exc}). Stop the running ReBot Hub instance or choose another --port "
                f"(refusing to overwrite active SHM/CAN0 channels)."
            ) from last_exc
        time.sleep(0.1)


@app.command()
def up(
    profile: str = typer.Option(DEFAULT_PROFILE, "--profile", "-p"),
    backend: str = typer.Option("mujoco", "--backend", "-b", help="mock | mujoco | real"),
    mock_sensors: bool | None = typer.Option(
        None,
        "--mock-sensors/--real-sensors",
        help="Use mock or physical cameras & tactile (auto: real sensors on --backend real, mock on sim)",
    ),
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8080, "--port"),
    evdev: bool = typer.Option(False, "--evdev/--no-evdev", help="Enable Linux evdev keyboard safety thread"),
    split_processes: bool = typer.Option(False, "--split-processes", help="Run L0 RT daemon in isolated .envs/rt subprocess (auto on --backend real)"),
) -> None:
    """Start full-stack ReBot Hub (L0 RT + L1 Sensor + L2 Core + L3 Agent + FastAPI Gateway & Web Studio)."""
    import uvicorn
    from rebot_gateway import ReBotGatewayContext, create_gateway_app

    use_mock_sensors = (backend != "real") if mock_sensors is None else bool(mock_sensors)
    if backend == "real" and use_mock_sensors:
        console.print("[bold yellow]WARNING: --backend real with --mock-sensors! Cameras/tactile are synthetic while motors are REAL.[/bold yellow]")

    _check_port_available(host, port)
    prof_path = _resolve_profile(profile)
    use_evdev = evdev or (backend == "real")
    log_dir = init_hub_logging(
        component="up",
        backend=backend,
        profile=prof_path.name,
        extra_meta={"mock_sensors": use_mock_sensors, "host": host, "port": port, "evdev": use_evdev},
    )
    ctx = ReBotGatewayContext(
        prof_path,
        backend=backend,
        mock_sensors=use_mock_sensors,
        embedded=True,
        enable_evdev=use_evdev,
        port=port,
        split_rt_process=True if split_processes else None,
        persist_profile_changes=True,
    )
    try:
        ctx.start()
        fastapi_app = create_gateway_app(ctx, manage_lifecycle=True)
        console.print(
            f"[green]ReBot Hub Studio running[/green] http://127.0.0.1:{port} "
            f"(profile={ctx.profile.profile_id}, backend={backend}, mock_sensors={use_mock_sensors}, evdev={use_evdev})\n"
            f"[dim]Runtime logs: {log_dir}[/dim]"
        )
        config = uvicorn.Config(
            fastapi_app,
            host=host,
            port=port,
            log_level="info",
            timeout_graceful_shutdown=1,
        )
        server = uvicorn.Server(config)
        _orig_handle_exit = server.handle_exit

        def _fast_handle_exit(sig: int, frame: object) -> None:
            ctx.shutdown_event.set()
            _orig_handle_exit(sig, frame)

        server.handle_exit = _fast_handle_exit  # type: ignore[method-assign]
        server.run()
    except Exception as exc:
        log_hub_event("cli.up", "fatal_error", level="CRITICAL", summary=f"rebot up failed: {exc}", exc=exc)
        raise
    finally:
        console.print("[yellow]Shutting down ReBot Hub safely (drop-proof teardown)...[/yellow]")
        ctx.stop()
        log_hub_event("cli.up", "shutdown_complete", level="INFO", summary="ReBot Hub stopped cleanly")
        shutdown_hub_logging()


def _resolve_desktop_launcher(hub_root: Path, engine: str = "auto") -> tuple[str, list[str]] | None:
    """Resolve the best available native desktop runtime (preferring dynamic-Hz Qt6 GPU WebEngine)."""
    req = (engine or "auto").strip().lower()
    order = ["qt6", "tauri", "webkit"] if req == "auto" else [req]

    for candidate in order:
        if candidate == "qt6":
            qt_py = hub_root / ".envs" / "desktop" / "bin" / "python"
            qt_script = hub_root / "scripts" / "rebot_desktop_qt_window.py"
            if qt_py.is_file() and qt_script.is_file():
                check = subprocess.run(
                    [str(qt_py), "-c", "import PyQt6.QtWebEngineQuick"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if check.returncode == 0:
                    return ("qt6", [str(qt_py), str(qt_script)])
        elif candidate == "tauri":
            tauri_bin = hub_root / "apps" / "desktop-tauri" / "src-tauri" / "target" / "release" / "rebot-hub-desktop"
            if tauri_bin.is_file():
                return ("tauri", [str(tauri_bin)])
        elif candidate == "webkit":
            sys_py = Path("/usr/bin/python3")
            win_script = hub_root / "scripts" / "rebot_desktop_window.py"
            if sys_py.is_file() and win_script.is_file():
                check = subprocess.run(
                    [
                        str(sys_py),
                        "-c",
                        "import gi; gi.require_version('Gtk','3.0'); gi.require_version('WebKit2','4.0'); from gi.repository import Gtk, WebKit2",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if check.returncode == 0:
                    return ("webkit", [str(sys_py), str(win_script)])
    return None


@app.command()
def desktop(
    profile: str = typer.Option(DEFAULT_PROFILE, "--profile", "-p"),
    backend: str = typer.Option("mujoco", "--backend", "-b", help="mock | mujoco | real"),
    mock_sensors: bool | None = typer.Option(
        None,
        "--mock-sensors/--real-sensors",
        help="Auto-uses --real-sensors on --backend real, --mock-sensors on sim",
    ),
    port: int = typer.Option(8080, "--port"),
    attach_only: bool = typer.Option(False, "--attach-only", help="Attach to an already running ReBot Hub gateway"),
    engine: str = typer.Option("auto", "--engine", help="auto | qt6 | webkit | tauri"),
) -> None:
    """Launch standalone native ReBot Hub Studio Desktop App (dynamic-Hz Qt6 WebEngine, Tauri, or GTK3 WebKit2)."""
    use_mock_sensors = (backend != "real") if mock_sensors is None else bool(mock_sensors)
    hub_root = get_hub_root()
    log_dir = init_hub_logging(
        component="desktop",
        backend=backend,
        profile=profile,
        extra_meta={"real_sensors": not use_mock_sensors, "port": port, "engine": engine, "attach_only": attach_only},
        attach_uvicorn=False,
    )
    resolved = _resolve_desktop_launcher(hub_root, engine=engine)
    if resolved is not None:
        kind, base_cmd = resolved
        if kind == "tauri":
            console.print(f"[green]Launching native Tauri 2 desktop binary:[/green] {base_cmd[0]}\n[dim]Runtime logs: {log_dir}[/dim]")
            subprocess.run(base_cmd, check=False)
            shutdown_hub_logging()
            return

        label = "Qt6 WebEngine GPU High-Hz" if kind == "qt6" else "GTK3 + WebKit2GTK"
        console.print(
            f"[green]Launching native Linux Desktop App ({label})[/green] "
            f"profile={profile} backend={backend} real_sensors={not use_mock_sensors} port={port}\n"
            f"[dim]Runtime logs: {log_dir}[/dim]"
        )
        cmd = [
            *base_cmd,
            "--profile",
            profile,
            "--backend",
            backend,
            "--port",
            str(port),
        ]
        if not use_mock_sensors:
            cmd.append("--real-sensors")
        if attach_only:
            cmd.append("--attach-only")
        proc = subprocess.Popen(cmd, cwd=str(hub_root))
        try:
            rc = proc.wait()
            log_hub_event("cli.desktop", "desktop_exited", level="INFO" if rc == 0 else "WARNING", summary=f"Desktop shell exited rc={rc}")
        except KeyboardInterrupt:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except Exception:
                    pass
                try:
                    proc.wait(timeout=18.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
        finally:
            shutdown_hub_logging()
        return

    # Headless fallback when no native GUI runtime is present
    url = f"http://127.0.0.1:{port}"
    console.print(f"[yellow]No native GUI runtime detected; starting web gateway at {url}[/yellow]")
    up(profile=profile, backend=backend, mock_sensors=use_mock_sensors, host="127.0.0.1", port=port, evdev=(backend == "real"))


@app.command()
def mcp(
    profile: str = typer.Option(DEFAULT_PROFILE, "--profile", "-p"),
    backend: str = typer.Option("mock", "--backend", "-b"),
    mock_sensors: bool = typer.Option(True, "--mock-sensors/--real-sensors"),
    transport: str = typer.Option("stdio", "--transport", help="stdio | sse"),
) -> None:
    """Run ReBot Hub as an official MCP 2.x Server exposing all plugins and live resources."""
    from rebot_agent import create_rebot_mcp_server
    from rebot_gateway import ReBotGatewayContext

    init_hub_logging(component="mcp", backend=backend, profile=profile, extra_meta={"transport": transport}, attach_uvicorn=False)
    ctx = ReBotGatewayContext(_resolve_profile(profile), backend=backend, mock_sensors=mock_sensors, embedded=True)
    ctx.start()
    try:
        server = create_rebot_mcp_server(
            registry=ctx.registry,
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            skill_loader=ctx.skill_loader,
        )
        server.run(transport=transport)  # type: ignore[arg-type]
    finally:
        ctx.stop()
        shutdown_hub_logging()


@plugin_app.command("list")
def plugin_list() -> None:
    """List all discovered composable ReBot Hub plugins."""
    from rebot_core import PluginRegistry

    reg = PluginRegistry()
    reg.discover_builtin_plugins()
    table = Table(title="ReBot Hub Registered Plugins")
    table.add_column("Plugin ID", style="cyan")
    table.add_column("Domain")
    table.add_column("Archetype")
    table.add_column("Risk Tier")
    table.add_column("Description")
    for m in reg.list_manifests():
        table.add_row(m.id, m.domain, m.archetype.value, m.risk_tier.value, m.description)
    console.print(table)


@skill_app.command("list")
def skill_list() -> None:
    """List all progressive-disclosure ReBot Hub skills."""
    from rebot_agent import SkillLoader

    loader = SkillLoader()
    table = Table(title="ReBot Hub Skills")
    table.add_column("Name", style="cyan")
    table.add_column("Title")
    table.add_column("Risk")
    table.add_column("Triggers")
    for s in loader.list_skills():
        table.add_row(s.name, s.title, s.risk_tier, ", ".join(s.triggers[:6]))
    console.print(table)


@graph_app.command("run")
def graph_run(
    workflow: str = typer.Argument(..., help="Path to workflow.yaml or skill name"),
    profile: str = typer.Option(DEFAULT_PROFILE, "--profile", "-p"),
    backend: str = typer.Option("mujoco", "--backend", "-b"),
    mode: ExecutionMode = typer.Option(ExecutionMode.SIM_RUN, "--mode", "-m"),
) -> None:
    """Execute a HybridTaskGraph workflow.yaml from the CLI."""
    from rebot_gateway import ReBotGatewayContext

    wf_path = Path(workflow)
    if not wf_path.is_file():
        wf_path = get_hub_root() / "skills" / workflow / "workflow.yaml"
    if not wf_path.is_file():
        raise typer.BadParameter(f"Workflow not found: {workflow}")

    log_dir = init_hub_logging(component="graph", backend=backend, profile=profile, extra_meta={"workflow": workflow, "mode": mode.value}, attach_uvicorn=False)
    ctx = ReBotGatewayContext(_resolve_profile(profile), backend=backend, mock_sensors=True, embedded=True)
    ctx.start()
    try:
        spec = ctx.engine.load_graph_from_yaml(wf_path)
        spec.execution_mode = mode
        snap = ctx.engine.run_sync(spec)
        console.print(f"Graph {spec.graph_id} -> [bold]{snap['status']}[/bold]  [dim](logs: {log_dir})[/dim]")
        for nid, ns in snap["nodes"].items():
            console.print(f"  - {nid} ({ns['status']}): {ns['summary'] or ns['error']}")
        if snap["status"] != "succeeded":
            raise typer.Exit(code=1)
    finally:
        ctx.stop()
        shutdown_hub_logging()


@assets_app.command("init")
def assets_init() -> None:
    """Initialize read-only external symlinks under /home/tony/wey/rebot_assets."""
    script = get_hub_root() / "scripts" / "setup_assets.sh"
    subprocess.run(["bash", str(script)], check=True)


@urdf_app.command("build")
def urdf_build(
    profile: str = typer.Option(DEFAULT_PROFILE, "--profile", "-p"),
) -> None:
    """Assemble modular URDF + compile MjSpec MJCF + verify Pinocchio/MuJoCo parity."""
    from rebot_urdf_studio import build_and_sync_profile

    prof = load_profile(_resolve_profile(profile))
    res = build_and_sync_profile(prof)
    console.print(f"[green]Built assembly {res.assembled.assembly_hash}[/green]")
    console.print(f"  URDF:   {res.assembled.urdf_path}")
    console.print(f"  MJCF:   {res.mjcf_path}")
    console.print(
        f"  Parity: passed={res.parity.passed} "
        f"fk_pos={res.parity.max_fk_pos_err_m:.6f}m "
        f"fk_rot={res.parity.max_fk_rot_err_rad:.6f}rad "
        f"grav={res.parity.max_gravity_err_nm:.6f}Nm"
    )
    console.print(f"  Snapshot: {res.profile_snapshot_path}")
    console.print(f"  Recommended calibrations: {', '.join(res.recommended_calibrations) or 'none'}")


@rt_app.command("start")
def rt_start(
    profile: str = typer.Option(DEFAULT_PROFILE, "--profile", "-p"),
    backend: str = typer.Option("mock", "--backend", "-b", help="mock | mujoco | real"),
    no_evdev: bool = typer.Option(False, "--no-evdev", help="Disable Linux evdev keyboard safety thread"),
) -> None:
    """Start L0 hard-safe real-time daemon (LazyArm: motors stay disabled until explicitly enabled)."""
    from rebot_rt_daemon.daemon import run_daemon_cli

    prof_path = _resolve_profile(profile)
    console.print(f"[cyan]Starting rebot-rt-daemon[/cyan] profile={prof_path.name} backend={backend} (LazyArm=ON)")
    run_daemon_cli(prof_path, backend=backend, enable_evdev=not no_evdev)


@sensor_app.command("start")
def sensor_start(
    profile: str = typer.Option(DEFAULT_PROFILE, "--profile", "-p"),
    mock: bool = typer.Option(False, "--mock", help="Use deterministic synthetic camera & tactile drivers"),
) -> None:
    """Start L1 multi-camera (Gemini 305/2 + UVC) and SEN0705 tactile SHM daemon."""
    from rebot_sensor_daemon import ReBotSensorDaemon

    log_dir = init_hub_logging(component="sensor", backend="mock" if mock else "real", profile=profile, attach_uvicorn=False)
    prof = load_profile(_resolve_profile(profile))
    daemon = ReBotSensorDaemon(prof, force_mock=mock)
    daemon.start()
    console.print(
        f"[green]rebot-sensor-daemon running[/green] cameras={daemon.active_cameras} "
        f"skipped={daemon.skipped_optional_cameras}\n[dim]Runtime logs: {log_dir}[/dim]"
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        daemon.stop()
        shutdown_hub_logging()


@sensor_app.command("tactile-probe")
def sensor_tactile_probe(
    duration: float = typer.Option(1.5, "--duration", "-d", help="Seconds to sample live 50 Hz tactile frames"),
    baudrate: int = typer.Option(115200, "--baud", help="UART baudrate (default 115200)"),
    udev: bool = typer.Option(False, "--udev", help="Print /etc/udev/rules.d/99-rebot-tactile.rules for detected adapters"),
) -> None:
    """Scan CH343P/CP2102 USB-TTL tactile adapters and verify live 50 Hz dual SEN0705 frames."""
    from rebot_sensor_daemon import (
        SEN0705TactileDriver,
        discover_sen0705_ports,
        generate_tactile_udev_rules,
        inspect_tactile_serial_ports,
    )

    ports = inspect_tactile_serial_ports()
    cands = [p for p in ports if p["is_tactile_candidate"]]
    console.print("[bold]Detected USB serial adapters:[/bold]")
    for p in ports:
        tag = p["chip"] or ("VOICE(Yahboom)" if p["is_voice"] else "CAMERA_CDC" if p["is_camera"] else "OTHER")
        console.print(
            f"  {p['device']}  VID:PID={p['vid']:04x}:{p['pid']:04x}  [{tag}]  "
            f"serial={p['serial'] or '-'}  desc={p['description']}"
        )

    if udev:
        if not cands:
            console.print("[red]No CH343P/CP2102 tactile adapters found to generate udev rules.[/red]")
            raise typer.Exit(code=1)
        left_i = cands[0] if len(cands) >= 1 else None
        right_i = cands[1] if len(cands) >= 2 else None
        console.print("\n[bold cyan]# Generated /etc/udev/rules.d/99-rebot-tactile.rules[/bold cyan]")
        print(generate_tactile_udev_rules(left_i, right_i), end="")
        return

    lp, rp = discover_sen0705_ports()
    console.print(f"\nResolved tactile ports: left={lp}  right={rp}")
    drv = SEN0705TactileDriver(left_port=lp, right_port=rp, baudrate=baudrate)
    try:
        drv.open()
        for side, path in drv.active_ports.items():
            rp_real = drv.resolved_ports.get(side, path)
            chip = drv.adapter_chips.get(side, "USB-TTL")
            info = drv.device_info.get(side, {})
            console.print(
                f"  [green]OK[/green] {side:5s}: {path} -> {rp_real} [{chip}] "
                f"VID=0x{info.get('vid', 0):04x} PID={info.get('pid', 0)} model={info.get('model', -1)} fw={info.get('version', 0)}"
            )
        drv.tare(samples=5)
        n_ok = 0
        t0 = time.perf_counter()
        max_l = 0.0
        max_r = 0.0
        while (time.perf_counter() - t0) < max(0.2, duration):
            l_arr, r_arr = drv.read_raw_arrays()
            if drv.is_healthy:
                n_ok += 1
                max_l = max(max_l, float(l_arr.sum()))
                max_r = max(max_r, float(r_arr.sum()))
        dt = max(1e-3, time.perf_counter() - t0)
        console.print(
            f"[bold green]Live stream OK:[/bold green] {n_ok} frames in {dt:.2f}s ({n_ok / dt:.1f} Hz), "
            f"peak_sum L={max_l:.1f} R={max_r:.1f} ADC"
        )
    finally:
        drv.close()


@calib_app.command("autotune")
def calib_autotune(
    profile: str = typer.Option(DEFAULT_PROFILE, "--profile", "-p"),
    style: str = typer.Option("precision_grasp", "--style", help="soft_teleop | precision_grasp | fast_servo"),
    backend: str = typer.Option("mujoco", "--backend", "-b", help="mock | mujoco | real"),
    step_deg: float = typer.Option(2.5, "--step-deg", help="Safe single-joint excitation step (<=3.5 deg)"),
) -> None:
    """Run 4-stage physics-constrained safe closed-loop MIT kp/kd auto-tuner."""
    from rebot_calib_plugins import MITGainAutoTuner
    from rebot_rt_daemon.backends import MockArmBackend, MuJoCoArmBackend, RealB601RSBackend
    from rebot_urdf_studio import build_and_sync_profile

    prof = load_profile(_resolve_profile(profile))
    if backend == "mujoco":
        res_build = build_and_sync_profile(prof)
        b = MuJoCoArmBackend(res_build.mjcf_path, q_init=prof.primary_robot().home_joints_rad)
    elif backend == "mock":
        b = MockArmBackend(q_init=prof.primary_robot().home_joints_rad)
    elif backend == "real":
        b = RealB601RSBackend(prof.primary_robot())
    else:
        raise typer.BadParameter(f"Unknown backend: {backend}")

    tuner = MITGainAutoTuner(prof, b)
    rep = tuner.run(style=style, step_deg=step_deg)  # type: ignore[arg-type]
    status = "[green]ACCEPTED[/green]" if rep.accepted else f"[red]ROLLED BACK ({rep.rollback_reason})[/red]"
    console.print(f"MIT Auto-Tuner ({style}) -> {status}")
    console.print(f"  kp before:      {rep.kp_before}")
    console.print(f"  kp after:       {rep.kp_after}")
    console.print(f"  kd_near after:  {rep.kd_near_after}")
    console.print(f"  kd_far after:   {rep.kd_far_after}")
    if rep.snapshot_path:
        console.print(f"  Profile saved:  {rep.snapshot_path}")


@voice_app.command("test")
def voice_test(
    text: str = typer.Option("立刻急停", "--text", "-t", help="Utterance to test against <50ms safety reflex"),
) -> None:
    """Test local <50ms safety keyword interceptor and serial frame decoder."""
    from rebot_voice import SafetyKeywordInterceptor

    hit = SafetyKeywordInterceptor().match(text)
    if hit is None:
        console.print(f"[cyan]Normal utterance (routed to Agent):[/cyan] {text}")
    else:
        console.print(
            f"[red]SAFETY INTERCEPTED (<50ms):[/red] action={hit.action.value} "
            f"rule={hit.matched_rule} latency={hit.latency_ms:.3f}ms"
        )


@voice_app.command("yahboom-probe")
def voice_yahboom_probe(
    port: str = typer.Option("", "--port", help="Serial port (auto-detects /dev/myspeech or 1a86:7522 if omitted)"),
    baud: int = typer.Option(115200, "--baud", help="UART baudrate (default 115200; some firmware uses 9600)"),
    broadcast: str = typer.Option("init_done", "--broadcast", help="Test speaker broadcast (e.g. init_done / 0x67)"),
    listen_s: float = typer.Option(0.0, "--listen", help="Optional seconds to listen for live spoken CI1302 frames"),
) -> None:
    """Probe Yahboom YB-MAE01 (CI1302+STC8H) USB-UART module, trigger speaker test, and optionally listen live."""
    import serial
    from rebot_voice import YahboomFrameParser, detect_yahboom_serial_port, encode_yahboom_broadcast_frame, load_yahboom_voice_config

    cfg = load_yahboom_voice_config()
    resolved = port.strip() or detect_yahboom_serial_port()
    if not resolved:
        console.print("[yellow]未检测到 Yahboom 语音模块 (VID 1a86:7522 / /dev/myspeech)[/yellow]")
        console.print("  1. 用 Type-C 线将模块插入电脑 USB 口，并确认模块滑动开关拨在右侧 (STC8 通讯档，非左侧 1 烧录档)")
        console.print("  2. 运行 bash scripts/install_yahboom_voice_udev.sh 固定映射为 /dev/myspeech")
        raise typer.Exit(code=1)

    bmap = cfg.get("broadcast_map", {})
    bid = int(bmap[broadcast]["id"]) if broadcast in bmap else int(broadcast, 0)
    frame = encode_yahboom_broadcast_frame(bid)
    console.print(f"[green]Found Yahboom CI1302 on {resolved} @ {baud} 8N1[/green]")
    with serial.Serial(resolved, baud, timeout=0.1) as ser:
        ser.write(frame)
        ser.flush()
        console.print(f"  Sent onboard speaker broadcast {broadcast} (0x{bid:02X}): {frame.hex(' ').upper()}")
        if listen_s > 0:
            console.print(
                f"  Listening for {listen_s:.1f}s... Say wake word ('你好，小亚' / '小雅小雅' / 'Hi Yahboom') then a command (Ctrl+C to stop)"
            )
            parser = YahboomFrameParser()
            cmap = {int(k): v for k, v in (cfg.get("command_map") or {}).items()}
            smap = {int(k): v for k, v in (cfg.get("status_frames") or {}).items()}
            deadline = time.monotonic() + listen_s
            total_rx = 0
            while time.monotonic() < deadline:
                chunk = ser.read(32)
                if not chunk:
                    continue
                total_rx += len(chunk)
                console.print(f"  [dim]RAW ({len(chunk)}B)[/dim] {chunk.hex(' ').upper()}")
                for fr in parser.feed(chunk):
                    if fr.is_status:
                        lbl = smap.get(fr.func, f"status_0x{fr.func:02X}")
                    else:
                        entry = cmap.get(fr.data_id, {})
                        lbl = entry.get("label", f"unknown_cmd_0x{fr.data_id:02X}")
                    console.print(
                        f"  [cyan]FRAME[/cyan] {fr.hex_str} -> func=0x{fr.func:02X} id=0x{fr.data_id:02X} label={lbl}"
                    )
            if total_rx == 0:
                console.print(
                    "[yellow]0 bytes received on UART.[/yellow] 请检查：① 模块拨码开关是否在右端 STC8 档（非 1 烧录档）；"
                    "② 对模块说唤醒词时板载喇叭是否发声；③ 试试 `--baud 9600`。"
                )


@mlops_app.command("export")
def mlops_export(
    version: str = typer.Option("v3.0", "--version", help="LeRobot target format: v2.1 | v3.0 | vNext"),
    tactile_mode: str = typer.Option("summary_vector", "--tactile-mode", help="full_matrix | summary_vector | omit"),
    demogen_factor: int = typer.Option(1, "--demogen", help="DemoGen trajectory augmentation factor (>=1)"),
) -> None:
    """Export Canonical MCAP episodes to version-isolated LeRobot dataset layout."""
    from rebot_core import VramSlotManager
    from rebot_mlops import MLOpsManager, TactileExportMode

    mgr = MLOpsManager(VramSlotManager(probe_gpu=False))
    rep = mgr.export_lerobot(
        version=version,
        tactile_mode=TactileExportMode(tactile_mode),
        demogen_factor=demogen_factor,
    )
    console.print(
        f"[green]Exported LeRobot {rep.target_version}[/green] -> {rep.dataset_dir} "
        f"(episodes={rep.episode_count}, frames={rep.total_frames}, tactile={rep.tactile_mode.value}, worker={rep.worker_env})"
    )


@rl_app.command("train")
def rl_train(
    engine: str = typer.Option("sim2real_ppo_sac", "--engine", help="sim2real_ppo_sac | hil_serl_online | bc_to_rl_finetune"),
    action_mode: str = typer.Option("residual_osc", "--action-mode", help="residual_osc | delta_tcp | residual_over_bc | delta_q"),
    iterations: int = typer.Option(10, "--iterations"),
    gauntlet: bool = typer.Option(True, "--gauntlet/--no-gauntlet", help="Run T0-T3 Sim2Real Gauntlet immediately"),
) -> None:
    """Train a residual RL policy on isomorphic ReBotRLEnv and optionally certify via T0-T3 Gauntlet."""
    from rebot_core import VramSlotManager
    from rebot_rl import ActionSpaceMode, RLEngineType, RLTrainingManager

    mgr = RLTrainingManager(VramSlotManager(probe_gpu=False))
    job = mgr.start_training(
        engine=RLEngineType(engine),
        action_mode=ActionSpaceMode(action_mode),
        total_iterations=iterations,
        synchronous=True,
    )
    console.print(f"[green]RL job {job.job_id}[/green] -> ckpt={job.checkpoint_id} status={job.status}")
    if gauntlet and job.status == "succeeded":
        rep = mgr.run_gauntlet(job.checkpoint_id, episodes_per_tier=6)
        console.print(f"  {rep.summary}")


@worker_app.command("list")
def worker_list() -> None:
    """List isolated .envs/workers/* sandboxes declared in configs/workers.yaml."""
    from rebot_core import WorkerManager

    wm = WorkerManager()
    table = Table(title="ReBot Hub Isolated Workers (.envs/workers/*)")
    table.add_column("Worker", style="cyan")
    table.add_column("Role")
    table.add_column("Python")
    table.add_column("VRAM MB")
    table.add_column("Manifest")
    table.add_column("Installed")
    for w in wm.list_workers():
        table.add_row(
            w.name,
            w.role,
            w.python_version,
            str(w.vram_mb),
            "OK" if w.manifest_exists else "MISSING",
            "[green]READY[/green]" if w.installed else "[yellow]ON-DEMAND[/yellow]",
        )
    console.print(table)


@worker_app.command("init")
def worker_init(
    name: str = typer.Argument(..., help="Worker name from configs/workers.yaml (e.g. lerobot_v3, rl_sim, vllm)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print uv provisioning command without creating venv"),
) -> None:
    """Create an isolated .envs/workers/<name> Python sandbox on demand."""
    from rebot_core import WorkerManager

    res = WorkerManager().provision_worker(name, dry_run=dry_run)
    console.print(f"[green]Worker {name}[/green] dry_run={dry_run}: {res['command']}")


@logs_app.command("list")
def logs_list(
    limit: int = typer.Option(15, "--limit", "-n", help="Max number of recent sessions to display"),
) -> None:
    """List recent runtime log sessions inside hub_log/."""
    sessions = list_log_sessions(limit=limit)
    if not sessions:
        console.print("[yellow]No sessions found in hub_log/ yet.[/yellow]")
        return
    table = Table(title="ReBot Hub Runtime Log Sessions (hub_log/)")
    table.add_column("Session ID", style="cyan")
    table.add_column("Created")
    table.add_column("Backend")
    table.add_column("Profile")
    table.add_column("Warn/Err Lines")
    table.add_column("Files")
    for s in sessions:
        err_cnt = int(s["error_lines"])
        err_cell = f"[red]{err_cnt}[/red]" if err_cnt > 0 else "[green]0[/green]"
        files_str = ", ".join(f"{k}({v}B)" for k, v in s["files"].items())
        table.add_row(s["session_id"], s["created_at"], s["backend"] or "-", s["profile"] or "-", err_cell, files_str)
    console.print(table)


@logs_app.command("tail")
def logs_tail(
    file: str = typer.Option("hub.log", "--file", "-f", help="hub.log | errors.log | events.jsonl | desktop_qt.log | rt_daemon.log | session_meta.json"),
    lines: int = typer.Option(100, "--lines", "-n"),
    session: str = typer.Option("latest", "--session", "-s"),
) -> None:
    """Print the tail of a log file from hub_log/latest (or a specific session)."""
    res = read_log_tail(filename=file, lines=lines, session=session)
    if not res.get("ok"):
        console.print(f"[yellow]{res.get('error', 'No logs available')}[/yellow]")
        raise typer.Exit(code=1)
    console.print(f"[bold cyan]{res['path']}[/bold cyan] (showing {len(res['lines'])} / {res['total_lines']} lines)\n")
    for ln in res["lines"]:
        print(ln)


@logs_app.command("errors")
def logs_errors(
    lines: int = typer.Option(120, "--lines", "-n"),
    session: str = typer.Option("latest", "--session", "-s"),
) -> None:
    """Quickly show WARNING/ERROR/traceback lines from errors.log."""
    res = read_log_tail(filename="errors.log", lines=lines, session=session)
    if not res.get("ok"):
        console.print(f"[yellow]{res.get('error', 'No logs available')}[/yellow]")
        raise typer.Exit(code=1)
    console.print(f"[bold red]{res['path']}[/bold red] ({res['total_lines']} lines)\n")
    if not res["lines"]:
        console.print("[green]No warnings or errors recorded in this session.[/green]")
        return
    for ln in res["lines"]:
        print(ln)


@logs_app.command("path")
def logs_path() -> None:
    """Print the resolved path of hub_log/latest."""
    res = read_log_tail(filename="hub.log", lines=1, session="latest")
    if not res.get("ok"):
        console.print(str(get_hub_root() / "hub_log"))
        return
    print(str(Path(res["path"]).parent))


if __name__ == "__main__":
    app()
