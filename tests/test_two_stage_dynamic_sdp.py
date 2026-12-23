"""Unit & integration tests for fused two-stage CPQR static + physically feasible SDP dynamic SysID."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pinocchio as pin
import pytest

from rebot_calib_plugins.two_stage_sysid import (
    cpqr_select_base_columns,
    build_static_safe_tour,
    build_structural_dynamic_base,
    export_param_id_npz,
    generate_fourier_excitation_trajectories,
    import_param_id_npz,
    run_two_stage_dynamic_identification,
    solve_static_robust_wls,
)
from rebot_contracts import (
    ControlMode,
    ExecutionMode,
    HybridTaskGraphSpec,
    TaskNodeSpec,
    get_hub_root,
    load_profile,
    resolve_asset_path,
)
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel


def _build_nominal_dyn() -> tuple[Any, PinocchioDynamicsModel]:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rob = prof.primary_robot()
    # Isolate nominal URDF without profile calibration overrides
    rob.mit_v15.gravity_model_mode = "legacy"
    rob.mit_v15.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    rob.mit_v15.gravity_ff_bias_nm = [0.0] * 6
    rob.mit_v15.gravity_static_delta = []
    rob.mit_v15.gravity_static_base_cols = []
    rob.mit_v15.gravity_static_base_params = []
    rob.mit_v15.dynamics_identified_enable = False
    rob.mit_v15.dynamics_pi_phys = []
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(str(rob.assets.urdf)),
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        extra_payload_mass_kg=float(rob.mit_v15.gravity_payload_mass_kg),
        extra_payload_com_link6_m=list(rob.mit_v15.gravity_payload_com_link6_m),
        asset_hash=str(getattr(rob.assets, "compiled_hash", "") or ""),
    )
    return rob, dyn


def _make_mock_ctx(tmp_path: Path, *, persist_profile_changes: bool = False) -> ReBotGatewayContext:
    src = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"
    prof_path = tmp_path / "test_profile.yaml"
    prof_path.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        prof_path,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "gen_plugins",
        shm_prefix=f"t_sdp_{tag}",
        socket_path=tmp_path / f"rt_sdp_{tag}.sock",
        persist_profile_changes=persist_profile_changes,
    )
    ctx.llm_router.keys_file = tmp_path / "llm_keys.json"
    return ctx


def test_arm6_reduction_and_static_gravity_regressor_parity() -> None:
    _rob, dyn = _build_nominal_dyn()
    assert dyn.model.nv >= 6
    arm6 = dyn.arm6_model_copy()
    assert arm6.nv == 6
    d6 = arm6.createData()
    pi_nom = dyn.arm6_nominal_inertial_params()
    assert pi_nom.shape == (60,)
    pi_g_nom = np.concatenate([pi_nom[10 * b : 10 * b + 4] for b in range(6)])
    assert pi_g_nom.shape == (24,)

    rng = np.random.default_rng(17)
    for _ in range(12):
        q6 = rng.uniform([-1.5, -0.2, -1.6, -1.5, -1.4, -1.5], [1.5, 1.8, 0.2, 1.5, 1.4, 1.5])
        g_full = dyn.gravity(q6)
        g_red = pin.computeGeneralizedGravity(arm6, d6, q6)
        assert float(np.max(np.abs(g_full - g_red))) < 1e-10
        Yg = dyn.arm6_static_gravity_regressor(q6)
        assert Yg.shape == (6, 24)
        assert float(np.max(np.abs(Yg @ pi_g_nom - g_full))) < 1e-10


def test_stage1_cpqr_robust_wls_with_outliers_and_tau_ff_anchor() -> None:
    rob, dyn = _build_nominal_dyn()
    keyframes, tour_diag = build_static_safe_tour(
        dyn,
        mjcf_path=resolve_asset_path(rob.assets.mjcf),
        num_poses=40,
        safety_cfg=rob.safety_shield,
        bidirectional=True,
    )
    assert len(keyframes) >= 24
    assert int(tour_diag["base_regressor_rank"]) == 10

    Yg_blocks = [dyn.arm6_static_gravity_regressor(q) for q in keyframes]
    Yg_stack = np.vstack([Y[1:6, :] for Y in Yg_blocks])
    idx_g, rank, _ = cpqr_select_base_columns(Yg_stack)
    assert rank == 10
    assert len(idx_g) == 10

    pi_nom = dyn.arm6_nominal_inertial_params()
    pi_g_nom = np.concatenate([pi_nom[10 * b : 10 * b + 4] for b in range(6)])
    rng = np.random.default_rng(99)
    pi_g_true = pi_g_nom * rng.uniform(0.92, 1.15, size=24)
    true_bias = np.array([0.0, 0.14, -0.09, 0.05, -0.03, 0.02], dtype=np.float64)
    fc_true = np.array([0.50, 0.25, 0.30, 0.14, 0.10, 0.10], dtype=np.float64)

    # Create bidirectional (+1/-1) stiction pairs per pose and take midpoint equilibrium torques
    # (canceling symmetric Coulomb stiction, matching gravity_friction_sysid Stage-1), plus 10% severe outliers
    N_kf = len(keyframes)
    Y_obs = np.zeros((N_kf, 6, 10), dtype=np.float64)
    tau_obs = np.zeros((N_kf, 6), dtype=np.float64)
    for row, q in enumerate(keyframes):
        Yg_q = dyn.arm6_static_gravity_regressor(q)
        g_q = Yg_q @ pi_g_true + true_bias
        tau_p = g_q + fc_true + rng.normal(0.0, 0.012, size=6)
        tau_n = g_q - fc_true + rng.normal(0.0, 0.012, size=6)
        Y_obs[row] = Yg_q[:, idx_g]
        tau_obs[row] = 0.5 * (tau_p + tau_n)
    outlier_idx = rng.choice(N_kf, size=max(3, N_kf // 10), replace=False)
    for oi in outlier_idx:
        tau_obs[oi, 1:5] += rng.choice([-1.2, 1.2], size=4)

    fit = solve_static_robust_wls(Y_obs, tau_obs, use_offset=True)
    pi_hat = np.asarray(fit["pi_g"], dtype=np.float64)
    off_hat = np.asarray(fit["offset"], dtype=np.float64)
    assert off_hat[0] == 0.0
    assert int(fit["n_rejected"]) > 0

    # Evaluate on independent held-out poses (pure equilibrium torque without outlier/stiction)
    val_qs = [rng.uniform([-1.2, -0.1, -1.5, -1.4, -1.2, -1.2], [1.2, 1.6, 0.0, 1.4, 1.2, 1.2]) for _ in range(20)]
    errs = []
    for qv in val_qs:
        Yg_v = dyn.arm6_static_gravity_regressor(qv)
        g_true_v = (Yg_v @ pi_g_true + true_bias)[1:5]
        g_pred_v = (Yg_v[:, idx_g] @ pi_hat + off_hat)[1:5]
        errs.append(g_pred_v - g_true_v)
    rmse_holdout = float(np.sqrt(np.mean(np.square(np.vstack(errs)))))
    assert rmse_holdout < 0.035


def test_stage2_fourier_excitation_and_sdp_identification() -> None:
    rob, dyn = _build_nominal_dyn()
    bundle = generate_fourier_excitation_trajectories(
        dyn,
        mjcf_path=resolve_asset_path(rob.assets.mjcf),
        safety_cfg=rob.safety_shield,
        q_home=np.asarray(rob.home_joints_rad[:6], dtype=np.float64),
        n_train_segments=4,
        n_val_segments=2,
        sample_dt=0.02,
        max_vel=1.0,
        max_acc=3.2,
        seg_period_s=4.0,
    )
    rep = bundle["preflight_report"]
    assert rep["ok"] is True
    assert rep["self_collision_violations"] == 0
    assert rep["min_margin_rad"] > 0.0

    for split_name in ("train", "val"):
        tr = bundle[split_name]
        qd = tr["qd"]
        qdd = tr["qdd"]
        # C2 endpoint continuity (starts and ends smoothly near zero velocity & accel)
        assert float(np.max(np.abs(qd[0]))) < 1e-3
        assert float(np.max(np.abs(qd[-1]))) < 1e-3
        assert float(np.max(np.abs(qdd[0]))) < 1e-2
        assert float(np.max(np.abs(qdd[-1]))) < 1e-2

    # Synthesize perturbed ground-truth dynamic data
    arm6_true = dyn.arm6_model_copy()
    for jid in range(1, 7):
        iner = arm6_true.inertias[jid]
        arm6_true.inertias[jid] = pin.Inertia(iner.mass * 1.10, iner.lever, iner.inertia * 1.15)
    d_true = arm6_true.createData()
    fv_true = np.array([0.07, 0.05, 0.06, 0.02, 0.015, 0.015], dtype=np.float64)
    fc_true = np.array([0.52, 0.28, 0.34, 0.14, 0.11, 0.12], dtype=np.float64)

    def _sim_split(tr: dict[str, Any], seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        t_s = np.asarray(tr["time"], dtype=np.float64)
        q_s = np.asarray(tr["q"], dtype=np.float64)
        qd_s = np.asarray(tr["qd"], dtype=np.float64)
        qdd_s = np.asarray(tr["qdd"], dtype=np.float64)
        tau_s = np.zeros_like(q_s)
        for k in range(len(t_s)):
            tau_s[k] = pin.rnea(arm6_true, d_true, q_s[k], qd_s[k], qdd_s[k]) + fv_true * qd_s[k] + fc_true * np.tanh(qd_s[k] / 0.05)
        tau_s += rng.normal(0.0, 0.01, size=tau_s.shape)
        return {"time": t_s, "q": q_s, "dq": qd_s, "tau": tau_s}

    train_raw = _sim_split(bundle["train"], 31)
    val_raw = _sim_split(bundle["val"], 32)

    # Lock Stage-1 true static gravity
    q_sample = train_raw["q"][::8]
    Yg_s = np.vstack([dyn.arm6_static_gravity_regressor(qr)[1:6, :] for qr in q_sample])
    idx_g, _, _ = cpqr_select_base_columns(Yg_s)
    tau_g_true = np.vstack([pin.computeGeneralizedGravity(arm6_true, d_true, qr) for qr in q_sample])
    st_fit = solve_static_robust_wls(
        np.asarray([dyn.arm6_static_gravity_regressor(qr)[:, idx_g] for qr in q_sample]),
        tau_g_true,
        use_offset=False,
    )
    static_ctx = {"idx_g": idx_g.tolist(), "pi_g": st_fit["pi_g"].tolist(), "offset": [0.0] * 6}

    dyn_res = run_two_stage_dynamic_identification(
        dyn.arm6_model_copy(),
        train_raw,
        val_raw,
        static_ctx,
        filter_cutoff_hz=2.5,
        trim_edges=40,
        coulomb_v0=0.05,
    )
    assert dyn_res["spd_info"]["all_spd"] is True
    assert float(dyn_res["val_metrics"]["overall"]["r2"]) > 0.99
    assert np.all(dyn_res["fc"] >= 0.0) and np.all(dyn_res["fv"] >= 0.0)

    # Verify _id_arm6_model native C++ crba/rnea parity with dynamic regressor
    rob.mit_v15.dynamics_pi_phys = dyn_res["pi_phys"].tolist()
    rob.mit_v15.dynamics_pi_phys_hash = str(rob.assets.compiled_hash or "")
    rob.mit_v15.dynamics_identified_enable = True
    dyn.sync_runtime_dynamics_config(rob.mit_v15)
    assert dyn.has_active_identified_inertias() is True
    rng = np.random.default_rng(7)
    q_t = rng.uniform(-1.0, 1.0, size=6)
    dq_t = rng.uniform(-0.8, 0.8, size=6)
    ddq_t = rng.uniform(-1.5, 1.5, size=6)
    Y_full = pin.computeJointTorqueRegressor(dyn.arm6_model_copy(), dyn.arm6_model_copy().createData(), q_t, dq_t, ddq_t)
    tau_reg = Y_full @ dyn_res["pi_phys"]
    M_id, C_dq_id, g_id = dyn.mass_matrix_and_coriolis(q_t, dq_t)
    tau_cpp = M_id @ ddq_t + C_dq_id + g_id
    assert float(np.max(np.abs(tau_reg - tau_cpp))) < 1e-8


def test_real_npz_interop_and_bare_arm_warning(tmp_path: Path) -> None:
    rob, dyn = _build_nominal_dyn()
    ref_root = Path("/home/tony/wey/rebot_developer/rebot_parameter_identify")
    real_static_npz = ref_root / "results/static/id_rs/real/rs_static_robust_wls.npz"
    real_dyn_npz = ref_root / "results/dynamic/ident_rs_real/rs_real_identified_params.npz"

    if real_static_npz.exists():
        # Bare-arm static .npz against assembled URDF must warn & require force_override
        imp_warn = import_param_id_npz(real_static_npz, dyn, force_override=False)
        assert imp_warn["ok"] is False
        assert imp_warn["requires_force_override"] is True
        assert imp_warn["payload_mismatch_warning"] is True
        assert float(imp_warn["max_gravity_diff_nm"]) > 0.35

        imp_ok = import_param_id_npz(real_static_npz, dyn, force_override=True)
        assert imp_ok["ok"] is True
        assert len(imp_ok["static_cols"]) == 10
        assert len(imp_ok["static_params"]) == 10

    if real_dyn_npz.exists():
        imp_d = import_param_id_npz(real_dyn_npz, dyn, force_override=True)
        assert imp_d["ok"] is True
        assert len(imp_d["pi_phys"]) == 60
        assert len(imp_d["fc"]) == 6
        assert len(imp_d["fv"]) == 6

    # Always test roundtrip export -> import with matching assembled URDF hash
    arm6 = dyn.arm6_model_copy()
    pin_ctx = build_structural_dynamic_base(arm6, dynamic_only=True)
    pi_nom = dyn.arm6_nominal_inertial_params()
    rng_s = np.random.default_rng(123)
    q_rand = [rng_s.uniform([-1.2, -0.1, -1.4, -1.2, -1.2, -1.2], [1.2, 1.5, 0.0, 1.2, 1.2, 1.2]) for _ in range(25)]
    Yg_list = [dyn.arm6_static_gravity_regressor(qr) for qr in q_rand]
    idx_g, rank_s, _ = cpqr_select_base_columns(np.vstack([Y[1:6, :] for Y in Yg_list]))
    assert rank_s == 10
    pi_g_nom = np.concatenate([pi_nom[10 * b : 10 * b + 4] for b in range(6)])
    beta_g_nom, *_ = np.linalg.lstsq(
        np.vstack([Y[:, idx_g] for Y in Yg_list]),
        np.concatenate([Y @ pi_g_nom for Y in Yg_list]),
        rcond=None,
    )
    static_res = {
        "idx_g": idx_g,
        "pi_g": beta_g_nom,
        "offset": np.zeros(6),
        "f_c_static": np.array([0.4, 0.2, 0.2, 0.1, 0.1, 0.1]),
    }
    dyn_res = {
        "param_names": list(pin_ctx["base_names"]) + [f"fv_j{i+1}" for i in range(6)] + [f"fc_j{i+1}" for i in range(6)],
        "theta_hat": np.zeros(len(pin_ctx["base_names"]) + 12),
        "param_std": np.zeros(len(pin_ctx["base_names"]) + 12),
        "beta_inertial": pin_ctx["beta_cad"],
        "beta_cad": pin_ctx["beta_cad"],
        "base_cols": pin_ctx["base_cols"],
        "dep_cols": pin_ctx["dep_cols"],
        "Kd": pin_ctx["Kd"],
        "pi_phys": pi_nom,
        "fv": np.array([0.05] * 6),
        "fc": np.array([0.2] * 6),
        "coulomb_v0": 0.05,
        "static_gravity": static_res,
    }
    exp = export_param_id_npz(
        tmp_path / "exp",
        robot_id="b601_test",
        compiled_hash=str(rob.assets.compiled_hash or ""),
        urdf_path=str(rob.assets.urdf),
        static_result=static_res,
        dynamic_result=dyn_res,
    )
    imp_rt = import_param_id_npz(exp["dynamic_npz_path"], dyn, force_override=False)
    assert imp_rt["ok"] is True
    assert imp_rt["payload_mismatch_warning"] is False
    assert np.allclose(imp_rt["pi_phys"], pi_nom.tolist(), atol=1e-6)


def test_gateway_dynamic_sdp_and_runtime_endpoints(tmp_path: Path) -> None:
    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=True)
    app = create_gateway_app(ctx, manage_lifecycle=False)
    ctx.start()
    try:
        with TestClient(app) as http:
            # 1. Stage-2 preflight
            g_pre = HybridTaskGraphSpec(
                graph_id="test_sdp_pre",
                robot_id="b601_rs_primary",
                execution_mode=ExecutionMode.SIM_RUN,
                nodes=[
                    TaskNodeSpec(
                        id="dynamic_sdp_sysid",
                        kind="action",
                        plugin="calibration.dynamic_sdp_sysid",
                        params={"phase": "preflight", "n_train_segments": 3, "n_val_segments": 1},
                    )
                ],
            )
            ctx.engine.run_sync(g_pre, timeout_s=20.0)
            snap_pre = ctx.engine.snapshot()
            assert snap_pre["status"] == "succeeded"
            out_pre = snap_pre["nodes"]["dynamic_sdp_sysid"]["output"]
            assert out_pre["phase"] == "preflight"
            assert out_pre["preflight_report"]["ok"] is True

            # 2. Stage-2 half_speed_test
            ctx.bridge.enable_motors()
            g_half = HybridTaskGraphSpec(
                graph_id="test_sdp_half",
                robot_id="b601_rs_primary",
                execution_mode=ExecutionMode.SIM_RUN,
                nodes=[
                    TaskNodeSpec(
                        id="dynamic_sdp_sysid",
                        kind="action",
                        plugin="calibration.dynamic_sdp_sysid",
                        params={"phase": "half_speed_test", "n_train_segments": 2, "n_val_segments": 1, "speed_scale": 0.5},
                    )
                ],
            )
            ctx.engine.run_sync(g_half, timeout_s=100.0)
            snap_half = ctx.engine.snapshot()
            assert snap_half["status"] == "succeeded"
            assert snap_half["nodes"]["dynamic_sdp_sysid"]["output"]["half_speed_passed"] is True

            # 3. Stage-2 full_collect_and_id (in mock mode runs synthetic RNEA ground truth + SDP)
            g_full = HybridTaskGraphSpec(
                graph_id="test_sdp_full",
                robot_id="b601_rs_primary",
                execution_mode=ExecutionMode.SIM_RUN,
                nodes=[
                    TaskNodeSpec(
                        id="dynamic_sdp_sysid",
                        kind="action",
                        plugin="calibration.dynamic_sdp_sysid",
                        params={"phase": "full_collect_and_id", "n_train_segments": 4, "n_val_segments": 2, "trim_edges": 30},
                    )
                ],
            )
            ctx.engine.run_sync(g_full, timeout_s=200.0)
            snap_full = ctx.engine.snapshot()
            assert snap_full["status"] == "succeeded", snap_full["nodes"]["dynamic_sdp_sysid"].get("error")
            out_full = snap_full["nodes"]["dynamic_sdp_sysid"]["output"]
            assert out_full["accepted"] is True
            assert out_full["spd_info"]["all_spd"] is True
            assert Path(out_full["dynamic_npz_path"]).exists()

            # 4. Runtime HTTP toggles & bounds
            resp_rt = http.post(
                "/api/calibration/dynamics/runtime",
                json={
                    "dynamics_identified_enable": True,
                    "free_teach_fric_assist_scale": 0.35,
                    "traj_dyn_ff_enable": True,
                    "persist": True,
                },
            )
            assert resp_rt.status_code == 200
            j_rt = resp_rt.json()
            assert j_rt["ok"] is True
            assert j_rt["pi_phys_active"] is True
            assert abs(j_rt["free_teach_fric_assist_scale"] - 0.35) < 1e-6
            assert j_rt["traj_dyn_ff_enable"] is True

            # 5. Export & import NPZ routes
            resp_exp = http.get("/api/calibration/dynamics/export_npz")
            assert resp_exp.status_code == 200
            dyn_npz = resp_exp.json()["dynamic_npz_path"]
            assert Path(dyn_npz).exists()

            resp_imp_warn = http.post(
                "/api/calibration/dynamics/import_npz",
                json={"npz_path": dyn_npz, "force_override": False, "persist": False},
            )
            assert resp_imp_warn.status_code == 200
            j_warn = resp_imp_warn.json()
            assert j_warn["ok"] is False
            assert j_warn["requires_force_override"] is True
            assert float(j_warn["max_gravity_diff_nm"]) > 0.35

            resp_imp = http.post(
                "/api/calibration/dynamics/import_npz",
                json={"npz_path": dyn_npz, "force_override": True, "persist": False},
            )
            assert resp_imp.status_code == 200
            assert resp_imp.json()["ok"] is True
    finally:
        ctx.stop()
