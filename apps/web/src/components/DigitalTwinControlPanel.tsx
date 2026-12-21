import { TwinOperatorPanel } from "./TwinOperatorPanel";
import React, { useEffect, useRef, useState } from "react";
import { Anchor, BookmarkCheck, Pause, Play, RefreshCw, RotateCcw, ShieldAlert, Square } from "lucide-react";
import type { DigitalTwinTeleopV15Status, HubStateSnapshot, ReBotClient, TcpPivotPattern } from "@rebot/protocol-sdk";

interface DigitalTwinControlPanelProps {
  allowRealMotion?: boolean;
  client: ReBotClient;
  snapshot: HubStateSnapshot | null;
  runSafe: (label: string, fn: () => Promise<unknown>) => Promise<unknown>;
  onSwitchPalmReal: () => Promise<void>;
  onSaveVirtualObservePose?: (qRad: number[]) => void;
  onTwinState?: (state: DigitalTwinTeleopV15Status) => void;
}

const JOINT_LABELS = ["J1 底座", "J2 大臂", "J3 小臂", "J4 腕1", "J5 腕2", "J6 腕3"];
const JOINT_LIMITS_DEG: Array<[number, number]> = [
  [-158, 158],
  [-6, 173],
  [-12, 173],
  [-98, 98],
  [-88, 88],
  [-158, 158],
];

const radToDeg = (r: number) => (r * 180) / Math.PI;
const degToRad = (d: number) => (d * Math.PI) / 180;

export const DigitalTwinControlPanel: React.FC<DigitalTwinControlPanelProps> = ({
  client,
  snapshot,
  runSafe,
  onSwitchPalmReal,
  allowRealMotion = false,
  onSaveVirtualObservePose,
  onTwinState,
}) => {
  const palm = snapshot?.palm_follow;
  const twin = snapshot?.twin_teleop;

  const [localQDeg, setLocalQDeg] = useState<number[]>([0, 20, 21, 5, 0, 0]);
  const [localGrip, setLocalGrip] = useState<number>(285.2);
  const [localIk, setLocalIk] = useState<[number, number, number]>([0.28, 0.0, 0.25]);
  const [localSpeed, setLocalSpeed] = useState<number>(25.0);
  const [localPivotRpy, setLocalPivotRpy] = useState<[number, number, number]>([0, 0, 0]);
  const [localPivotOffsetMm, setLocalPivotOffsetMm] = useState<number>(0);
  const [localPivotPitchAmp, setLocalPivotPitchAmp] = useState<number>(24);
  const [localPivotYawAmp, setLocalPivotYawAmp] = useState<number>(24);
  const [localPivotRollAmp, setLocalPivotRollAmp] = useState<number>(50);
  const [localPivotPeriod, setLocalPivotPeriod] = useState<number>(8);
  const lastTxRef = useRef<number>(0);

  // Sync local sliders when backend state resets/syncs or when panel is not actively sliding
  useEffect(() => {
    if (!twin?.active) return;
    if (twin.q_des_rad?.length === 6) {
      setLocalQDeg(twin.q_des_rad.map((v) => Number(radToDeg(v).toFixed(1))));
    }
    if (Number.isFinite(twin.gripper_des_deg)) {
      setLocalGrip(Number(twin.gripper_des_deg.toFixed(1)));
    }
    if (twin.ik_target_xyz?.length === 3) {
      setLocalIk([
        Number(twin.ik_target_xyz[0].toFixed(3)),
        Number(twin.ik_target_xyz[1].toFixed(3)),
        Number(twin.ik_target_xyz[2].toFixed(3)),
      ]);
    }
    if (Number.isFinite(twin.max_speed_deg_s)) {
      setLocalSpeed(Number(twin.max_speed_deg_s.toFixed(0)));
    }
    if (twin.pivot_rpy_deg?.length === 3) {
      setLocalPivotRpy([
        Number(twin.pivot_rpy_deg[0].toFixed(1)),
        Number(twin.pivot_rpy_deg[1].toFixed(1)),
        Number(twin.pivot_rpy_deg[2].toFixed(1)),
      ]);
    }
    if (Number.isFinite(twin.pivot_tcp_offset_m)) {
      setLocalPivotOffsetMm(Math.round((twin.pivot_tcp_offset_m ?? 0) * 1000));
    }
    if (Number.isFinite(twin.pivot_pitch_amp_deg)) {
      setLocalPivotPitchAmp(Number((twin.pivot_pitch_amp_deg ?? 20).toFixed(0)));
    }
    if (Number.isFinite(twin.pivot_yaw_amp_deg)) {
      setLocalPivotYawAmp(Number((twin.pivot_yaw_amp_deg ?? 20).toFixed(0)));
    }
    if (Number.isFinite(twin.pivot_roll_amp_deg)) {
      setLocalPivotRollAmp(Number((twin.pivot_roll_amp_deg ?? 35).toFixed(0)));
    }
    if (Number.isFinite(twin.pivot_period_s)) {
      setLocalPivotPeriod(Number((twin.pivot_period_s ?? 8).toFixed(1)));
    }
  }, [
    twin?.active,
    twin?.mode,
    twin?.armed,
    twin?.cmd_seq,
    twin?.q_des_rad?.[0],
    twin?.q_des_rad?.[1],
    twin?.q_des_rad?.[2],
    twin?.q_des_rad?.[3],
    twin?.q_des_rad?.[4],
    twin?.q_des_rad?.[5],
    twin?.ik_target_xyz?.[0],
    twin?.ik_target_xyz?.[1],
    twin?.ik_target_xyz?.[2],
    twin?.pivot_rpy_deg?.[0],
    twin?.pivot_rpy_deg?.[1],
    twin?.pivot_rpy_deg?.[2],
    twin?.pivot_tcp_offset_m,
    twin?.pivot_pattern,
    twin?.pivot_auto_running,
    twin?.pivot_state,
  ]);

  const sendThrottled = (payload: Parameters<ReBotClient["sendTwinTeleopCommand"]>[0]) => {
    const now = performance.now();
    if (now - lastTxRef.current < 35) return;
    lastTxRef.current = now;
    void client.sendTwinTeleopCommand(payload).catch(() => undefined);
  };

  if (!palm?.active && !twin?.active) {
    return null;
  }

  return (
    <div className="rb-stack" style={{ gap: 10 }}>
      {palm?.active && (
        <div className="rb-card" style={{ borderColor: "rgba(16, 185, 129, 0.4)" }}>
          <div className="rb-card-head">
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <strong>手掌视觉实时跟随 (palm_follow_v14)</strong>
              <span className={`rb-pill ${palm.virtual_preview ? "rb-pill-warn" : "rb-pill-ok"}`}>
                {palm.virtual_preview ? "3D 孪生预演（不驱真机）" : `${palm.mode_tag.toUpperCase()} 视觉伺服`}
              </span>
              <span className="rb-pill">FSM: {palm.fsm_mode}</span>
              {palm.dedicated_window && (
                <span className="rb-pill rb-pill-ok rb-mono">
                  独立 60fps 专用窗口{palm.camera_resolution ? ` · ${palm.camera_resolution}` : ""}
                </span>
              )}
              {!palm.following && (
                <span className="rb-pill rb-pill-warn">已就位 HOME 待命 · 按 Space 启动追踪</span>
              )}
              <span className="rb-pill rb-mono">
                {palm.visible ? `可见 · 深度 ${palm.target_depth_m.toFixed(2)}m · 误差 ${(palm.error_norm_m * 100).toFixed(1)}cm` : "等待手掌入镜"}
              </span>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <button
                type="button"
                className={`rb-btn ${!palm.following ? "rb-btn-primary" : ""}`}
                onClick={() => void runSafe(palm.following ? "暂停跟随" : "开始 / 恢复追踪", () => client.togglePalmFollowV14(!palm.following))}
                title="启动、暂停或恢复机械臂手掌追踪（快捷键: Space / G）"
              >
                {palm.following ? "暂停追踪 (Space / G)" : "开始追踪 (Space / G)"}
              </button>
              {palm.virtual_preview && snapshot?.backend === "real" && (
                <button
                  type="button"
                  className="rb-btn rb-btn-primary"
                  onClick={() => void onSwitchPalmReal()}
                >
                  <Play size={12} />
                  切至真机跟随
                </button>
              )}
              <button
                type="button"
                className="rb-btn rb-btn-danger"
                onClick={() => void runSafe("停止手掌追踪", () => client.stopPalmFollowV14())}
              >
                <Square size={12} />
                停止手掌追踪
              </button>
            </div>
          </div>
          <div style={{ padding: "8px 12px", fontSize: 12, display: "flex", gap: 14, flexWrap: "wrap" }} className="rb-mono rb-muted">
            {(["low", "medium", "high", "full"] as const).map((level,i) => (
              <button key={level} type="button" aria-pressed={palm.speed_level === level}
                className={palm.speed_level === level ? "rb-btn rb-btn-primary" : "rb-btn"}
                onClick={() => void runSafe("切换追踪速度", () => client.setPalmSpeed(level))}>
                {["低速","中速","高速","全速"][i]}
              </button>
            ))}
            <span>上限 {palm.speed_cap_rad_s ?? "—"} rad/s</span>
            <span>{palm.palm_fast ? "高速采集" : "采集"} · 彩色 {palm.color_fps ?? "—"} / 深度 {palm.depth_fps ?? "—"} FPS</span>
            {palm.palm_fast && <span className={palm.capture_60s_passed === false ? "rb-text-danger" : ""}>
              {palm.capture_60s_passed == null ? "正在统计 60 秒有效帧率" :
                `近 60 秒 · 彩色 ${palm.color_60s_fps} / 深度 ${palm.depth_60s_fps} FPS · ${palm.capture_60s_passed ? "达标" : "未达 55 FPS"}`}
            </span>}
            {palm.dedicated_window ? (
              <span>
                识别 {palm.vision_fps ?? "—"} FPS · 延迟 {palm.obs_age_ms_avg ?? "—"} ms
              </span>
            ) : (
              <span>识别 {palm.vision_fps ?? "—"} / 预览发送 {palm.preview_fps ?? "—"} FPS</span>
            )}
            <span>伺服 {palm.servo_hz ?? "—"} Hz · 推理 {palm.det_avg_ms ?? "—"} ms</span>
            {palm.camera_fallback && <span className="rb-text-danger">高速模式降级 · {palm.camera_fallback}</span>}
            <span>相机: {palm.cam_id} ({palm.detector_backend})</span>
            <span>夹爪: {palm.gripper_deg.toFixed(1)}° {palm.pinch_frozen ? "[移动冻结]" : "[捏合随动]"}</span>
            <span>最大关节速: {palm.joint_speed_max.toFixed(2)} rad/s</span>
            <span>帧/伺服拍: {palm.frames_processed} / {palm.servo_ticks}</span>
            {palm.last_error && <span className="rb-text-danger">错误: {palm.last_error}</span>}
          </div>
        </div>
      )}

      {twin?.active && snapshot?.backend === "real" && <TwinOperatorPanel client={client} twin={twin} safety={snapshot.safety} allowMotion={allowRealMotion} onSave={onSaveVirtualObservePose} onTwinState={onTwinState} />}
      {twin?.active && snapshot?.backend !== "real" && (
        <div className="rb-card" style={{ borderColor: twin.armed ? "rgba(56, 189, 248, 0.65)" : undefined }}>
          <div className="rb-card-head" style={{ flexWrap: "wrap", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <strong>双向 3D 数字孪生控制 (mujoco_teleop_v15)</strong>
              <span className={`rb-pill ${twin.armed ? "rb-pill-danger" : "rb-pill-ok"}`}>
                {twin.armed ? "ARMED 真机/仿真联动中" : "DISARMED 安全待命"}
              </span>
              <span className={`rb-pill rb-mono ${twin.align_err_deg > 8.0 ? "rb-pill-danger" : "rb-pill-ok"}`}>
                虚实角差: {twin.align_err_deg.toFixed(1)}° / 8.0°
              </span>
              <span className="rb-pill rb-mono">{twin.arm_reason}</span>
            </div>

            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {(["MONITOR", "JOINT", "IK_3D", "TCP_PIVOT"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`rb-btn ${twin.mode === m ? "rb-btn-primary" : ""}`}
                  onClick={() => void runSafe(`切换模式 ${m}`, () => client.sendTwinTeleopCommand({ mode: m }))}
                >
                  {m === "MONITOR"
                    ? "只读镜像"
                    : m === "JOINT"
                    ? "关节滑块"
                    : m === "IK_3D"
                    ? "3D 目标球 IK"
                    : "TCP 定点多姿态"}
                </button>
              ))}
              <button
                type="button"
                className="rb-btn"
                onClick={() => void runSafe("同步对齐真机", () => client.syncTwinTeleopV15())}
              >
                <RefreshCw size={12} />
                同步对齐真机
              </button>
              {twin.armed ? (
                <button
                  type="button"
                  className="rb-btn rb-btn-danger"
                  onClick={() => void runSafe("解除数字孪生武装", () => client.armTwinTeleopV15(false))}
                >
                  <ShieldAlert size={12} />
                  解除武装 (HOLD)
                </button>
              ) : (
                <button
                  type="button"
                  className="rb-btn rb-btn-primary"
                  onClick={() => void runSafe("武装数字孪生联动", () => client.armTwinTeleopV15(true))}
                >
                  <Play size={12} />
                  ARM 联动机械臂
                </button>
              )}
              <button
                type="button"
                className="rb-btn"
                onClick={() => void runSafe("孪生回 HOME", () => client.homeTwinTeleopV15())}
              >
                回 HOME
              </button>
              {onSaveVirtualObservePose && twin.q_des_rad?.length === 6 && (
                <button
                  type="button"
                  className="rb-btn"
                  title="将当前孪生虚拟臂姿态保存为视觉抓取默认观测位姿"
                  onClick={() => onSaveVirtualObservePose(twin.q_des_rad)}
                >
                  <BookmarkCheck size={12} />
                  存为抓取观测位姿
                </button>
              )}
              <button
                type="button"
                className="rb-btn rb-btn-danger"
                onClick={() => void runSafe("退出数字孪生控制", () => client.closeTwinTeleopV15())}
              >
                退出控制
              </button>
            </div>
          </div>

          <div style={{ padding: "10px 12px", display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap", fontSize: 12 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span>安全限速 (°/s):</span>
                <input
                  type="range"
                  min={5}
                  max={60}
                  step={1}
                  value={localSpeed}
                  onChange={(e) => {
                    const spd = Number(e.target.value);
                    setLocalSpeed(spd);
                    sendThrottled({ max_speed_deg_s: spd });
                  }}
                />
                <span className="rb-mono">{localSpeed.toFixed(0)}°/s</span>
              </label>

              <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={twin.udp_bridge_enabled}
                  onChange={(e) =>
                    void runSafe("切换 MuJoCo UDP 桥接", () =>
                      client.sendTwinTeleopCommand({ udp_bridge: e.target.checked })
                    )
                  }
                />
                <span>同步 MuJoCo Studio UDP (:19870/:19871)</span>
              </label>
            </div>

            {twin.mode === "JOINT" && (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8 }}>
                {JOINT_LABELS.map((label, idx) => {
                  const [lo, hi] = JOINT_LIMITS_DEG[idx];
                  const val = localQDeg[idx] ?? 0;
                  return (
                    <label
                      key={label}
                      style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>{label}</span>
                        <span className="rb-mono">{val.toFixed(1)}°</span>
                      </div>
                      <input
                        type="range"
                        min={lo}
                        max={hi}
                        step={0.5}
                        value={val}
                        onChange={(e) => {
                          const nextDeg = [...localQDeg];
                          nextDeg[idx] = Number(e.target.value);
                          setLocalQDeg(nextDeg);
                          sendThrottled({ mode: "JOINT", q_des_rad: nextDeg.map(degToRad) });
                        }}
                      />
                    </label>
                  );
                })}
              </div>
            )}

            {twin.mode === "IK_3D" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap", fontSize: 12 }}>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={twin.ik_lock_orientation}
                      onChange={(e) =>
                        void runSafe("切换末端姿态锁定", () =>
                          client.sendTwinTeleopCommand({ ik_lock_orientation: e.target.checked })
                        )
                      }
                    />
                    <span>锁定 TCP 末端姿态</span>
                  </label>
                  <span className="rb-mono rb-muted">3D IK 残差: {twin.ik_residual_mm.toFixed(2)} mm</span>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8 }}>
                  {(
                    [
                      { axis: 0, label: "Target X (前后 m)", min: 0.08, max: 0.42 },
                      { axis: 1, label: "Target Y (左右 m)", min: -0.36, max: 0.36 },
                      { axis: 2, label: "Target Z (上下 m)", min: 0.06, max: 0.56 },
                    ] as const
                  ).map((item) => {
                    const v = localIk[item.axis];
                    return (
                      <label key={item.axis} style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                        <div style={{ display: "flex", justifyContent: "space-between" }}>
                          <span>{item.label}</span>
                          <span className="rb-mono">{v.toFixed(3)} m</span>
                        </div>
                        <input
                          type="range"
                          min={item.min}
                          max={item.max}
                          step={0.005}
                          value={v}
                          onChange={(e) => {
                            const nextIk: [number, number, number] = [...localIk] as [number, number, number];
                            nextIk[item.axis] = Number(e.target.value);
                            setLocalIk(nextIk);
                            sendThrottled({ mode: "IK_3D", ik_target_xyz: nextIk });
                          }}
                        />
                      </label>
                    );
                  })}
                </div>
              </div>
            )}

            {twin.mode === "TCP_PIVOT" && (() => {
              const pState = twin.pivot_state ?? (twin.pivot_auto_running ? "RUNNING" : "IDLE");
              const curPattern = twin.pivot_pattern ?? "multi_pose_medley";
              const closedDeg = twin.gripper_closed_deg ?? 0.22;
              const gripClosed = Math.abs((twin.gripper_des_deg ?? closedDeg) - closedDeg) <= 3.0;
              return (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", fontSize: 12 }}>
                  <span
                    className={`rb-pill ${
                      pState === "RUNNING"
                        ? "rb-pill-ok"
                        : pState === "STOPPING"
                        ? "rb-pill-danger"
                        : pState === "PAUSED"
                        ? "rb-pill-warn"
                        : ""
                    }`}
                  >
                    {pState === "RUNNING"
                      ? "巡游中 · Space 暂停 · Esc 回正停止"
                      : pState === "PAUSED"
                      ? "已原地暂停 · Space 继续 · Esc 回正停止"
                      : pState === "STOPPING"
                      ? "正在沿定点平滑回正停止…"
                      : "待命 (IDLE)"}
                  </span>
                  <span className="rb-pill">
                    当前姿态: {twin.pivot_stage_label ?? "全姿态综合巡游"}
                  </span>
                  <span className={`rb-pill rb-mono ${gripClosed ? "rb-pill-ok" : "rb-pill-warn"}`}>
                    夹爪: {(twin.gripper_des_deg ?? closedDeg).toFixed(1)}° {gripClosed ? "(已闭合)" : "(未全闭)"}
                  </span>
                  <span className="rb-pill rb-mono">
                    锚点 [{(twin.pivot_anchor_xyz ?? [0, 0, 0]).map((v) => v.toFixed(3)).join(", ")}] m
                  </span>
                  <span className={`rb-pill rb-mono ${(twin.pivot_pos_err_mm ?? 0) <= 2.0 ? "rb-pill-ok" : "rb-pill-warn"}`}>
                    TCP 漂移: {(twin.pivot_pos_err_mm ?? 0).toFixed(2)} mm
                  </span>
                  <span className="rb-pill rb-mono">
                    姿态残差: {(twin.pivot_rot_err_deg ?? 0).toFixed(2)}°
                  </span>
                  <span className={`rb-pill ${twin.pivot_dyn_ff_active ? "rb-pill-ok" : ""}`}>
                    参数辨识前馈: {twin.pivot_dyn_ff_active ? "已启用" : "未启用"}
                  </span>
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="rb-btn"
                    onClick={() =>
                      void runSafe("锁定当前 TCP 锚点", () =>
                        client.sendTwinTeleopCommand({ mode: "TCP_PIVOT", pivot_lock_current: true })
                      )
                    }
                  >
                    <Anchor size={12} />
                    锁定当前 TCP
                  </button>
                  <button
                    type="button"
                    className="rb-btn"
                    onClick={() =>
                      void runSafe("TCP 姿态归零", () =>
                        client.sendTwinTeleopCommand({ mode: "TCP_PIVOT", pivot_reset_attitude: true })
                      )
                    }
                  >
                    <RotateCcw size={12} />
                    姿态归零
                  </button>
                  {curPattern !== "manual" && (
                    <>
                      <button
                        type="button"
                        disabled={pState === "STOPPING"}
                        className={`rb-btn ${pState === "RUNNING" ? "" : "rb-btn-primary"}`}
                        onClick={() =>
                          void runSafe(
                            pState === "RUNNING" ? "暂停 TCP 定点巡游" : "开始 / 继续 TCP 定点巡游",
                            () => client.toggleTcpPivotPause()
                          )
                        }
                      >
                        {pState === "RUNNING" ? <Pause size={12} /> : <Play size={12} />}
                        {pState === "STOPPING"
                          ? "正在回正…"
                          : pState === "RUNNING"
                          ? "暂停 (Space)"
                          : pState === "PAUSED"
                          ? "继续巡游 (Space)"
                          : twin.armed
                          ? "开始持续巡游 (Space)"
                          : "开始巡游预览 (Space)"}
                      </button>
                      {(pState === "RUNNING" || pState === "PAUSED" || twin.pivot_auto_running) && (
                        <button
                          type="button"
                          className="rb-btn rb-btn-danger"
                          onClick={() =>
                            void runSafe("沿定点平滑回正停止", () => client.stopTcpPivot(true))
                          }
                        >
                          <Square size={12} />
                          停止并回正 (Esc)
                        </button>
                      )}
                    </>
                  )}
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap", fontSize: 12 }}>
                  <span className="rb-muted">运动模式:</span>
                  {(
                    [
                      { id: "multi_pose_medley", label: "全姿态综合巡游" },
                      { id: "spiral_cone", label: "螺旋变径锥面" },
                      { id: "sway_twist", label: "左右开弓大扭转" },
                      { id: "clover_star", label: "四叶星形多瓣" },
                      { id: "hemisphere_wander", label: "多姿态漫游" },
                      { id: "figure8", label: "8字摆动" },
                      { id: "cone_roll", label: "锥面+自转" },
                      { id: "cone_sweep", label: "圆锥环绕" },
                      { id: "axis_demo", label: "三轴演示" },
                      { id: "manual", label: "手动调姿" },
                    ] as Array<{ id: TcpPivotPattern; label: string }>
                  ).map((pat) => (
                    <button
                      key={pat.id}
                      type="button"
                      className={`rb-btn ${curPattern === pat.id ? "rb-btn-primary" : ""}`}
                      onClick={() =>
                        void runSafe(`切换定点模式 ${pat.label}`, () =>
                          client.sendTwinTeleopCommand({
                            mode: "TCP_PIVOT",
                            pivot_pattern: pat.id,
                            ...(pat.id === "manual" ? { pivot_auto_running: false } : {}),
                          })
                        )
                      }
                    >
                      {pat.label}
                    </button>
                  ))}
                </div>

                <label style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 12 }}>
                  <span>虚拟 TCP 工具偏置 (+X):</span>
                  <input
                    type="range"
                    min={0}
                    max={80}
                    step={2}
                    value={localPivotOffsetMm}
                    style={{ flex: 1, maxWidth: 260 }}
                    onChange={(e) => {
                      const mm = Number(e.target.value);
                      setLocalPivotOffsetMm(mm);
                      sendThrottled({ mode: "TCP_PIVOT", pivot_tcp_offset_m: mm / 1000 });
                    }}
                  />
                  <span className="rb-mono">{localPivotOffsetMm} mm</span>
                </label>

                {curPattern === "manual" ? (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: 8 }}>
                    {(
                      [
                        { idx: 0, label: "Roll 自转 (°)", min: -100, max: 100 },
                        { idx: 1, label: "Pitch 俯仰 (°)", min: -45, max: 45 },
                        { idx: 2, label: "Yaw 偏摆 (°)", min: -45, max: 45 },
                      ] as const
                    ).map((ax) => {
                      const val = localPivotRpy[ax.idx];
                      return (
                        <label key={ax.idx} style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                          <div style={{ display: "flex", justifyContent: "space-between" }}>
                            <span>{ax.label}</span>
                            <span className="rb-mono">{val.toFixed(1)}°</span>
                          </div>
                          <input
                            type="range"
                            min={ax.min}
                            max={ax.max}
                            step={0.5}
                            value={val}
                            onChange={(e) => {
                              const next: [number, number, number] = [...localPivotRpy] as [number, number, number];
                              next[ax.idx] = Number(e.target.value);
                              setLocalPivotRpy(next);
                              sendThrottled({ mode: "TCP_PIVOT", pivot_rpy_deg: next });
                            }}
                          />
                        </label>
                      );
                    })}
                  </div>
                ) : (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 8 }}>
                    <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>Pitch 摆幅 (°)</span>
                        <span className="rb-mono">±{localPivotPitchAmp.toFixed(0)}°</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={45}
                        step={1}
                        value={localPivotPitchAmp}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setLocalPivotPitchAmp(v);
                          sendThrottled({ mode: "TCP_PIVOT", pivot_pitch_amp_deg: v });
                        }}
                      />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>Yaw 摆幅 (°)</span>
                        <span className="rb-mono">±{localPivotYawAmp.toFixed(0)}°</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={45}
                        step={1}
                        value={localPivotYawAmp}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setLocalPivotYawAmp(v);
                          sendThrottled({ mode: "TCP_PIVOT", pivot_yaw_amp_deg: v });
                        }}
                      />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>Roll 自转幅值 (°)</span>
                        <span className="rb-mono">±{localPivotRollAmp.toFixed(0)}°</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        step={1}
                        value={localPivotRollAmp}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setLocalPivotRollAmp(v);
                          sendThrottled({ mode: "TCP_PIVOT", pivot_roll_amp_deg: v });
                        }}
                      />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>环绕周期 (s)</span>
                        <span className="rb-mono">{localPivotPeriod.toFixed(1)} s</span>
                      </div>
                      <input
                        type="range"
                        min={3}
                        max={20}
                        step={0.5}
                        value={localPivotPeriod}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setLocalPivotPeriod(v);
                          sendThrottled({ mode: "TCP_PIVOT", pivot_period_s: v });
                        }}
                      />
                    </label>
                  </div>
                )}
              </div>
              );
            })()}

            {twin.mode !== "MONITOR" && (
              <label style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 12 }}>
                <span>J7 夹爪目标角:</span>
                <input
                  type="range"
                  min={twin.gripper_closed_deg ?? 0.22}
                  max={twin.gripper_open_deg ?? 287.65}
                  step={1.0}
                  value={localGrip}
                  style={{ flex: 1, maxWidth: 280 }}
                  onChange={(e) => {
                    const g = Number(e.target.value);
                    setLocalGrip(g);
                    sendThrottled({ gripper_deg: g });
                  }}
                />
                <span className="rb-mono">{localGrip.toFixed(1)}°</span>
              </label>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
