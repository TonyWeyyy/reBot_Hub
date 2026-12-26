import React from "react";

export const layers = {
  pose: "六维姿态",
  masks: "分割",
  obstacles: "障碍",
  path: "路径",
  depth: "深度",
  tactile: "触觉",
};

export function DisplayModes({
  mode,
  change,
  busy,
}: {
  mode: string;
  change: (mode: string, layers: string[]) => void;
  busy?: boolean;
}) {
  return (
    <div className="rb-task-row" role="group" aria-label="追踪显示模式">
      {Object.entries({ simple: "简洁", full: "完整", debug: "调试" }).map(
        ([key, title]) => (
          <button
            key={key}
            type="button"
            className={"rb-mini-btn" + (mode === key ? " rb-btn-primary" : "")}
            aria-pressed={mode === key}
            disabled={busy}
            onClick={() =>
              change(
                key,
                key === "simple" ? ["pose", "masks"] : Object.keys(layers),
              )
            }
          >
            {title}
          </button>
        ),
      )}
    </div>
  );
}

const phases: Record<string, string> = {
  idle: "待启动",
  searching: "搜索中",
  locked: "已锁定",
  predicting: "短时预测",
  reacquiring: "重新搜索",
  lost: "已丢失",
};
const fmt = (x?: number) =>
  typeof x === "number" && Number.isFinite(x) ? x.toFixed(1) : "—";
const xyz = (v?: number[], scale = 1000) =>
  v?.map((x) => Math.round(x * scale)).join(", ") || "—";
export function TrackingStatus({ es }: { es: Record<string, any> }) {
  if (!es.running)
    return (
      <span className="rb-muted">
        {es.aim_drag_active ? "拖动对准中" : es.last_error || "待启动"}
      </span>
    );
  const t =
    es.tracking_state === "locked" || es.tracking_state === "predicting"
      ? (es.display_target ?? es.tracks?.[0])
      : null;
  const reason = es.last_error || es.loss_reason;
  return (
    <div className="rb-eskf-hud rb-mono">
      <span className="rb-eskf-chip">
        {phases[es.tracking_state] || "搜索中"} ·{" "}
        {es.active_pose_source || es.backend} ·{" "}
        {t?.label || es.target_query || "自动选取"}{" "}
        {t && !t.coasting && Number.isFinite(t.confidence)
          ? Math.round(t.confidence * 100) + "%"
          : ""}
      </span>
      <span>
        实测命中 {fmt(es.measurement_pct)}% · 锁定 {fmt(es.locked_pct)}% · 未锁定 {es.loss_ms ?? 0} ms
      </span>
      <span>
        框可见 {fmt(es.box_visibility_pct)}% · 跳变 {fmt(es.pose_jump_mm)} mm · 重锁 {es.relock_count ?? 0} 次
      </span>
      <span>
        采集 {fmt(es.camera_fps)} · 追踪 {fmt(es.tracking_fps ?? es.fps)} · 输出{" "}
        {fmt(es.output_fps)} FPS
      </span>
      <span>
        推理 {fmt(es.inference_ms)} · 画面{" "}
        {fmt(es.jpeg_latency_ms ?? es.latency_ms)} ms · 连续漏检{" "}
        {es.consecutive_misses ?? 0}
      </span>
      {es.display_mode === "debug" && (
        <span>
          采集至推理 {fmt(es.exposure_to_inference_ms)} · 追踪与滤波 {fmt(es.tracker_ms)} · 绘制 {fmt(es.render_ms)} · 编码 {fmt(es.encode_ms)} ms
        </span>
      )}
      {t && (
        <span>
          位置 [{xyz(t.position_m)}] → 预测 [{xyz(t.lead_position_m)}] mm · 速度{" "}
          {fmt(t.speed_m_s * 1000)} [{xyz(t.linear_vel_m_s)}] mm/s
        </span>
      )}
      {(t?.rpy_deg || (t && es.tracks?.[0]?.rpy_deg)) && (
        <span>RPY [{xyz(t.rpy_deg ?? es.tracks?.[0]?.rpy_deg, 1)}]°</span>
      )}
      {es.display_mode === "debug" && (
        <span>
          相机 #{es.frame_seq ?? "—"} · 推理 #{es.measurement_seq ?? "—"} · 渲染{" "}
          {fmt(es.render_ms)} ms · 编码 {fmt(es.encode_ms)} ms · JPEG{" "}
          {fmt(es.jpeg_fps)} FPS · 跳帧 {es.frame_drops ?? 0} · 候选{" "}
          {es.candidate_count ?? 0}
        </span>
      )}
      {es.dynamic && <span>{es.phase}</span>}
      {reason && (
        <span className={es.last_error ? "rb-text-danger" : "rb-muted"}>
          {reason}
        </span>
      )}
    </div>
  );
}
