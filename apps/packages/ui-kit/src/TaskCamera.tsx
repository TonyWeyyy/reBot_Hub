import React, { useRef, useState } from "react";
import type { CardLiveTelemetry } from "./ServerDrivenCard";
import "./task-camera.css";
import { TrackingStatus, DisplayModes, layers } from "./TrackingStatus";

type Values = Record<string, any>;
const numberLabel = (v: number) => (Number.isFinite(v) ? v.toFixed(1) : "—");
const defaults = {
  backend: "auto",
  target: "",
  container: "",
  placement: "container",
  attach_mode: "xy_yaw",
  speed: 0.18,
  margin: 0.045,
  lead_s: 0.2,
  detection_conf: 0.25,
  max_tilt_deg: 30,
  pregrasp_m: 0.08,
  force_tier: "inherit",
  layers: Object.keys(layers),
  marker_size_m: 0.1,
  marker_id: 0,
};
function RouteMap({ progress }: { progress: Values }) {
  const raw: number[][] = Array.isArray(progress.tcp)
    ? progress.tcp.slice(1)
    : [];
  if (
    raw.length < 2 ||
    !raw.every(
      (p) => Array.isArray(p) && p.length >= 2 && p.every(Number.isFinite),
    )
  )
    return null;
  const xy = raw.map(([x, y]) => [-y, -x]);
  const bounds = xy.reduce(
    ([x0, y0, x1, y1], [x, y]) => [
      Math.min(x0, x),
      Math.min(y0, y),
      Math.max(x1, x),
      Math.max(y1, y),
    ],
    [Infinity, Infinity, -Infinity, -Infinity],
  );
  const [x0, y0, x1, y1] = bounds;
  const scale = Math.min(
    264 / Math.max(x1 - x0, 0.001),
    112 / Math.max(y1 - y0, 0.001),
  );
  const coords = xy.map(([x, y]) => [
    144 + (x - (x0 + x1) / 2) * scale,
    68 + (y - (y0 + y1) / 2) * scale,
  ]);
  const n =
    progress.task === "patrol"
      ? Number(progress.waypoints_visited || 0)
      : Math.max(0, Math.floor(raw.length * (progress.progress || 0)));
  const route = coords.map((p) => p.join(","));
  const selected = coords[Math.min(coords.length - 1, Math.max(0, n - 1))];
  return (
    <div className="rb-route">
      <svg
        viewBox="0 0 288 136"
        role="img"
        aria-label="基座俯视路线，向上为前方"
      >
        <polyline
          fill="none"
          points={route.join(" ")}
          stroke="currentColor"
          opacity=".45"
          strokeDasharray="4 3"
          strokeWidth="1.5"
        />
        <polyline
          fill="none"
          points={route.slice(0, n).join(" ")}
          stroke="#15a789"
          strokeWidth="2.5"
        />
        {progress.task === "patrol" &&
          coords.map(([x, y], i) => (
            <circle
              key={i}
              cx={x}
              cy={y}
              r="3"
              fill={i < n ? "#15a789" : "currentColor"}
            />
          ))}
        <circle cx={selected[0]} cy={selected[1]} r="4.5" fill="#f3ad50" />
      </svg>
      <small>基座俯视 · 前方朝上 · 虚线为计划路径 · 绿色为已执行段</small>
    </div>
  );
}

export function TaskCamera({
  live,
  kind,
  instruction = "",
  initialTrackingMode,
}: {
  live?: CardLiveTelemetry;
  kind: string;
  instruction?: string;
  initialTrackingMode?: "model_free" | "foundationpose";
}) {
  const client = live?.client;
  const dyn = kind === "dynamic",
    tracking = kind === "track",
    vision = dyn || tracking;
  const ws = (live?.skillWorkspace?.config || {}) as Values;
  const progress = (live?.skillWorkspace?.progress || {}) as Values;
  const es = (live?.eskfTracking || {}) as Values;
  const parsed = instruction.match(
    /(?:抓取|抓住|抓放|抓)(.+?)[，,\s]*(?:放入|放到|放进)(.+?)(?:里|中|。)?$/,
  );
  const [opts, set] = useState<Values>(() =>
    vision
      ? {
          ...defaults,
          display_mode: dyn ? "full" : "simple",
          layers: dyn ? Object.keys(layers) : ["pose", "masks"],
          ...(dyn
            ? ws.dynamic_grasp
            : {
                target: es.target_query || "",
                backend: es.backend || "auto",
                ...(!es.dynamic && es.running
                  ? {
                      display_mode: es.display_mode || "simple",
                      layers: es.layers || ["pose", "masks"],
                    }
                  : {}),
              }),
          ...(parsed
            ? {
                target: parsed[1],
                container: parsed[2],
                placement: "container",
                target_uv: null,
                container_uv: null,
              }
            : {}),
        }
      : {
          mode: kind === "place" ? "current" : "saved",
          tool_width_m: 0.045,
          tool_mass_kg: 0.05,
          tool_offset_m: 0.055,
          direction: "x",
          strategy: "standard",
          speed_m_s: 0.035,
          half_extent_x_m: ws.wipe_patch?.half_extent_x_m ?? 0.04,
          half_extent_y_m: ws.wipe_patch?.half_extent_y_m ?? 0.07,
          normal_force_n: ws.wipe_patch?.normal_force_n ?? 2,
          cycles: ws.wipe_patch?.cycles ?? 1,
          ...ws.contact_tasks?.[kind],
        },
  );
  const activeView = vision && es.running && Boolean(es.dynamic) === dyn;
  const liveLayers = activeView ? es.layers?.join(",") : undefined;
  const liveMode = activeView ? es.display_mode : undefined;
  React.useEffect(() => {
    if (liveMode && liveLayers !== undefined) {
      set((prev) => ({
        ...prev,
        display_mode: liveMode,
        layers: liveLayers ? liveLayers.split(",") : [],
      }));
    }
  }, [liveMode, liveLayers]);
  const [msg, note] = useState("");
  const [busy, wait] = useState(false);
  const [which, select] = useState("target");
  const [corners, record] = useState<number[][]>([]);
  const [trackingMode, setTrackingMode] = useState<"model_free" | "foundationpose">(
    () =>
      initialTrackingMode ||
      (es.tracking_mode === "foundationpose" ? "foundationpose" : "model_free"),
  );
  React.useEffect(() => {
    if (tracking && initialTrackingMode) {
      setTrackingMode(initialTrackingMode);
    }
  }, [tracking, initialTrackingMode]);
  const [candidates, setCandidates] = useState<
    Array<{
      idx: number;
      label: string;
      confidence: number;
      bbox_xyxy: number[];
      center_uv: number[];
      depth_valid: boolean;
      distance_m: number | null;
      pos_base_m: number[] | null;
      in_workspace: boolean;
      size_cm: number[] | null;
    }>
  >([]);
  const [candPreviewB64, setCandPreviewB64] = useState("");
  const [maskPreview, setMaskPreview] = useState<{
    label?: string;
    mask_area_pct?: number;
    valid_points?: number;
    extents_cm?: number[];
    size_ok?: boolean;
    reason?: string;
    overlay_jpeg_b64?: string;
  } | null>(null);
  const [fpOnline, setFpOnline] = useState<boolean | null>(null);
  const [fpInfo, setFpInfo] = useState<{ device?: string; avg_track_ms?: number; log_path?: string }>({});
  const [meshPrepTab, setMeshPrepTab] = useState<"scan" | "import" | "primitive">("scan");
  const [scanMeshes, setScanMeshes] = useState<
    Array<{
      name: string;
      path: string;
      extents_cm?: number[];
      oversized?: boolean;
      scan_mode?: string;
      preview_jpeg_b64?: string;
    }>
  >([]);
  const [scanViewList, setScanViewList] = useState<
    Array<{
      view_id: number;
      points: number;
      label: string;
      extents_cm?: number[];
      thumb_jpeg_b64?: string;
    }>
  >([]);
  const [scanViews, setScanViews] = useState(0);
  const [scanPts, setScanPts] = useState(0);
  const [scanName, setScanName] = useState("");
  const [importName, setImportName] = useState("");
  const [importUnit, setImportUnit] = useState<"auto" | "mm" | "cm" | "m">("auto");
  const [importFile, setImportFile] = useState<{ name: string; b64: string } | null>(null);
  const [primShape, setPrimShape] = useState<"box" | "cylinder" | "sphere">("box");
  const [primName, setPrimName] = useState("my_box");
  const [primLen, setPrimLen] = useState(6);
  const [primWid, setPrimWid] = useState(6);
  const [primHei, setPrimHei] = useState(8);
  const [primDia, setPrimDia] = useState(6.5);
  const [meshPreviewB64, setMeshPreviewB64] = useState("");
  React.useEffect(() => {
    if (!vision || !client) return;
    if (tracking && trackingMode !== "foundationpose") return;
    let alive = true;
    void client
      .apiGet<{
        meshes?: typeof scanMeshes;
        views?: typeof scanViewList;
        captured_views?: number;
        total_points?: number;
      }>("/api/perception/mesh_scan/status")
      .then((r) => {
        if (!alive) return;
        if (Array.isArray(r.meshes)) setScanMeshes(r.meshes);
        if (Array.isArray(r.views)) setScanViewList(r.views);
        setScanViews(Number(r.captured_views || 0));
        setScanPts(Number(r.total_points || 0));
      })
      .catch(() => undefined);
    if (tracking && trackingMode === "foundationpose") {
      void client
        .apiGet<{ online?: boolean; device?: string; avg_track_ms?: number; log_path?: string }>(
          "/api/perception/foundationpose/status",
        )
        .then((r) => {
          if (!alive) return;
          setFpOnline(Boolean(r.online));
          setFpInfo({ device: r.device, avg_track_ms: r.avg_track_ms, log_path: r.log_path });
        })
        .catch(() => {
          if (alive) setFpOnline(false);
        });
    }
    return () => {
      alive = false;
    };
  }, [vision, tracking, trackingMode, client]);
  const selectedMeshObj = scanMeshes.find((m) => m.path === opts.mesh_path);
  const activeMeshPreviewB64 = meshPreviewB64 || selectedMeshObj?.preview_jpeg_b64 || "";
  const start = useRef<number[]>([]);
  const frame = useRef<HTMLDivElement>(null);
  const [box, mark] = useState<number[]>([]);
  const change = (k: string, v: unknown) =>
    set((old) => ({
      ...old,
      ...(!vision && k !== "confirmed" ? { confirmed: false } : {}),
      [k]: v,
    }));
  const action = async (fn: () => Promise<string>) => {
    if (!client || busy) return;
    wait(true);
    try {
      note(await fn());
    } catch (e) {
      note(e instanceof Error ? e.message : String(e));
    } finally {
      wait(false);
    }
  };
  const post = (path: string, body: Values = {}) =>
    client!.apiPost<Values>("/api/" + path, body);
  const display = (display_mode: string, layers: string[]) => {
    const patch = { display_mode, layers };
    set({ ...opts, ...patch });
    if (es.running && Boolean(es.dynamic) === dyn)
      action(async () => {
        await post("tracking/eskf/display", patch);
        return "画面已更新";
      });
  };
  const save = async (extra: Values = {}) => {
    if (vision) {
      if (dyn) await post("dynamic-grasp/config", opts);
      else
        await post("tracking/eskf/config", {
          ...opts,
          target_query: opts.target,
          hz: 30,
        });
    } else {
      const ret = await post("skills/contact/" + kind, { ...opts, ...extra });
      set(ret.settings);
    }
    return "配置已保存，请重新预演";
  };
  const uv = (e: React.PointerEvent<HTMLImageElement>) => {
    const b = e.currentTarget.getBoundingClientRect();
    return [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height].map(
      (v) => Math.min(1, Math.max(0, v)),
    );
  };
  const finish = (e: React.PointerEvent<HTMLImageElement>) => {
    const end = uv(e);
    if (vision) {
      change(which + "_uv", end);
      mark([...end, ...end]);
      note(
        "已选定" +
          (which === "target" ? "物体" : "容器") +
          "像素，启动追踪后核对分割",
      );
    } else {
      const rect = [...start.current, ...end];
      mark(rect);
      void action(() => save({ uv: rect }));
    }
  };
  const pick = (key: string, label: string, choices: string[][]) => (
    <label>
      {label}
      <select
        className="rb-select"
        value={opts[key] ?? ""}
        onChange={(e) => change(key, e.target.value)}
      >
        {choices.map(([v, t]) => (
          <option key={v} value={v}>
            {t}
          </option>
        ))}
      </select>
    </label>
  );
  const num = (
    key: string,
    label: string,
    min: number,
    max: number,
    step: number,
  ) => (
    <label>
      {label}
      <input
        type="number"
        value={opts[key] ?? ""}
        min={min}
        max={max}
        step={step}
        onChange={(e) => change(key, Number(e.target.value))}
      />
    </label>
  );
  const reorder = (i: number, delta: number, name?: string) =>
    action(async () => {
      const list = [...(ws.patrol_waypoints || [])];
      if (name != null) list[i] = { ...list[i], name };
      else if (delta === 0) list.splice(i, 1);
      else [list[i], list[i + delta]] = [list[i + delta], list[i]];
      await post("skills/workspace_config", { patrol: { waypoints: list } });
      await save({ confirmed: false, resume_index: 0, clearance_m: 0 });
      return "视点已更新，请核对后重新预演";
    });
  if (!client) return null;
  return (
    <div className="rb-task-cam">
      {dyn && (
        <ol className="rb-grasp-steps" aria-label="动态抓放操作顺序">
          {["观察", "选物", "追踪", "预演", "审批"].map((step, i) => (
            <li key={step}>
              {i + 1} {step}
            </li>
          ))}
        </ol>
      )}
      <div ref={frame} className="rb-task-image">
        <img
          src={client.cameraStreamUrl("wrist_rgbd")}
          draggable={false}
          alt="腕部实时 RGB-D"
          onPointerDown={(e) => {
            start.current = uv(e);
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!vision && e.currentTarget.hasPointerCapture(e.pointerId))
              mark([...start.current, ...uv(e)]);
          }}
          onPointerUp={finish}
        />
        {box.length === 4 && (
          <div
            style={{
              position: "absolute",
              pointerEvents: "none",
              border: "2px solid #32e9c2",
              left: 100 * Math.min(box[0], box[2]) + "%",
              top: 100 * Math.min(box[1], box[3]) + "%",
              width: 100 * Math.abs(box[0] - box[2]) + "%",
              height: 100 * Math.abs(box[1] - box[3]) + "%",
              minWidth: 6,
              minHeight: 6,
            }}
          />
        )}
        <button
          type="button"
          className="rb-mini-btn"
          onClick={() =>
            document.fullscreenElement
              ? document.exitFullscreen()
              : frame.current?.requestFullscreen()
          }
        >
          全屏
        </button>
      </div>
      {tracking ? (
        <>
          <div
            role="tablist"
            aria-label="6D 追踪模式切换"
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 4,
              padding: 3,
              borderRadius: 8,
              border: "1px solid var(--border)",
              background: "rgba(255,255,255,0.03)",
            }}
          >
            <button
              type="button"
              role="tab"
              aria-selected={trackingMode === "model_free"}
              className={`rb-mini-btn ${trackingMode === "model_free" ? "rb-btn-primary" : ""}`}
              style={{ justifyContent: "center", fontWeight: trackingMode === "model_free" ? 600 : 400 }}
              onClick={() => {
                setTrackingMode("model_free");
                change("backend", opts.backend === "aruco" ? "aruco" : "yoloe_icp");
                change("mesh_path", "");
                note("已切换至「无模型极速 6D 追踪」（不加载 FoundationPose 或 3D 扫描）");
              }}
            >
              无模型极速 6D 追踪
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={trackingMode === "foundationpose"}
              className={`rb-mini-btn ${trackingMode === "foundationpose" ? "rb-btn-primary" : ""}`}
              style={{ justifyContent: "center", fontWeight: trackingMode === "foundationpose" ? 600 : 400 }}
              onClick={() => {
                setTrackingMode("foundationpose");
                change("backend", "foundationpose");
                note("已切换至「有模型高精度 6D 追踪 (FoundationPose)」");
              }}
            >
              有模型高精度 (FoundationPose)
            </button>
          </div>

          <TrackingStatus es={es} />
          <DisplayModes mode={opts.display_mode} change={display} busy={busy} />

          {trackingMode === "model_free" ? (
            <div style={{ display: "grid", gap: 8 }}>
              <div style={{ padding: "8px 10px", borderRadius: 6, border: "1px solid var(--border)", display: "grid", gap: 6 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600 }}>步骤 1 · 视角准备</div>
                <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    disabled={busy}
                    onClick={() =>
                      action(async () => {
                        const r = await post("perception/eskf/enter_drag");
                        return String(r.agent_message || "已进入自由拖动，请对准目标");
                      })
                    }
                  >
                    拖动对准目标
                  </button>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    disabled={busy}
                    onClick={() =>
                      action(async () => {
                        const r = await post("perception/eskf/lock_aim");
                        return String(r.agent_message || "已锁定观测位");
                      })
                    }
                  >
                    锁定观测位
                  </button>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11.2, marginLeft: "auto" }}>
                    <input
                      type="checkbox"
                      checked={opts.backend === "aruco"}
                      onChange={(e) => change("backend", e.target.checked ? "aruco" : "yoloe_icp")}
                    />
                    使用 ArUco 标记
                  </label>
                </div>
              </div>

              <div style={{ padding: "8px 10px", borderRadius: 6, border: "1px solid var(--border)", display: "grid", gap: 6 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600 }}>步骤 2 · 选择追踪目标（点击画面或下方候选框）</div>
                {opts.backend === "aruco" ? (
                  <div className="rb-task-grid">
                    {num("marker_id", "标记 ID", 0, 49, 1)}
                    {num("marker_size_m", "标记边长 m", 0.01, 0.3, 0.01)}
                  </div>
                ) : (
                  <>
                    <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <input
                        style={{ flex: 1, minWidth: 120 }}
                        value={opts.target}
                        placeholder="留空识别全部，或输入如 toy / cup / bottle"
                        onChange={(e) => set({ ...opts, target: e.target.value, target_uv: null })}
                      />
                      <button
                        type="button"
                        className="rb-mini-btn"
                        disabled={busy}
                        onClick={() =>
                          action(async () => {
                            const qs = new URLSearchParams({
                              cam_id: "wrist_rgbd",
                              target_label: String(opts.target || ""),
                              conf: String(opts.detection_conf ?? 0.22),
                            });
                            const r = await client.apiGet<{
                              candidates?: typeof candidates;
                              preview_jpeg_b64?: string;
                              detector_error?: string;
                            }>(`/api/tracking/eskf/candidates?${qs.toString()}`);
                            setCandidates(Array.isArray(r.candidates) ? r.candidates : []);
                            setCandPreviewB64(String(r.preview_jpeg_b64 || ""));
                            if (r.detector_error) return `检测异常：${r.detector_error}`;
                            const cnt = (r.candidates || []).length;
                            return cnt > 0
                              ? `已检测到 ${cnt} 个候选目标，点击下方标签一键锁定`
                              : "当前画面未检测到目标，请调整视角或降低置信度";
                          })
                        }
                      >
                        刷新画面候选
                      </button>
                      <button
                        type="button"
                        className="rb-mini-btn"
                        onClick={() => {
                          mark([]);
                          set({ ...opts, target_uv: null });
                          note("已清除选点");
                        }}
                      >
                        清除选点
                      </button>
                    </div>
                    {candPreviewB64 && (
                      <img
                        src={`data:image/jpeg;base64,${candPreviewB64}`}
                        alt="当前候选目标快照"
                        style={{ width: "100%", maxHeight: 160, objectFit: "contain", borderRadius: 6, border: "1px solid var(--border)" }}
                      />
                    )}
                    {candidates.length > 0 && (
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                        {candidates.map((c) => {
                          const selected =
                            Array.isArray(opts.target_uv) &&
                            Math.hypot(opts.target_uv[0] - c.center_uv[0], opts.target_uv[1] - c.center_uv[1]) < 0.04;
                          return (
                            <button
                              key={`${c.idx}_${c.label}`}
                              type="button"
                              className={`rb-mini-btn ${selected ? "rb-btn-primary" : ""}`}
                              style={{ fontSize: 10.8 }}
                              onClick={() => {
                                set({ ...opts, target: c.label, target_uv: c.center_uv });
                                mark([...c.center_uv, ...c.center_uv]);
                                note(
                                  `已选中 #${c.idx + 1} ${c.label} (${Math.round(c.confidence * 100)}%)` +
                                    (c.depth_valid ? ` · ${c.distance_m?.toFixed(2)}m` : " · 无有效深度") +
                                    (c.in_workspace ? "" : " · 工作空间外"),
                                );
                              }}
                            >
                              #{c.idx + 1} {c.label} {Math.round(c.confidence * 100)}%
                              {c.size_cm ? ` · ${c.size_cm[0].toFixed(0)}×${c.size_cm[1].toFixed(0)}cm` : ""}
                              {c.depth_valid ? (c.in_workspace ? " ✓" : " ⚠") : " (无深度)"}
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </>
                )}
              </div>

              <div style={{ padding: "8px 10px", borderRadius: 6, border: "1px solid var(--border)", display: "grid", gap: 6 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600 }}>步骤 3 · 启动无模型 6D 追踪（YOLOE + PCA/ICP + ESKF）</div>
                <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <button
                    type="button"
                    className="rb-mini-btn rb-btn-primary"
                    disabled={busy}
                    onClick={() =>
                      action(async () => {
                        await post("tracking/eskf/start", {
                          tracking_mode: "model_free",
                          backend: opts.backend === "aruco" ? "aruco" : "yoloe_icp",
                          target_label: opts.target || "",
                          target_query: opts.target || "",
                          target_uv: opts.target_uv || null,
                          mesh_path: "",
                          lead_s: opts.lead_s ?? 0.2,
                          detection_conf: opts.detection_conf ?? 0.22,
                          marker_id: opts.marker_id ?? 0,
                          marker_size_m: opts.marker_size_m ?? 0.1,
                          display_mode: opts.display_mode,
                          layers: opts.layers,
                          hz: 30,
                        });
                        return "已启动无模型极速 6D 追踪";
                      })
                    }
                  >
                    启动无模型 6D 追踪
                  </button>
                  <button
                    type="button"
                    className="rb-mini-btn rb-btn-danger"
                    onClick={() =>
                      post("tracking/eskf/stop")
                        .then(() => note("已停止追踪"))
                        .catch((e) => note(String(e)))
                    }
                  >
                    停止
                  </button>
                </div>
                <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 8 }}>
                  {num("lead_s", "预测 s", 0, 0.6, 0.01)}
                  {num("detection_conf", "置信度", 0.15, 0.9, 0.05)}
                </div>
              </div>
            </div>
          ) : (
            <div style={{ display: "grid", gap: 8 }}>
              {/* 步骤 1 · 视角准备 & 服务状态 */}
              <div style={{ padding: "8px 10px", borderRadius: 6, border: "1px solid var(--border)", display: "grid", gap: 6 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600, display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 4 }}>
                  <span>步骤 1 · 视角准备与服务状态</span>
                  <span className="rb-mono" style={{ fontSize: 10.5, color: fpOnline ? "#15a789" : "#d97706" }}>
                    :5055 {fpOnline === null ? "检测中…" : fpOnline ? `在线${fpInfo.device ? ` · ${fpInfo.device}` : ""}${fpInfo.avg_track_ms ? ` · ${fpInfo.avg_track_ms.toFixed(1)}ms` : ""}` : "按需启动（点启动时自动拉起）"}
                  </span>
                </div>
                <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    disabled={busy}
                    onClick={() =>
                      action(async () => {
                        const r = await post("perception/eskf/enter_drag");
                        return String(r.agent_message || "已进入自由拖动，请对准目标");
                      })
                    }
                  >
                    拖动对准目标
                  </button>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    disabled={busy}
                    onClick={() =>
                      action(async () => {
                        const r = await post("perception/eskf/lock_aim");
                        return String(r.agent_message || "已锁定观测位");
                      })
                    }
                  >
                    锁定观测位
                  </button>
                </div>
              </div>

              {/* 步骤 2 · 三合一 3D 模型准备 */}
              <div style={{ padding: "8px 10px", borderRadius: 6, border: "1px solid var(--border)", display: "grid", gap: 8 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600 }}>步骤 2 · 3D 模型准备（三选一）</div>
                <div role="tablist" aria-label="3D 模型准备方式" style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4 }}>
                  {([
                    ["scan", "现场 RGB-D 扫描"],
                    ["import", "导入外部网格"],
                    ["primitive", "参数化几何体"],
                  ] as const).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      role="tab"
                      aria-selected={meshPrepTab === key}
                      className={`rb-mini-btn ${meshPrepTab === key ? "rb-btn-primary" : ""}`}
                      style={{ justifyContent: "center", fontSize: 10.8 }}
                      onClick={() => setMeshPrepTab(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {meshPrepTab === "scan" && (
                  <div style={{ display: "grid", gap: 6 }}>
                    <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <input
                        style={{ flex: 1, minWidth: 110 }}
                        value={opts.target}
                        placeholder="物体类别 (如 cup / toy / box)"
                        onChange={(e) => set({ ...opts, target: e.target.value, target_uv: null })}
                      />
                      <button
                        type="button"
                        className="rb-mini-btn"
                        disabled={busy}
                        onClick={() =>
                          action(async () => {
                            const r = await post("perception/mesh_scan/preview_mask", {
                              target_label: opts.target || "",
                              target_uv: opts.target_uv || null,
                              conf: opts.detection_conf ?? 0.25,
                            });
                            setMaskPreview(r);
                            return r.size_ok
                              ? `掩码正常：${r.label} · 约 ${r.extents_cm?.join("×")} cm · ${r.valid_points} 点`
                              : `掩码需调整：${r.reason || "尺寸异常或点云不足"}`;
                          })
                        }
                      >
                        预览分割掩码
                      </button>
                    </div>
                    {maskPreview && (
                      <div style={{ display: "grid", gap: 4 }}>
                        {maskPreview.overlay_jpeg_b64 && (
                          <img
                            src={`data:image/jpeg;base64,${maskPreview.overlay_jpeg_b64}`}
                            alt="分割掩码预览"
                            style={{ width: "100%", maxHeight: 150, objectFit: "contain", borderRadius: 6, border: `1px solid ${maskPreview.size_ok ? "#15a789" : "#ef4444"}` }}
                          />
                        )}
                        <div className="rb-mono" style={{ fontSize: 10.6, color: maskPreview.size_ok ? "#15a789" : "#ef4444" }}>
                          {maskPreview.size_ok ? "✅ 通过" : "⚠️ 异常"} · {maskPreview.label} · 占比 {maskPreview.mask_area_pct}% · 有效点 {maskPreview.valid_points}
                          {maskPreview.extents_cm?.length ? ` · ${maskPreview.extents_cm.join("×")} cm` : ""}
                          {maskPreview.reason ? `（${maskPreview.reason}）` : ""}
                        </div>
                      </div>
                    )}
                    <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <input
                        style={{ width: 120 }}
                        placeholder="新模型名 (如 my_cup)"
                        value={scanName}
                        onChange={(e) => setScanName(e.target.value)}
                      />
                      <button
                        type="button"
                        className="rb-mini-btn"
                        disabled={busy}
                        onClick={() =>
                          action(async () => {
                            const r = await post("perception/mesh_scan/capture", {
                              target_label: opts.target || "",
                              target_uv: opts.target_uv || null,
                              conf: opts.detection_conf ?? 0.25,
                            });
                            setScanViews(Number(r.captured_views || 0));
                            setScanPts(Number(r.total_points || 0));
                            if (Array.isArray(r.status?.views)) setScanViewList(r.status.views);
                            if (Array.isArray(r.status?.meshes)) setScanMeshes(r.status.meshes);
                            return `已采第 #${r.view_id ?? r.captured_views} 视角（${r.view_points} 点 · ${r.extents_cm?.join("×")} cm）`;
                          })
                        }
                      >
                        采集视角 ({scanViews})
                      </button>
                      <button
                        type="button"
                        className="rb-mini-btn rb-btn-primary"
                        disabled={busy}
                        onClick={() =>
                          action(async () => {
                            const r = await post("perception/mesh_scan/build", {
                              mode: scanViews >= 2 ? "multiview" : "single_fast",
                              name: scanName.trim() || opts.target || "scanned_obj",
                              target_label: opts.target || "",
                              target_uv: opts.target_uv || null,
                              conf: opts.detection_conf ?? 0.25,
                            });
                            if (Array.isArray(r.status?.meshes)) setScanMeshes(r.status.meshes);
                            if (r.preview_jpeg_b64) setMeshPreviewB64(String(r.preview_jpeg_b64));
                            change("mesh_path", r.obj_path);
                            return `已生成 ${r.name}.obj（${r.extents_cm?.join("×")} cm · ${r.triangles} 面）`;
                          })
                        }
                      >
                        {scanViews >= 2 ? `多视角建网 (${scanViews}帧)` : "单帧快扫建网"}
                      </button>
                      {scanViews > 0 && (
                        <button
                          type="button"
                          className="rb-mini-btn"
                          disabled={busy}
                          onClick={() =>
                            action(async () => {
                              await post("perception/mesh_scan/clear");
                              setScanViews(0);
                              setScanPts(0);
                              setScanViewList([]);
                              return "已清空全部扫描帧";
                            })
                          }
                        >
                          清空 ({scanPts}点)
                        </button>
                      )}
                    </div>
                    {scanViewList.length > 0 && (
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(96px, 1fr))", gap: 6 }}>
                        {scanViewList.map((v) => (
                          <div
                            key={v.view_id}
                            style={{
                              position: "relative",
                              border: "1px solid var(--border)",
                              borderRadius: 5,
                              overflow: "hidden",
                              background: "rgba(0,0,0,0.22)",
                              fontSize: 9.8,
                            }}
                          >
                            {v.thumb_jpeg_b64 ? (
                              <img
                                src={`data:image/jpeg;base64,${v.thumb_jpeg_b64}`}
                                alt={`视角 ${v.view_id}`}
                                style={{ width: "100%", height: 58, objectFit: "cover", display: "block" }}
                              />
                            ) : (
                              <div style={{ height: 58, display: "grid", placeItems: "center" }}>视角 #{v.view_id}</div>
                            )}
                            <button
                              type="button"
                              aria-label={`删除视角 ${v.view_id}`}
                              title="删除该视角"
                              disabled={busy}
                              style={{
                                position: "absolute",
                                top: 2,
                                right: 2,
                                background: "rgba(15,23,42,0.82)",
                                color: "#f8fafc",
                                border: "none",
                                borderRadius: 4,
                                width: 18,
                                height: 18,
                                cursor: "pointer",
                                lineHeight: "16px",
                                padding: 0,
                              }}
                              onClick={() =>
                                action(async () => {
                                  const r = await client.apiDelete<Values>(`/api/perception/mesh_scan/views/${v.view_id}`);
                                  if (Array.isArray(r.status?.views)) setScanViewList(r.status.views);
                                  setScanViews(Number(r.status?.captured_views || 0));
                                  setScanPts(Number(r.status?.total_points || 0));
                                  return `已删除视角 #${v.view_id}`;
                                })
                              }
                            >
                              ×
                            </button>
                            <div className="rb-mono" style={{ padding: "2px 4px", lineHeight: 1.25 }}>
                              <div>#{v.view_id} · {v.points}点</div>
                              {Array.isArray(v.extents_cm) && v.extents_cm.length > 0 && (
                                <div className="rb-muted">{v.extents_cm.map((x) => x.toFixed(1)).join("×")}cm</div>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                    <small className="rb-muted" style={{ fontSize: 10 }}>
                      第 2 帧起自动按 FK+手眼 3D 锚定目标中心，自动拒收漂移 &gt;10cm 或 &gt;30cm 坏帧。
                    </small>
                  </div>
                )}

                {meshPrepTab === "import" && (
                  <div style={{ display: "grid", gap: 6 }}>
                    <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <input
                        type="file"
                        accept=".obj,.ply,.stl,.glb"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (!f) {
                            setImportFile(null);
                            return;
                          }
                          if (!importName.trim()) {
                            setImportName(f.name.replace(/\.[^.]+$/, ""));
                          }
                          const reader = new FileReader();
                          reader.onload = () => {
                            const res = typeof reader.result === "string" ? reader.result : "";
                            setImportFile({ name: f.name, b64: res });
                          };
                          reader.readAsDataURL(f);
                        }}
                      />
                    </div>
                    <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <input
                        style={{ flex: 1, minWidth: 110 }}
                        placeholder="模型名 (如 custom_cup)"
                        value={importName}
                        onChange={(e) => setImportName(e.target.value)}
                      />
                      <select
                        className="rb-select"
                        value={importUnit}
                        onChange={(e) => setImportUnit(e.target.value as "auto" | "mm" | "cm" | "m")}
                      >
                        <option value="auto">单位自动识别</option>
                        <option value="mm">毫米 (mm)</option>
                        <option value="cm">厘米 (cm)</option>
                        <option value="m">米 (m)</option>
                      </select>
                      <button
                        type="button"
                        className="rb-mini-btn rb-btn-primary"
                        disabled={busy || !importFile}
                        onClick={() =>
                          action(async () => {
                            if (!importFile) throw new Error("请先选择网格文件");
                            const r = await post("perception/mesh_scan/import", {
                              name: importName.trim() || importFile.name.replace(/\.[^.]+$/, ""),
                              filename: importFile.name,
                              file_b64: importFile.b64,
                              unit: importUnit,
                            });
                            if (Array.isArray(r.status?.meshes)) setScanMeshes(r.status.meshes);
                            if (r.preview_jpeg_b64) setMeshPreviewB64(String(r.preview_jpeg_b64));
                            change("mesh_path", r.obj_path);
                            return `已导入 ${r.name}.obj（识别单位=${r.detected_unit} · ${r.extents_cm?.join("×")} cm）`;
                          })
                        }
                      >
                        上传导入
                      </button>
                    </div>
                  </div>
                )}

                {meshPrepTab === "primitive" && (
                  <div style={{ display: "grid", gap: 6 }}>
                    <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                      <select
                        className="rb-select"
                        value={primShape}
                        onChange={(e) => setPrimShape(e.target.value as "box" | "cylinder" | "sphere")}
                      >
                        <option value="box">长方体 (Box)</option>
                        <option value="cylinder">圆柱体 (Cylinder)</option>
                        <option value="sphere">球体 (Sphere)</option>
                      </select>
                      <input
                        style={{ flex: 1, minWidth: 100 }}
                        placeholder="模型名 (如 tea_box)"
                        value={primName}
                        onChange={(e) => setPrimName(e.target.value)}
                      />
                    </div>
                    <div className="rb-task-grid">
                      {primShape === "box" && (
                        <>
                          <label>长 cm<input type="number" min={1} max={30} step={0.5} value={primLen} onChange={(e) => setPrimLen(Number(e.target.value))} /></label>
                          <label>宽 cm<input type="number" min={1} max={30} step={0.5} value={primWid} onChange={(e) => setPrimWid(Number(e.target.value))} /></label>
                          <label>高 cm<input type="number" min={1} max={30} step={0.5} value={primHei} onChange={(e) => setPrimHei(Number(e.target.value))} /></label>
                        </>
                      )}
                      {primShape === "cylinder" && (
                        <>
                          <label>直径 cm<input type="number" min={1} max={30} step={0.5} value={primDia} onChange={(e) => setPrimDia(Number(e.target.value))} /></label>
                          <label>高 cm<input type="number" min={1} max={30} step={0.5} value={primHei} onChange={(e) => setPrimHei(Number(e.target.value))} /></label>
                        </>
                      )}
                      {primShape === "sphere" && (
                        <label>直径 cm<input type="number" min={1} max={30} step={0.5} value={primDia} onChange={(e) => setPrimDia(Number(e.target.value))} /></label>
                      )}
                    </div>
                    <button
                      type="button"
                      className="rb-mini-btn rb-btn-primary"
                      disabled={busy}
                      onClick={() =>
                        action(async () => {
                          const r = await post("perception/mesh_scan/primitive", {
                            name: primName.trim() || `prim_${primShape}`,
                            shape: primShape,
                            length_cm: primLen,
                            width_cm: primWid,
                            height_cm: primHei,
                            diameter_cm: primDia,
                          });
                          if (Array.isArray(r.status?.meshes)) setScanMeshes(r.status.meshes);
                          if (r.preview_jpeg_b64) setMeshPreviewB64(String(r.preview_jpeg_b64));
                          change("mesh_path", r.obj_path);
                          return `已秒建 ${r.name}.obj（${r.extents_cm?.join("×")} cm）并自动选中`;
                        })
                      }
                    >
                      立即生成几何体模型
                    </button>
                  </div>
                )}

                {/* 当前已选模型 + 预览 */}
                <div style={{ display: "grid", gap: 5, paddingTop: 6, borderTop: "1px solid var(--border)" }}>
                  <label>
                    当前选用网格
                    <select
                      className="rb-select"
                      value={opts.mesh_path || ""}
                      onChange={(e) => {
                        setMeshPreviewB64("");
                        change("mesh_path", e.target.value);
                      }}
                    >
                      <option value="">（请选择网格模型或上方生成）</option>
                      {scanMeshes.map((m) => (
                        <option key={m.path} value={m.path} disabled={Boolean(m.oversized)}>
                          {m.name}
                          {Array.isArray(m.extents_cm) ? ` (${m.extents_cm.map((v) => v.toFixed(1)).join("×")}cm)` : ""}
                          {m.oversized ? " [超大异常已禁用]" : ""}
                        </option>
                      ))}
                    </select>
                  </label>
                  {activeMeshPreviewB64 && (
                    <img
                      src={`data:image/jpeg;base64,${activeMeshPreviewB64}`}
                      alt="当前选中 3D 网格预览"
                      style={{ width: "100%", maxHeight: 150, objectFit: "contain", borderRadius: 6, border: "1px solid var(--border)" }}
                    />
                  )}
                </div>
              </div>

              {/* 步骤 3 · 启动与追踪控制 */}
              <div style={{ padding: "8px 10px", borderRadius: 6, border: "1px solid var(--border)", display: "grid", gap: 6 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600 }}>步骤 3 · 启动 FoundationPose 6D 追踪</div>
                <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6 }}>
                  <button
                    type="button"
                    className="rb-mini-btn rb-btn-primary"
                    disabled={busy || !opts.mesh_path}
                    onClick={() =>
                      action(async () => {
                        const ready = await post("perception/foundationpose/ensure_ready", {
                          mesh_path: opts.mesh_path,
                        });
                        setFpInfo({
                          device: ready.device,
                          avg_track_ms: ready.avg_track_ms,
                          log_path: ready.log_path,
                        });
                        if (!ready.ok || !ready.ready) {
                          setFpOnline(Boolean(ready.online));
                          throw new Error(String(ready.error || "FoundationPose :5055 启动或模型加载失败"));
                        }
                        setFpOnline(true);
                        await post("tracking/eskf/start", {
                          tracking_mode: "foundationpose",
                          backend: "foundationpose",
                          mesh_path: opts.mesh_path,
                          target_label: opts.target || "",
                          target_query: opts.target || "",
                          target_uv: opts.target_uv || null,
                          lead_s: opts.lead_s ?? 0.2,
                          detection_conf: opts.detection_conf ?? 0.25,
                          display_mode: opts.display_mode,
                          layers: opts.layers,
                          hz: 30,
                        });
                        return "FoundationPose :5055 已就绪并启动 6D 追踪";
                      })
                    }
                  >
                    启动 FoundationPose 6D 追踪
                  </button>
                  {es.running && es.tracking_mode === "foundationpose" && (
                    <button
                      type="button"
                      className="rb-mini-btn"
                      disabled={busy}
                      onClick={() =>
                        action(async () => {
                          await post("tracking/eskf/reregister");
                          return "已触发 FoundationPose 重新全局配准";
                        })
                      }
                    >
                      重新配准
                    </button>
                  )}
                  <button
                    type="button"
                    className="rb-mini-btn rb-btn-danger"
                    onClick={() =>
                      post("tracking/eskf/stop")
                        .then(() => note("已停止追踪"))
                        .catch((e) => note(String(e)))
                    }
                  >
                    停止
                  </button>
                </div>
                {es.running && es.tracking_mode === "foundationpose" && (
                  <div className="rb-mono rb-muted" style={{ fontSize: 10.6 }}>
                    配准：{es.fp_registered ? "✅ 已锁定" : "⏳ 全局配准中"} · 深度置信度 {Math.round(Number(es.fp_confidence || 0) * 100)}%
                    {es.pose_backend_ms ? ` · FP耗时 ${Number(es.pose_backend_ms).toFixed(1)}ms` : ""}
                  </div>
                )}
                {fpInfo.log_path && (
                  <small className="rb-mono rb-muted" style={{ fontSize: 9.8 }}>
                    服务日志：{fpInfo.log_path}
                  </small>
                )}
                {!opts.mesh_path && (
                  <small className="rb-muted">请先在步骤 2 选择合格网格或扫描/导入/秒建模型</small>
                )}
              </div>
            </div>
          )}

          <div className="rb-task-row">
            {Object.entries(layers).map(([k, t]) => (
              <label key={k}>
                <input
                  type="checkbox"
                  checked={opts.layers.includes(k)}
                  onChange={(e) =>
                    display(
                      opts.display_mode,
                      e.target.checked
                        ? [...opts.layers, k]
                        : opts.layers.filter((l: string) => l !== k),
                    )
                  }
                />
                {t}
              </label>
            ))}
          </div>
        </>
      ) : vision ? (
        <>
          <TrackingStatus es={es} />
          <DisplayModes mode={opts.display_mode} change={display} busy={busy} />
          <div className="rb-task-grid">
            {dyn && (
              <label>
                抓放指令
                <input
                  placeholder="抓取玩具，放入盒子"
                  onChange={(e) => {
                    const m = e.target.value.match(
                      /(?:抓取|抓住|抓放|抓)(.+?)[，,\s]*(?:放入|放到|放进)(.+?)(?:里|中|。)?$/,
                    );
                    if (m)
                      set({
                        ...opts,
                        target: m[1].trim(),
                        container: m[2].trim(),
                        placement: "container",
                        target_uv: null,
                        container_uv: null,
                      });
                  }}
                />
              </label>
            )}
            <label>
              物体
              <input
                value={opts.target}
                placeholder="toy"
                onFocus={() => select("target")}
                onChange={(e) =>
                  set({ ...opts, target: e.target.value, target_uv: null })
                }
              />
            </label>
            {dyn && (
              <label>
                容器
                <input
                  placeholder="box"
                  value={opts.container}
                  onFocus={() => select("container")}
                  onChange={(e) =>
                    set({
                      ...opts,
                      container: e.target.value,
                      container_uv: null,
                    })
                  }
                />
              </label>
            )}
            {pick("backend", "追踪", [
              ["auto", "自动"],
              ["yoloe_icp", "YOLOE + ICP"],
              ["aruco", "ArUco"],
              ["icp", "点云 ICP"],
              ["foundationpose", "FoundationPose"],
            ])}
            {dyn &&
              pick("placement", "放置", [
                ["container", "视觉容器"],
                ["taught", "示教点"],
                ["fixed", "固定位置"],
                ["soft", "接触轻放"],
              ])}
            {dyn &&
              pick("force_tier", "夹持", [
                ["inherit", "全局设置（最高 L4）"],
                ["auto", "AUTO 无级（需启用）"],
                ["L1_ultra_fragile", "超易碎"],
                ["L2_fragile", "易碎"],
                ["L3_soft", "柔软"],
                ["L4_standard", "标准"],
              ])}
            {dyn && num("speed", "速度 rad/s", 0.05, 0.35, 0.01)}
          </div>
          {dyn && ["fixed", "soft"].includes(opts.placement) && (
            <label>
              落点 XYZ（米）
              <input
                placeholder="0.26, 0.10, 0.07"
                defaultValue={opts.place_xyz?.join(",")}
                onBlur={(e) =>
                  change("place_xyz", e.target.value.split(",").map(Number))
                }
              />
            </label>
          )}
          <div className="rb-task-row">
            点击画面选择
            {["target", ...(dyn ? ["container"] : [])].map((k) => (
              <button
                key={k}
                className="rb-mini-btn"
                aria-pressed={which === k}
                onClick={() => select(k)}
              >
                {k === "target" ? "物体" : "容器"}
              </button>
            ))}
            <button
              className="rb-mini-btn"
              onClick={() => {
                mark([]);
                set({ ...opts, target_uv: null, container_uv: null });
              }}
            >
              清除选点
            </button>
          </div>
          <div className="rb-task-row">
            {Object.entries(layers).map(([k, t]) => (
              <label key={k}>
                <input
                  type="checkbox"
                  checked={opts.layers.includes(k)}
                  onChange={(e) =>
                    display(
                      opts.display_mode,
                      e.target.checked
                        ? [...opts.layers, k]
                        : opts.layers.filter((l: string) => l !== k),
                    )
                  }
                />
                {t}
              </label>
            ))}
          </div>
          <details>
            <summary>高级参数</summary>
            <div className="rb-task-grid">
              {num("lead_s", "预测时间 s", 0, 0.6, 0.01)}
              {num("detection_conf", "检测置信度", 0.15, 0.9, 0.05)}
              {dyn && num("max_tilt_deg", "抓取倾角上限 °", 0, 45, 1)}
              {dyn && num("pregrasp_m", "预抓距离 m", 0.05, 0.14, 0.005)}
              {dyn && num("margin", "动态余量 m", 0.042, 0.1, 0.001)}
              {dyn &&
                pick("attach_mode", "运动绑定", [
                  ["xy_yaw", "平面与偏航"],
                  ["xy_only", "平面平移"],
                  ["se3", "完整 SE(3)"],
                ])}
              {num("marker_id", "标记 ID", 0, 49, 1)}
              {num("marker_size_m", "边长 m", 0.01, 0.3, 0.01)}
              <label>
                模型选择
                <select
                  className="rb-select"
                  value={opts.mesh_path || ""}
                  onChange={(e) => change("mesh_path", e.target.value)}
                >
                  <option value="">（无模型 · 自动降级 YOLOE+ICP）</option>
                  {scanMeshes.map((m) => (
                    <option key={m.path} value={m.path}>
                      {m.name}
                      {Array.isArray(m.extents_cm) ? ` (${m.extents_cm.map((v) => v.toFixed(1)).join("×")}cm)` : ""}
                    </option>
                  ))}
                  {opts.mesh_path && !scanMeshes.some((m) => m.path === opts.mesh_path) && (
                    <option value={opts.mesh_path}>{opts.mesh_path}</option>
                  )}
                </select>
              </label>
              <label>
                模型路径
                <input
                  value={opts.mesh_path || ""}
                  onChange={(e) => change("mesh_path", e.target.value)}
                />
              </label>
              <button
                className="rb-mini-btn"
                onClick={() => set({ ...defaults })}
              >
                恢复默认
              </button>
            </div>
          </details>
          <details>
            <summary>3D 扫描建模（生成 FoundationPose 网格 · 已采 {scanViews} 视角 / {scanPts} 点）</summary>
            <div className="rb-task-row" style={{ flexWrap: "wrap", gap: 6, marginTop: 6 }}>
              <input
                style={{ width: 130 }}
                placeholder="模型名 (如 my_cup)"
                value={scanName}
                onChange={(e) => setScanName(e.target.value)}
              />
              <button
                type="button"
                className="rb-mini-btn"
                disabled={busy}
                onClick={() =>
                  action(async () => {
                    const r = await post("perception/mesh_scan/capture", {
                      target_label: opts.target || "",
                      target_uv: opts.target_uv || null,
                      conf: opts.detection_conf ?? 0.25,
                    });
                    setScanViews(Number(r.captured_views || 0));
                    setScanPts(Number(r.total_points || 0));
                    if (Array.isArray(r.status?.meshes)) setScanMeshes(r.status.meshes);
                    return `已采集第 ${r.captured_views} 视角（本帧 ${r.view_points} 点 · ${r.label}），拖动换角度继续采集或点击融合生成`;
                  })
                }
              >
                采集当前视角
              </button>
              <button
                type="button"
                className="rb-mini-btn rb-btn-primary"
                disabled={busy}
                onClick={() =>
                  action(async () => {
                    const r = await post("perception/mesh_scan/build", {
                      mode: scanViews >= 2 ? "multiview" : "single_fast",
                      name: scanName.trim() || opts.target || "scanned_obj",
                      target_label: opts.target || "",
                      target_uv: opts.target_uv || null,
                      conf: opts.detection_conf ?? 0.25,
                    });
                    if (Array.isArray(r.status?.meshes)) setScanMeshes(r.status.meshes);
                    change("mesh_path", r.obj_path);
                    change("backend", "foundationpose");
                    return `已生成 ${r.name}.obj（${r.triangles} 面 · ${r.extents_cm?.join("×")} cm）并自动绑定 FoundationPose`;
                  })
                }
              >
                {scanViews >= 2 ? `多视角融合生成 (${scanViews}帧)` : "单帧快速生成模型"}
              </button>
              {scanViews > 0 && (
                <button
                  type="button"
                  className="rb-mini-btn"
                  disabled={busy}
                  onClick={() =>
                    action(async () => {
                      await post("perception/mesh_scan/clear");
                      setScanViews(0);
                      setScanPts(0);
                      return "已清空扫描暂存帧";
                    })
                  }
                >
                  清空帧
                </button>
              )}
            </div>
          </details>
          <div className="rb-task-row">
            <button
              className="rb-mini-btn rb-btn-primary"
              disabled={busy}
              onClick={() =>
                action(async () => {
                  if (dyn) await save();
                  await post(
                    dyn ? "dynamic-grasp/track" : "tracking/eskf/start",
                    dyn ? {} : { ...opts, target_query: opts.target, hz: 30 },
                  );
                  return "等待实时检测结果";
                })
              }
            >
              启动 / 更新追踪
            </button>
            {dyn && (
              <button
                disabled={busy}
                className="rb-mini-btn"
                onClick={() =>
                  action(async () => {
                    const r = await post("dynamic-grasp/preflight");
                    return (
                      "孪生预演 · " +
                      r.phases
                        .map(
                          (p: Values) => p.label + (p.detour ? "（绕行）" : ""),
                        )
                        .join(" → ")
                    );
                  })
                }
              >
                预演当前追踪路线
              </button>
            )}
            {dyn && (
              <button
                disabled={busy}
                className="rb-mini-btn"
                onClick={() =>
                  action(async () => {
                    await post("dynamic-grasp/replan");
                    return "已请求重规划";
                  })
                }
              >
                重规划
              </button>
            )}
            <button
              className="rb-mini-btn rb-btn-danger"
              onClick={() =>
                post(dyn ? "dynamic-grasp/stop" : "tracking/eskf/stop")
                  .then(() => note("已请求停止"))
                  .catch((e) => note(String(e)))
              }
            >
              停止
            </button>
          </div>
          {dyn && es.grasp_status && <small>{es.grasp_status}</small>}
          {dyn && es.control?.control_hz && (
            <small>
              控制 {numberLabel(es.control.control_hz)} Hz · 求解{" "}
              {numberLabel(es.control.solve_ms)} ms · 约束{" "}
              {es.control.constraints}
            </small>
          )}
        </>
      ) : (
        <>
          <div>
            {kind === "place"
              ? "在画面点选承托面，或选择下方放置方式"
              : "在静止画面拖框选取平整区域，或使用示教位置"}
          </div>
          <div className="rb-task-grid">
            {pick(
              "mode",
              "定位",
              kind === "place"
                ? [
                    ["current", "原地下放"],
                    ["taught", "示教落点"],
                    ["point", "画面落点"],
                  ]
                : [
                    ["saved", "已保存示教"],
                    ["region", "画面选区"],
                    ...(kind === "wipe" ? [["corners", "两个对角点"]] : []),
                  ],
            )}
            {num("speed_m_s", "速度 m/s", 0.005, 0.08, 0.005)}
            {kind === "place" &&
              pick("strategy", "轻放", [
                ["fragile", "易碎"],
                ["standard", "标准"],
                ["heavy", "重物"],
              ])}
            {kind !== "patrol" &&
              num("tool_offset_m", "接触偏移 m", 0.015, 0.15, 0.005)}
            {kind !== "patrol" &&
              num("tool_mass_kg", "负载 kg", 0.001, 0.5, 0.005)}
            {kind === "wipe" && opts.mode === "saved" && (
              <>
                {num("half_extent_x_m", "X 半长 m", 0.015, 0.25, 0.005)}
                {num("half_extent_y_m", "Y 半长 m", 0.015, 0.25, 0.005)}
              </>
            )}
            {kind === "wipe" && (
              <>
                {num("tool_width_m", "工具宽度 m", 0.015, 0.12, 0.005)}
                {num("normal_force_n", "压力 N", 1, 8, 0.25)}
                {num("cycles", "覆盖次数", 1, 5, 1)}
                {pick("direction", "方向", [
                  ["x", "沿 X"],
                  ["y", "沿 Y"],
                ])}
              </>
            )}
          </div>
          {kind === "wipe" && (
            <div className="rb-task-row">
              {["轻柔", "标准", "加强"].map((v, i) => (
                <button
                  key={v}
                  className="rb-mini-btn"
                  onClick={() => change("normal_force_n", [1.5, 2.5, 4][i])}
                >
                  {v}
                </button>
              ))}
              <button
                className="rb-mini-btn"
                onClick={() => {
                  if (!live?.tcp) return;
                  if (corners.length) {
                    void action(() =>
                      save({
                        mode: "corners",
                        corners: [corners[0], live.tcp],
                      }),
                    );
                    record([]);
                  } else record([live.tcp]);
                }}
              >
                {corners.length ? "记录第二角" : "记录第一角"}
              </button>
            </div>
          )}
          {kind === "patrol" &&
            (ws.patrol_waypoints || []).map(
              (wp: Values, i: number, list: Values[]) => (
                <div className="rb-task-row" key={wp.id}>
                  <input
                    style={{ width: "40%" }}
                    defaultValue={wp.name}
                    onBlur={(e) => {
                      if (e.target.value !== wp.name)
                        void reorder(i, 0, e.target.value);
                    }}
                  />
                  <button
                    className="rb-mini-btn"
                    disabled={!i}
                    onClick={() => reorder(i, -1)}
                  >
                    ↑
                  </button>
                  <button
                    className="rb-mini-btn"
                    disabled={i === list.length - 1}
                    onClick={() => reorder(i, 1)}
                  >
                    ↓
                  </button>
                  <button className="rb-mini-btn" onClick={() => reorder(i, 0)}>
                    删除
                  </button>
                </div>
              ),
            )}
          {opts.region && (
            <div>
              选区中心 XYZ（米）{" "}
              {opts.region
                .slice(0, 3)
                .map((v: number) => v.toFixed(3))
                .join(" / ")}
            </div>
          )}
          <label>
            <input
              type="checkbox"
              checked={!!opts.confirmed}
              onChange={(e) => change("confirmed", e.target.checked)}
            />{" "}
            已核对工具、位置与全臂净空
          </label>
          <button
            className="rb-mini-btn"
            disabled={busy}
            onClick={() => action(() => save())}
          >
            保存任务配置
          </button>
          {progress.task === kind && (
            <>
              <progress value={progress.progress || 0} max="1" />
              <span>
                {progress.reason || progress.phase} ·{" "}
                {Math.round((progress.progress || 0) * 100)}%
              </span>
              {kind !== "place" && <RouteMap progress={progress} />}
              {progress.control_quality && (
                <small>
                  避障{" "}
                  {progress.control_quality === "nominal" ? "正常" : "约束中"} ·
                  障碍距离{" "}
                  {progress.obstacle_distance_m == null
                    ? "—"
                    : numberLabel(progress.obstacle_distance_m * 1000)}{" "}
                  mm
                </small>
              )}
              {progress.grip_state && (
                <small>
                  {progress.grip_state} · 下降{" "}
                  {numberLabel(progress.descent_m * 1000)} mm · 接触高度{" "}
                  {numberLabel(progress.contact_z_m * 1000)} mm
                </small>
              )}
              {progress.force_trace && (
                <>
                  <div>
                    估计法向力 {numberLabel(progress.estimated_force_n)} N{" "}
                    {kind === "wipe" &&
                      " / 目标 " + numberLabel(progress.normal_force_n) + " N"}
                  </div>
                  <svg viewBox="0 0 300 60">
                    <polyline
                      fill="none"
                      stroke="#15a789"
                      strokeWidth="2"
                      points={progress.force_trace
                        .map((v: number, i: number) =>
                          [3 * i, 55 - 5 * v].join(","),
                        )
                        .join(" ")}
                    />
                  </svg>
                </>
              )}
              {progress.report && <span>报告 {progress.report}</span>}
              {progress.contact_detected && kind === "patrol" && (
                <button
                  className="rb-mini-btn"
                  onClick={() =>
                    action(() =>
                      save({
                        resume_index: progress.resume_index,
                        clearance_m: 0.04,
                        confirmed: false,
                      }),
                    )
                  }
                >
                  生成剩余视点绕行配置，需重新预演
                </button>
              )}
            </>
          )}
        </>
      )}
      <small role="status">{busy ? "处理中…" : msg}</small>
      <small>核对实体墙与相机盲区净空。未通过现场验收的运动仅支持预演。</small>
    </div>
  );
}
