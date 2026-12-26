import React, { useEffect, useState } from "react";
import type { VisionGraspConfigPatch } from "./ServerDrivenCard";

interface VisualGraspAdvancedPanelProps {
  vgCfg: Record<string, unknown> | undefined;
  actionMode: "pick_only" | "pick_and_place";
  hasObsPose: boolean;
  hasDetections: boolean;
  disabled?: boolean;
  onPatch: (patch: VisionGraspConfigPatch) => void;
}

const DEFAULT_RADIUS_M = 0.42;
const DEFAULT_DEPTH_BIAS_MM = 0;
const DEFAULT_CLEARANCE_MM = 10;
const DEFAULT_XYZ_MM: [number, number, number] = [0, 0, 0];
const DEFAULT_CUP_XYZ_MM: [number, number, number] = [-15, 0, 15];
const DEFAULT_CUP_RADIAL_BIAS_MM = -10;

const CLEARANCE_PRESETS = [
  { label: "贴桌薄物 3mm", value: 3 },
  { label: "标准 10mm", value: 10 },
  { label: "保守 20mm", value: 20 },
] as const;

const AXIS_META = [
  { key: 0, axis: "X", dir: "前+/后-" },
  { key: 1, axis: "Y", dir: "左+/右-" },
  { key: 2, axis: "Z", dir: "上+/下-" },
] as const;

const CUP_AXIS_META = [
  { key: 0, axis: "X", dir: "径向深+/浅-" },
  { key: 1, axis: "Y", dir: "横向左+/右-" },
  { key: 2, axis: "Z", dir: "竖直上+/下-" },
] as const;

function toMmVec(raw: unknown, fallback: [number, number, number] = DEFAULT_XYZ_MM): [number, number, number] {
  if (Array.isArray(raw) && raw.length === 3) {
    return [
      Math.round(Number(raw[0] ?? 0) * 1000),
      Math.round(Number(raw[1] ?? 0) * 1000),
      Math.round(Number(raw[2] ?? 0) * 1000),
    ].map((v) => (Number.isFinite(v) ? Math.max(-80, Math.min(80, v)) : 0)) as [number, number, number];
  }
  return [...fallback];
}

function clamp(val: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, val));
}

function fmtSigned(v: number): string {
  return v > 0 ? `+${v}` : String(v);
}

function XyzOffsetRow({
  title,
  values,
  disabled,
  onChange,
  onReset,
  axisMeta = AXIS_META,
  extraActionLabel,
  onExtraAction,
}: {
  title: string;
  values: [number, number, number];
  disabled?: boolean;
  onChange: (next: [number, number, number]) => void;
  onReset: () => void;
  axisMeta?: ReadonlyArray<{ key: 0 | 1 | 2; axis: string; dir: string }>;
  extraActionLabel?: string;
  onExtraAction?: () => void;
}) {
  const isZero = values[0] === 0 && values[1] === 0 && values[2] === 0;
  return (
    <div style={{ display: "grid", gap: 4 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
        <span style={{ fontSize: 11, fontWeight: 600 }}>{title}</span>
        <div style={{ display: "inline-flex", gap: 4 }}>
          {extraActionLabel && onExtraAction && (
            <button
              type="button"
              className="rb-mini-btn"
              disabled={disabled}
              onClick={onExtraAction}
              style={{ fontSize: 10, padding: "1px 6px" }}
            >
              {extraActionLabel}
            </button>
          )}
          <button
            type="button"
            className="rb-mini-btn"
            disabled={disabled || isZero}
            onClick={onReset}
            style={{ fontSize: 10, padding: "1px 6px" }}
          >
            归零
          </button>
        </div>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 5 }}>
        {axisMeta.map(({ key, axis, dir }) => {
          const cur = values[key];
          const setAxis = (nextVal: number) => {
            if (!Number.isFinite(nextVal)) return;
            const c = Math.round(clamp(nextVal, -80, 80));
            const out: [number, number, number] = [...values];
            out[key] = c;
            onChange(out);
          };
          return (
            <div
              key={axis}
              style={{
                display: "grid",
                gap: 2,
                padding: "4px 5px",
                borderRadius: 6,
                border: "1px solid var(--border-etched)",
                background: "var(--bg-well)",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, opacity: 0.8 }}>
                <strong>{axis}</strong>
                <span>{dir}</span>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 2 }}>
                <button
                  type="button"
                  className="rb-mini-btn rb-mono"
                  disabled={disabled || cur <= -80}
                  onClick={() => setAxis(cur - 1)}
                  style={{ padding: "0 5px", minWidth: 20, justifyContent: "center" }}
                  aria-label={`${title} ${axis} 减 1mm`}
                >
                  −
                </button>
                <input
                  type="number"
                  className="rb-mono"
                  step={1}
                  min={-80}
                  max={80}
                  disabled={disabled}
                  value={cur}
                  onChange={(e) => setAxis(Number(e.target.value))}
                  style={{ width: "100%", minWidth: 0, textAlign: "center", fontSize: 11, padding: "1px 2px" }}
                />
                <button
                  type="button"
                  className="rb-mini-btn rb-mono"
                  disabled={disabled || cur >= 80}
                  onClick={() => setAxis(cur + 1)}
                  style={{ padding: "0 5px", minWidth: 20, justifyContent: "center" }}
                  aria-label={`${title} ${axis} 加 1mm`}
                >
                  +
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function VisualGraspAdvancedPanel({
  vgCfg,
  actionMode,
  hasObsPose,
  hasDetections,
  disabled,
  onPatch,
}: VisualGraspAdvancedPanelProps) {
  const canReplan = Boolean(hasObsPose && hasDetections);

  const cfgRadius = Number(vgCfg?.workspace_max_radius_m ?? DEFAULT_RADIUS_M);
  const cfgDepthMm = Math.round(Number(vgCfg?.grasp_depth_bias_m ?? 0) * 1000);
  const cfgClearanceMm = Math.round(Number(vgCfg?.table_clearance_m ?? 0.01) * 1000);
  const cfgCupRadialMm = Math.round(
    Number(vgCfg?.cup_radial_bias_m ?? DEFAULT_CUP_RADIAL_BIAS_MM / 1000) * 1000
  );
  const cfgForceTier = String(vgCfg?.force_tier ?? "L4_standard");
  const cfgCbf = vgCfg?.cbf_enabled !== false;
  const cfgGraspXyzKey = JSON.stringify(toMmVec(vgCfg?.grasp_xyz_offset_m));
  const cfgCupXyzKey = JSON.stringify(toMmVec(vgCfg?.cup_grasp_xyz_offset_m, DEFAULT_CUP_XYZ_MM));
  const cfgPlaceXyzKey = JSON.stringify(toMmVec(vgCfg?.place_xyz_offset_m));

  const [radiusDraft, setRadiusDraft] = useState(String(Number.isFinite(cfgRadius) ? cfgRadius : DEFAULT_RADIUS_M));
  const [depthDraft, setDepthDraft] = useState(String(Number.isFinite(cfgDepthMm) ? cfgDepthMm : DEFAULT_DEPTH_BIAS_MM));
  const [clearanceDraft, setClearanceDraft] = useState(String(Number.isFinite(cfgClearanceMm) ? cfgClearanceMm : DEFAULT_CLEARANCE_MM));
  const [cupRadialDraft, setCupRadialDraft] = useState(
    String(Number.isFinite(cfgCupRadialMm) ? cfgCupRadialMm : DEFAULT_CUP_RADIAL_BIAS_MM)
  );
  const [graspXyz, setGraspXyz] = useState<[number, number, number]>(() => toMmVec(vgCfg?.grasp_xyz_offset_m));
  const [cupXyz, setCupXyz] = useState<[number, number, number]>(() =>
    toMmVec(vgCfg?.cup_grasp_xyz_offset_m, DEFAULT_CUP_XYZ_MM)
  );
  const [placeXyz, setPlaceXyz] = useState<[number, number, number]>(() => toMmVec(vgCfg?.place_xyz_offset_m));

  useEffect(() => {
    setRadiusDraft(String(Number.isFinite(cfgRadius) ? cfgRadius : DEFAULT_RADIUS_M));
  }, [cfgRadius]);
  useEffect(() => {
    setDepthDraft(String(Number.isFinite(cfgDepthMm) ? cfgDepthMm : DEFAULT_DEPTH_BIAS_MM));
  }, [cfgDepthMm]);
  useEffect(() => {
    setClearanceDraft(String(Number.isFinite(cfgClearanceMm) ? cfgClearanceMm : DEFAULT_CLEARANCE_MM));
  }, [cfgClearanceMm]);
  useEffect(() => {
    setCupRadialDraft(String(Number.isFinite(cfgCupRadialMm) ? cfgCupRadialMm : DEFAULT_CUP_RADIAL_BIAS_MM));
  }, [cfgCupRadialMm]);
  useEffect(() => {
    setGraspXyz(JSON.parse(cfgGraspXyzKey) as [number, number, number]);
  }, [cfgGraspXyzKey]);
  useEffect(() => {
    setCupXyz(JSON.parse(cfgCupXyzKey) as [number, number, number]);
  }, [cfgCupXyzKey]);
  useEffect(() => {
    setPlaceXyz(JSON.parse(cfgPlaceXyzKey) as [number, number, number]);
  }, [cfgPlaceXyzKey]);

  const commitRadius = () => {
    const n = Number(radiusDraft);
    if (!Number.isFinite(n)) {
      setRadiusDraft(String(cfgRadius));
      return;
    }
    const v = Math.round(clamp(n, 0.2, 0.5) * 100) / 100;
    setRadiusDraft(String(v));
    if (Math.abs(v - cfgRadius) > 1e-4) {
      onPatch({ workspace_max_radius_m: v, trigger_redetect: false });
    }
  };

  const commitDepth = () => {
    const n = Number(depthDraft);
    if (!Number.isFinite(n)) {
      setDepthDraft(String(cfgDepthMm));
      return;
    }
    const v = Math.round(clamp(n, -30, 30));
    setDepthDraft(String(v));
    if (v !== cfgDepthMm) {
      onPatch({ grasp_depth_bias_m: v / 1000, trigger_redetect: canReplan });
    }
  };

  const commitClearance = (overrideMm?: number) => {
    const n = overrideMm !== undefined ? overrideMm : Number(clearanceDraft);
    if (!Number.isFinite(n)) {
      setClearanceDraft(String(cfgClearanceMm));
      return;
    }
    const v = Math.round(clamp(n, 2, 60));
    setClearanceDraft(String(v));
    if (v !== cfgClearanceMm) {
      onPatch({ table_clearance_m: v / 1000, trigger_redetect: canReplan });
    }
  };

  const commitGraspXyz = (next: [number, number, number]) => {
    setGraspXyz(next);
    onPatch({
      grasp_xyz_offset_m: [next[0] / 1000, next[1] / 1000, next[2] / 1000],
      trigger_redetect: canReplan,
    });
  };

  const commitCupXyz = (next: [number, number, number]) => {
    setCupXyz(next);
    onPatch({
      cup_grasp_xyz_offset_m: [next[0] / 1000, next[1] / 1000, next[2] / 1000],
      trigger_redetect: canReplan,
    });
  };

  const commitCupRadial = () => {
    const n = Number(cupRadialDraft);
    if (!Number.isFinite(n)) {
      setCupRadialDraft(String(cfgCupRadialMm));
      return;
    }
    const v = Math.round(clamp(n, -30, 30));
    setCupRadialDraft(String(v));
    if (v !== cfgCupRadialMm) {
      onPatch({ cup_radial_bias_m: v / 1000, trigger_redetect: canReplan });
    }
  };

  const commitPlaceXyz = (next: [number, number, number]) => {
    setPlaceXyz(next);
    onPatch({
      place_xyz_offset_m: [next[0] / 1000, next[1] / 1000, next[2] / 1000],
      trigger_redetect: false,
    });
  };

  const hasGraspXyz = graspXyz[0] !== 0 || graspXyz[1] !== 0 || graspXyz[2] !== 0;
  const hasPlaceXyz = placeXyz[0] !== 0 || placeXyz[1] !== 0 || placeXyz[2] !== 0;
  const activeDepthNum = Number(depthDraft);
  const showFloorHint =
    (Number.isFinite(activeDepthNum) && activeDepthNum > 10) ||
    graspXyz[2] < -10 ||
    cupXyz[2] < -10;
  const activeClearanceMm = Number.isFinite(Number(clearanceDraft))
    ? Math.round(clamp(Number(clearanceDraft), 2, 60))
    : cfgClearanceMm;

  return (
    <details style={{ fontSize: 11.5, marginTop: 4 }}>
      <summary style={{ cursor: "pointer", fontWeight: 600, display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
        <span>高级参数微调（工作空间 / XYZ 补偿 / 指尖下探 / 防撞底线 / CBF）</span>
        {hasGraspXyz && (
          <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
            抓({fmtSigned(graspXyz[0])},{fmtSigned(graspXyz[1])},{fmtSigned(graspXyz[2])})mm
          </span>
        )}
        <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
          杯子({fmtSigned(cupXyz[0])},{fmtSigned(cupXyz[1])},{fmtSigned(cupXyz[2])})mm
        </span>
        {cfgCupRadialMm !== DEFAULT_CUP_RADIAL_BIAS_MM && (
          <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
            径向{fmtSigned(cfgCupRadialMm)}mm
          </span>
        )}
        {actionMode === "pick_and_place" && hasPlaceXyz && (
          <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
            放({fmtSigned(placeXyz[0])},{fmtSigned(placeXyz[1])},{fmtSigned(placeXyz[2])})mm
          </span>
        )}
        {cfgClearanceMm !== DEFAULT_CLEARANCE_MM && (
          <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
            底线 {cfgClearanceMm}mm
          </span>
        )}
      </summary>

      <div
        style={{
          display: "grid",
          gap: 10,
          marginTop: 8,
          padding: 9,
          borderRadius: 8,
          border: "1px solid var(--border)",
          background: "var(--bg-well)",
        }}
      >
        {/* 分组 1：工作空间与指尖下探 */}
        <div style={{ display: "grid", gap: 6 }}>
          <div style={{ fontSize: 11, fontWeight: 600, opacity: 0.9 }}>1 · 工作空间与指尖下探</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <label style={{ display: "grid", gap: 2 }}>
              <span className="rb-mono" style={{ fontSize: 10.5 }}>工作空间半径 (m)</span>
              <input
                type="number"
                className="rb-mono"
                step={0.02}
                min={0.2}
                max={0.5}
                disabled={disabled}
                value={radiusDraft}
                onChange={(e) => setRadiusDraft(e.target.value)}
                onBlur={commitRadius}
                onKeyDown={(e) => {
                  if (e.key === "Enter") commitRadius();
                }}
              />
            </label>
            <label style={{ display: "grid", gap: 2 }}>
              <span className="rb-mono" style={{ fontSize: 10.5 }}>指尖下探偏置 (mm)</span>
              <input
                type="number"
                className="rb-mono"
                step={1}
                min={-30}
                max={30}
                disabled={disabled}
                value={depthDraft}
                onChange={(e) => setDepthDraft(e.target.value)}
                onBlur={commitDepth}
                onKeyDown={(e) => {
                  if (e.key === "Enter") commitDepth();
                }}
              />
              <small className="rb-muted" style={{ fontSize: 9.8 }}>仅非杯子物体 · 正值沿夹爪方向多探入</small>
            </label>
          </div>
        </div>

        {/* 分组 2：基座系 XYZ 补偿 */}
        <div
          style={{
            display: "grid",
            gap: 8,
            paddingTop: 8,
            borderTop: "1px solid var(--border-etched)",
          }}
        >
          <div style={{ fontSize: 11, fontWeight: 600, opacity: 0.9 }}>
            2 · 基座系 XYZ 补偿（mm · 修改后自动重算抓姿）
          </div>
          <XyzOffsetRow
            title="通用抓取 XYZ 补偿（非杯子物体）"
            values={graspXyz}
            disabled={disabled}
            onChange={commitGraspXyz}
            onReset={() => commitGraspXyz([0, 0, 0])}
          />
          <div
            style={{
              display: "grid",
              gap: 6,
              padding: 8,
              borderRadius: 8,
              border: "1px solid var(--accent-border)",
              background: "var(--accent-soft)",
            }}
          >
            <div style={{ fontSize: 10.5, fontWeight: 600 }}>
              杯子径向局部系专用补偿（仅 cup/mug/paper_cup/coffee/杯 生效，随杯位自动旋转对齐）
            </div>
            <XyzOffsetRow
              title="杯子 XYZ 补偿 (mm)"
              values={cupXyz}
              axisMeta={CUP_AXIS_META}
              disabled={disabled}
              onChange={commitCupXyz}
              onReset={() => commitCupXyz([0, 0, 0])}
              extraActionLabel="恢复原项目默认"
              onExtraAction={() => {
                setCupXyz([...DEFAULT_CUP_XYZ_MM]);
                setCupRadialDraft(String(DEFAULT_CUP_RADIAL_BIAS_MM));
                onPatch({ reset_cup_params: true, trigger_redetect: canReplan });
              }}
            />
            <label style={{ display: "grid", gap: 2 }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                <span className="rb-mono" style={{ fontSize: 10.5 }}>杯子径向偏置 (mm)</span>
                <input
                  type="number"
                  className="rb-mono"
                  step={1}
                  min={-30}
                  max={30}
                  disabled={disabled}
                  value={cupRadialDraft}
                  onChange={(e) => setCupRadialDraft(e.target.value)}
                  onBlur={commitCupRadial}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") commitCupRadial();
                  }}
                  style={{ width: 64, fontSize: 11, textAlign: "center" }}
                />
              </div>
              <small className="rb-muted" style={{ fontSize: 9.8 }}>
                原项目实测 -10 mm（配合 17.1 mm 感应垫中心，负值拉浅防撞杯壁）
              </small>
            </label>
          </div>
          {actionMode === "pick_and_place" && (
            <XyzOffsetRow
              title="放置 XYZ 补偿"
              values={placeXyz}
              disabled={disabled}
              onChange={commitPlaceXyz}
              onReset={() => commitPlaceXyz([0, 0, 0])}
            />
          )}
        </div>

        {/* 分组 3：防撞桌安全底线、力控与 CBF */}
        <div
          style={{
            display: "grid",
            gap: 7,
            paddingTop: 8,
            borderTop: "1px solid var(--border-etched)",
          }}
        >
          <div style={{ fontSize: 11, fontWeight: 600, opacity: 0.9 }}>
            3 · 防撞桌安全底线、力控与避障
          </div>
          <div style={{ display: "grid", gap: 4 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
              <span className="rb-mono" style={{ fontSize: 10.8, fontWeight: 600 }}>防撞桌安全底线 (mm)</span>
              <div style={{ display: "inline-flex", gap: 4, flexWrap: "wrap", alignItems: "center" }}>
                {CLEARANCE_PRESETS.map((p) => (
                  <button
                    key={p.value}
                    type="button"
                    className={`rb-mini-btn rb-mono ${activeClearanceMm === p.value ? "rb-btn-primary" : ""}`}
                    disabled={disabled}
                    style={{ fontSize: 10, padding: "1px 6px" }}
                    onClick={() => commitClearance(p.value)}
                  >
                    {p.label}
                  </button>
                ))}
                <input
                  type="number"
                  className="rb-mono"
                  step={1}
                  min={2}
                  max={60}
                  disabled={disabled}
                  value={clearanceDraft}
                  onChange={(e) => setClearanceDraft(e.target.value)}
                  onBlur={() => commitClearance()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") commitClearance();
                  }}
                  style={{ width: 52, fontSize: 11, textAlign: "center" }}
                />
              </div>
            </div>
            <small className="rb-muted" style={{ fontSize: 10 }}>
              指尖距桌面最低保护高度（当前桌面 Z=0 mm），防止抓取/放置或下探过深撞桌；同步生效到抓取、放置与 3D 预演。
            </small>
            {showFloorHint && (
              <small style={{ fontSize: 10, color: "var(--warn)" }}>
                提示：向下微调仍受最低 {activeClearanceMm} mm 防撞底线保护，过低时抓点会被自动抬高。
              </small>
            )}
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <label className="rb-mono" style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 10.8 }}>
              <span>全局默认夹爪力控</span>
              <select
                className="rb-select"
                style={{ fontSize: 11, padding: "3px 24px 3px 8px" }}
                disabled={disabled}
                value={cfgForceTier}
                onChange={(e) => onPatch({ force_tier: e.target.value, trigger_redetect: false })}
              >
                <option value="auto">无级力控（自动探测）</option>
                <option value="L1_ultra_fragile">L1 极轻 (250 ADC)</option>
                <option value="L2_fragile">L2 柔和</option>
                <option value="L3_soft">L3 轻握</option>
                <option value="L4_standard">L4 标准</option>
                <option value="L5_heavy">L5 稳固</option>
                <option value="L6_firm">L6 强力</option>
              </select>
            </label>
            <small className="rb-muted" style={{ fontSize: 10 }}>单次执行可由下方「仅本任务力控」覆盖</small>
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer", fontSize: 11 }}>
              <input
                type="checkbox"
                disabled={disabled}
                checked={cfgCbf}
                onChange={(e) => onPatch({ cbf_enabled: e.target.checked, trigger_redetect: false })}
              />
              启用 CBF 实时障碍物避让（默认开启）
            </label>
            <button
              type="button"
              className="rb-mini-btn"
              disabled={disabled}
              onClick={() => onPatch({ reset_advanced: true, trigger_redetect: canReplan })}
              style={{ fontSize: 10.5 }}
            >
              恢复高级默认
            </button>
          </div>
        </div>
      </div>
    </details>
  );
}
