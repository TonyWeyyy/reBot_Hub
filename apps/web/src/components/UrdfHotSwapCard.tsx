import React, { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Layers, Wrench } from "lucide-react";
import type { CalibrationFreshness, ReBotClient, UrdfComponentSpec } from "@rebot/protocol-sdk";

interface UrdfHotSwapCardProps {
  client: ReBotClient;
  onBuilt: (res: {
    ok: boolean;
    assembly_hash: string;
    urdf_path: string;
    mjcf_path: string;
    parity: {
      passed: boolean;
      max_fk_pos_err_m: number;
      max_fk_rot_err_rad: number;
      max_gravity_err_nm: number;
      configs_tested: number;
    };
    recommended_calibrations: string[];
  }) => void;
  onRefreshProfiles: () => Promise<void>;
  refreshKey?: number;
  assemblyHash?: string;
}

export const UrdfHotSwapCard: React.FC<UrdfHotSwapCardProps> = ({
  client,
  onBuilt,
  onRefreshProfiles,
  refreshKey = 0,
  assemblyHash,
}) => {
  const [cameras, setCameras] = useState<{driver: string; label: string; mount: string}[]>([]);
  const [finger, setFinger] = useState("50");
  const [weight, setWeight] = useState("");
  const [xyz, setXyz] = useState("");
  const [rpy, setRpy] = useState("");
  const [modelHash, setModelHash] = useState("");
  const triple = (value: string, scale: number) => {
    if (!value.trim()) return null;
    const fields = value.trim().replace(/，/g, ",").split(",").map(v => v.trim());
    if (fields.some(v => !v)) throw new Error("请输入完整的三个数值");
    const values = fields.flatMap(v => v.split(/\s+/)).map(Number);
    if (values.length !== 3 || !values.every(Number.isFinite)) throw new Error("请输入三个有效数值");
    return values.map(v => v * scale);
  };
  const [components, setComponents] = useState<UrdfComponentSpec[]>([]);
  const [endEffector, setEndEffector] = useState("soft_gripper_tpu");
  const [wristMount, setWristMount] = useState("gemini305_case_v3");
  const [tactilePads, setTactilePads] = useState("sen0705_tactile_pads");
  const [freshness, setFreshness] = useState<CalibrationFreshness | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");

  const load = useCallback(async () => {
    try {
      const res = await client.getUrdfComponents();
      setComponents(res.components);
      if (res.assembly.end_effector) setEndEffector(res.assembly.end_effector);
      if (res.assembly.wrist_mount) setWristMount(res.assembly.wrist_mount);
      setTactilePads(res.assembly.tactile_pads || "none");
      setCameras(res.camera_models);
      setModelHash(res.assembly_hash);
      setFinger(String(res.assembly.v13_finger_mass_kg * 1000));
      setWeight(res.assembly.wrist_mass_kg ? String(res.assembly.wrist_mass_kg * 1000) : "");
      setXyz(res.assembly.wrist_xyz_m?.map(v => v * 1000).join(", ") || "");
      setRpy(res.assembly.wrist_rpy_rad?.map(v => v * 180 / Math.PI).join(", ") || "");
      setFreshness(res.calibration_status);
    } catch {
      /* gateway warming up */
    }
  }, [client]);

  useEffect(() => {
    void load();
  }, [load, refreshKey, assemblyHash]);

  const eeList = components.filter((c) => c.category === "end_effector");
  const mountList = components.filter((c) => c.category === "wrist_mount");
  const camera = cameras.find(c => c.mount === wristMount);
  const selectMount = (mount: string) => {
    setWristMount(mount);
    setXyz("");
    setRpy("");
    setWeight("");
  };
  const tacList = components.filter((c) => c.category === "tactile_pads" || c.component_id === "none");

  return (
    <div className="rb-card">
      <div className="rb-card-head">
        <span className="rb-card-title">
          <Layers size={14} className="rb-text-accent" />
          硬件装配 · {modelHash}
        </span>
        <button
          className="rb-btn rb-btn-primary"
          disabled={busy || !components.length || Boolean(assemblyHash && assemblyHash !== modelHash)}
          onClick={async () => {
            setBusy(true);
            setMsg("");
            try {
              if (weight && !(Number(weight) > 0 && Number(weight) <= 2000)) {
                throw new Error("相机与支架总重应大于 0 且不超过 2000 g");
              }
              if (endEffector === "tactile_gripper_v13" && !(Number(finger) > 0 && Number(finger) <= 300)) {
                throw new Error("单指重量应大于 0 且不超过 300 g");
              }
              const res = await client.assembleUrdf({
                end_effector: endEffector,
                camera_model: camera?.driver,
                wrist_mount: wristMount,
                wrist_xyz_m: triple(xyz, 0.001),
                wrist_rpy_rad: triple(rpy, Math.PI / 180),
                wrist_mass_kg: weight ? Number(weight) / 1000 : null,
                v13_finger_mass_kg: endEffector === "tactile_gripper_v13" ? Number(finger) / 1000 : undefined,
                tactile_pads: tactilePads,
              });
              setFreshness(res.calibration_status);
              onBuilt(res);
              await load();
              await onRefreshProfiles();
              setMsg(
                `已应用装配 ${res.assembly_hash} · ${res.profile_persisted ? "已保存" : "仅本次运行生效"} · 建议重标 ${
                  res.recommended_calibrations.join(", ") || "无"
                }`
              );
            } catch (err) {
              setMsg(`装配失败: ${String(err)}`);
            } finally {
              setBusy(false);
            }
          }}
        >
          <CheckCircle2 size={13} />
          {busy ? "装配编译中..." : "生成并应用 URDF / MJCF"}
        </button>
      </div>

      <div className="rb-row" style={{ gap: 10, flexWrap: "wrap" }}>
        <div className="rb-field" style={{ flex: "1 1 200px" }}>
          <label>末端夹爪 (End-Effector)</label>
          <select className="rb-select" value={endEffector} onChange={(e) => setEndEffector(e.target.value)}>
            {eeList.map((c) => (
              <option key={c.component_id} value={c.component_id}>
                {c.display_name}
              </option>
            ))}
          </select>
        </div>

        <div className="rb-field" style={{ flex: "1 1 220px" }}>
          <label>相机型号</label>
          <select className="rb-select" value={camera?.driver ?? ""}
            onChange={e => selectMount(cameras.find(c => c.driver === e.target.value)?.mount ?? "none")}>
            <option value="">不安装腕部相机</option>
            {cameras.map(c => <option key={c.driver} value={c.driver}>{c.label}</option>)}
          </select>
        </div>
        <div className="rb-field" style={{flex: "1 1 220px"}}>
          <label>配套支架（联动相机）</label>
          <select className="rb-select" value={wristMount} onChange={(e) => selectMount(e.target.value)}>
            {mountList.map((c) => (
              <option key={c.component_id} value={c.component_id}>
                {c.display_name}
              </option>
            ))}
          </select>
        </div>

        <div className="rb-field" style={{ flex: "1 1 180px" }}>
          <label>指尖触觉阵列 (Tactile Pads)</label>
          <select className="rb-select" value={tactilePads} onChange={(e) => setTactilePads(e.target.value)}>
            {tacList.map((c) => (
              <option key={c.component_id} value={c.component_id}>
                {c.display_name}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="rb-muted" style={{fontSize: 12}}>
        先放下工件、结束任务和录制，确认机械臂已稳定支撑后失能。换装后按提示重新标定。支架采用预设参数，实测值可在下方填写。
      </div>
      <div className="rb-row" style={{gap: 10, flexWrap: "wrap"}}>
        {endEffector === "tactile_gripper_v13" && <div className="rb-field">
          <label>单指含电路，不含滑块（g，初值为估算）</label>
          <input type="number" className="rb-input" min={1} max={300} value={finger} onChange={e => setFinger(e.target.value)} />
        </div>}
        {camera && <>
          <div className="rb-field"><label>相机与支架总重（g）</label>
            <input className="rb-input" type="number" min={1} max={2000} value={weight}
              placeholder={String((mountList.find(c => c.component_id === wristMount)?.mass_kg ?? 0) * 1000)}
              onChange={e => setWeight(e.target.value)} /></div>
          <div className="rb-field"><label>相对 link6 的 XYZ（mm）</label>
            <input className="rb-input" value={xyz} placeholder="用逗号分隔，留空使用预设" onChange={e => setXyz(e.target.value)} /></div>
          <div className="rb-field"><label>相对 link6 的 RPY（°）</label>
            <input className="rb-input" value={rpy} placeholder="用逗号分隔，留空使用预设" onChange={e => setRpy(e.target.value)} /></div>
        </>}
      </div>
      {freshness && (
        <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
          <span className="rb-muted" style={{ fontSize: 11.5, display: "inline-flex", alignItems: "center", gap: 4 }}>
            <Wrench size={11} />
            联动标定状态:
          </span>
          <span className={`rb-pill rb-mono ${freshness.gravity_stale ? "rb-pill-warn" : "rb-pill-ok"}`}>
            重力 {freshness.gravity_stale ? "需重标" : "已标定"}
          </span>
          <span className={`rb-pill rb-mono ${freshness.handeye_stale ? "rb-pill-warn" : "rb-pill-ok"}`}>
            手眼 {freshness.handeye_stale ? "需重标" : "已标定"}
          </span>
          <span className={`rb-pill rb-mono ${freshness.tactile_stale ? "rb-pill-warn" : "rb-pill-ok"}`}>
            触觉 {freshness.tactile_stale ? "需重标" : "已标定"}
          </span>
          <span className={`rb-pill rb-mono ${freshness.mit_gains_stale ? "rb-pill-warn" : "rb-pill-ok"}`}>
            MIT 增益 {freshness.mit_gains_stale ? "需整定" : "已标定"}
          </span>
          <span className={freshness.gripper_stale ? "rb-pill rb-pill-warn" : "rb-pill rb-pill-ok"}>
            夹爪 {freshness.gripper_stale ? "需校准" : "已校准"}
          </span>
        </div>
      )}

      {msg && (
        <div className="rb-run-log rb-mono" style={{ maxHeight: "none" }}>
          {msg}
        </div>
      )}
    </div>
  );
};
