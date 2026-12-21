import React, { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Layers, Wrench } from "lucide-react";
import type { CalibrationFreshness, ReBotClient, UrdfComponentSpec } from "@rebot/protocol-sdk";

function assemblyError(err: unknown): string {
  const message = err instanceof Error ? err.message : String(err);
  const start = message.indexOf("{");
  if (start >= 0) {
    try {
      const { detail } = JSON.parse(message.slice(start));
      if (typeof detail === "string" && detail) return detail;
    } catch { /* Preserve non-JSON gateway errors. */ }
  }
  return message;
}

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
  type Catalog = Awaited<ReturnType<ReBotClient["getUrdfComponents"]>>;
  const [cameras, setCameras] = useState<Catalog["camera_models"]>([]);
  const [mounts, setMounts] = useState<Catalog["mount_models"]>([]);
  const [driver, setDriver] = useState("");
  const [preview, setPreview] = useState<Catalog["wrist"]>(null);
  const [cameraWeight, setCameraWeight] = useState("");
  const [mountWeight, setMountWeight] = useState("");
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
      setMounts(res.mount_models);
      setDriver(res.assembly.camera_model ?? res.camera_models.find(c => c.mount === res.assembly.wrist_mount)?.driver ?? "");
      setCameraWeight(res.assembly.camera_mass_kg ? String(res.assembly.camera_mass_kg * 1000) : "");
      setMountWeight(res.assembly.mount_mass_kg ? String(res.assembly.mount_mass_kg * 1000) : "");
      setModelHash(res.assembly_hash);
      setFinger(String(res.assembly.v13_finger_mass_kg * 1000));
      setWeight(res.assembly.wrist_mass_kg ? String(res.assembly.wrist_mass_kg * 1000) : "");
      setXyz(res.assembly.wrist_xyz_m?.map((v) => Number((v * 1000).toFixed(2))).join(", ") || "");
      setRpy(res.assembly.wrist_rpy_rad?.map((v) => Number(((v * 180) / Math.PI).toFixed(2))).join(", ") || "");
      setFreshness(res.calibration_status);
    } catch (err) {
      setMsg(`读取硬件装配配置失败：${err instanceof Error ? err.message : String(err)}`);
    }
  }, [client]);

  useEffect(() => {
    void load();
  }, [load, refreshKey, assemblyHash]);

  const eeList = components.filter((c) => c.category === "end_effector");
  const camera = cameras.find(c => c.driver === driver);
  const mount = mounts.find(m => m.id === wristMount);
  const mountList = components.filter(c => mounts.some(m => m.id === c.component_id && m.drivers.includes(driver)));
  const draft = () => ({
    camera_model: camera?.driver,
    wrist_mount: wristMount,
    wrist_xyz_m: triple(xyz, 0.001),
    wrist_rpy_rad: triple(rpy, Math.PI / 180),
    camera_mass_kg: cameraWeight ? Number(cameraWeight)/1000 : null,
    mount_mass_kg: mountWeight ? Number(mountWeight)/1000 : null,
    wrist_mass_kg: weight ? Number(weight)/1000 : null,
  });
  useEffect(() => {
    let active = true;
    setPreview(null);
    if (!camera) return;
    const timer = window.setTimeout(async () => {
      try {
        const result = await client.previewWrist(draft());
        if (active) setPreview(result.wrist);
      } catch { /* Partial numeric input is checked again on apply. */ }
    }, 200);
    return () => { active = false; window.clearTimeout(timer); };
  }, [client, camera, wristMount, xyz, rpy, weight, mountWeight, cameraWeight]);
  const selectMount = (mount: string) => {
    setWristMount(mount);
    setXyz("");
    setRpy("");
    setWeight("");
    setCameraWeight("");
    setMountWeight("");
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
            let applied = "";
            try {
              if (weight && !(Number(weight) >= 2 && Number(weight) <= 2000)) {
                throw new Error("相机与支架总重应至少为 2 g 且不超过 2000 g");
              }
              if (cameraWeight && !(Number(cameraWeight) >= 1 && Number(cameraWeight) <= 1000)) {
                throw new Error("相机实测重量应在 1～1000 g 之间");
              }
              if (mountWeight && !(Number(mountWeight) >= 1 && Number(mountWeight) <= 1000)) {
                throw new Error("支架实测重量应在 1～1000 g 之间");
              }
              if (endEffector === "tactile_gripper_v13" && !(Number(finger) > 0 && Number(finger) <= 300)) {
                throw new Error("单指重量应大于 0 且不超过 300 g");
              }
              const res = await client.assembleUrdf({
                end_effector: endEffector,
                ...draft(),
                v13_finger_mass_kg: endEffector === "tactile_gripper_v13" ? Number(finger) / 1000 : undefined,
                tactile_pads: tactilePads,
              });
              applied = res.assembly_hash;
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
              setMsg(applied
                ? `已应用装配 ${applied}，界面刷新失败。请刷新页面核对。${assemblyError(err)}`
                : `装配未完成。${assemblyError(err)}`);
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
            onChange={e => {
              const next = e.target.value;
              setDriver(next);
              selectMount(mount?.drivers.includes(next) ? wristMount : cameras.find(c => c.driver === next)?.mount ?? "none");
            }}>
            <option value="">不安装腕部相机</option>
            {cameras.map(c => <option key={c.driver} value={c.driver}>{c.label}</option>)}
          </select>
        </div>
        <div className="rb-field" style={{flex: "1 1 220px"}}>
          <label>相机支架</label>
          <select className="rb-select" disabled={!camera} value={wristMount} onChange={(e) => selectMount(e.target.value)}>
            {!camera && <option value="none">无支架</option>}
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

      {camera && mount && <div className="rb-row" style={{gap: 16, flexWrap: "wrap", alignItems: "center"}}>
        <img src={`/wrist/${wristMount}-${camera.driver}.png`} width={184} height={138} style={{borderRadius: 8}}
          alt={`${mount.source} 配 ${camera.label}，V13.1 夹爪示意`} />
        <div style={{fontSize: 12, lineHeight: 1.85}}>
          <strong>{mount.source} · {mount.angle}° · {mount.volume_cm3.toFixed(2)} cm³</strong>
          {preview ? <>
            <div>支架 {(preview.mount_mass_kg*1000).toFixed(2)} g（{preview.mount_source}） · 机身 {(preview.camera_mass_kg*1000).toFixed(2)} g（{preview.camera_source}）</div>
            <div>组合 <b>{(preview.mass_kg*1000).toFixed(2)} g</b> · 质心 XYZ [{preview.com_m.map(x => (1000*x).toFixed(2)).join(", ")}] mm（link6）</div>
          </> : <div>等待有效装配参数</div>}
          <div className="rb-muted">蓝色为支架，示意图使用 V13.1 与预设位姿。实测值留空时采用 1.10 g/cm³ 和机身标称质量，未含额外线缆与紧固件。</div>
        </div>
      </div>}
      <div className="rb-muted" style={{fontSize: 12}}>
        先放下工件、结束任务和录制，确认机械臂已稳定支撑后失能。换装后按提示重新标定。支架采用预设参数，实测值可在下方填写。
      </div>
      <div className="rb-row" style={{gap: 10, flexWrap: "wrap"}}>
        {endEffector === "tactile_gripper_v13" && <div className="rb-field">
          <label>单指含电路，不含滑块（g，初值为估算）</label>
          <input type="number" className="rb-input" min={1} max={300} value={finger} onChange={e => setFinger(e.target.value)} />
        </div>}
        {camera && <>
          <div className="rb-field"><label>支架实测（g）</label>
            <input className="rb-input" type="number" min={1} max={1000} disabled={!!weight} value={mountWeight}
              placeholder={((mountList.find(c => c.component_id === wristMount)?.mass_kg ?? 0)*1000).toFixed(2)}
              onChange={e => setMountWeight(e.target.value)} /></div>
          <div className="rb-field"><label>机身实测（g）</label>
            <input className="rb-input" type="number" min={1} max={1000} disabled={!!weight} value={cameraWeight}
              placeholder={String(camera.mass_g)} onChange={e => setCameraWeight(e.target.value)} /></div>
          <div className="rb-field"><label>或实测总重（g，按比例分摊）</label>
            <input className="rb-input" type="number" min={2} max={2000} value={weight}
              disabled={!!cameraWeight || !!mountWeight} placeholder="选填" onChange={e => setWeight(e.target.value)} /></div>
          <div className="rb-field"><label>支架相对 link6 的 XYZ（mm）</label>
            <input className="rb-input" value={xyz} placeholder={mount?.origin_mm.join(", ")} onChange={e => setXyz(e.target.value)} /></div>
          <div className="rb-field"><label>支架相对 link6 的 RPY（°）</label>
            <input className="rb-input" value={rpy} placeholder="0, 0, -90" onChange={e => setRpy(e.target.value)} /></div>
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
