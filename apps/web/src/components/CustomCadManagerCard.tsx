import { useCallback, useEffect, useState } from "react";
import { CadMountPreview } from "./CadMountPreview";
import { HubActionDialog, CALIB_LABELS_ZH, type HubActionDialogState } from "./HubActionDialog";
import type {
  CustomCadAttachment,
  CustomCadPartItem,
  HardwarePreview,
  ReBotClient,
} from "@rebot/protocol-sdk";

export interface UrdfBuiltSummary {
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
}

interface CustomCadManagerCardProps {
  client: ReBotClient;
  onBuilt: (res: UrdfBuiltSummary) => void;
  onRefreshProfiles: () => Promise<void>;
  refreshKey?: number;
}

function Measurement({ value, change }: { value: number; change: (n: number) => void }) {
  const [text, setText] = useState<string>();
  return <input className="rb-input" type="number" step="any" value={text ?? +value.toFixed(4)}
    onChange={e => { setText(e.target.value); if (Number.isFinite(e.target.valueAsNumber)) change(e.target.valueAsNumber); }}
    onBlur={() => setText(undefined)} onKeyDown={e => { if (e.key === "Enter") e.currentTarget.blur(); }} />;
}

type Attachment = CustomCadAttachment;
type List = Awaited<ReturnType<ReBotClient["getCustomMeshes"]>>;
function initial(p: CustomCadPartItem, list: List): Attachment {
  const att = list.attached.find(a => a.id === p.component_id);
  return {
    id: p.component_id,
    name: p.name,
    parent_link: "link6",
    mount_xyz_m: [0, 0, .05],
    mount_rpy_rad: [0, 0, 0],
    mass_kg: p.mass_kg,
    mesh_path: p.visual_mesh,
    com_m: p.com_m,
    ...att,
  };
}

export function CustomCadManagerCard({ client, onRefreshProfiles, onBuilt, refreshKey }: CustomCadManagerCardProps) {
  const [list, setList] = useState<List>({ ok: true, items: [], attached: [], parent_links: [] });
  const [draft, setDraft] = useState<Attachment>();
  const [history, setHistory] = useState<Attachment[]>([]), [future, setFuture] = useState<Attachment[]>([]);
  const [unit, setUnit] = useState("auto"), [mass, setMass] = useState("50"), [displayName, setDisplayName] = useState("");
  const [status, setStatus] = useState(""), [busy, setBusy] = useState(false);
  const [report, setReport] = useState<HardwarePreview>();
  const [revision, setRevision] = useState(0);
  const [dialog, setDialog] = useState<HubActionDialogState | null>(null);

  const select = (p: CustomCadPartItem | undefined, l: List) => {
    setDraft(p ? initial(p, l) : undefined); setHistory([]); setFuture([]); setReport(undefined);
  };
  const load = useCallback(async (id?: string) => {
    const l = await client.getCustomMeshes();
    setList(l); select(l.items.find(p => p.component_id === id) ?? l.items[0], l); setRevision(v => v + 1);
  }, [client]);
  useEffect(() => { load().catch(e => setStatus(String(e))); }, [load, refreshKey]);

  const part = list.items.find(p => p.component_id === draft?.id);
  const mounted = list.attached.some(a => a.id === draft?.id);
  const update = (d: Attachment) => {
    if (draft) setHistory([...history.slice(-59), draft]);
    setFuture([]); setDraft(d); setReport(undefined);
  };
  async function run(fn: () => Promise<void>) {
    setBusy(true); setStatus("");
    try { await fn(); } catch (e) { setStatus(String(e)); } finally { setBusy(false); }
  }
  const upload = (f?: File) => f && run(async () => {
    if (!(Number(mass) >= 1 && Number(mass) <= 5000)) throw Error("质量应在 1～5000 g 之间");
    const r = await client.importMesh(f, "", Number(mass) / 1000, unit, displayName.trim());
    setDisplayName("");
    await load(r.component_id);
    setStatus("已导入「" + r.name + "」，请核对缩放、尺寸与惯量来源。");
  });
  const payload = (remove = false) => ({ custom_attachments: [...list.attached.filter(a => a.id !== draft?.id), ...(!remove && draft ? [draft] : [])] });
  const apply = (remove = false) => run(async () => {
    const result = await client.assembleUrdf(payload(remove));
    onBuilt(result); await load(draft?.id); await onRefreshProfiles();
    const labels = result.recommended_calibrations.map(k => CALIB_LABELS_ZH[k] ?? k);
    setStatus((remove ? "已卸载" : "已挂载") + " · " + result.assembly_hash + " · " + (result.profile_persisted ? "已保存" : "仅本次运行") + " · 建议核验 " + (labels.join("、") || "无"));
  });

  return <section className="rb-card" id="hub-cad">
    <strong>导入自定义 CAD 部件 · 固定附件</strong>
    <fieldset disabled={busy} style={{ display: "grid", gap: 12, minWidth: 0, padding: 0, border: 0 }}>
      <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
        <b>1　导入文件</b>
        <select aria-label="文件单位" className="rb-select" style={{ width: 110 }} value={unit} onChange={e => setUnit(e.target.value)}>
          {["auto", "mm", "cm", "m"].map(v => <option key={v} value={v}>{v === "auto" ? "自动单位" : v}</option>)}
        </select>
        质量 (g)<input className="rb-input" style={{ width: 90 }} type="number" min={1} max={5000} value={mass} onChange={e => setMass(e.target.value)} />
        <input className="rb-input" style={{ flex: "1 1 160px" }} placeholder="中文部件名称（可选，留空取文件名）" maxLength={80} value={displayName} onChange={e => setDisplayName(e.target.value)} />
      </div>
      <label className="rb-file-dropzone" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); if (!busy) upload(e.dataTransfer.files[0]); }}>
        点击或拖入 STEP、STP、STL、3MF、OBJ、PLY
        <input type="file" hidden accept=".step,.stp,.stl,.3mf,.obj,.ply" onChange={e => { upload(e.target.files?.[0]); e.target.value = ""; }} />
      </label>
      {!!list.items.length && <select className="rb-select" value={draft?.id} onChange={e => select(list.items.find(p => p.component_id === e.target.value), list)}>
        {list.items.map(p => <option value={p.component_id} key={p.component_id}>{p.name} · {p.component_id.slice(-6)} {list.attached.some(a => a.id === p.component_id) ? "已挂载" : ""}</option>)}
      </select>}
      {draft && part && <>
        <b>2　检查模型</b>
        <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center", fontSize: 12 }}>
          <span className="rb-muted">{part.converter_engine} · ×{part.scale_applied} · {part.extents_m.map(v => (v * 1000).toFixed(2)).join(" × ")} mm · 凸包 {part.hull_vertices} 顶点 · 原点沿用 CAD 坐标</span>
          {part.inertia_source === "volume" ? (
            <span className="rb-pill rb-pill-ok" style={{ fontSize: 11 }}>封闭网格 · 体积积分惯量</span>
          ) : (
            <span className="rb-pill rb-pill-warn" style={{ fontSize: 11 }}>非封闭网格 · 惯量为包围盒近似，建议填写实测质量与质心</span>
          )}
        </div>
        <b>3　可视化安装</b>
        <CadMountPreview
          client={client}
          draft={draft}
          update={update}
          parents={list.parent_links}
          revision={revision}
          conflicts={report?.conflict_details}
        />
        <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>父连杆
          <select className="rb-select" style={{ width: 130 }} value={draft.parent_link} onChange={e => update({ ...draft, parent_link: e.target.value })}>
            {list.parent_links.map(l => <option key={l}>{l}</option>)}</select>
          <button type="button" className="rb-mini-btn" disabled={!history.length} onClick={() => { setFuture([draft, ...future]); setDraft(history.at(-1)); setHistory(history.slice(0, -1)); setReport(undefined); }}>撤销</button>
          <button type="button" className="rb-mini-btn" disabled={!future.length} onClick={() => { setHistory([...history, draft]); setDraft(future[0]); setFuture(future.slice(1)); setReport(undefined); }}>重做</button>
          <button type="button" className="rb-mini-btn" onClick={() => update({ ...draft, mount_xyz_m: [0, 0, 0], mount_rpy_rad: [0, 0, 0] })}>对齐原点</button>
          <button type="button" className="rb-mini-btn" onClick={() => update({ ...draft, mount_xyz_m: [0, 0, 0.05], mount_rpy_rad: [0, 0, 0] })}>Z +50 mm</button>
          <button type="button" className="rb-mini-btn" onClick={() => update(initial(part, list))}>复位</button>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3,minmax(0,1fr))", gap: 8 }}>
          {(["mount_xyz_m", "mount_rpy_rad", "com_m"] as const).map((k, index) => {
            const scale = index === 1 ? 180 / Math.PI : 1000;
            return draft[k]?.map((v, i) => <label key={k + i}>{[["X", "Y", "Z"], ["Roll", "Pitch", "Yaw"], ["质心 X", "质心 Y", "质心 Z"]][index][i]} ({index === 1 ? "°" : "mm"})
              <Measurement value={v * scale} change={number => {
                const a = [...draft[k]!]; a[i] = number / scale; update({ ...draft, [k]: a });
              }} /></label>);
          })}
          <label>质量 (g)<Measurement value={draft.mass_kg * 1000} change={number => update({ ...draft, mass_kg: number / 1000 })} /></label>
          <label style={{ gridColumn: "span 2" }}>部件名称
            <div className="rb-row" style={{ gap: 6 }}>
              <input className="rb-input" value={draft.name} maxLength={80} onChange={e => update({ ...draft, name: e.target.value })} />
              <button type="button" className="rb-mini-btn" disabled={!draft.name.trim() || draft.name.trim() === part.name}
                onClick={() => run(async () => {
                  const res = await client.renameCustomMesh(draft.id, draft.name.trim());
                  setList(prev => ({ ...prev, items: prev.items.map(it => it.component_id === res.component_id ? { ...it, name: res.name } : it) }));
                  setStatus("已更新部件名称为「" + res.name + "」");
                })}>保存名称</button>
            </div>
          </label>
        </div>
        <b>4　校验并应用</b>
        <div className="rb-muted">检查 5 组代表性姿态（零位/HOME/屈肘/俯腕/侧伸）× 3 种夹爪开度（0/25/50 mm）。静态检查无法覆盖完整运动轨迹。</div>
        {report && <div className={report.ok ? "rb-text-ok" : "rb-text-danger"} style={{ fontSize: 12, lineHeight: 1.7 }}>
          {report.ok
            ? "一致性校验通过 · 负载 " + (report.mass_kg * 1000).toFixed(2) + " g · 建议核验 " + ((report.recommended_calibrations_labels ?? report.recommended_calibrations.map(k => CALIB_LABELS_ZH[k] ?? k)).join("、") || "无")
            : <><strong>检测到干涉冲突（已在 3D 视口标红）：</strong>{report.conflicts.map((c, idx) => <div key={idx}>• {c}</div>)}</>}
        </div>}
        <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="rb-btn" onClick={() => run(async () => setReport(await client.previewHardware(payload())))}>检查干涉</button>
          <button type="button" className="rb-btn rb-btn-primary" disabled={!report?.ok} onClick={() => apply()}>{mounted ? "更新挂载" : "挂载并应用"}</button>
          {mounted
            ? <button type="button" className="rb-btn" onClick={() => apply(true)}>卸载</button>
            : <button type="button" className="rb-btn" onClick={() => setDialog({
              mode: "confirm",
              tone: "danger",
              title: "删除自定义 CAD 部件",
              description: `确认永久删除部件「${draft.name}」？若仍被任何个人档案引用，服务端会阻止删除。`,
              confirmLabel: "删除部件",
              onCancel: () => setDialog(null),
              onConfirm: () => {
                setDialog(null);
                void run(async () => { await client.deleteCustomMesh(draft.id); await load(); });
              },
            })}>删除</button>}
        </div>
      </>}
    </fieldset>
    <div role="status" style={{ overflowWrap: "anywhere" }}>{busy ? "正在处理…" : status}</div>
    <HubActionDialog dialog={dialog} />
  </section>;
}
