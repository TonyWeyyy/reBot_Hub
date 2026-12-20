import React, { useCallback, useEffect, useRef, useState } from "react";
import { CheckCircle2, Layers, Link2, RefreshCw, Trash2, Unlink, Upload } from "lucide-react";
import type {
  CustomCadAttachment,
  CustomCadPartItem,
  MeshImportResult,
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

interface MountDraft {
  parent_link: string;
  x: string;
  y: string;
  z: string;
  r: string;
  p: string;
  yaw: string;
  mass_kg: string;
}

const DEFAULT_PARENT_LINKS = ["link6", "gripper_end", "link5", "link4", "link3", "link2", "link1", "base_link"];

function draftFromAttachment(att: CustomCadAttachment | undefined, fallbackMass: number): MountDraft {
  if (!att) {
    return {
      parent_link: "link6",
      x: "0",
      y: "0",
      z: "0.05",
      r: "0",
      p: "0",
      yaw: "0",
      mass_kg: String(fallbackMass || 0.05),
    };
  }
  return {
    parent_link: att.parent_link || "link6",
    x: String(att.mount_xyz_m?.[0] ?? 0),
    y: String(att.mount_xyz_m?.[1] ?? 0),
    z: String(att.mount_xyz_m?.[2] ?? 0.05),
    r: String(att.mount_rpy_rad?.[0] ?? 0),
    p: String(att.mount_rpy_rad?.[1] ?? 0),
    yaw: String(att.mount_rpy_rad?.[2] ?? 0),
    mass_kg: String(att.mass_kg ?? fallbackMass ?? 0.05),
  };
}

export const CustomCadManagerCard: React.FC<CustomCadManagerCardProps> = ({
  client,
  onBuilt,
  onRefreshProfiles,
  refreshKey = 0,
}) => {
  const [parts, setParts] = useState<CustomCadPartItem[]>([]);
  const [attached, setAttached] = useState<CustomCadAttachment[]>([]);
  const [parentLinks, setParentLinks] = useState<string[]>(DEFAULT_PARENT_LINKS);
  const [drafts, setDrafts] = useState<Record<string, MountDraft>>({});
  const [meshMassKg, setMeshMassKg] = useState("0.05");
  const [meshUploading, setMeshUploading] = useState(false);
  const [meshSelectedName, setMeshSelectedName] = useState("");
  const [meshDragOver, setMeshDragOver] = useState(false);
  const [lastImport, setLastImport] = useState<MeshImportResult | null>(null);
  const [busyCid, setBusyCid] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState("");
  const [errMsg, setErrMsg] = useState("");
  const cadInputRef = useRef<HTMLInputElement | null>(null);

  const loadList = useCallback(async () => {
    try {
      const res = await client.getCustomMeshes();
      setParts(res.items || []);
      setAttached(res.attached || []);
      if (res.parent_links?.length) setParentLinks(res.parent_links);
      setDrafts((prev) => {
        const next: Record<string, MountDraft> = { ...prev };
        for (const item of res.items || []) {
          const att = (res.attached || []).find((a) => a.id === item.component_id);
          if (!next[item.component_id] || att) {
            next[item.component_id] = draftFromAttachment(att, item.mass_kg);
          }
        }
        return next;
      });
    } catch {
      /* gateway warming up */
    }
  }, [client]);

  useEffect(() => {
    void loadList();
  }, [loadList, refreshKey]);

  const handleImportCadFile = async (f: File) => {
    setMeshSelectedName(f.name);
    setMeshUploading(true);
    setErrMsg("");
    setStatusMsg("");
    try {
      const mass = Math.max(0.001, Number.parseFloat(meshMassKg) || 0.05);
      const cid = f.name.replace(/\.[^.]+$/, "");
      const res = await client.importMesh(f, cid, mass);
      setLastImport(res);
      setStatusMsg(
        `已导入 ${res.component_id} (${res.source_format || ""} · 引擎 ${res.converter_engine || "trimesh"} · 尺寸 ${(
          res.extents_m || [0, 0, 0]
        )
          .map((v) => `${(v * 1000).toFixed(1)}mm`)
          .join("×")} · 凸包 ${res.hull_vertices} 顶点)，可在下方直接挂载到 URDF 装配体。`
      );
      await loadList();
    } catch (err) {
      setErrMsg(`导入失败: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setMeshUploading(false);
    }
  };

  const updateDraft = (cid: string, patch: Partial<MountDraft>, fallbackMass: number) => {
    setDrafts((prev) => ({
      ...prev,
      [cid]: {
        ...(prev[cid] ?? draftFromAttachment(undefined, fallbackMass)),
        ...patch,
      },
    }));
  };

  const applyCustomAttachments = async (nextAttachments: CustomCadAttachment[], label: string, cid: string) => {
    setBusyCid(cid);
    setErrMsg("");
    setStatusMsg("");
    try {
      const res = await client.assembleUrdf({ custom_attachments: nextAttachments });
      onBuilt({
        ok: res.ok,
        assembly_hash: res.assembly_hash,
        urdf_path: res.urdf_path,
        mjcf_path: res.mjcf_path,
        parity: res.parity,
        recommended_calibrations: res.recommended_calibrations,
      });
      await onRefreshProfiles();
      await loadList();
      setStatusMsg(
        `${label}完成 · 装配版本 ${res.assembly_hash} · Parity=${res.parity.passed ? "PASS" : "FAIL"} · 建议重标: ${
          res.recommended_calibrations.join(", ") || "无"
        }`
      );
    } catch (err) {
      setErrMsg(`${label}失败: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyCid(null);
    }
  };

  const handleMountPart = async (part: CustomCadPartItem) => {
    const d = drafts[part.component_id] ?? draftFromAttachment(undefined, part.mass_kg);
    const num = (s: string, def = 0) => {
      const v = Number.parseFloat(s);
      return Number.isFinite(v) ? v : def;
    };
    const nextEntry: CustomCadAttachment = {
      id: part.component_id,
      name: part.name || part.component_id,
      parent_link: d.parent_link || "link6",
      mount_xyz_m: [num(d.x, 0), num(d.y, 0), num(d.z, 0.05)],
      mount_rpy_rad: [num(d.r, 0), num(d.p, 0), num(d.yaw, 0)],
      mass_kg: Math.max(0.001, Math.min(5.0, num(d.mass_kg, part.mass_kg || 0.05))),
      mesh_path: part.visual_mesh,
    };
    const others = attached.filter((a) => a.id !== part.component_id);
    await applyCustomAttachments([...others, nextEntry], `挂载 ${part.component_id}`, part.component_id);
  };

  const handleUnmountPart = async (cid: string) => {
    const next = attached.filter((a) => a.id !== cid);
    await applyCustomAttachments(next, `卸载 ${cid}`, cid);
  };

  const handleDeletePart = async (cid: string) => {
    setBusyCid(cid);
    setErrMsg("");
    setStatusMsg("");
    try {
      await client.deleteCustomMesh(cid, false);
      setStatusMsg(`已删除自定义部件 ${cid}`);
      await loadList();
    } catch (err) {
      setErrMsg(`删除失败: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBusyCid(null);
    }
  };

  return (
    <div className="rb-card">
      <div className="rb-card-head" style={{ flexWrap: "wrap" }}>
        <span className="rb-card-title">
          <Upload size={14} className="rb-text-cyan" />
          导入自定义 CAD 部件 (.stl / .3mf / .obj / .ply / .step / .stp 自动毫米转米制 + 凸包碰撞 + 惯量估算)
        </span>
        <label
          className="rb-row"
          style={{ gap: 6, fontSize: 11.5, color: "var(--muted)" }}
          data-rb-tip="自定义部件质量 · 用于 Pinocchio 末端惯量与重力前馈估算（单位 kg）"
        >
          <span>质量 (kg)</span>
          <input
            type="number"
            step="0.01"
            min="0.005"
            max="5.0"
            value={meshMassKg}
            onChange={(e) => setMeshMassKg(e.target.value)}
            className="rb-input rb-mono"
            style={{ width: 72, padding: "3px 7px", fontSize: 11.5 }}
          />
        </label>
      </div>

      <input
        ref={cadInputRef}
        type="file"
        accept=".stl,.3mf,.obj,.ply,.step,.stp"
        className="rb-sr-file"
        onChange={async (e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (!f) return;
          await handleImportCadFile(f);
        }}
      />
      <div
        className={`rb-file-dropzone ${meshDragOver ? "is-drag" : ""} ${meshUploading ? "is-busy" : ""}`}
        role="button"
        tabIndex={0}
        data-rb-tip="选择或拖拽 CAD 网格或实体文件 · 支持 .stl / .3mf / .obj / .ply / .step / .stp，自动转换单位并生成碰撞凸包"
        onClick={() => !meshUploading && cadInputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !meshUploading) {
            e.preventDefault();
            cadInputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setMeshDragOver(true);
        }}
        onDragLeave={() => setMeshDragOver(false)}
        onDrop={async (e) => {
          e.preventDefault();
          setMeshDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f && !meshUploading) await handleImportCadFile(f);
        }}
      >
        <div className="rb-file-drop-left">
          <span className="rb-file-drop-icon">
            <Upload size={15} />
          </span>
          <div className="rb-file-drop-meta">
            <div className="rb-file-drop-title">
              {meshUploading
                ? `正在解析并导入 ${meshSelectedName}…`
                : meshSelectedName
                  ? `最近选择：${meshSelectedName}`
                  : "点击选择 CAD 文件，或将 .stl / .3mf / .obj / .step / .stp 拖拽至此"}
            </div>
            <div className="rb-file-drop-sub">
              支持 STEP 实体（cascadio / FreeCAD OpenCASCADE 双引擎自动合并）· 毫米→米归一化 + 凸包碰撞体 + 转动惯量估算
            </div>
          </div>
        </div>
        <span className="rb-btn rb-file-drop-cta">
          <Upload size={12} />
          {meshUploading ? "处理中…" : meshSelectedName ? "继续导入" : "选择文件"}
        </span>
      </div>

      {lastImport && (
        <div className="rb-row rb-mono" style={{ gap: 6, flexWrap: "wrap", fontSize: 11 }}>
          <span className="rb-pill rb-pill-ok">
            <CheckCircle2 size={10} />
            {lastImport.component_id}
          </span>
          <span className="rb-pill">格式: {lastImport.source_format || "-"}</span>
          <span className="rb-pill">引擎: {lastImport.converter_engine || "trimesh"}</span>
          <span className="rb-pill">缩放: ×{lastImport.scale_applied}</span>
          <span className="rb-pill">
            尺寸: {(lastImport.extents_m || [0, 0, 0]).map((v) => `${(v * 1000).toFixed(1)}`).join("×")} mm
          </span>
        </div>
      )}

      {errMsg && (
        <div className="rb-run-log rb-mono rb-text-danger" style={{ maxHeight: "none" }}>
          {errMsg}
        </div>
      )}
      {statusMsg && (
        <div className="rb-run-log rb-mono" style={{ maxHeight: "none" }}>
          {statusMsg}
        </div>
      )}

      {/* Imported custom parts list + one-click URDF mount */}
      <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 4 }}>
        <div className="rb-row" style={{ justifyContent: "space-between", alignItems: "center" }}>
          <span className="rb-card-title" style={{ fontSize: 12 }}>
            <Layers size={13} className="rb-text-accent" />
            已导入自定义部件列表（支持一键挂载到 URDF 装配体）
            <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
              {parts.length} 个部件 · 已挂载 {attached.length} 个
            </span>
          </span>
          <button
            type="button"
            className="rb-mini-btn"
            onClick={() => void loadList()}
            title="刷新自定义部件列表"
          >
            <RefreshCw size={10} />
            刷新
          </button>
        </div>

        {parts.length === 0 ? (
          <div className="rb-muted" style={{ fontSize: 11.5 }}>
            暂无已导入的自定义部件。上传 .step / .stp / .stl / .3mf / .obj 后，可在此配置挂载父连杆与偏移并一键编译到 URDF/MJCF。
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {parts.map((part) => {
              const att = attached.find((a) => a.id === part.component_id);
              const isMounted = Boolean(att);
              const isBusy = busyCid === part.component_id;
              const d = drafts[part.component_id] ?? draftFromAttachment(att, part.mass_kg);
              const dimsMm = (part.extents_m || [0, 0, 0]).map((v) => (v * 1000).toFixed(1)).join("×");

              return (
                <div
                  key={part.component_id}
                  className="rb-cam-preview-box"
                  style={{ gap: 8, padding: "9px 11px" }}
                >
                  <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
                    <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                      <strong className="rb-mono" style={{ fontSize: 12 }}>
                        {part.component_id}
                      </strong>
                      <span className={`rb-pill rb-mono ${isMounted ? "rb-pill-ok" : ""}`} style={{ fontSize: 10 }}>
                        {isMounted ? `已挂载 · ${att?.parent_link}` : "未挂载"}
                      </span>
                      <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
                        {part.source_format || ".stl"} · {dimsMm} mm
                      </span>
                    </div>
                    <div className="rb-row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="rb-btn rb-btn-primary"
                        style={{ padding: "3px 10px", fontSize: 11.5 }}
                        disabled={isBusy || meshUploading}
                        onClick={() => void handleMountPart(part)}
                      >
                        <Link2 size={12} />
                        {isBusy ? "编译中..." : isMounted ? "更新挂载 & 重编译" : "一键挂载并热编译"}
                      </button>
                      {isMounted ? (
                        <button
                          type="button"
                          className="rb-mini-btn"
                          disabled={isBusy || meshUploading}
                          onClick={() => void handleUnmountPart(part.component_id)}
                          title="从当前 URDF 装配体卸载该部件"
                        >
                          <Unlink size={11} />
                          卸载
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="rb-mini-btn"
                          disabled={isBusy || meshUploading}
                          onClick={() => void handleDeletePart(part.component_id)}
                          title="删除已导入的自定义部件文件"
                        >
                          <Trash2 size={11} />
                          删除
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "flex-end" }}>
                    <div className="rb-field" style={{ flex: "1 1 110px", minWidth: 105 }}>
                      <label style={{ fontSize: 10.5 }}>父连杆 (Parent)</label>
                      <select
                        className="rb-select rb-mono"
                        style={{ padding: "3px 6px", fontSize: 11 }}
                        value={d.parent_link}
                        onChange={(e) => updateDraft(part.component_id, { parent_link: e.target.value }, part.mass_kg)}
                      >
                        {parentLinks.map((lnk) => (
                          <option key={lnk} value={lnk}>
                            {lnk}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="rb-field" style={{ flex: "0 1 74px" }}>
                      <label style={{ fontSize: 10.5 }}>X (m)</label>
                      <input
                        type="number"
                        step="0.005"
                        className="rb-input rb-mono"
                        style={{ padding: "3px 6px", fontSize: 11 }}
                        value={d.x}
                        onChange={(e) => updateDraft(part.component_id, { x: e.target.value }, part.mass_kg)}
                      />
                    </div>
                    <div className="rb-field" style={{ flex: "0 1 74px" }}>
                      <label style={{ fontSize: 10.5 }}>Y (m)</label>
                      <input
                        type="number"
                        step="0.005"
                        className="rb-input rb-mono"
                        style={{ padding: "3px 6px", fontSize: 11 }}
                        value={d.y}
                        onChange={(e) => updateDraft(part.component_id, { y: e.target.value }, part.mass_kg)}
                      />
                    </div>
                    <div className="rb-field" style={{ flex: "0 1 74px" }}>
                      <label style={{ fontSize: 10.5 }}>Z (m)</label>
                      <input
                        type="number"
                        step="0.005"
                        className="rb-input rb-mono"
                        style={{ padding: "3px 6px", fontSize: 11 }}
                        value={d.z}
                        onChange={(e) => updateDraft(part.component_id, { z: e.target.value }, part.mass_kg)}
                      />
                    </div>
                    <div className="rb-field" style={{ flex: "0 1 68px" }}>
                      <label style={{ fontSize: 10.5 }}>R (rad)</label>
                      <input
                        type="number"
                        step="0.1"
                        className="rb-input rb-mono"
                        style={{ padding: "3px 6px", fontSize: 11 }}
                        value={d.r}
                        onChange={(e) => updateDraft(part.component_id, { r: e.target.value }, part.mass_kg)}
                      />
                    </div>
                    <div className="rb-field" style={{ flex: "0 1 68px" }}>
                      <label style={{ fontSize: 10.5 }}>P (rad)</label>
                      <input
                        type="number"
                        step="0.1"
                        className="rb-input rb-mono"
                        style={{ padding: "3px 6px", fontSize: 11 }}
                        value={d.p}
                        onChange={(e) => updateDraft(part.component_id, { p: e.target.value }, part.mass_kg)}
                      />
                    </div>
                    <div className="rb-field" style={{ flex: "0 1 68px" }}>
                      <label style={{ fontSize: 10.5 }}>Yaw (rad)</label>
                      <input
                        type="number"
                        step="0.1"
                        className="rb-input rb-mono"
                        style={{ padding: "3px 6px", fontSize: 11 }}
                        value={d.yaw}
                        onChange={(e) => updateDraft(part.component_id, { yaw: e.target.value }, part.mass_kg)}
                      />
                    </div>
                    <div className="rb-field" style={{ flex: "0 1 76px" }}>
                      <label style={{ fontSize: 10.5 }}>质量 (kg)</label>
                      <input
                        type="number"
                        step="0.01"
                        min="0.001"
                        max="5.0"
                        className="rb-input rb-mono"
                        style={{ padding: "3px 6px", fontSize: 11 }}
                        value={d.mass_kg}
                        onChange={(e) => updateDraft(part.component_id, { mass_kg: e.target.value }, part.mass_kg)}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
