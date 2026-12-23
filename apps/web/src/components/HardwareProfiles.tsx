import { useState } from "react";
import type { ReBotClient } from "@rebot/protocol-sdk";
import { HubActionDialog, type HubActionDialogState } from "./HubActionDialog";

type Profiles = Awaited<ReturnType<ReBotClient["getProfiles"]>>["profiles"];
export function HardwareProfiles({client, profiles, refresh, onSwitch}: {
  client: ReBotClient; profiles: Profiles; refresh:()=>Promise<void>; onSwitch:(id:string)=>Promise<void>;
}) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [dialog, setDialog] = useState<HubActionDialogState | null>(null);

  async function commit(action: Parameters<ReBotClient["manageProfile"]>[0], name: string, profileId?: string) {
    setError("");
    setBusy(true);
    try {
      await client.manageProfile(action, name, profileId);
      await refresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  function act(action: Parameters<ReBotClient["manageProfile"]>[0] | "switch", p?: Profiles[number]) {
    setError("");
    if (action === "switch") {
      if (p) {
        setBusy(true);
        void onSwitch(p.profile_id).catch((e) => setError(String(e))).finally(() => setBusy(false));
      }
      return;
    }
    if (action === "delete" && p) {
      setDialog({
        mode: "confirm",
        tone: "danger",
        title: "删除个人硬件档案",
        description: `确认永久删除档案「${p.description || p.profile_id}」？此操作不会删除已引用的全局 CAD 资产。`,
        confirmLabel: "删除档案",
        onCancel: () => setDialog(null),
        onConfirm: () => {
          setDialog(null);
          void commit("delete", p.description, p.profile_id);
        },
      });
      return;
    }
    if (action === "save" && p) {
      setDialog({
        mode: "confirm",
        tone: "warning",
        title: "覆盖保存个人档案",
        description: `将当前已应用的装配状态覆盖保存到「${p.description || p.profile_id}」？`,
        confirmLabel: "覆盖保存",
        onCancel: () => setDialog(null),
        onConfirm: () => {
          setDialog(null);
          void commit("save", p.description, p.profile_id);
        },
      });
      return;
    }
    const initial = action === "copy" ? `${p?.description || p?.profile_id || ""} 副本` : p?.description || "";
    const title = action === "create" ? "当前配置另存为个人档案" : action === "copy" ? "复制硬件档案" : "重命名硬件档案";
    setDialog({
      mode: "prompt",
      title,
      description: action === "create" ? "保存当前已应用的夹爪、相机、支架、质量与自定义附件。" : undefined,
      placeholder: "输入 1～80 字的中文或英文档案名称",
      initialValue: initial,
      confirmLabel: action === "rename" ? "保存名称" : "保存档案",
      onCancel: () => setDialog(null),
      onConfirm: (name) => {
        setDialog(null);
        void commit(action, name, p?.profile_id);
      },
    });
  }

  return <section className="rb-card" id="hub-profiles">
    <div className="rb-card-head"><strong>我的硬件档案</strong>
      <button className="rb-btn" disabled={busy} onClick={()=>act("create")}>当前配置另存为</button></div>
    {error && <div className="rb-text-danger">{error}</div>}
    {profiles.map(p=><div className="rb-row" style={{flexWrap:"wrap", gap:6}} key={p.profile_id}>
      <div style={{flex:"1 1 220px"}} title={p.profile_id}>{p.description || p.profile_id}
        <div className="rb-muted">{p.kind==="preset"?"内置只读":p.kind==="user"?"个人档案":"工作站"} · {p.assembly.tactile_pads==="none"?"无触觉":"双侧 SEN0705"} · {p.wrist?.camera || "无相机"} · {p.wrist?.mount || "无支架"} · 附件 {p.assembly.custom_attachments?.length || 0}</div>
      </div>
      {p.active?<span className="rb-pill rb-pill-ok">已应用</span>:<button className="rb-mini-btn" disabled={busy} onClick={()=>act("switch",p)}>对比并切换</button>}
      <button className="rb-mini-btn" disabled={busy} onClick={()=>act("copy",p)}>复制</button>
      {p.kind==="user" && <>
        <button className="rb-mini-btn" disabled={busy} onClick={()=>act("rename",p)}>重命名</button>
        <button className="rb-mini-btn" disabled={busy} onClick={()=>act("save",p)}>保存当前</button>
        <button className="rb-mini-btn" disabled={busy || p.active} onClick={()=>act("delete",p)}>删除</button>
      </>}
    </div>)}
    <HubActionDialog dialog={dialog} />
  </section>
}
