import React, {useEffect, useRef, useState} from "react";
import type {DigitalTwinTeleopV15Status, HubStateSnapshot, ReBotClient} from "@rebot/protocol-sdk";

type Edit = Parameters<ReBotClient["sendTwinTeleopCommand"]>[0];

export function TwinOperatorPanel({client, twin, safety, allowMotion, onSave, onTwinState}: {
  client: ReBotClient; twin: DigitalTwinTeleopV15Status; safety: HubStateSnapshot["safety"];
  allowMotion: boolean; onSave?: (q: number[]) => void; onTwinState?: (state: DigitalTwinTeleopV15Status) => void;
}) {
  const [live, setLive] = useState(false);
  const [error, setError] = useState("");
  const [inFlight, setInFlight] = useState(0);
  const [, setOwnerTick] = useState(0);
  const pending = inFlight > 0;
  const held = useRef(false);
  const timer = useRef<number | undefined>(undefined);
  const generation = useRef(0);
  const previewTimer = useRef<number | undefined>(undefined);
  const pendingPreviewPayload = useRef<Edit | null>(null);
  const syncedEver = useRef(false);
  const canRun = allowMotion && client.twinOwner && twin.operator_synced && safety?.motors_enabled &&
    !safety.gravity_stale && safety.can_feedback_fresh && !safety.estop_latched && !safety.m6_fault_latched &&
    !safety.can_error && !safety.bus_released && twin.mode !== "MONITOR";
  const [draft, setDraft] = useState(twin);
  const editing = useRef(false);
  const lastSyncKey = useRef("");
  useEffect(() => {
    const syncKey = `${twin.mode}:${twin.cmd_seq}:${twin.operator_synced}:${twin.armed}`;
    if (!editing.current && syncKey !== lastSyncKey.current) {
      lastSyncKey.current = syncKey;
      setDraft(twin);
    }
  }, [twin]);
  useEffect(() => client.onTwinOwnerChange(() => setOwnerTick((t) => t + 1)), [client]);
  useEffect(() => {
    if (client.twinOwner && twin.operator_synced) syncedEver.current = true;
    else if (syncedEver.current && !twin.operator_synced && client.twinOwner) {
      syncedEver.current = false;
      client.clearTwinSession();
    }
  }, [client, twin.operator_synced]);
  const report = (e: unknown) => setError(e instanceof Error ? e.message : String(e));
  function release(overrideError?: unknown) {
    if (overrideError !== undefined) report(overrideError);
    if (!held.current) return;
    held.current = false;
    ++generation.current;
    window.clearInterval(timer.current);
    timer.current = undefined;
    void client.twinOperator("release").catch((err) => {
      if (overrideError === undefined) report(err);
    });
  }
  function press() {
    if (held.current || !canRun || pending || (!live && !twin.preview_valid) || !document.hasFocus()) return;
    setError("");
    held.current = true;
    const id = ++generation.current;
    const fail = (e: unknown) => {
      if (id !== generation.current) return;
      release(e);
    };
    void client.twinOperator("start", {}, live).then((res) => {
      if (res.twin_teleop && onTwinState) onTwinState(res.twin_teleop);
      if (id !== generation.current) return;
      timer.current = window.setInterval(() => {
        if (!document.hasFocus() || document.hidden) return release();
        void client.twinOperator("pulse").catch(fail);
      }, 50);
    }).catch(fail);
  }
  const startRef = useRef(press);
  startRef.current = press;
  const releaseRef = useRef(release);
  releaseRef.current = release;
  useEffect(() => client.onTwinForceRelease((err) => releaseRef.current(err)), [client]);
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code === "Escape") {
        releaseRef.current();
        return;
      }
      if (e.code === "ShiftLeft" && live && !e.repeat && !e.ctrlKey && !e.altKey &&
          !(e.target instanceof HTMLTextAreaElement) &&
          !(e.target instanceof HTMLInputElement && e.target.type !== "range")) startRef.current();
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "ShiftLeft" || e.code === "Escape") releaseRef.current();
    };
    const end = () => { editing.current = false; releaseRef.current(); };
    const onPageHide = () => {
      editing.current = false;
      releaseRef.current();
      if (client.twinOwner) void client.twinOperator("leave").catch(() => undefined);
    };
    window.addEventListener("keydown", down, true);
    window.addEventListener("keyup", up);
    const events = ["blur", "pointerup", "pointercancel"] as const;
    events.forEach(name => window.addEventListener(name, end));
    window.addEventListener("pagehide", onPageHide);
    document.addEventListener("visibilitychange", end);
    return () => {
      end();
      window.clearTimeout(previewTimer.current);
      window.removeEventListener("keydown", down, true);
      window.removeEventListener("keyup", up);
      events.forEach(name => window.removeEventListener(name, end));
      window.removeEventListener("pagehide", onPageHide);
      document.removeEventListener("visibilitychange", end);
    };
  }, [client, live]);
  useEffect(() => () => {
    if (client.twinOwner && twin.active) void client.twinOperator("leave").catch(() => undefined);
  }, [client]);
  useEffect(() => { if (!canRun) release(); }, [canRun]);
  async function act(action: "sync" | "home" | "preview" | "leave", payload: Edit = {}) {
    if (action !== "preview") release();
    if (action === "sync") syncedEver.current = false;
    setError("");
    setInFlight((c) => c + 1);
    try {
      const res = await client.twinOperator(action, payload);
      if (res.twin_teleop && onTwinState) onTwinState(res.twin_teleop);
    } catch (e) {
      if (action !== "leave") release(e);
      else report(e);
    } finally {
      setInFlight((c) => Math.max(0, c - 1));
    }
  }
  function schedulePreview(payload: Edit) {
    pendingPreviewPayload.current = payload;
    if (previewTimer.current !== undefined) return;
    previewTimer.current = window.setTimeout(() => {
      previewTimer.current = undefined;
      const p = pendingPreviewPayload.current;
      pendingPreviewPayload.current = null;
      if (p) void act("preview", p);
    }, 35);
  }
  const DEFAULT_LIMITS: [number, number][] = [[-2.9, 2.9], [0, 3.1], [0, 3.1], [-1.7, 1.7], [-1.7, 1.7], [-3.1, 3.1]];
  const slider = (label: string, value: number, min: number, max: number, step: number,
                  change: (v: number) => Edit, throttled = false) =>
    <label key={label} style={{display:"grid",gridTemplateColumns:"78px 1fr 64px",gap:6,alignItems:"center"}}>
      {label}<input type="range" min={min} max={max} value={value} step={step}
        onPointerDown={() => {editing.current=true;}}
        onChange={e => {
          const p = change(+e.target.value);
          if (throttled) schedulePreview(p);
          else void act("preview", p);
        }}/>
      <span className="rb-mono">{value.toFixed(step < 1 ? 1 : 0)}</span>
    </label>;
  const clampIkXyz = (xyz: [number, number, number]): [number, number, number] => {
    const r = Math.hypot(xyz[0], xyz[1]);
    if (r > 0.415) {
      const s = 0.415 / r;
      return [xyz[0] * s, xyz[1] * s, xyz[2]];
    }
    return xyz;
  };
  return <section className="rb-card rb-stack" style={{padding:12,gap:10}}>
    <div className="rb-row" style={{flexWrap:"wrap",gap:8}}>
      <strong>V15 · 真机遥控</strong>
      <span className={twin.armed ? "rb-pill rb-pill-danger":"rb-pill"}>
        {twin.armed ? "正在执行" : client.twinOwner && twin.operator_synced ? "已同步 · 待命" : "等待同步"}
      </span>
      <span>目标角差 {twin.align_err_deg.toFixed(1)}°</span>
      <span>{safety?.can_feedback_fresh ? "七轴反馈正常" : "等待 CAN 反馈"}</span>
      <button className="rb-btn rb-btn-danger" onClick={() => {
        release(); void client.robotCommand("estop").catch(report);
      }}>紧急停止</button>
    </div>
    <div className="rb-row" style={{flexWrap:"wrap",gap:6}}>
      <button className="rb-btn" disabled={pending || twin.armed} onClick={() => void act("sync")}>同步真机</button>
      {[false,true].map(v => <button key={String(v)} disabled={twin.armed}
        className={live===v?"rb-btn rb-btn-primary":"rb-btn"} onClick={()=>{release();setLive(v);}}>
        {v?"实时跟随":"预演执行"}</button>)}
      <button className="rb-btn" disabled={!client.twinOwner || !twin.operator_synced || twin.armed || live} onClick={()=>void act("home")}>预演 Home</button>
      <button className="rb-btn" disabled={!client.twinOwner || !twin.operator_synced || twin.armed || live} onClick={()=>void act("preview")}>重新检查路径</button>
      <button className="rb-btn" disabled={!client.twinOwner} onClick={()=>void act("leave")}>解除联动</button>
      <button className="rb-btn" onClick={()=>{release();void client.closeTwinTeleopV15().catch(report);}}>退出控制</button>
    </div>
    <div>{!allowMotion ? "当前为预演模式。真机执行需切换至真机单步或自动模式。" :
      safety?.estop_latched || safety?.m6_fault_latched ? "安全故障已锁存，请先核查现场并手动解除。" :
      safety?.bus_released || safety?.can_error || !safety?.can_feedback_fresh ? "CAN 反馈异常或总线维护中，当前为监视模式。" :
      twin.mode === "MONITOR" ? "当前为监视模式，请检查反馈后重新同步。" :
      safety?.gravity_stale ? "当前装配重力参数待验证，仅允许虚拟预演。" :
      !safety?.motors_enabled ? "请先手动使能并确认现场安全。" :
      live ? "先同步，按住左 Shift 拖动目标。松开鼠标或按键后停止。" :
      "先同步并调整蓝色虚影，检查路径后按住执行，松开保位。"}</div>
    <button className="rb-btn rb-btn-primary" style={{minHeight:44,touchAction:"none",userSelect:"none"}}
      disabled={!canRun || (!live && !twin.preview_valid)}
      onPointerDown={e => {if (e.button===0) {e.currentTarget.setPointerCapture(e.pointerId);press();}}}
      onPointerUp={() => release()} onPointerCancel={() => release()} onLostPointerCapture={() => release()}
      onContextMenu={e=>e.preventDefault()}>
      {twin.armed ? "松开即停止" : live ? "按住跟随 · 左 Shift" : "按住执行"}
    </button>
    <div role="status" className={error || twin.last_error ? "rb-text-danger":"rb-muted"}>
      {error || twin.last_error || (twin.preview_valid ? "路径预检通过" : twin.arm_reason)}
    </div>
    <fieldset disabled={!client.twinOwner || !twin.operator_synced || twin.mode === "MONITOR" || Boolean(safety?.estop_latched || safety?.m6_fault_latched || safety?.can_error || safety?.bus_released || !safety?.can_feedback_fresh) || (twin.armed && !live)}
      style={{border:0,padding:0,margin:0,minWidth:0}}>
      <div className="rb-row" style={{gap:6,flexWrap:"wrap"}}>
        {(["JOINT","IK_3D","TCP_PIVOT"] as const).map((mode,i)=>
          <button key={mode} className={mode===twin.mode?"rb-btn rb-btn-primary":"rb-btn"} disabled={twin.armed}
            onClick={()=>void act("preview",{mode})}>{["关节","XYZ 平移","定点旋转"][i]}</button>)}
        {onSave && <button disabled={!twin.preview_valid || twin.armed} className="rb-btn"
          onClick={()=>onSave(twin.q_des_rad)}>存为抓取观测位姿</button>}
      </div>
      {slider("速度 °/s",draft.max_speed_deg_s,5,60,1,v=>{
        setDraft({...draft,max_speed_deg_s:v});return {max_speed_deg_s:v};
      }, true)}
      {twin.mode==="JOINT" && draft.q_des_rad.map((q,i)=>{
        const [lo,hi]=twin.joint_limits?.[i] ?? DEFAULT_LIMITS[i] ?? [-3.1, 3.1];
        return slider("J"+(i+1)+" °",q*180/Math.PI,lo*180/Math.PI,hi*180/Math.PI,.1,v=>{
          const next=[...draft.q_des_rad];next[i]=v*Math.PI/180;
          setDraft({...draft,q_des_rad:next});return {q_des_rad:next};
        }, true);
      })}
      {twin.mode==="IK_3D" && draft.ik_target_xyz.map((x,i)=>
        slider("XYZ"[i]+" mm",x*1000,[80,-380,50][i],[415,380,620][i],1,v=>{
          const raw:[number,number,number]=[...draft.ik_target_xyz];raw[i]=v/1000;
          const xyz = clampIkXyz(raw);
          setDraft({...draft,ik_target_xyz:xyz});return {ik_target_xyz:xyz};
        }, true))}
      {twin.mode==="TCP_PIVOT" && draft.pivot_rpy_deg?.map((x,i)=>
        slider(["滚转 °","俯仰 °","偏航 °"][i],x,i?-50:-120,i?50:120,.5,v=>{
          const rpy:[number,number,number]=[...draft.pivot_rpy_deg!];rpy[i]=v;
          setDraft({...draft,pivot_rpy_deg:rpy});return {pivot_rpy_deg:rpy};
        }, true))}
      {slider("夹爪 °",draft.gripper_des_deg,twin.gripper_closed_deg??0,twin.gripper_open_deg??285,1,v=>{
        setDraft({...draft,gripper_des_deg:v});return {gripper_deg:v};
      }, true)}
    </fieldset>
  </section>;
}
