import React, { useEffect, useRef, useState } from "react";
import { BookmarkCheck, Minus, Play, RefreshCw, Square } from "lucide-react";
import { Plus } from "lucide-react";
import type { DigitalTwinTeleopV15Status, HubStateSnapshot, ReBotClient } from "@rebot/protocol-sdk";

type Edit = Parameters<ReBotClient["sendTwinTeleopCommand"]>[0];
type HoldSource = "button" | "shift" | "run" | "arm_live" | null;

export function TwinOperatorPanel({ client, twin, safety, allowMotion, onSave, onTwinState }: {
  client: ReBotClient;
  twin: DigitalTwinTeleopV15Status;
  safety: HubStateSnapshot["safety"];
  allowMotion: boolean;
  onSave?: (q: number[]) => void;
  onTwinState?: (state: DigitalTwinTeleopV15Status) => void;
}) {
  const [live, setLive] = useState(false);
  const [error, setError] = useState("");
  const [inFlight, setInFlight] = useState(0);
  const [, setOwnerTick] = useState(0);
  const pending = inFlight > 0;
  const held = useRef(false);
  const holdSource = useRef<HoldSource>(null);
  const timer = useRef<number | undefined>(undefined);
  const generation = useRef(0);
  const previewTimer = useRef<number | undefined>(undefined);
  const pendingPreviewPayload = useRef<Edit | null>(null);
  const syncedEver = useRef(false);
  const autoSyncedRef = useRef(false);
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

  function stopHeartbeat() {
    held.current = false;
    holdSource.current = null;
    ++generation.current;
    window.clearInterval(timer.current);
    timer.current = undefined;
  }

  function release(overrideError?: unknown) {
    window.clearTimeout(previewTimer.current);
    previewTimer.current = undefined;
    pendingPreviewPayload.current = null;
    if (overrideError !== undefined) report(overrideError);
    if (!held.current) return;
    stopHeartbeat();
    void client.twinOperator("release").catch((err) => {
      if (overrideError === undefined) report(err);
    });
  }

  // Stop heartbeat cleanly when backend auto-completes run_to_target (e.g. REACHED).
  useEffect(() => {
    if (held.current && holdSource.current === "run" && !twin.armed) {
      release();
    }
  }, [twin.armed]);

  function startMotion(mode: "button" | "shift" | "run" | "arm_live") {
    const isLive = mode === "shift" || mode === "arm_live";
    const action = mode === "arm_live" ? "arm_live" : mode === "run" ? "run" : "start";
    if (held.current || !canRun || pending || (!isLive && !twin.preview_valid) || !document.hasFocus()) return;
    if (!client.twinAuthorized) {
      setInFlight(c => c + 1);
      void client.authorizeTwin().then(() => setError("会话已确认，请再次按住以开始控制。"))
        .catch(report).finally(() => setInFlight(c => c - 1));
      return;
    }
    setError("");
    held.current = true;
    holdSource.current = mode;
    const id = ++generation.current;
    const fail = (e: unknown) => {
      if (id !== generation.current) return;
      release(e);
    };
    void client.twinOperator(action, {}, isLive).then((res) => {
      if (id !== generation.current) return;
      if (res.twin_teleop && onTwinState) onTwinState(res.twin_teleop);
      timer.current = window.setInterval(() => {
        if (!document.hasFocus() || document.hidden) return release();
        void client.twinOperator("pulse").catch(fail);
      }, 90);
    }).catch(fail);
  }

  const startRef = useRef(startMotion);
  startRef.current = startMotion;
  const releaseRef = useRef(release);
  releaseRef.current = release;

  useEffect(() => client.onTwinForceRelease((err) => releaseRef.current(err)), [client]);

  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code === "Escape" || (e.code === "Space" && held.current)) {
        e.preventDefault();
        releaseRef.current();
        return;
      }
      if (
        e.code === "ShiftLeft" &&
        live &&
        !e.repeat &&
        !e.ctrlKey &&
        !e.altKey &&
        !(e.target instanceof HTMLTextAreaElement) &&
        !(e.target instanceof HTMLInputElement && e.target.type !== "range")
      ) {
        startRef.current("shift");
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "ShiftLeft" && holdSource.current === "shift") {
        releaseRef.current();
      } else if (e.code === "Escape") {
        releaseRef.current();
      }
    };
    const onPointerUp = () => {
      editing.current = false;
      if (holdSource.current === "button") {
        releaseRef.current();
      }
    };
    const onBlurOrHidden = () => {
      editing.current = false;
      releaseRef.current();
    };
    const onPageHide = () => {
      editing.current = false;
      releaseRef.current();
      if (client.twinOwner) void client.twinOperator("leave").catch(() => undefined);
    };
    window.addEventListener("keydown", down, true);
    window.addEventListener("keyup", up);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
    window.addEventListener("blur", onBlurOrHidden);
    window.addEventListener("pagehide", onPageHide);
    document.addEventListener("visibilitychange", onBlurOrHidden);
    return () => {
      onBlurOrHidden();
      window.clearTimeout(previewTimer.current);
      window.removeEventListener("keydown", down, true);
      window.removeEventListener("keyup", up);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
      window.removeEventListener("blur", onBlurOrHidden);
      window.removeEventListener("pagehide", onPageHide);
      document.removeEventListener("visibilitychange", onBlurOrHidden);
    };
  }, [client, live]);

  useEffect(() => () => {
    if (client.twinOwner && twin.active) void client.twinOperator("leave").catch(() => undefined);
  }, [client]);

  useEffect(() => {
    const onWarn = (ev: Event) => {
      const detail = (ev as CustomEvent<string>).detail;
      if (detail) setError(String(detail));
    };
    window.addEventListener("rebot:twin-preview-warning", onWarn);
    return () => window.removeEventListener("rebot:twin-preview-warning", onWarn);
  }, []);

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
      if (action === "preview" || action === "leave") report(e);
      else release(e);
    } finally {
      setInFlight((c) => Math.max(0, c - 1));
    }
  }

  useEffect(() => {
    const canAutoSync =
      twin.active &&
      !client.twinOwner &&
      !twin.armed &&
      !autoSyncedRef.current &&
      Boolean(safety?.can_feedback_fresh) &&
      !safety?.estop_latched &&
      !safety?.m6_fault_latched &&
      !safety?.can_error &&
      !safety?.bus_released;
    if (canAutoSync) {
      autoSyncedRef.current = true;
      void act("sync");
    }
  }, [twin.active, client.twinOwner, twin.armed, safety?.can_feedback_fresh, safety?.estop_latched, safety?.m6_fault_latched, safety?.can_error, safety?.bus_released]);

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
  const slider = (
    label: string,
    value: number,
    min: number,
    max: number,
    step: number,
    nudgeStep: number,
    change: (v: number) => Edit,
    throttled = false
  ) => (
    <label key={label} className="rb-twin-slider-row">
      <span className="rb-muted" style={{ fontSize: 11.5 }}>{label}</span>
      <button
        type="button"
        className="rb-twin-nudge-btn"
        aria-label={`${label} 减少`}
        onClick={() => {
          const nv = Math.max(min, Math.min(max, value - nudgeStep));
          void act("preview", change(nv));
        }}
      >
        <Minus size={11} />
      </button>
      <input
        type="range"
        min={min}
        max={max}
        value={value}
        step={step}
        onPointerDown={() => { editing.current = true; }}
        onChange={(e) => {
          const p = change(+e.target.value);
          if (throttled) schedulePreview(p);
          else void act("preview", p);
        }}
      />
      <button
        type="button"
        className="rb-twin-nudge-btn"
        aria-label={`${label} 增加`}
        onClick={() => {
          const nv = Math.max(min, Math.min(max, value + nudgeStep));
          void act("preview", change(nv));
        }}
      >
        <Plus size={11} />
      </button>
      <span className="rb-mono" style={{ fontSize: 11.5, textAlign: "right" }}>
        {value.toFixed(step < 1 ? 1 : 0)}
      </span>
    </label>
  );

  const clampIkXyz = (xyz: [number, number, number]): [number, number, number] => {
    const r = Math.hypot(xyz[0], xyz[1]);
    if (r > 0.415) {
      const s = 0.415 / r;
      return [xyz[0] * s, xyz[1] * s, xyz[2]];
    }
    return xyz;
  };

  const blockerText = !allowMotion ? "当前为预演模式，切换顶部「单步/自动」后可同步真机。" :
    safety?.estop_latched || safety?.m6_fault_latched ? "安全故障已锁存，请先核查现场并手动解除。" :
    safety?.bus_released || safety?.can_error || !safety?.can_feedback_fresh ? "CAN 反馈异常或维护中，仅允许只读监视。" :
    twin.mode === "MONITOR" ? "当前为只读监视，请先点击「对齐实机位姿」。" :
    safety?.gravity_stale ? "当前装配重力参数待验证，仅允许虚拟预演。" :
    !safety?.motors_enabled ? "实机电机未使能，可先安全调整蓝色虚拟臂，使能后再执行。" :
    "";

  return (
    <section className="rb-ctrl-panel is-cyan" style={{ "--ctrl-accent": "var(--accent)" } as React.CSSProperties}>
      <header className="rb-ctrl-head" style={{ padding: "10px 12px" }}>
        <div className="rb-ctrl-head-left">
          <strong className="rb-ctrl-title" style={{ fontSize: 12.5 }}>双向数字孪生 (v15)</strong>
          <span className={twin.armed ? "rb-pill rb-pill-danger" : client.twinOwner && twin.operator_synced ? "rb-pill rb-pill-ok" : "rb-pill"}>
            {twin.armed ? (twin.arm_reason === "RUNNING" ? "真机执行中" : "实时联动中") : client.twinOwner && twin.operator_synced ? "虚拟预演中" : "等待同步"}
          </span>
          <span className="rb-pill rb-mono" style={{ fontSize: 10.5 }}>角差 {twin.align_err_deg.toFixed(1)}°</span>
        </div>
        <button className="rb-btn rb-btn-danger" style={{ padding: "4px 9px", fontSize: 11.5 }} onClick={() => {
          release();
          void client.robotCommand("estop").catch(report);
        }}>急停</button>
      </header>

      <div className="rb-ctrl-body" style={{ padding: "10px 12px 12px", gap: 10 }}>
        {/* Step 1: Virtual Simulation Control */}
        {twin.armed && live && (
          <div className="rb-sdui-inline-status is-danger" style={{ justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <strong>🔴 ARM 已激活 · 实时联动跟随中（直接拖动 3D 球体或滑条移动机械臂）</strong>
            <button type="button" className="rb-mini-btn" onClick={() => release()}>
              解除 ARM (Space/Esc)
            </button>
          </div>
        )}
        <div className="rb-twin-step-box">
          <div className="rb-twin-step-head" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span className="rb-twin-step-num">1</span>
              仿真虚拟调姿（仅动蓝色虚影，不动真机）
            </span>
            <button
              type="button"
              className="rb-mini-btn"
              disabled={pending || twin.armed}
              onClick={() => void act("sync")}
              title="将蓝色虚拟臂对齐到当前真机位置"
            >
              <RefreshCw size={11} />
              对齐实机位姿
            </button>
          </div>

          <div className="rb-ctrl-seg" role="group" aria-label="仿真调姿方式" style={{ width: "100%" }}>
            {(
              [
                { id: "IK_3D", label: "3D 拖动 XYZ" },
                { id: "TCP_PIVOT", label: "定点旋转 RPY" },
                { id: "JOINT", label: "6 轴关节" },
              ] as const
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                style={{ flex: 1 }}
                disabled={!client.twinOwner || !twin.operator_synced || twin.armed}
                className={item.id === twin.mode ? "active" : ""}
                onClick={() => void act("preview", { mode: item.id })}
              >
                {item.label}
              </button>
            ))}
          </div>

          <fieldset
            disabled={
              !client.twinOwner ||
              !twin.operator_synced ||
              twin.mode === "MONITOR" ||
              Boolean(safety?.estop_latched || safety?.m6_fault_latched || safety?.can_error || safety?.bus_released || !safety?.can_feedback_fresh) ||
              (twin.armed && !live)
            }
            style={{ border: 0, padding: 0, margin: 0, minWidth: 0, display: "flex", flexDirection: "column", gap: 6 }}
          >
            {twin.mode === "IK_3D" && (
              <>
                <label className="rb-row" style={{ gap: 6, fontSize: 11.5, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={draft.ik_lock_orientation !== false}
                    onChange={(e) => {
                      const next = e.target.checked;
                      setDraft({ ...draft, ik_lock_orientation: next });
                      void act("preview", { ik_lock_orientation: next });
                    }}
                  />
                  锁定末端姿态（保持工具朝向）
                </label>
                {draft.ik_target_xyz.map((x, i) =>
                  slider("XYZ"[i] + " mm", x * 1000, [80, -380, 50][i], [415, 380, 620][i], 1, 5, (v) => {
                    const raw: [number, number, number] = [...draft.ik_target_xyz];
                    raw[i] = v / 1000;
                    const xyz = clampIkXyz(raw);
                    setDraft({ ...draft, ik_target_xyz: xyz });
                    return { mode: "IK_3D", ik_target_xyz: xyz };
                  }, true)
                )}
              </>
            )}

            {twin.mode === "TCP_PIVOT" && draft.pivot_rpy_deg?.map((x, i) =>
              slider(["滚转 °", "俯仰 °", "偏航 °"][i], x, i ? -50 : -120, i ? 50 : 120, 0.5, 2, (v) => {
                const rpy: [number, number, number] = [...draft.pivot_rpy_deg!];
                rpy[i] = v;
                setDraft({ ...draft, pivot_rpy_deg: rpy });
                return { pivot_rpy_deg: rpy };
              }, true)
            )}

            {twin.mode === "JOINT" && draft.q_des_rad.map((q, i) => {
              const [lo, hi] = twin.joint_limits?.[i] ?? DEFAULT_LIMITS[i] ?? [-3.1, 3.1];
              return slider("J" + (i + 1) + " °", q * 180 / Math.PI, lo * 180 / Math.PI, hi * 180 / Math.PI, 0.1, 1, (v) => {
                const next = [...draft.q_des_rad];
                next[i] = v * Math.PI / 180;
                setDraft({ ...draft, q_des_rad: next });
                return { q_des_rad: next };
              }, true);
            })}

            {twin.measured_gripper_deg != null && <small>实测开度 {twin.measured_gripper_deg.toFixed(1)}° · 心跳延迟 {twin.pulse_age_ms ?? "—"} ms</small>}
            {slider("夹爪 °", draft.gripper_des_deg, twin.gripper_closed_deg ?? 0, twin.gripper_open_deg ?? 285, 1, 10, (v) => {
              setDraft({ ...draft, gripper_des_deg: v });
              return { gripper_deg: v };
            }, true)}

            {slider("限速 °/s", draft.max_speed_deg_s, 5, 60, 1, 5, (v) => {
              setDraft({ ...draft, max_speed_deg_s: v });
              return { max_speed_deg_s: v };
            }, true)}

            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap", paddingTop: 2 }}>
              <button
                type="button"
                className="rb-mini-btn"
                disabled={!client.twinOwner || !twin.operator_synced || twin.armed || live}
                onClick={() => void act("home")}
              >
                一键抬至工作位 (Ready)
              </button>
              <button
                type="button"
                className="rb-mini-btn"
                disabled={!client.twinOwner || !twin.operator_synced}
                onClick={() => {
                  const openDeg = twin.gripper_open_deg ?? 285.2;
                  setDraft({ ...draft, gripper_des_deg: openDeg });
                  void act("preview", { gripper_deg: openDeg });
                }}
              >
                打开夹爪
              </button>
              {onSave && (
                <button
                  type="button"
                  className="rb-mini-btn"
                  disabled={!twin.preview_valid || twin.armed}
                  onClick={() => onSave(twin.q_des_rad)}
                >
                  <BookmarkCheck size={11} />
                  存为观测位姿
                </button>
              )}
            </div>
          </fieldset>
        </div>

        {/* Step 2: Sync to Real Robot */}
        <div className="rb-twin-step-box">
          <div className="rb-twin-step-head" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span className={`rb-twin-step-num ${twin.armed ? "is-live" : ""}`}>2</span>
              同步到真机执行（48V 实机动作）
            </span>
            <div className="rb-ctrl-seg" role="group" aria-label="同步方式">
              <button type="button" disabled={twin.armed} className={!live ? "active" : ""} onClick={() => { release(); setLive(false); }}>
                预演执行
              </button>
              <button type="button" disabled={twin.armed} className={live ? "active" : ""} onClick={() => { release(); setLive(true); }}>
                实时跟随
              </button>
            </div>
          </div>

          {!live ? (
            <div className="rb-row" style={{ gap: 6 }}>
              {twin.armed ? (
                <button
                  type="button"
                  className="rb-btn rb-btn-danger"
                  style={{ flex: 1, minHeight: 38, justifyContent: "center" }}
                  onClick={() => release()}
                >
                  <Square size={12} />
                  立即停止 (Space / Esc)
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    className="rb-btn rb-btn-primary"
                    style={{ flex: 1, minHeight: 38, justifyContent: "center" }}
                    disabled={!canRun || !twin.preview_valid || pending}
                    onClick={() => startMotion("run")}
                  >
                    <Play size={12} />
                    让真机执行到虚拟臂位置
                  </button>
                  <button
                    type="button"
                    className="rb-btn"
                    style={{ minHeight: 38, touchAction: "none", userSelect: "none" }}
                    disabled={!canRun || !twin.preview_valid || pending}
                    onPointerDown={(e) => {
                      if (e.button === 0) {
                        e.currentTarget.setPointerCapture(e.pointerId);
                        startMotion("button");
                      }
                    }}
                    onPointerUp={() => { if (holdSource.current === "button") release(); }}
                    onPointerCancel={() => { if (holdSource.current === "button") release(); }}
                    onLostPointerCapture={() => { if (holdSource.current === "button") release(); }}
                    onContextMenu={(e) => e.preventDefault()}
                  >
                    按住点动
                  </button>
                </>
              )}
            </div>
          ) : (
            <button
              type="button"
              className={`rb-btn ${twin.armed ? "rb-btn-danger" : "rb-btn-primary"}`}
              style={{ minHeight: 38, justifyContent: "center" }}
              disabled={!canRun && !twin.armed}
              onClick={() => {
                if (twin.armed) {
                  release();
                } else {
                  startMotion("arm_live");
                }
              }}
            >
              {twin.armed ? "解除 ARM 实时联动 (Space / Esc)" : "开启 ARM 实时联动跟随（单击自动对齐后直接拖动）"}
            </button>
          )}

          <div role="status" className={error || twin.last_error ? "rb-text-danger" : "rb-muted"} style={{ fontSize: 11.5, lineHeight: 1.45 }}>
            {error || twin.last_error || blockerText || (twin.arm_reason === "REACHED" ? "已到达目标位姿（可继续拖动下一目标）" : twin.preview_valid ? "蓝色虚拟路径预检通过，可安全执行" : twin.arm_reason)}
          </div>
        </div>

        <div className="rb-row" style={{ justifyContent: "space-between", gap: 8 }}>
          <button className="rb-mini-btn" disabled={!client.twinOwner} onClick={() => void act("leave")}>解除控制权</button>
          <button className="rb-mini-btn" onClick={() => { release(); void client.closeTwinTeleopV15().catch(report); }}>退出孪生控制</button>
        </div>
      </div>
    </section>
  );
}
