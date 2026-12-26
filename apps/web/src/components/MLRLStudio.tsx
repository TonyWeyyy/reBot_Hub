import React, { useCallback, useEffect, useState } from "react";
import {
  Brain,
  CheckCircle2,
  Cpu,
  Database,
  Flag,
  Gamepad2,
  Hand,
  Layers,
  Play,
  Radar,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Square,
} from "lucide-react";
import type { ConfirmDialogOptions } from "@rebot/ui-kit";
import type {
  ExecutionMode,
  FreeTeachStatus,
  GauntletReport,
  HubStateSnapshot,
  MLOpsSummary,
  RLSummary,
  ReBotClient,
  TaughtPathMeta,
  TeleopDeviceItem,
  TeleopHardwareProbe,
  WorkerSpecItem,
} from "@rebot/protocol-sdk";

interface MLRLStudioProps {
  client: ReBotClient;
  snapshot?: HubStateSnapshot | null;
  executionMode?: ExecutionMode;
  onPluginRegistered: () => Promise<void>;
  onConfirm?: (options: ConfirmDialogOptions) => Promise<boolean>;
}

const Sparkline: React.FC<{ values: number[]; color: string; label: string }> = ({ values, color, label }) => {
  if (!values.length) return null;
  const w = 220;
  const h = 44;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(1e-5, max - min);
  const pts = values
    .map((v, i) => {
      const x = values.length === 1 ? w / 2 : (i / (values.length - 1)) * (w - 8) + 4;
      const y = h - 6 - ((v - min) / span) * (h - 12);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <div className="rb-sparkline-box">
      <div className="rb-sparkline-head rb-mono">
        <span>{label}</span>
        <span>{values[values.length - 1]?.toFixed(3)}</span>
      </div>
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} style={{ display: "block", width: "100%", height: h }}>
        <polyline fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" points={pts} />
      </svg>
    </div>
  );
};

export const MLRLStudio: React.FC<MLRLStudioProps> = ({
  client,
  snapshot,
  executionMode = "SIM_RUN",
  onPluginRegistered,
  onConfirm,
}) => {
  const [mlops, setMlops] = useState<MLOpsSummary | null>(null);
  const [rl, setRl] = useState<RLSummary | null>(null);
  const [workers, setWorkers] = useState<WorkerSpecItem[]>([]);
  const [teleopDevices, setTeleopDevices] = useState<TeleopDeviceItem[]>([]);
  const [teleopHw, setTeleopHw] = useState<TeleopHardwareProbe | null>(null);
  const [teachLocal, setTeachLocal] = useState<FreeTeachStatus | null>(null);
  const [teachTask, setTeachTask] = useState<string>("kinesthetic_pick_demo");
  const [namedPaths, setNamedPaths] = useState<TaughtPathMeta[]>([]);
  const [namedPathsDir, setNamedPathsDir] = useState<string>("");
  const [busy, setBusy] = useState<string>("");
  const [notice, setNotice] = useState<string>("");

  // MLOps controls
  const [lerobotVer, setLerobotVer] = useState<"v2.1" | "v3.0" | "vNext">("v3.0");
  const [tactileMode, setTactileMode] = useState<"summary_vector" | "full_matrix" | "omit">("summary_vector");
  const [demogenFactor, setDemogenFactor] = useState<number>(3);
  const [bcArch, setBcArch] = useState<string>("act");

  // RL controls
  const [rlEngine, setRlEngine] = useState<"sim2real_ppo_sac" | "hil_serl_online" | "bc_to_rl_finetune">("sim2real_ppo_sac");
  const [actionMode, setActionMode] = useState<"residual_osc" | "delta_tcp" | "residual_over_bc" | "delta_q">("residual_osc");
  const [warmstartBcId, setWarmstartBcId] = useState<string>("");
  const [arm102SerialPort, setArm102SerialPort] = useState<string>("/dev/ttyUSB0");
  const [activeGauntlet, setActiveGauntlet] = useState<GauntletReport | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [m, r, w, t, hw, ft, tp] = await Promise.all([
        client.getMLOpsSummary(),
        client.getRLSummary(),
        client.listWorkers(),
        client.listTeleopDevices(),
        client.probeTeleopHardware(),
        client.getTeachStatus(),
        client.listTeachPaths().catch(() => ({ ok: false, paths_dir: "", paths: [] as TaughtPathMeta[] })),
      ]);
      setMlops(m);
      setRl(r);
      setWorkers(w.workers);
      setTeleopDevices(t.devices);
      setTeleopHw(hw.hardware);
      setTeachLocal(ft.free_teach);
      setNamedPaths(tp.paths || []);
      if (tp.paths_dir) setNamedPathsDir(tp.paths_dir);
      const withReport = r.checkpoints.find((c) => c.gauntlet_report);
      if (withReport?.gauntlet_report) {
        setActiveGauntlet((prev) => prev ?? withReport.gauntlet_report);
      }
    } catch {
      /* gateway warming up */
    }
  }, [client]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll, snapshot?.free_teach?.saved_paths_count, snapshot?.free_teach?.last_saved_path_name]);

  const runAction = async (tag: string, fn: () => Promise<void>) => {
    setBusy(tag);
    setNotice("");
    try {
      await fn();
    } catch (err) {
      setNotice(`操作失败: ${String(err)}`);
    } finally {
      setBusy("");
    }
  };

  const latestBc = mlops?.jobs?.[0] ?? null;
  const latestRl = rl?.jobs?.[0] ?? null;
  const vram = rl?.vram ?? mlops?.vram;
  const freeTeach = snapshot?.free_teach ?? teachLocal;
  const isRealBackend = snapshot?.backend === "real";
  const replayExecMode: ExecutionMode = isRealBackend ? executionMode ?? "REAL_DRY_RUN" : "SIM_RUN";
  const runBlocked = isRealBackend && (!onConfirm || !["REAL_STEP", "REAL_AUTO"].includes(replayExecMode));
  const interactiveBusy = Boolean(freeTeach?.state && freeTeach.state !== "idle" && !freeTeach.legacy_mode);

  return (
    <div className="rb-stack">
      <div className="rb-page-head">
        <div>
          <h2 className="rb-page-title">MLOps 数据管线与 RL 策略工坊</h2>
          <p className="rb-page-sub">
            版本免疫 Canonical MCAP · LeRobot v2.1/v3.0/vNext 适配器 · Sim2Real PPO/SAC &amp; HIL-SERL · T0–T3 门禁一键注册 Agent 插件
          </p>
        </div>
        <button className="rb-btn" onClick={() => void refreshAll()} disabled={Boolean(busy)}>
          <RefreshCw size={13} />
          刷新状态
        </button>
      </div>

      {notice && (
        <div className="rb-card" style={{ padding: "8px 12px", borderColor: "var(--accent)" }}>
          <span className="rb-mono" style={{ fontSize: 12 }}>
            {notice}
          </span>
        </div>
      )}

      {/* Top 4 KPI Tiles */}
      <div className="rb-kpi-grid">
        <div className="rb-kpi">
          <span className="rb-kpi-label">Canonical 示范集</span>
          <span className="rb-kpi-val rb-mono">{mlops?.canonical_count ?? 0} eps</span>
        </div>
        <div className="rb-kpi">
          <span className="rb-kpi-label">RL 检查点 / 已认证</span>
          <span className="rb-kpi-val rb-mono">
            {rl?.checkpoints.length ?? 0} / <span className="rb-text-ok">{rl?.certified_count ?? 0}</span>
          </span>
        </div>
        <div className="rb-kpi">
          <span className="rb-kpi-label">已注册 PolicyPlugin</span>
          <span className="rb-kpi-val rb-mono rb-text-accent">{rl?.registered_plugin_count ?? 0}</span>
        </div>
        <div className="rb-kpi">
          <span className="rb-kpi-label">4090 D 显存调度</span>
          <span className="rb-kpi-val rb-mono" style={{ fontSize: 14 }}>
            {vram?.cloud_failover_active
              ? "本地推理已让出显存，云端需授权"
              : `${Math.round((vram?.hw_used_mb ?? 0) / 1024)} / ${Math.round((vram?.total_mb ?? 49140) / 1024)} GB`}
          </span>
        </div>
      </div>

      {/* Card 0: Stage B1 Kinesthetic FREE_TEACH Gravity Drag Teaching & 1:1 Replay */}
      <div className="rb-card">
        <div className="rb-card-head">
          <span className="rb-card-title">
            <Hand size={14} className="rb-text-accent" />
            零刚度重力拖拽示教 (FREE_TEACH) → Canonical MP4 示范 → 1:1 复现
          </span>
          <div className="rb-row" style={{ gap: 6 }}>
            <span className={`rb-pill rb-mono ${freeTeach?.active ? "rb-pill-ok" : ""}`}>
              {freeTeach?.active
                ? `TEACHING · ${freeTeach.frames_recorded} 帧 · ${freeTeach.video_frames_recorded} 视频帧 · ${freeTeach.duration_s.toFixed(1)}s`
                : freeTeach?.last_episode_id
                ? `最近示范: ${freeTeach.last_episode_id}`
                : "STANDBY (kp=0 重力补偿待机)"}
            </span>
          </div>
        </div>
        <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
          <input
            className="rb-input rb-mono"
            style={{ width: 220 }}
            value={teachTask}
            onChange={(e) => setTeachTask(e.target.value)}
            placeholder="任务名称 (如 pick_cup_teach)"
            disabled={Boolean(freeTeach?.active)}
          />
          {interactiveBusy ? (
            <span>交互式示教或回放中，请使用示教卡片操作。</span>
          ) : !freeTeach?.active ? (
            <button
              className="rb-btn rb-btn-primary"
              disabled={Boolean(busy)}
              onClick={async () => {
                if (isRealBackend && onConfirm) {
                  const ok = await onConfirm({
                    title: "开启 48V 真机零刚度自由拖动",
                    badge: "48V REAL · FREE_TEACH",
                    tone: "danger",
                    description: "机械臂将进入 95% 重力补偿自由拖动示教模式，同时录制关节、触觉与相机数据。",
                    checklist: [
                      "B601-RS 无机械抱闸：请先用双手稳固托住机械臂后再确认",
                      "周围 0.6 m 无人员与碰撞障碍物",
                    ],
                    confirmLabel: "我已托稳，进入自由拖动",
                  });
                  if (!ok) return;
                }
                void runAction("teach_start", async () => {
                  const res = await client.startFreeTeach(teachTask, 20);
                  setTeachLocal(res.free_teach);
                  setNotice("已进入 L0 FREE_TEACH 零刚度重力补偿模式，请直接手拉机械臂示教（同步录制关节+触觉+RGB视频）。");
                });
              }}
            >
              <Hand size={13} />
              开启零刚度拖拽示教
            </button>
          ) : (
            <>
              <button
                className="rb-btn"
                disabled={Boolean(busy)}
                onClick={() =>
                  void runAction("teach_wp", async () => {
                    const res = await client.markTeachWaypoint(`wp_${(freeTeach?.waypoint_count ?? 0) + 1}`);
                    setTeachLocal(res.free_teach);
                    setNotice(`已记录关键路径点 #${res.waypoint_count}`);
                  })
                }
              >
                <Flag size={13} />
                打点关键帧 ({freeTeach?.waypoint_count ?? 0})
              </button>
              <button
                className="rb-btn rb-btn-danger"
                disabled={Boolean(busy)}
                onClick={() =>
                  void runAction("teach_stop", async () => {
                    const res = await client.stopFreeTeach();
                    if (res.mlops) setMlops(res.mlops);
                    setTeachLocal((prev) =>
                      prev ? { ...prev, active: false, last_episode_id: res.episode?.episode_id || prev.last_episode_id } : null
                    );
                    setNotice(
                      res.ok
                        ? `拖拽示教已保存至 Canonical Store (${res.episode?.episode_id}, ${res.episode?.frame_count ?? 0} 帧, ${res.video_frames ?? 0} 视频帧)。`
                        : "拖拽示教结束（未捕获有效帧）。"
                    );
                  })
                }
              >
                <Square size={12} />
                结束并保存示范
              </button>
            </>
          )}
          <button
            className="rb-btn"
            disabled={Boolean(busy) || Boolean(freeTeach?.active)}
            onClick={() =>
              void runAction("teach_replay_dry", async () => {
                const res = await client.replayTeachEpisode({
                  episode_id: freeTeach?.last_episode_id || undefined,
                  execution_mode: "REAL_DRY_RUN",
                });
                setNotice(
                  res.ok
                    ? `1:1 影子预演完成 (${res.episode_id}, ${res.waypoints_replayed} 轨迹点)，可在 3D 数字孪生查看蓝晶影子。`
                    : "暂无可复现示范，请先拖拽示教或合成示范轨迹。"
                );
              })
            }
          >
            <Play size={12} />
            1:1 影子预演复现
          </button>
          <button
            className="rb-btn rb-btn-ok"
            disabled={Boolean(busy) || Boolean(freeTeach?.active) || interactiveBusy || runBlocked}
            onClick={async () => {
              if (isRealBackend && onConfirm) {
                const ok = await onConfirm({
                  title: "真机 1:1 复现示教轨迹",
                  badge: `48V REAL · ${replayExecMode}`,
                  tone: "danger",
                  description: `即将在 48V 真机后端以 ${replayExecMode} 模式 1:1 复现示范轨迹。`,
                  checklist: [
                    "建议已先通过「1:1 影子预演复现」确认轨迹无碰撞",
                    "机械臂当前工作空间净空，手边备好急停 (F12)",
                  ],
                  confirmLabel: "确认实机复现",
                });
                if (!ok) return;
              }
              void runAction("teach_replay_sim", async () => {
                const res = await client.replayTeachEpisode({
                  episode_id: freeTeach?.last_episode_id || undefined,
                  execution_mode: replayExecMode,
                });
                setNotice(
                  res.ok
                    ? `1:1 闭环轨迹复现完成 (${res.episode_id}, ${res.waypoints_replayed} 轨迹点, mode=${replayExecMode})。`
                    : "暂无可复现示范，请先拖拽示教或合成示范轨迹。"
                );
              });
            }}
          >
            <Play size={12} />
            {isRealBackend ? `1:1 实机复现 (${replayExecMode})` : "1:1 闭环执行复现"}
          </button>
        </div>

        <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
          <div className="rb-row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
            <span className="rb-mono" style={{ fontSize: 11, opacity: 0.85 }}>
              已命名示教路径 ({namedPaths.length}){namedPathsDir ? ` · ${namedPathsDir}` : ""}
            </span>
          </div>
          {namedPaths.length === 0 ? (
            <span className="rb-muted" style={{ fontSize: 11 }}>
              暂无已命名示教路径（可在对话中说「开始拖动示教」，用 Space / G / Enter 录制并命名保存）。
            </span>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {namedPaths.map((p) => (
                <div
                  key={p.name}
                  className="rb-row"
                  style={{
                    justifyContent: "space-between",
                    gap: 8,
                    padding: "6px 8px",
                    borderRadius: 6,
                    border: "1px solid var(--border)",
                  }}
                >
                  <div className="rb-mono" style={{ fontSize: 11 }}>
                    <strong>{p.name}</strong> · {p.frame_count} 帧 · {p.duration_s.toFixed(1)}s · 夹爪 {p.gripper_toggle_count} 次
                  </div>
                  <div className="rb-row" style={{ gap: 6 }}>
                    <button
                      className="rb-mini-btn"
                      disabled={Boolean(busy)}
                      onClick={() =>
                        void runAction(`tp_dry_${p.name}`, async () => {
                          const res = await client.replayTeachPath({
                            name: p.name,
                            execution_mode: "REAL_DRY_RUN",
                            background: false,
                          });
                          setNotice(
                            res.ok
                              ? `已在 3D 数字孪生预演路径「${p.name}」（${res.waypoints_replayed ?? 0} 路点）。`
                              : `预演失败: ${res.detail || res.error}`
                          );
                        })
                      }
                    >
                      影子预演
                    </button>
                    <button
                      className="rb-mini-btn"
                      disabled={Boolean(busy) || interactiveBusy || runBlocked}
                      title={runBlocked ? "当前仅允许影子预演" : ""}
                      onClick={() => void runAction(`tp_run_${p.name}`, async () => {
                          const plan = await client.previewTeachPath(p.name);
                          if (!plan.ok || !plan.right_wall_ok || plan.path?.name !== p.name || !plan.revision) {
                            setNotice(plan.detail || plan.right_wall_error || "路径预检失败，请刷新列表。");
                            return;
                          }
                          if (isRealBackend && onConfirm) {
                            const ok = await onConfirm({
                              title: `真机回放示教路径：${p.name}`,
                              badge: `48V REAL · ${replayExecMode}`,
                              tone: "danger",
                              description: `起点偏差 ${plan.start_delta_deg}°，右侧边界预检通过。将以 1x 速度回放。`,
                              checklist: ["确认工作区净空", "运行中 Space 暂停 / Esc 中止 / F12 急停"],
                              confirmLabel: "确认回放",
                            });
                            if (!ok) return;
                          }
                          const res = await client.replayTeachPath({
                            name: p.name,
                            execution_mode: replayExecMode,
                            revision: plan.revision,
                            background: true,
                          });
                          setNotice(
                            res.ok
                              ? `已启动回放「${p.name}」（${replayExecMode}）。`
                              : `回放失败: ${res.detail || res.error}`
                          );
                        })}
                    >
                      回放
                    </button>
                    <button
                      className="rb-mini-btn"
                      disabled={Boolean(busy)}
                      onClick={() =>
                        void runAction(`tp_del_${p.name}`, async () => {
                          if (!await onConfirm?.({
                            title: "删除示教路径", tone: "danger", badge: "删除",
                            description: `确认删除「${p.name}」？已同步的数据集将保留。`,
                            confirmLabel: "确认删除",
                          })) return;
                          const deleted = await client.deleteTeachPath(p.name);
                          if (!deleted.ok) throw new Error(deleted.error || "路径不存在");
                          await refreshAll();
                          setNotice(`已删除示教路径「${p.name}」。`);
                        })
                      }
                    >
                      删除
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Card 1: Version-Immune MLOps & LeRobot Pipeline */}
      <div className="rb-card">
        <div className="rb-card-head">
          <span className="rb-card-title">
            <Database size={14} className="rb-text-accent" />
            版本免疫 Canonical MCAP → LeRobot 导出与 BC 模仿训练 (D13)
          </span>
          <div className="rb-row" style={{ gap: 6 }}>
            <button
              className="rb-mini-btn"
              disabled={Boolean(busy)}
              onClick={() =>
                void runAction("demo", async () => {
                  const res = await client.synthesizeCanonicalDemo("pick_blue_cup", 36);
                  setMlops(res.summary);
                  setNotice("已合成 1 条包含 4×8 触觉阵列的 Canonical 示范轨迹。");
                })
              }
            >
              + 合成示范轨迹
            </button>
          </div>
        </div>

        <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
          <div className="rb-seg">
            {(["v2.1", "v3.0", "vNext"] as const).map((v) => (
              <button
                key={v}
                type="button"
                className={lerobotVer === v ? "active" : ""}
                onClick={() => setLerobotVer(v)}
              >
                LeRobot {v}
              </button>
            ))}
          </div>
          <select
            className="rb-select"
            aria-label="触觉导出模式"
            value={tactileMode}
            onChange={(e) => setTactileMode(e.target.value as "summary_vector" | "full_matrix" | "omit")}
          >
            <option value="summary_vector">触觉: summary_vector (5D)</option>
            <option value="full_matrix">触觉: full_matrix (64D · 2×4×8)</option>
            <option value="omit">触觉: omit (纯视觉本体)</option>
          </select>
          <select
            className="rb-select"
            aria-label="DemoGen 增广倍率"
            value={demogenFactor}
            onChange={(e) => setDemogenFactor(Number(e.target.value))}
          >
            <option value={1}>DemoGen: 1× (原样)</option>
            <option value={3}>DemoGen: 3× 轨迹增广</option>
            <option value={5}>DemoGen: 5× 轨迹增广</option>
          </select>
          <select className="rb-select" aria-label="BC 策略架构" value={bcArch} onChange={(e) => setBcArch(e.target.value)}>
            <option value="act">ACT</option>
            <option value="dp3">DP3 (3D PointCloud)</option>
            <option value="diffusion">Diffusion Policy</option>
            <option value="groot_n17">GR00T N1.7</option>
          </select>
          <button
            className="rb-btn rb-btn-primary"
            disabled={Boolean(busy)}
            onClick={() =>
              void runAction("export", async () => {
                const res = await client.exportLeRobot({
                  version: lerobotVer,
                  tactile_mode: tactileMode,
                  demogen_factor: demogenFactor,
                });
                setMlops(res.summary);
                setNotice(
                  `已导出 LeRobot ${res.report.target_version} (${res.report.episode_count} eps, ${res.report.total_frames} frames, worker=${res.report.worker_env})`
                );
              })
            }
          >
            <Layers size={13} />
            {busy === "export" ? "导出中..." : `导出 LeRobot ${lerobotVer}`}
          </button>
          <button
            className="rb-btn"
            disabled={Boolean(busy)}
            onClick={() =>
              void runAction("bc_train", async () => {
                const res = await client.startBCTraining({
                  policy_arch: bcArch,
                  lerobot_version: lerobotVer,
                  total_epochs: 10,
                  synchronous: true,
                });
                setMlops(res.summary);
                setNotice(`BC 训练完成 (${bcArch.toUpperCase()} / LeRobot ${lerobotVer})，显存槽位已安全释放。`);
              })
            }
          >
            <Play size={12} />
            {busy === "bc_train" ? "训练中..." : "启动 BC 训练"}
          </button>
        </div>

        {(mlops?.recent_exports?.length || latestBc) && (
          <div className="rb-mlrl-split">
            {mlops && mlops.recent_exports.length > 0 && (
              <div className="rb-table-wrap" style={{ flex: 1 }}>
                <table className="rb-table rb-mono">
                  <thead>
                    <tr>
                      <th>版本</th>
                      <th>隔离 Worker</th>
                      <th>Episodes / 帧</th>
                      <th>触觉模式</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mlops.recent_exports.slice(0, 4).map((ex, i) => (
                      <tr key={i}>
                        <td>
                          <span className="rb-pill rb-pill-ok">{ex.target_version}</span>
                        </td>
                        <td>{ex.worker_env}</td>
                        <td>
                          {ex.episode_count} / {ex.total_frames}
                        </td>
                        <td>{ex.tactile_mode}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {latestBc && (
              <Sparkline
                values={latestBc.loss_history}
                color="#2563EB"
                label={`BC ${latestBc.policy_arch.toUpperCase()} Loss (${latestBc.status})`}
              />
            )}
          </div>
        )}
      </div>

      {/* Card 2: RL Training + T0-T3 Gauntlet Gate + 1-Click PolicyPlugin Registration */}
      <div className="rb-card">
        <div className="rb-card-head">
            <span className="rb-card-title">
              <Brain size={14} className="rb-text-accent" />
              同构 Sim/Real RL 训练 · T0–T3 Sim2Real Gauntlet 门禁 · 一键注册 Agent 插件 (D18)
            </span>
            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="rb-pill rb-pill-warn rb-mono" title="当前内置轻量闭环训练器仅输出合成曲线/演示检查点，正式训练请切换到隔离 Worker">
                合成演示训练器
              </span>
              <span className="rb-pill rb-mono">L0 SafeActionWrapper: r≤0.42m · F≤3200</span>
            </div>
        </div>

        <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
          <div className="rb-seg">
            {(
              [
                ["sim2real_ppo_sac", "Sim2Real PPO/SAC"],
                ["hil_serl_online", "HIL-SERL 在线"],
                ["bc_to_rl_finetune", "BC → RL 微调"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                className={rlEngine === id ? "active" : ""}
                onClick={() => setRlEngine(id)}
              >
                {label}
              </button>
            ))}
          </div>
          <select
            className="rb-select"
            aria-label="安全残差动作空间"
            value={actionMode}
            onChange={(e) =>
              setActionMode(e.target.value as "residual_osc" | "delta_tcp" | "residual_over_bc" | "delta_q")
            }
          >
            <option value="residual_osc">动作空间: residual_osc</option>
            <option value="delta_tcp">动作空间: delta_tcp</option>
            <option value="residual_over_bc">动作空间: residual_over_bc</option>
            <option value="delta_q">动作空间: delta_q</option>
          </select>
          {rlEngine === "bc_to_rl_finetune" && (
            <select
              className="rb-select rb-mono"
              aria-label="热启动 BC 检查点"
              value={warmstartBcId}
              onChange={(e) => setWarmstartBcId(e.target.value)}
            >
              <option value="">热启动 BC 模型（可选/默认最新）</option>
              {(mlops?.jobs ?? []).map((jb) => (
                <option key={jb.job_id} value={jb.job_id}>
                  {jb.job_id} ({jb.policy_arch.toUpperCase()})
                </option>
              ))}
            </select>
          )}
          <button
            className="rb-btn rb-btn-primary"
            disabled={Boolean(busy)}
            onClick={() =>
              void runAction("rl_train", async () => {
                const res = await client.startRLTraining({
                  task_name: "pick_blue_cup_residual",
                  engine: rlEngine,
                  action_mode: actionMode,
                  warmstart_bc_id: rlEngine === "bc_to_rl_finetune" ? warmstartBcId : "",
                  total_iterations: 8,
                  synchronous: true,
                });
                setRl(res.summary);
                setNotice(`RL 训练完成 (${rlEngine} · ${actionMode})，请点击「运行 T0–T3 门禁」进行 Sim2Real 认证。`);
              })
            }
          >
            <Sparkles size={13} />
            {busy === "rl_train" ? "RL 训练中..." : "启动 RL 策略训练"}
          </button>
        </div>

        {latestRl && (
          <div className="rb-mlrl-split">
            <Sparkline
              values={latestRl.reward_history}
              color="#0F172A"
              label={`RL Reward (${latestRl.engine})`}
            />
            <Sparkline
              values={latestRl.success_history}
              color="#059669"
              label={`Rollout SR (${latestRl.status})`}
            />
          </div>
        )}

        <div className="rb-table-wrap">
          <table className="rb-table">
            <thead>
              <tr>
                <th>检查点 / 引擎</th>
                <th style={{ whiteSpace: "nowrap" }}>训练 SR</th>
                <th style={{ whiteSpace: "nowrap" }}>T0–T3 门禁</th>
                <th style={{ whiteSpace: "nowrap" }}>操作</th>
              </tr>
            </thead>
            <tbody>
              {(rl?.checkpoints ?? []).slice(0, 6).map((ck) => {
                const cert = Boolean(ck.gauntlet_report?.certified);
                return (
                  <tr key={ck.checkpoint_id}>
                    <td>
                      <div className="rb-mono" style={{ fontWeight: 600, whiteSpace: "nowrap" }}>
                        {ck.checkpoint_id}
                      </div>
                      <div className="rb-muted rb-mono" style={{ fontSize: 11, whiteSpace: "nowrap" }}>
                        {ck.engine} · {ck.action_mode}
                      </div>
                    </td>
                    <td className="rb-mono" style={{ whiteSpace: "nowrap" }}>
                      {(ck.final_success_rate * 100).toFixed(0)}%
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      {ck.gauntlet_report ? (
                        <span className={`rb-pill rb-mono ${cert ? "rb-pill-ok" : "rb-pill-danger"}`}>
                          {cert ? `CERTIFIED ${(ck.gauntlet_report.overall_success_rate * 100).toFixed(0)}%` : "HOLD"}
                        </span>
                      ) : (
                        <span className="rb-pill">待门禁</span>
                      )}
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <div className="rb-row" style={{ gap: 6, flexWrap: "nowrap" }}>
                        <button
                          className="rb-mini-btn"
                          disabled={Boolean(busy)}
                          onClick={() =>
                            void runAction(`g_${ck.checkpoint_id}`, async () => {
                              const res = await client.runRLGauntlet(ck.checkpoint_id, 6);
                              setActiveGauntlet(res.report);
                              setRl(res.summary);
                              setNotice(res.report.summary);
                            })
                          }
                        >
                          <ShieldCheck size={11} />
                          T0–T3 门禁
                        </button>
                        {ck.registered_plugin_id ? (
                          <span className="rb-pill rb-pill-ok rb-mono">{ck.registered_plugin_id}</span>
                        ) : (
                          <button
                            className="rb-mini-btn"
                            disabled={!cert || Boolean(busy)}
                            title={cert ? "一键注册为实时可调用的 Agent & TaskGraph PolicyPlugin" : "需先通过 T0–T3 Sim2Real Gauntlet 门禁"}
                            onClick={() =>
                              void runAction(`reg_${ck.checkpoint_id}`, async () => {
                                const res = await client.registerRLPolicyPlugin(ck.checkpoint_id);
                                setRl(res.summary);
                                await onPluginRegistered();
                                setNotice(`已一键注册为实时策略插件 ${res.plugin_id}，现已在 Agent 与任务图中可用！`);
                              })
                            }
                          >
                            <CheckCircle2 size={11} />
                            注册插件
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
              {(rl?.checkpoints?.length ?? 0) === 0 && (
                <tr>
                  <td colSpan={4} className="rb-muted">
                    暂无 RL 检查点，点击上方「启动 RL 策略训练」即可在 4090 D 显存保护下生成首个残差策略。
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {activeGauntlet && (
          <div className="rb-table-wrap">
            <table className="rb-table rb-mono">
              <thead>
                <tr>
                  <th>Gauntlet 扰动层级 ({activeGauntlet.checkpoint_id})</th>
                  <th style={{ whiteSpace: "nowrap" }}>成功率 SR</th>
                  <th style={{ whiteSpace: "nowrap" }}>峰值力 ADC</th>
                  <th style={{ whiteSpace: "nowrap" }}>越界违规率</th>
                  <th style={{ whiteSpace: "nowrap" }}>结论</th>
                </tr>
              </thead>
              <tbody>
                {activeGauntlet.tiers.map((t) => (
                  <tr key={t.tier}>
                    <td style={{ whiteSpace: "nowrap" }}>{t.tier}</td>
                    <td style={{ whiteSpace: "nowrap" }}>{(t.success_rate * 100).toFixed(1)}%</td>
                    <td style={{ whiteSpace: "nowrap" }}>{t.peak_force_adc.toFixed(0)}</td>
                    <td style={{ whiteSpace: "nowrap" }}>{(t.violation_rate * 100).toFixed(2)}%</td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <span className={`rb-pill ${t.passed ? "rb-pill-ok" : "rb-pill-danger"}`}>
                        {t.passed ? "PASS" : "FAIL"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Card 3: Multi-Device Teleop (v15 5-Line Armor) & Isolated Workers */}
      <div className="rb-mlrl-grid-2">
        <div className="rb-card">
          <div className="rb-card-head">
            <span className="rb-card-title">
              <Gamepad2 size={14} className="rb-text-accent" />
              多源遥操设备矩阵 (v15 5-Line 安全装甲 + 物理驱动)
            </span>
            <div className="rb-row" style={{ gap: 6 }}>
              <button
                className="rb-mini-btn"
                disabled={Boolean(busy)}
                onClick={() =>
                  void runAction("probe_hw", async () => {
                    const r = await client.probeTeleopHardware();
                    setTeleopHw(r.hardware);
                    setNotice(
                      `物理遥操探针: 手柄 ${r.hardware.gamepads_detected.length} · 串口 ${r.hardware.serial_ports_detected.length} · 掌心相机 ${
                        r.hardware.palm_camera_ready ? "READY" : "OFF"
                      }`
                    );
                  })
                }
              >
                <Radar size={11} />
                硬件探针
              </button>
              {teleopHw?.active_stream_device && (
                <button
                  className="rb-mini-btn"
                  disabled={Boolean(busy)}
                  onClick={() =>
                    void runAction("stop_stream", async () => {
                      const r = await client.stopTeleopStream();
                      setTeleopHw(r.hardware);
                      setNotice("已停止物理遥操采集线程。");
                    })
                  }
                >
                  停止采集流
                </button>
              )}
            </div>
          </div>
          {teleopHw && (
            <div className="rb-mono rb-muted" style={{ fontSize: 11, marginBottom: 6 }}>
              HID 手柄: {teleopHw.gamepads_detected.length ? teleopHw.gamepads_detected.join(", ") : "未接入"} · 串口:{" "}
              {teleopHw.serial_ports_detected.length ? teleopHw.serial_ports_detected.join(", ") : "无"} · 掌心视觉:{" "}
              {teleopHw.palm_camera_ready ? "READY" : "OFF"}
              {teleopHw.active_stream_device ? ` · 推流中: ${teleopHw.active_stream_device}` : ""}
            </div>
          )}
          <div className="rb-table-wrap">
            <table className="rb-table">
              <thead>
                <tr>
                  <th>设备</th>
                  <th>链路</th>
                  <th>状态</th>
                  <th>控制</th>
                </tr>
              </thead>
              <tbody>
                {teleopDevices.map((d) => (
                  <tr key={d.device_id}>
                    <td>
                      <div style={{ fontWeight: 500 }}>{d.label}</div>
                      <div className="rb-muted" style={{ fontSize: 11 }}>
                        {d.notes}
                      </div>
                    </td>
                    <td className="rb-mono" style={{ fontSize: 11 }}>
                      {d.transport}
                    </td>
                    <td>
                      <span className={`rb-pill rb-mono ${d.armed ? "rb-pill-ok" : ""}`}>
                        {d.armed ? "ARMED" : "DISARMED"}
                      </span>
                    </td>
                    <td>
                      <div className="rb-row" style={{ gap: 4, flexWrap: "nowrap" }}>
                        {d.device_id === "arm102_leader" && (
                          <input
                            className="rb-input rb-mono"
                            style={{ width: 108, padding: "2px 6px", fontSize: 11 }}
                            title="ARM102 主从臂 USB 串口路径（如 /dev/ttyUSB0 或 /dev/ttyACM0）"
                            placeholder="/dev/ttyUSB0"
                            value={arm102SerialPort}
                            onChange={(e) => setArm102SerialPort(e.target.value)}
                          />
                        )}
                        <button
                          className="rb-mini-btn"
                          disabled={Boolean(busy)}
                          onClick={() =>
                            void runAction(`arm_${d.device_id}`, async () => {
                              if (!d.armed && isRealBackend) {
                                const msg = `即将武装真机遥操设备「${d.label}」，请确认主从姿态已对齐（角差 ≤ 8°）且周围无障碍。`;
                                const ok = onConfirm ? await onConfirm({ title: "真机遥操武装确认", description: msg, tone: "danger" }) : window.confirm(msg);
                                if (!ok) return;
                              }
                              const res = await client.armTeleopDevice({ device_id: d.device_id, arm: !d.armed });
                              setTeleopDevices(res.devices);
                              setNotice(res.summary);
                            })
                          }
                        >
                          {d.armed ? "解除" : "武装"}
                        </button>
                        {d.device_id !== "mobile_6d_pose" && (
                          <button
                            className="rb-mini-btn"
                            disabled={Boolean(busy)}
                            onClick={() =>
                              void runAction(`stream_${d.device_id}`, async () => {
                                if (isRealBackend) {
                                  const msg = `即将启动「${d.label}」硬件拉流并驱动机械臂跟随（经 v15 5-Line 限速过滤），确认继续？`;
                                  const ok = onConfirm ? await onConfirm({ title: "真机遥操拉流确认", description: msg, tone: "danger" }) : window.confirm(msg);
                                  if (!ok) return;
                                }
                                const serial = d.device_id === "arm102_leader" ? arm102SerialPort.trim() : "";
                                const res = await client.startTeleopStream(d.device_id, serial);
                                setTeleopHw(res.hardware);
                                setNotice(`已启动 ${d.label} 硬件采集线程（全量经 v15 5-Line 限速过滤）。`);
                              })
                            }
                          >
                            拉流
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rb-card">
          <div className="rb-card-head">
            <span className="rb-card-title">
              <Cpu size={14} className="rb-text-accent" />
              隔离 Worker 沙箱 (.envs/workers/*)
            </span>
            <span className="rb-pill rb-mono">{workers.length} 清单就绪</span>
          </div>
          <div className="rb-table-wrap">
            <table className="rb-table rb-mono">
              <thead>
                <tr>
                  <th>Worker</th>
                  <th>Py / VRAM</th>
                  <th>状态 / 装机</th>
                </tr>
              </thead>
              <tbody>
                {workers.map((w) => (
                  <tr key={w.name}>
                    <td title={w.install_command}>
                      <div style={{ fontWeight: 500 }}>{w.name}</div>
                      <div className="rb-muted" style={{ fontSize: 10 }}>
                        {w.role}
                      </div>
                    </td>
                    <td>
                      {w.python_version} · {Math.round(w.vram_mb / 1024)}G
                    </td>
                    <td>
                      <div className="rb-row" style={{ gap: 4, flexWrap: "nowrap" }}>
                        <span className={`rb-pill ${w.installed ? "rb-pill-ok" : ""}`}>
                          {w.installed ? "READY" : "ON-DEMAND"}
                        </span>
                        <button
                          className="rb-mini-btn"
                          disabled={Boolean(busy)}
                          title="预览一键隔离环境装机命令 (rebot worker init)"
                          onClick={() =>
                            void runAction(`prov_${w.name}`, async () => {
                              const res = await client.provisionWorker(w.name, true);
                              const cmds = (res.commands as string[] | undefined)?.join(" && ") || w.install_command;
                              setNotice(`[Worker ${w.name}] 隔离装机命令: rebot worker init ${w.name} (${cmds})`);
                            })
                          }
                        >
                          装机指引
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
