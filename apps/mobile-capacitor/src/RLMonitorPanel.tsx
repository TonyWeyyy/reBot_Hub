import React, { useCallback, useEffect, useState } from "react";
import { Brain, CheckCircle2, RefreshCw, ShieldCheck, Sparkles } from "lucide-react";
import type { HubStateSnapshot, MLOpsSummary, RLSummary, ReBotClient } from "@rebot/protocol-sdk";

interface RLMonitorPanelProps {
  client: ReBotClient;
  snapshot: HubStateSnapshot | null;
  onHaptic: (pattern: number | number[]) => void;
}

const MiniSpark: React.FC<{ values: number[]; color: string; label: string }> = ({ values, color, label }) => {
  if (!values.length) return null;
  const w = 156;
  const h = 38;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(1e-5, max - min);
  const pts = values
    .map((v, i) => {
      const x = values.length === 1 ? w / 2 : (i / (values.length - 1)) * (w - 6) + 3;
      const y = h - 5 - ((v - min) / span) * (h - 10);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <div className="rm-stat" style={{ gap: 4 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "var(--muted)" }} className="rm-mono">
        <span>{label}</span>
        <strong>{values[values.length - 1]?.toFixed(2)}</strong>
      </div>
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: h, display: "block" }}>
        <polyline fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" points={pts} />
      </svg>
    </div>
  );
};

export const RLMonitorPanel: React.FC<RLMonitorPanelProps> = ({ client, snapshot, onHaptic }) => {
  const [rl, setRl] = useState<RLSummary | null>(null);
  const [mlops, setMlops] = useState<MLOpsSummary | null>(null);
  const [busy, setBusy] = useState("");
  const [notice, setNotice] = useState("");

  const refresh = useCallback(async () => {
    try {
      const [r, m] = await Promise.all([client.getRLSummary(), client.getMLOpsSummary()]);
      setRl(r);
      setMlops(m);
    } catch {
      setRl(null);
      setMlops(null);
    }
  }, [client]);

  useEffect(() => {
    void refresh();
    const t = window.setInterval(() => void refresh(), 5000);
    return () => window.clearInterval(t);
  }, [refresh]);

  const vram = snapshot?.vram_status ?? rl?.vram;
  const usedGb = vram?.hw_used_mb == null ? null : Math.round(vram.hw_used_mb / 1024);
  const totalGb = vram?.total_mb ? Math.round(vram.total_mb / 1024) : null;
  const ww = snapshot?.world_watcher;
  const latestRl = rl?.jobs?.[0] ?? null;
  const latestBc = mlops?.jobs?.[0] ?? null;

  return (
    <>
      <section className="rm-card">
        <div className="rm-card-head">
          <span className="rm-card-title">
            <Brain size={14} />
            显存与 RL 训练监控
          </span>
          <button className="rm-btn" style={{ padding: "4px 8px", fontSize: 11 }} onClick={() => void refresh()}>
            <RefreshCw size={11} />
            刷新
          </button>
        </div>

        <div className="rm-stat-row">
          <div className="rm-stat">
            <span className="rm-stat-k">GPU 显存</span>
            <span className="rm-stat-v rm-mono">
              {vram?.cloud_failover_active ? "云端热备" : usedGb == null || totalGb == null ? "未知" : `${usedGb}/${totalGb} GB`}
            </span>
          </div>
          <div className="rm-stat">
            <span className="rm-stat-k">RL 认证策略</span>
            <span className="rm-stat-v rm-mono">
              {rl ? [rl.certified_count, rl.checkpoints.length].join(" / ") : "未知"}
            </span>
          </div>
          <div className="rm-stat">
            <span className="rm-stat-k">WorldWatcher</span>
            <span className="rm-stat-v rm-mono">
              {!ww ? "未知" : ww.enabled === false ? "OFF" : ww?.paused ? "PAUSE" : `3Hz #${ww?.tick_count ?? 0}`}
            </span>
          </div>
        </div>

        <div className="rm-grid-2">
          <button
            className="rm-btn rm-btn-primary"
            disabled={Boolean(busy)}
            onClick={async () => {
              setBusy("hil");
              onHaptic(25);
              try {
                const res = await client.startRLTraining({
                  task_name: "pick_blue_cup_hil",
                  engine: "hil_serl_online",
                  action_mode: "residual_over_bc",
                  total_iterations: 6,
                  synchronous: true,
                });
                setRl(res.summary);
                setNotice("HIL-SERL 在线训练完成，已生成新残差检查点！");
                onHaptic([25, 30, 40]);
              } catch (err) {
                setNotice(String(err));
              } finally {
                setBusy("");
              }
            }}
          >
            <Sparkles size={13} />
            {busy === "hil" ? "训练中..." : "HIL-SERL 训练"}
          </button>

          <button
            className="rm-btn"
            disabled={Boolean(busy)}
            onClick={async () => {
              setBusy("bc");
              onHaptic(20);
              try {
                const res = await client.exportLeRobot({
                  version: "v3.0",
                  tactile_mode: "summary_vector",
                  demogen_factor: 2,
                });
                setMlops(res.summary);
                setNotice(`已导出 LeRobot v3.0 (${res.report.episode_count} eps)`);
              } catch (err) {
                setNotice(String(err));
              } finally {
                setBusy("");
              }
            }}
          >
            {busy === "bc" ? "导出中..." : "导出 LeRobot v3"}
          </button>
        </div>

        {(latestRl || latestBc) && (
          <div className="rm-grid-2">
            {latestRl && <MiniSpark values={latestRl.reward_history} color="#0F172A" label="RL Reward" />}
            {latestRl && <MiniSpark values={latestRl.success_history} color="#059669" label="Rollout SR" />}
            {!latestRl && latestBc && <MiniSpark values={latestBc.loss_history} color="#2563EB" label="BC Loss" />}
          </div>
        )}

        {notice && (
          <div className="rm-log-item rm-mono" style={{ fontSize: 11.5 }}>
            {notice}
          </div>
        )}
      </section>

      <section className="rm-card">
        <div className="rm-card-head">
          <span className="rm-card-title">
            <ShieldCheck size={14} />
            RL 检查点 · T0–T3 门禁与一键上岗
          </span>
          <span className="rm-pill rm-mono">已注册 {rl?.registered_plugin_count ?? 0}</span>
        </div>

        {(rl?.checkpoints ?? []).slice(0, 4).map((ck) => {
          const cert = Boolean(ck.gauntlet_report?.certified);
          return (
            <div key={ck.checkpoint_id} className="rm-log-item" style={{ gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                <strong className="rm-mono" style={{ fontSize: 11.5 }}>{ck.checkpoint_id}</strong>
                <span className={`rm-pill rm-mono ${cert ? "ok" : ""}`}>
                  {cert ? `PASS ${((ck.gauntlet_report?.overall_success_rate ?? 0) * 100).toFixed(0)}%` : "待门禁"}
                </span>
              </div>
              <div style={{ fontSize: 11, color: "var(--muted)" }} className="rm-mono">
                {ck.engine} · {ck.action_mode} · SR {(ck.final_success_rate * 100).toFixed(0)}%
              </div>
              <div className="rm-grid-2">
                <button
                  className="rm-btn"
                  style={{ fontSize: 11.5, padding: "6px 8px" }}
                  disabled={Boolean(busy)}
                  onClick={async () => {
                    setBusy(`g_${ck.checkpoint_id}`);
                    try {
                      const res = await client.runRLGauntlet(ck.checkpoint_id, 6);
                      setRl(res.summary);
                      setNotice(res.report.summary);
                      onHaptic(res.report.certified ? [30, 30, 50] : [100, 40, 100]);
                    } catch (err) {
                      setNotice(`门禁运行失败: ${String(err)}`);
                    } finally {
                      setBusy("");
                    }
                  }}
                >
                  <ShieldCheck size={12} />
                  T0–T3 门禁
                </button>
                {ck.registered_plugin_id ? (
                  <span className="rm-pill ok rm-mono" style={{ justifyContent: "center" }}>
                    {ck.registered_plugin_id}
                  </span>
                ) : (
                  <button
                    className="rm-btn rm-btn-primary"
                    style={{ fontSize: 11.5, padding: "6px 8px" }}
                    disabled={!cert || Boolean(busy)}
                    onClick={async () => {
                      setBusy(`r_${ck.checkpoint_id}`);
                      try {
                        const res = await client.registerRLPolicyPlugin(ck.checkpoint_id);
                        setRl(res.summary);
                        setNotice(`已注册实时插件 ${res.plugin_id}`);
                        onHaptic([30, 20, 45]);
                      } catch (err) {
                        setNotice(`注册插件失败: ${String(err)}`);
                      } finally {
                        setBusy("");
                      }
                    }}
                  >
                    <CheckCircle2 size={12} />
                    注册插件
                  </button>
                )}
              </div>
            </div>
          );
        })}

        {(rl?.checkpoints?.length ?? 0) === 0 && (
          <div style={{ fontSize: 12, color: "var(--muted)" }}>
            暂无 RL 检查点，点上方「HIL-SERL 训练」即可随时在手机端发起一轮残差策略训练。
          </div>
        )}
      </section>
    </>
  );
};
