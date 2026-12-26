import React, { useState } from "react";
import {
  AlertTriangle,
  Camera,
  Check,
  CheckCircle2,
  Copy,
  Crosshair,
  FolderOpen,
  Play,
  ShieldAlert,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import type {
  ExecutionMode,
  HandEyeGrade,
  HandEyeSessionState,
  HandEyeSolveResponse,
  ReBotClient,
} from "@rebot/protocol-sdk";

function IntrinsicsWizard({client, camId, ready}: {client:ReBotClient;camId:string;ready?:boolean}) {
  const [mm, setMm] = useState(20);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const board = '<svg xmlns="http://www.w3.org/2000/svg" width="'+(mm*12)+'mm" height="'+(mm*9)+'mm" viewBox="0 0 12 9"><rect width="12" height="9" fill="white"/>'+
    Array.from({length:70},(_,i)=> (i+Math.floor(i/10))%2===0 ? '<rect x="'+(i%10+1)+'" y="'+(Math.floor(i/10)+1)+'" width="1" height="1"/>':'').join("")+'</svg>';
  async function act(action:string,file?:File) {
    setBusy(true);
    try {
      const r = await client.checkerboard(camId, action, mm, file ? JSON.parse(await file.text()) : undefined);
      setNote("已采 "+r.count+" 组 · 覆盖 "+r.coverage+"/9 格"+(r.intrinsics ? " · 已绑定"+(r.intrinsics.rms_px != null ? " · 误差 "+r.intrinsics.rms_px.toFixed(2)+" px":""):""));
    } catch(err) { setNote(formatErr(err)); } finally { setBusy(false); }
  }
  return <details open={!ready} className="rb-stack">
    <summary>USB 相机内参 · {ready ? "已绑定" : "请先标定或导入"}</summary>
    <p>按原尺寸横向打印 10×7 格棋盘。量取单格边长，保持相机固定，移动棋盘至画面中央及四周，分别向左右、上下倾斜。完整入镜，至少采集 12 组并覆盖 5 格。</p>
    <div className="rb-row" style={{flexWrap:"wrap"}}>
      <label>方格 mm <input type="number" style={{width:65}} min={5} max={80} value={mm} onChange={e=>setMm(+e.target.value)}/></label>
      <a download="rebot-checkerboard.svg" href={"data:image/svg+xml;charset=utf-8,"+encodeURIComponent(board)}>下载打印棋盘</a>
      {Object.entries({capture:"采集棋盘",solve:"求解并绑定",reset:"重新采集",status:"查看进度"}).map(([key,label])=>
        <button key={key} className="rb-mini-btn" disabled={busy} onClick={()=>void act(key)}>{label}</button>)}
    </div>
    <small>导入 JSON 需包含 serial、width、height、camera_matrix、dist_coeffs。更换内参会清空当前相机的旧手眼样本。</small>
    <input type="file" accept=".json" disabled={busy} onChange={e=>{const f=e.target.files?.[0];if(f) void act("import",f)}}/>
    <div role="status">{busy?"处理中…":note}</div>
  </details>;
}

interface HandEyeLiveMonitorProps {
  client: ReBotClient;
  session: HandEyeSessionState;
  executionMode: ExecutionMode;
  backend?: string;
  onSessionUpdate?: (next: HandEyeSessionState) => void;
  onSolved?: (res: HandEyeSolveResponse) => void;
  onConfirmStartAuto?: () => Promise<boolean>;
}

function formatErr(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err);
  try {
    const idx = raw.indexOf("{");
    if (idx >= 0) {
      const parsed = JSON.parse(raw.slice(idx)) as { detail?: string };
      if (parsed.detail) return parsed.detail;
    }
  } catch {
    /* keep raw */
  }
  return raw;
}

const GRADE_META: Record<HandEyeGrade, { label: string; cls: string }> = {
  EXCELLENT: { label: "优秀 · EXCELLENT", cls: "is-excellent" },
  GOOD: { label: "良好 · GOOD", cls: "is-good" },
  ACCEPTABLE: { label: "合格 · ACCEPTABLE", cls: "is-acceptable" },
  FAIL: { label: "不合格 · FAIL", cls: "is-fail" },
};

export const HandEyeLiveMonitor: React.FC<HandEyeLiveMonitorProps> = ({
  client,
  session,
  executionMode,
  backend = "mujoco",
  onSessionUpdate,
  onSolved,
  onConfirmStartAuto,
}) => {
  const [busy, setBusy] = useState("");
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [copiedPath, setCopiedPath] = useState(false);

  const camId = session.cam_id || (session.mode === "eye_to_hand" ? "front_rgb" : "wrist_rgbd");
  const isEth = session.mode === "eye_to_hand";
  const isAuto = session.workflow_mode === "auto";
  const gravityGated = backend === "real" && Boolean(session.gravity_stale);
  const unboundShared = backend === "real" && Boolean(session.saved_shared) && session.assembly_bound === false;
  const liveDet = session.live_detection;
  const lastResult = session.last_result;
  const evalData = lastResult?.evaluation;
  const errBySample = new Map<number, { pos_err_mm: number; rot_err_deg: number; is_outlier: boolean }>();
  if (evalData?.per_sample_errors) {
    for (const item of evalData.per_sample_errors) {
      errBySample.set(item.sample_idx, item);
    }
  }

  const streamUrl = `${client.baseUrl}/stream/camera/${encodeURIComponent(camId)}?overlay=handeye`;

  const runAction = async (key: string, fn: () => Promise<void>) => {
    setBusy(key);
    setMsg(null);
    try {
      await fn();
    } catch (err) {
      setMsg({ ok: false, text: formatErr(err) });
    } finally {
      setBusy("");
    }
  };

  const handleCopyPath = (pathText: string) => {
    try {
      void navigator.clipboard.writeText(pathText);
      setCopiedPath(true);
      setTimeout(() => setCopiedPath(false), 1600);
    } catch {
      /* ignore */
    }
  };

  return (
    <div className="rb-card rb-he-monitor">
      <div className="rb-card-head">
        <span className="rb-card-title">
          <Crosshair size={14} className="rb-text-accent" />
          手眼标定实时标注监控
          <span className="rb-pill rb-mono rb-pill-accent">{isEth ? "眼在手外 ETH" : "眼在手上 EIH"}</span>
          <span className="rb-pill rb-mono">{camId}</span>
        </span>
        <div className="rb-row" style={{ gap: 5 }}>
          <span className={`rb-pill rb-mono ${liveDet?.detected ? "rb-pill-ok" : "rb-pill-warn"}`}>
            <span className={`rb-he-dot ${liveDet?.detected ? "is-live" : ""}`} />
            {liveDet?.detected
              ? `ID=${liveDet.marker_id ?? 0} · Z=${(liveDet.distance_m ?? 0).toFixed(3)}m`
              : "等待 ArUco"}
          </span>
          <button
            type="button"
            className="rb-icon-btn"
            title="收起实时手眼监控"
            onClick={() => void runAction("close", async () => {
              const r = await client.updateHandEyeSession({ active: false });
              onSessionUpdate?.(r.handeye_session);
            })}
          >
            <X size={13} />
          </button>
        </div>
      </div>

      {/* Live Annotated Camera Feed */}
      <div className="rb-he-video-wrap">
        <img src={streamUrl} alt={`${camId} live ArUco calibration stream`} className="rb-he-video" />
        <div className="rb-he-video-bar rb-mono">
          <span>
            {liveDet?.detected
              ? `✅ ArUco 检出 · 边长 ${(session.marker_size_m * 1000).toFixed(0)}mm · 清晰度 ${liveDet.sharpness.toFixed(0)}${
                  liveDet.depth_refined ? " · 深度增强" : ""
                }`
              : `⏳ ${liveDet?.hint || "请将 ArUco 标定板移入相机画面"}`}
          </span>
          <span>
            样本 {session.valid_count}/{session.sample_count}
          </span>
        </div>
      </div>

      {/* Placement & Workflow Guidance Banner */}
      <div className="rb-he-hint-banner">
        <Sparkles size={12} style={{ flexShrink: 0 }} />
        <span>
          {isEth
            ? "眼在手外 (ETH)：请将 ArUco 标定板刚性固定/夹持在机械臂末端，面向外部相机。"
            : isAuto
            ? "自动标定提示：请将 ArUco 标定板平放到机械臂正前方约 40 cm 左右的桌面（无反光），确认绿框后启动多角度自动扫描。"
            : "手动拖拽提示：开启「重力补偿自由拖动」后，用手摆出 6~8 个不同高度与倾斜视角，点击「采集」或按 Space 键采帧。"}
        </span>
      </div>

      {gravityGated && (
        <div className="rb-sdui-inline-status is-warn">
          <ShieldAlert size={12} style={{ flexShrink: 0 }} />
          <span>
            当前装配重力补偿待复核（gravity_stale=True），L0 暂禁真机自由拖动与自动多视角运动。请先完成受保护的重力补偿验证，或先失能电机、人工托举摆姿后直接点击「采集样本」完成手动标定。
          </span>
        </div>
      )}

      {unboundShared && (
        <div className="rb-sdui-inline-status is-warn">
          <AlertTriangle size={12} style={{ flexShrink: 0 }} />
          <span>
            检测到历史共享标定，但未绑定当前装配/相机（assembly_bound=False），真机手掌追踪与视觉抓取无法直接复用；请重新采集 ≥4 组样本并求解绑定。
          </span>
        </div>
      )}

      {/* Auto Calibration Progress & Terminal Failure/Cancel Banner */}
      {session.auto_progress && (session.auto_running || session.auto_progress.active) && (
        <div className="rb-he-progress">
          <div className="rb-row" style={{ justifyContent: "space-between", fontSize: 11 }}>
            <span>{session.auto_progress.message}</span>
            <span className="rb-mono">
              {session.auto_progress.current}/{session.auto_progress.total}
            </span>
          </div>
          <div className="rb-he-progress-track">
            <div
              className="rb-he-progress-fill"
              style={{
                width: `${Math.min(
                  100,
                  Math.round(
                    (session.auto_progress.current / Math.max(1, session.auto_progress.total)) * 100
                  )
                )}%`,
              }}
            />
          </div>
        </div>
      )}
      {!session.auto_running &&
        !session.auto_progress?.active &&
        session.auto_progress &&
        (session.auto_progress.status === "failed" || session.auto_progress.status === "cancelled") &&
        !msg && (
          <div className="rb-sdui-inline-status is-warn">
            <AlertTriangle size={12} />
            <span>{session.auto_progress.message}</span>
          </div>
        )}

      {isEth && backend==="real" && <IntrinsicsWizard key={camId} client={client} camId={camId} ready={session.intrinsics_ready}/>}
      {isAuto && backend==="real" && !session.auto_running && <div className="rb-stack">
        <span>{session.drag_active ? "拖动机械臂至同一标记完整可见，扶稳后记录起点。记录会退出拖动。" :
          session.anchor_previewed ? "已预演。确认净空并移开双手，再批准执行。" :
          session.anchor_recorded ? "起点已记录，请点击 3D 预演并核对完整路径。" : "先开启自由拖动，将标记移到画面中央。"}</span>
        <div className="rb-row">
          <button className="rb-btn" disabled={!!busy || gravityGated || (isEth && !session.intrinsics_ready)}
            onClick={()=>void runAction("anchor",async()=>{
              const r = session.drag_active ? await client.recordHandEyeAnchor() : await client.enterHandEyeDrag();
              onSessionUpdate?.(r.handeye_session);
            })}>{session.drag_active ? "记录初始位置" : "开启自由拖动"}</button>
          {session.drag_active && <button className="rb-btn" disabled={!!busy} onClick={()=>void runAction("exit",async()=>{
            onSessionUpdate?.((await client.exitHandEyeDrag()).handeye_session);
          })}>退出拖动</button>}
        </div>
      </div>}
      {/* Quick Control Bar inside Monitor */}
      <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
        {isAuto ? (
          <>
            {session.auto_running ? (
              <button
                type="button"
                className="rb-btn rb-btn-danger"
                disabled={Boolean(busy)}
                onClick={() =>
                  void runAction("auto_cancel", async () => {
                    const r = await client.cancelAutoHandEye();
                    onSessionUpdate?.(r.handeye_session);
                    setMsg({ ok: false, text: "已停止自动手眼标定" });
                  })
                }
              >
                <Square size={12} />
                停止自动标定
              </button>
            ) : (
              <>
                <button
                  type="button"
                  className="rb-btn rb-btn-primary"
                  disabled={Boolean(busy) || gravityGated || (backend==="real" && !session.anchor_previewed)}
                  title={
                    gravityGated
                      ? "当前装配重力补偿待复核（gravity_stale=True），暂禁真机自动多视角标定；请先完成重力验证或使用「3D 预演」/失能手动采帧"
                      : undefined
                  }
                  onClick={() =>
                    void runAction("auto", async () => {
                      if (backend === "real" && onConfirmStartAuto) {
                        const ok = await onConfirmStartAuto();
                        if (!ok) return;
                      }
                      const targetExecMode: ExecutionMode =
                        backend === "real" ? (executionMode === "REAL_STEP" ? "REAL_STEP" : "REAL_AUTO") : "SIM_RUN";
                      const r = await client.startAutoHandEye({
                        mode: session.mode,
                        cam_id: camId,
                        marker_size_m: session.marker_size_m,
                        aruco_dict: session.aruco_dict,
                        execution_mode: targetExecMode,
                        clear_existing: true,
                      });
                      onSessionUpdate?.(r.handeye_session);
                      setMsg({
                        ok: true,
                        text:
                          backend === "real" && executionMode === "REAL_DRY_RUN"
                            ? "已切换实机连续模式 (REAL_AUTO) 启动多角度自动标定（以已记录起点为中心）"
                            : "已启动多角度自动手眼标定（以当前/正前方 40cm 视角为锚点）",
                      });
                    })
                  }
                >
                  <Play size={12} />
                  一键自动多视角标定
                </button>
                <button
                  type="button"
                  className="rb-mini-btn"
                  disabled={Boolean(busy) || (backend==="real" && !session.anchor_recorded)}
                  title="仅在 3D 数字孪生中预演自动多视角扫描轨迹，不动真机"
                  onClick={() =>
                    void runAction("auto_preview", async () => {
                      const r = await client.startAutoHandEye({
                        mode: session.mode,
                        cam_id: camId,
                        marker_size_m: session.marker_size_m,
                        aruco_dict: session.aruco_dict,
                        execution_mode: "REAL_DRY_RUN",
                        clear_existing: false,
                      });
                      onSessionUpdate?.(r.handeye_session);
                      setMsg({ ok: true, text: "正在预检路径，请等待预演完成后到「3D 数字孪生」核对" });
                    })
                  }
                >
                  3D 预演
                </button>
              </>
            )}
          </>
        ) : (
          <>
            {!session.drag_active ? (
              <button
                type="button"
                className="rb-btn rb-btn-primary"
                disabled={Boolean(busy) || gravityGated}
                title={
                  gravityGated
                    ? "当前装配重力补偿待复核（gravity_stale=True），暂禁真机自由拖动；请先完成重力验证，或失能后人工托举摆姿并点击「采集样本」"
                    : undefined
                }
                onClick={() =>
                  void runAction("drag_on", async () => {
                    const r = await client.enterHandEyeDrag();
                    onSessionUpdate?.(r.handeye_session);
                    setMsg({ ok: true, text: "已开启纯重力补偿自由拖动，请用手摆姿并按 Space 或点「采集当前样本」" });
                  })
                }
              >
                开启重力补偿拖动
              </button>
            ) : (
              <button
                type="button"
                className="rb-btn rb-btn-danger"
                disabled={Boolean(busy)}
                onClick={() =>
                  void runAction("drag_off", async () => {
                    const r = await client.exitHandEyeDrag();
                    onSessionUpdate?.(r.handeye_session);
                    setMsg({ ok: true, text: "已原地锁紧机械臂 (HOLD_GRAVITY)" });
                  })
                }
              >
                锁定当前位置
              </button>
            )}
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              disabled={Boolean(busy)}
              onClick={() =>
                void runAction("cap", async () => {
                  const r = await client.captureHandEyeSample({
                    cam_id: camId,
                    mode: session.mode,
                    marker_size_m: session.marker_size_m,
                    aruco_dict: session.aruco_dict,
                  });
                  if (r.handeye_session) onSessionUpdate?.(r.handeye_session);
                  setMsg({
                    ok: r.marker_detected,
                    text: r.marker_detected
                      ? `已采集样本 #${r.sample?.sample_idx ?? session.sample_count + 1} (ID=${r.sample?.marker_id ?? 0})`
                      : "已记录机械臂位姿，但未检测到 ArUco 板（建议删除该无效样本后重采）",
                  });
                })
              }
            >
              <Camera size={12} />
              采集样本 {session.drag_active ? "(Space)" : ""}
            </button>
          </>
        )}

        <button
          type="button"
          className="rb-btn rb-btn-primary"
          disabled={
            Boolean(busy) ||
            (backend === "real"
              ? (session.valid_count ?? session.sample_count) < (session.mode === "eye_to_hand" ? 6 : 4)
              : session.sample_count < (session.mode === "eye_to_hand" ? 6 : 4))
          }
          onClick={() =>
            void runAction("solve", async () => {
              const res = await client.solveHandEye({
                mode: session.mode,
                cam_id: camId,
                auto_sample_if_insufficient: false,
                marker_size_m: session.marker_size_m,
                aruco_dict: session.aruco_dict,
              });
              onSolved?.(res);
              setMsg({
                ok: res.calibrated,
                text: `解算完成：${res.grade ?? "GOOD"} · 位置 RMSE ${(res.residual_pos_rmse_m * 1000).toFixed(2)} mm`,
              });
            })
          }
        >
          求解并评判
        </button>
      </div>

      {msg && (
        <div className={`rb-sdui-inline-status ${msg.ok ? "is-ok" : "is-warn"}`}>
          {msg.ok ? <CheckCircle2 size={12} /> : <AlertTriangle size={12} />}
          <span>{msg.text}</span>
        </div>
      )}

      {/* Sample Table with Single-Sample Delete */}
      {session.samples && session.samples.length > 0 && (
        <div className="rb-he-samples-box">
          <div className="rb-he-samples-head rb-mono">
            <span>已采样本明细 ({session.samples.length} 组 · 有效 {session.valid_count} 组)</span>
            <button
              type="button"
              className="rb-mini-btn"
              disabled={Boolean(busy)}
              onClick={() =>
                void runAction("clear", async () => {
                  await client.clearHandEyeSamples(session.mode, camId);
                  const r = await client.getHandEyeSession();
                  onSessionUpdate?.(r.handeye_session);
                })
              }
            >
              全部清空
            </button>
          </div>
          <div className="rb-he-samples-list rb-mono">
            {session.samples.map((s) => {
              const sErr = errBySample.get(s.sample_idx);
              const isOutlier = Boolean(sErr?.is_outlier);
              return (
                <div key={`${s.sample_idx}_${s.ts}`} className={`rb-he-sample-row ${isOutlier ? "is-outlier" : ""}`}>
                  <span>#{s.sample_idx}</span>
                  <span className={s.marker_detected ? "rb-text-ok" : "rb-text-warn"}>
                    {s.marker_detected ? `ID=${s.marker_id ?? 0}` : "未检出"}
                  </span>
                  <span>
                    {s.marker_cam_xyz && s.marker_cam_xyz.length >= 3
                      ? `Z=${Number(s.marker_cam_xyz[2]).toFixed(3)}m`
                      : "-"}
                  </span>
                  <span>{s.source === "auto" ? "自动" : "手动"}</span>
                  <span>
                    {sErr
                      ? `${sErr.pos_err_mm.toFixed(1)}mm / ${sErr.rot_err_deg.toFixed(1)}°${isOutlier ? " 离群!" : ""}`
                      : s.depth_refined
                      ? "深度增强"
                      : "-"}
                  </span>
                  <button
                    type="button"
                    className="rb-icon-btn"
                    title={`删除样本 #${s.sample_idx}`}
                    disabled={Boolean(busy)}
                    onClick={() =>
                      void runAction(`del_${s.sample_idx}`, async () => {
                        const r = await client.deleteHandEyeSample(s.sample_idx, session.mode, camId);
                        onSessionUpdate?.(r.handeye_session);
                      })
                    }
                  >
                    <Trash2 size={11} />
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* 6-Dimensional 4-Tier Quality Evaluation Report */}
      {evalData && lastResult && (
        <div className={`rb-he-eval-card ${GRADE_META[evalData.grade]?.cls || ""}`}>
          <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
            <span className="rb-he-grade-badge rb-mono">
              {evalData.grade === "FAIL" ? <ShieldAlert size={13} /> : <CheckCircle2 size={13} />}
              {GRADE_META[evalData.grade]?.label || evalData.grade}
            </span>
            <span className="rb-pill rb-mono">
              {lastResult.saved_to_shared
                ? "已写入共享库并热生效"
                : lastResult.protected_existing
                ? "已保护原有效标定不被覆盖"
                : "仅保存历史快照"}
            </span>
          </div>

          <div className="rb-he-eval-grid rb-mono">
            <div>
              <span className="rb-muted">位置 RMSE</span>
              <b>{evalData.pos_rmse_mm.toFixed(2)} mm</b>
            </div>
            <div>
              <span className="rb-muted">旋转 RMSE</span>
              <b>{evalData.rot_rmse_deg.toFixed(2)}°</b>
            </div>
            <div>
              <span className="rb-muted">视角旋转跨度</span>
              <b>{evalData.rot_span_deg.toFixed(1)}°</b>
            </div>
            <div>
              <span className="rb-muted">有效样本数</span>
              <b>{evalData.sample_count} 组</b>
            </div>
            <div>
              <span className="rb-muted">物理合理性</span>
              <b>{evalData.physical_sanity_ok ? "正常" : "异常"}</b>
            </div>
            <div>
              <span className="rb-muted">最大单点误差</span>
              <b>{evalData.max_pos_err_mm.toFixed(2)} mm</b>
            </div>
          </div>

          {evalData.recommendations && evalData.recommendations.length > 0 && (
            <ul className="rb-he-eval-recs">
              {evalData.recommendations.map((rec, i) => (
                <li key={i}>{rec}</li>
              ))}
            </ul>
          )}

          {(lastResult.shared_file_path || lastResult.shared_dir) && (
            <div className="rb-he-shared-path rb-mono">
              <FolderOpen size={12} style={{ flexShrink: 0 }} />
              <span title={lastResult.shared_file_path || lastResult.shared_dir}>
                共享位置: {lastResult.shared_file_path || lastResult.shared_dir}
              </span>
              <button
                type="button"
                className="rb-mini-btn"
                onClick={() => handleCopyPath(lastResult.shared_file_path || lastResult.shared_dir || "")}
              >
                {copiedPath ? <Check size={10} /> : <Copy size={10} />}
                {copiedPath ? "已复制" : "复制"}
              </button>
            </div>
          )}

          <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
            {evalData.worst_sample_idx !== null && session.sample_count > 4 && (
              <button
                type="button"
                className="rb-mini-btn"
                disabled={Boolean(busy)}
                onClick={() =>
                  void runAction("drop_worst", async () => {
                    const delRes = await client.deleteHandEyeSample(
                      evalData.worst_sample_idx!,
                      session.mode,
                      camId
                    );
                    onSessionUpdate?.(delRes.handeye_session);
                    const solved = await client.solveHandEye({
                      mode: session.mode,
                      cam_id: camId,
                      auto_sample_if_insufficient: false,
                      marker_size_m: session.marker_size_m,
                      aruco_dict: session.aruco_dict,
                    });
                    onSolved?.(solved);
                  })
                }
              >
                剔除最差样本 (#{evalData.worst_sample_idx}) 并重算
              </button>
            )}
            {evalData.grade === "FAIL" && !lastResult.saved_to_shared && (
              <button
                type="button"
                className="rb-mini-btn"
                disabled={Boolean(busy)}
                onClick={() =>
                  void runAction("force_save", async () => {
                    const solved = await client.solveHandEye({
                      mode: session.mode,
                      cam_id: camId,
                      auto_sample_if_insufficient: false,
                      force_save: true,
                      marker_size_m: session.marker_size_m,
                      aruco_dict: session.aruco_dict,
                    });
                    onSolved?.(solved);
                  })
                }
              >
                仍强制覆盖共享库
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
