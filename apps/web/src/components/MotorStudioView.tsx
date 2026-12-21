import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RightWallAcceptance } from "./RightWallAcceptance";
import { createPortal } from "react-dom";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Copy,
  Cpu,
  Download,
  Lock,
  Play,
  Plus,
  Power,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Square,
  Terminal,
  Unlock,
  Upload,
  Wrench,
  X,
} from "lucide-react";
import type {
  SafetyStatus,
  MotorCardInfo,
  MotorParamSpec,
  MotorStudioCatalog,
  MotorStudioStatus,
  ReBotClient,
} from "@rebot/protocol-sdk";

const reading = (value: number | null, digits: number, unit = "") =>
  value != null && Number.isFinite(value) ? value.toFixed(digits) + unit : "—";

interface MotorStudioViewProps {
  safety?: SafetyStatus;
  real?: boolean;
  client: ReBotClient;
  onOpenCalibration?: () => void;
}

export const MotorStudioView: React.FC<MotorStudioViewProps> = ({ client, safety, real, onOpenCalibration }) => {
  const [status, setStatus] = useState<MotorStudioStatus | null>(null);
  const [catalog, setCatalog] = useState<MotorStudioCatalog | null>(null);
  const [viewMode, setViewMode] = useState<"arm" | "general">("arm");
  const [channel, setChannel] = useState("can0");
  const [transport, setTransport] = useState("socketcan");
  const [selectedKey, setSelectedKey] = useState<string>("robstride:1");

  // General scan & manual card state
  const [scanVendor, setScanVendor] = useState("robstride");
  const [scanModel, setScanModel] = useState("rs-00");
  const [scanStart, setScanStart] = useState(1);
  const [scanEnd, setScanEnd] = useState(7);
  const [scanHostIds, setScanHostIds] = useState("0xFD,0xFF,0xFE");
  const [manualVendor, setManualVendor] = useState("robstride");
  const [manualModel, setManualModel] = useState("rs-00");
  const [manualId, setManualId] = useState(8);
  const [manualMasterId, setManualMasterId] = useState("0xFD");

  // Self-check, modals, & feedback
  const [busy, setBusy] = useState("");
  const [bannerMsg, setBannerMsg] = useState("");
  const [errMsg, setErrMsg] = useState("");
  const [guideOpen, setGuideOpen] = useState(false);
  const [zeroModalIds, setZeroModalIds] = useState<number[] | null>(null);
  const [zeroConfirmed, setZeroConfirmed] = useState(false);
  const [confirmOp, setConfirmOp] = useState<
    | null
    | { kind: "write_defaults" }
    | { kind: "import_tsv"; filename: string; text: string }
  >(null);
  const [selfCheck, setSelfCheck] = useState<{
    ok: boolean;
    source: string;
    summary: Record<string, number>;
    items: Array<{ name: string; status: string; detail: string; hint: string }>;
  } | null>(null);

  // Selected motor control & register inspector state
  const [ctrlMode, setCtrlMode] = useState("mit");
  const [targetPos, setTargetPos] = useState(0);
  const [kpVal, setKpVal] = useState(20);
  const [kdVal, setKdVal] = useState(2.5);
  const [advancedUnlocked, setAdvancedUnlocked] = useState(false);
  const [newCanId, setNewCanId] = useState(1);
  const [newMasterId, setNewMasterId] = useState("0xFD");
  const [paramSearch, setParamSearch] = useState("");
  const [paramAccessFilter, setParamAccessFilter] = useState<"ALL" | "RW" | "RO">("ALL");
  const [paramAddrHex, setParamAddrHex] = useState("0x7019");
  const [paramType, setParamType] = useState("f32");
  const [paramWriteVal, setParamWriteVal] = useState("");
  const [paramStoreFlash, setParamStoreFlash] = useState(false);
  const [paramReadResult, setParamReadResult] = useState("");
  const [showRawJson, setShowRawJson] = useState(false);
  const [showLogs, setShowLogs] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const tsvInputRef = useRef<HTMLInputElement | null>(null);
  const catalogLoadedRef = useRef(false);
  const channelInitRef = useRef(false);

  const refresh = useCallback(async () => {
    try {
      const [st, cat] = await Promise.all([
        client.getMotorStudioStatus(),
        catalogLoadedRef.current ? Promise.resolve(null) : client.getMotorStudioCatalog(),
      ]);
      setStatus(st);
      if (cat) {
        catalogLoadedRef.current = true;
        setCatalog(cat);
      }
      if (!channelInitRef.current && st.default_channel) {
        channelInitRef.current = true;
        setChannel(st.default_channel);
      }
    } catch (err) {
      setStatus(null);
      setErrMsg(`加载电机总线状态失败: ${formatApiErr(err)}`);
    }
  }, [client]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const motors = status?.motors ?? [];
  const selectedMotor: MotorCardInfo | null = useMemo(() => {
    return motors.find((m) => m.key === selectedKey) ?? motors[0] ?? null;
  }, [motors, selectedKey]);

  useEffect(() => {
    if (selectedMotor) {
      setSelectedKey(selectedMotor.key);
      if (selectedMotor.pos_rad != null) setTargetPos(Number(selectedMotor.pos_rad.toFixed(3)));
      setNewCanId(selectedMotor.motor_id);
      setNewMasterId(selectedMotor.master_id_hex);
      setCtrlMode(selectedMotor.run_mode || "mit");
    }
  }, [selectedMotor?.key, selectedMotor?.pos_rad != null]);

  const activeCatalog: MotorParamSpec[] = useMemo(() => {
    if (!catalog || !selectedMotor) return [];
    const base = selectedMotor.vendor === "damiao" ? catalog.damiao_registers : catalog.robstride_params;
    const q = paramSearch.trim().toLowerCase();
    return base.filter((p) => {
      if (paramAccessFilter !== "ALL" && p.access !== paramAccessFilter) return false;
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.id.toLowerCase().includes(q) ||
        p.description.toLowerCase().includes(q)
      );
    });
  }, [catalog, selectedMotor, paramSearch, paramAccessFilter]);

  const parseHexOrInt = (s: string, fallback: number): number => {
    const clean = s.trim();
    const n = clean.toLowerCase().startsWith("0x") ? parseInt(clean, 16) : parseInt(clean, 10);
    return Number.isFinite(n) ? n : fallback;
  };

  const formatApiErr = (err: unknown): string => {
    const text = err instanceof Error ? err.message : String(err);
    const idx = text.indexOf("{");
    if (idx >= 0) {
      try {
        const parsed = JSON.parse(text.slice(idx));
        if (parsed && typeof parsed.detail === "string" && parsed.detail) return parsed.detail;
      } catch {
        // fall through
      }
    }
    return text;
  };

  const runScan = async (override?: { vendor?: string; start_id?: number; end_id?: number; model?: string }) => {
    setBusy("scan");
    setErrMsg("");
    setBannerMsg("");
    try {
      const hostList = scanHostIds
        .split(",")
        .map((x) => parseHexOrInt(x, 0xfd))
        .filter((n) => n >= 0 && n <= 255);
      const res = await client.scanMotorBus({
        channel,
        transport,
        vendor: override?.vendor ?? scanVendor,
        model: override?.model ?? scanModel,
        start_id: override?.start_id ?? scanStart,
        end_id: override?.end_id ?? scanEnd,
        host_ids: hostList.length > 0 ? hostList : [0xfd, 0xff, 0xfe],
        use_simulated_if_down: true,
      });
      await refresh();
      setBannerMsg(
        `扫描完成（${res.source === "real_can" ? "真实 CAN 总线" : "仿真预览"}）：发现 ${res.detected_count} 台电机${
          res.hint ? ` · ${res.hint}` : ""
        }`
      );
    } catch (err) {
      setErrMsg(`扫描失败: ${formatApiErr(err)}`);
    } finally {
      setBusy("");
    }
  };

  const runSelfCheck = async () => {
    setBusy("selfcheck");
    setSelfCheck(null);
    setBannerMsg("");
    setErrMsg("");
    try {
      const rep = await client.runMotorSelfCheck(channel);
      setSelfCheck(rep);
      await refresh();
      setBannerMsg(
        `7 关节自检完成（${rep.source === "real_can" ? "真实 CAN" : "仿真预览"}）：OK=${rep.summary.OK ?? 0} · WARN=${
          rep.summary.WARN ?? 0
        } · FAIL=${rep.summary.FAIL ?? 0}`
      );
    } catch (err) {
      setErrMsg(`一键自检失败: ${formatApiErr(err)}`);
    } finally {
      setBusy("");
    }
  };

  const confirmAndZero = async () => {
    if (!zeroModalIds || !zeroConfirmed) return;
    setBusy("zero");
    setErrMsg("");
    try {
      const isArmBulk = viewMode === "arm" && zeroModalIds.length > 1;
      const zeroVendor = isArmBulk ? "robstride" : selectedMotor?.vendor || "robstride";
      const zeroMasterId = isArmBulk ? 0xfd : selectedMotor?.master_id || 0xfd;
      const res = await client.zeroMotors({
        motor_ids: zeroModalIds,
        vendor: zeroVendor,
        channel,
        master_id: zeroMasterId,
        confirm_safe_pose: true,
      });
      if (selectedMotor && zeroModalIds.includes(selectedMotor.motor_id)) {
        setTargetPos(0);
      }
      setZeroModalIds(null);
      setZeroConfirmed(false);
      await refresh();
      setBannerMsg(
        `标零并持久化成功（${res.source === "real_can" ? "真实 CAN" : "仿真预览"}）：关节 ID [${res.zeroed_ids
          .map((id) => `0x${id.toString(16).toUpperCase().padStart(2, "0")}`)
          .join(", ")}] 已设为机械零点。`
      );
    } catch (err) {
      setErrMsg(`标零失败: ${formatApiErr(err)}`);
    } finally {
      setBusy("");
    }
  };

  const runAction = async (
    action: "ping" | "refresh" | "fault_report" | "clear_fault" | "store_params" | "ensure_mode" | "enable" | "disable" | "stop" | "move",
    motor?: MotorCardInfo
  ) => {
    const target = motor ?? selectedMotor;
    if (!target) return;
    setBusy(`act_${action}`);
    setErrMsg("");
    try {
      const res = await client.motorAction({
        action,
        vendor: target.vendor,
        channel,
        motor_id: target.motor_id,
        master_id: target.master_id,
        mode: ctrlMode,
        target_pos: targetPos,
        target_vel: 0.3,
        kp: kpVal,
        kd: kdVal,
      });
      await refresh();
      setBannerMsg(
        `已执行 ${action} → ${target.joint_name || target.can_id_hex} (${
          res.source === "real_can" ? "真实 CAN" : "仿真预览"
        })${real ? "" : " · pos=" + reading(res.motor.pos_rad, 3, " rad")}`
      );
    } catch (err) {
      setErrMsg(`执行 ${action} 失败: ${formatApiErr(err)}`);
    } finally {
      setBusy("");
    }
  };

  const handleReadParam = async (addrOverride?: number, typeOverride?: string) => {
    if (!selectedMotor) return;
    const addr = addrOverride ?? parseHexOrInt(paramAddrHex, 0x7019);
    const dtype = typeOverride ?? paramType;
    setBusy("read_param");
    setErrMsg("");
    try {
      const res = await client.readMotorParam({
        vendor: selectedMotor.vendor,
        channel,
        motor_id: selectedMotor.motor_id,
        master_id: selectedMotor.master_id,
        param_addr: addr,
        data_type: dtype,
      });
      setParamReadResult(`${res.param_hex} (${res.data_type}) = ${res.value} [${res.source}]`);
      setParamWriteVal(String(res.value));
    } catch (err) {
      setErrMsg(`读取参数失败: ${formatApiErr(err)}`);
    } finally {
      setBusy("");
    }
  };

  const handleWriteParam = async () => {
    if (!selectedMotor || !advancedUnlocked) return;
    const addr = parseHexOrInt(paramAddrHex, 0x7019);
    const numVal = Number(paramWriteVal);
    if (!Number.isFinite(numVal)) {
      setErrMsg("请输入有效数字后再写入参数");
      return;
    }
    setBusy("write_param");
    setErrMsg("");
    try {
      const res = await client.writeMotorParam({
        vendor: selectedMotor.vendor,
        channel,
        motor_id: selectedMotor.motor_id,
        master_id: selectedMotor.master_id,
        param_addr: addr,
        data_type: paramType,
        value: numVal,
        store: paramStoreFlash,
        confirm_high_risk: true,
      });
      setParamReadResult(`已写入 0x${addr.toString(16).toUpperCase()} = ${res.value}${res.stored ? " (已存 Flash)" : ""}`);
      await refresh();
    } catch (err) {
      setErrMsg(`写入参数失败: ${formatApiErr(err)}`);
    } finally {
      setBusy("");
    }
  };

  const handleExportTsv = async () => {
    setBusy("export");
    setErrMsg("");
    try {
      const res = await client.exportMotorParamsTsv();
      const blob = new Blob([res.tsv], { type: "text/tab-separated-values;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = res.filename;
      a.click();
      URL.revokeObjectURL(url);
      setBannerMsg(`已导出 7 关节参数表：${res.filename}`);
    } catch (err) {
      setErrMsg(`导出 TSV 失败: ${formatApiErr(err)}`);
    } finally {
      setBusy("");
    }
  };

  const primaryCan = status?.can_interfaces.find((c) => c.name === channel);
  const setup = status?.can_setup;
  const can0 = status?.can_interfaces.find((c) => c.name === "can0");
  const local = ["127.0.0.1", "localhost", "[::1]"].includes(window.location.hostname);
  const [confirmRate, setConfirmRate] = useState(false);
  const [canNotice, setCanNotice] = useState("");
  const settingUp = setup?.busy || busy === "can";

  useEffect(() => {
    if (!setup || busy) return;
    const id = window.setInterval(() => { if (!document.hidden) void refresh(); }, 2500);
    return () => window.clearInterval(id);
  }, [Boolean(setup), busy, refresh]);

  useEffect(() => {
    setConfirmRate(false);
    if (setup?.code === "ready") setCanNotice("");
  }, [setup?.code, setup?.connected, setup?.feedback, can0?.bitrate]);

  const configureCan = async (auto?: boolean) => {
    if (auto === undefined && setup?.code === "wrong_rate" && !confirmRate) {
      setConfirmRate(true);
      return;
    }
    setBusy("can");
    setCanNotice("");
    setConfirmRate(false);
    try {
      if (auto === undefined) {
        await client.bringupCan(setup?.code === "wrong_rate" && confirmRate);
      } else {
        await client.setCanAuto(auto);
      }
    } catch (err) {
      setCanNotice(formatApiErr(err));
    } finally {
      await refresh();
      setBusy("");
    }
  };

  return (
    <div className="rb-stack">
      {safety && <section className="rb-card" style={{ padding: 14 }}>
        <div className="rb-row" style={{flexWrap: "wrap", gap: 14}}>
          <strong>右侧 340 mm · {safety.motion_safety_scope === "visual_grasp" ? "视觉抓取" : safety.motion_safety_scope === "dynamics_calibration" ? "动力学标定" : "普通模式未启用"}</strong>
          <span className="rb-mono">最右外缘 {safety.right_clearance_m == null ? "—" :
              Math.ceil(340 - 1000*safety.right_clearance_m) + " mm"}</span>
          <span>最近部件 {safety.limiting_link || "—"}</span>
          <span className={safety.right_clearance_m != null && safety.right_clearance_m <= 0 ? "rb-mono rb-text-danger" : "rb-mono"}>
            剩余 {safety.right_clearance_m == null ? "—" : Math.floor(1000*safety.right_clearance_m) + " mm"}
          </span>
          <span>预计停止余量 {safety.predicted_clearance_m == null ? "—" :
              Math.floor(1000*safety.predicted_clearance_m) + " mm"}</span>
          <span className={safety.right_guard_reason ? "rb-text-danger" : "rb-muted"}>
            {safety.right_guard_reason || (safety.right_wall_verified ?
              (safety.motion_safety_scope === "normal" ? "专项保护未启用" : "监测中") : "专项边界待验收")}</span>
          {real && <span>重力参数 · {safety.gravity_stale ? "待验证" : "已验证"}</span>}
        </div>
        {real && <RightWallAcceptance key={safety.right_wall_signature} client={client} safety={safety} onOpenCalibration={onOpenCalibration} />}
        {safety.right_guard_details && Object.keys(safety.right_guard_details).length > 0 &&
          <details style={{marginTop: 8, fontSize: 12}}>
            <summary>最近保护触发详情</summary>
            <pre style={{whiteSpace: "pre-wrap", overflowWrap: "anywhere"}}>{JSON.stringify(safety.right_guard_details, null, 2)}</pre>
          </details>}
        <details open={Boolean(safety.right_guard_reason)} style={{ marginTop: 8, fontSize: 12 }}>
          <summary>装配标识与越界恢复</summary>
          {safety.right_wall_signature && <code style={{overflowWrap:"anywhere"}}>{safety.right_wall_signature}</code>}
          <p>底座中心朝工作台前方，右侧为 −Y。触及边界后禁止自动归位。由现场人员隔离危险、可靠支撑机械臂，
            确认失能后向内恢复。复核所有部件和停止余量，确认安全后再人工解锁。更换装配后需重新验收。</p>
        </details>
      </section>}
      {/* Header */}
      <div className="rb-page-head">
        <div>
          <h2 className="rb-page-title">电机总线诊断与标定（MotorBridge）</h2>
          <p className="rb-page-sub">
            原生集成 motorbridge {status?.sdk_version || "0.5.5"} · 支持 CAN 总线扫描、7 关节一键自检、安全标零（Zero + Save）、CAN ID 修改与全量寄存器读写
          </p>
        </div>
        <div className="rb-row" style={{ gap: 6 }}>
          <button type="button" className="rb-btn" onClick={() => setGuideOpen(true)}>
            <BookOpen size={13} />
            首次标零安全向导
          </button>
          <button type="button" className="rb-btn" disabled={Boolean(busy)} onClick={() => void refresh()}>
            <RefreshCw size={13} />
            刷新总线
          </button>
          <button
            type="button"
            className="rb-btn rb-btn-primary"
            disabled={Boolean(busy) || Boolean(setup && (!setup.connected || setup.locked || setup.busy))}
            onClick={() => void runSelfCheck()}
          >
            <ShieldCheck size={13} />
            {busy === "selfcheck" ? "自检中..." : "7 关节一键自检"}
          </button>
        </div>
      </div>

      {/* CAN Bus & Transport Status Strip */}
      <div className="rb-card" style={{ gap: 8 }}>
        <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <span className="rb-card-title">
              <Cpu size={14} className="rb-text-accent" />
              总线通道
            </span>
            <select
              className="rb-select rb-mono"
              style={{ width: 120 }}
              value={transport}
              onChange={(e) => setTransport(e.target.value)}
            >
              <option value="socketcan">socketcan</option>
              <option value="socketcanfd">socketcanfd</option>
              <option value="dm-serial">dm-serial</option>
              <option value="mcu-serial">mcu-serial</option>
            </select>
            <input
              className="rb-input rb-mono"
              style={{ width: 110 }}
              value={channel}
              onChange={(e) => setChannel(e.target.value)}
              placeholder="can0"
            />
            {status?.can_interfaces.map((iface) => (
              <span
                key={iface.name}
                className={`rb-pill rb-mono ${iface.up ? "rb-pill-ok" : "rb-pill-warn"}`}
                title={`驱动: ${iface.driver} · 状态: ${iface.can_state} · TX/RX err: ${iface.tx_err}/${iface.rx_err}`}
              >
                {iface.name} ({iface.driver}) · {iface.up ? `UP ${iface.bitrate ? `${iface.bitrate / 1000}k` : ""}` : "DOWN"}
              </span>
            ))}
            {status?.simulation && <span className="rb-pill">仿真模式 · 未连接真实 CAN</span>}
            {status && !status.simulation && status.can_interfaces.length === 0 && (
              <span className="rb-pill rb-pill-warn rb-mono">未检测到 SocketCAN 网卡</span>
            )}
          </div>

          <div className="rb-segmented">
            <button
              type="button"
              className={`rb-seg-btn ${viewMode === "arm" ? "active" : ""}`}
              onClick={() => setViewMode("arm")}
            >
              B601-RS 七关节模式
            </button>
            <button
              type="button"
              className={`rb-seg-btn ${viewMode === "general" ? "active" : ""}`}
              onClick={() => setViewMode("general")}
            >
              通用多厂商扫描
            </button>
          </div>
        </div>

        {setup && (
          <div className="rb-stack" style={{ gap: 9, borderTop: "1px solid var(--border)", paddingTop: 10 }}>
            <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
              <strong className="rb-card-title">CAN 总线管理</strong>
              <span className={`rb-pill ${setup.code === "ready" ? "rb-pill-ok" : "rb-pill-warn"}`}>
                can0 · {setup.code === "ready" ? "接口就绪" : can0?.can_state ?? "未连接"}
              </span>
              <span className="rb-pill">{!setup.rt_connected ? "实时服务通信异常" : setup.operation_id ?
                "CAN 维护中 · " + setup.operation_id.slice(0, 8) : setup.connected ? "实时服务已接管" : "等待接管"}</span>
              <span className={`rb-pill ${setup.feedback ? "rb-pill-ok" : ""}`}>
                {setup.feedback ? "七轴反馈正常 · 7/7" : setup.connected ? "有效反馈 " + setup.feedback_count + "/7" : "反馈未确认"}
              </span>
              <span className={`rb-pill ${setup.enabled ? "rb-pill-warn" : ""}`}>
                {setup.enabled === null ? "使能状态未知" : setup.enabled ? "电机已使能" : "电机已失能"}
              </span>
            </div>
            <div className="rb-row rb-mono" style={{ gap: 16, flexWrap: "wrap", fontSize: 12 }}>
              <span>驱动 {can0?.driver ?? "—"}</span>
              <span>波特率 {can0?.bitrate ? can0.bitrate / 1000000 + " Mbps" : "—"}</span>
              <span>已发 {can0?.tx_packets ?? "—"} 帧</span>
              <span>已收 {can0?.rx_packets ?? "—"} 帧</span>
              <span>最后响应 {setup.last_reply_ts ? new Date(setup.last_reply_ts * 1000).toLocaleTimeString() : "—"}</span>
              {setup.connected && setup.missing_ids?.length > 0 && (
                <span className="rb-text-danger">未响应 ID {setup.missing_ids.join("、")}</span>
              )}
              <span>发送错误 {can0?.tx_err ?? "—"}</span>
              <span>接收错误 {can0?.rx_err ?? "—"}</span>
            </div>
            <div className="rb-row" style={{ gap: 12, flexWrap: "wrap" }}>
              <label className="rb-row" style={{ gap: 6 }}>
                <input type="checkbox" checked={setup.auto} disabled={!local || Boolean(busy) || setup.busy}
                  onChange={(e) => void configureCan(e.target.checked)} />
                真机启动时自动初始化 CAN
              </label>
              <button type="button" className="rb-btn rb-btn-primary"
                disabled={!local || Boolean(busy) || setup.busy || setup.locked || ["bus_off", "fault", "unknown"].includes(setup.code)}
                onClick={() => void configureCan()}>
                {settingUp ? "处理中，请留意系统授权窗口…" : confirmRate ? "确认断开并切换到 1 Mbps" : "一键初始化 / 重试"}
              </button>
              {confirmRate && <button type="button" className="rb-btn" onClick={() => setConfirmRate(false)}>取消</button>}
            </div>
            {setup.usb_warning && <div className="rb-text-danger">{setup.usb_warning}</div>}
            <div role="status" className="rb-page-sub">
              {!local ? "请在本机打开 ReBot Hub 操作 CAN" : confirmRate ?
                "此操作将临时断开 can0。请确认其他控制程序均已退出，机械臂已失能。" :
                setup.error || canNotice || (settingUp ? "正在初始化 CAN" :
                  busy === "selfcheck" || busy === "scan" ? "正在检查电机，结束后实时服务将接回总线" :
                  setup.message + (setup.locked ? " · 维护、使能或安全锁定期间禁止初始化" : ""))}
            </div>
          </div>
        )}

        {primaryCan && !primaryCan.up && !(setup && channel === "can0") && (
          <div className="rb-tip-banner" style={{ margin: 0, padding: "7px 10px" }}>
            <span style={{ fontSize: 11.5 }}>
              <strong>{primaryCan.name} 当前未拉起 (DOWN)：</strong>当前展示仿真预览数据；实机调试前请在终端运行{" "}
              <code className="rb-inline-code">{primaryCan.bringup_cmd}</code> 后点击「扫描全部 7 关节」。
            </span>
            <button
              type="button"
              className="rb-mini-btn"
              onClick={() => {
                void navigator.clipboard?.writeText(primaryCan.bringup_cmd);
                setCopiedCmd(true);
                window.setTimeout(() => setCopiedCmd(false), 1800);
              }}
              title="一键复制 CAN 拉起命令到剪贴板"
            >
              <Copy size={11} />
              {copiedCmd ? "已复制" : "复制拉起命令"}
            </button>
          </div>
        )}

        {status?.bus_locked_by_rt && (
          <div className="rb-run-log rb-text-warn" style={{ maxHeight: "none" }}>
            <AlertTriangle size={12} style={{ verticalAlign: "middle", marginRight: 5 }} />
            {status.bus_lock_reason}
          </div>
        )}
      </div>

      {/* Mode-Specific Toolbar */}
      {viewMode === "arm" ? (
        <div className="rb-card" style={{ gap: 10 }}>
          <div className="rb-card-head" style={{ flexWrap: "wrap" }}>
            <span className="rb-card-title">
              <Wrench size={14} className="rb-text-accent" />
              reBot Arm B601-RS 整臂电机维护（RobStride RS-06 ×3 + RS-00 ×4 · Host ID {status?.default_host_id_hex || "0xFD"}）
            </span>
            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
              <button
                type="button"
                className="rb-btn"
                disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))}
                onClick={() => void runScan({ vendor: "robstride", start_id: 1, end_id: 7, model: "rs-00" })}
              >
                <Search size={12} />
                {busy === "scan" ? "扫描中..." : "扫描全部 7 关节"}
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-warn"
                disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))}
                onClick={() => {
                  setZeroConfirmed(false);
                  setZeroModalIds([1, 2, 3, 4, 5, 6, 7]);
                }}
              >
                <RotateCcw size={12} />
                全臂标零 (Zero All)
              </button>
              <button type="button" className="rb-mini-btn" disabled={Boolean(busy)} onClick={() => void handleExportTsv()}>
                <Download size={11} />
                导出参数 .tsv
              </button>
              <button
                type="button"
                className="rb-mini-btn"
                disabled={Boolean(busy)}
                onClick={() => tsvInputRef.current?.click()}
              >
                <Upload size={11} />
                差异导入 .tsv
              </button>
              <input
                ref={tsvInputRef}
                type="file"
                accept=".tsv,.txt"
                style={{ display: "none" }}
                onChange={async (e) => {
                  const f = e.target.files?.[0];
                  if (f) {
                    const text = await f.text();
                    setConfirmOp({ kind: "import_tsv", filename: f.name, text });
                  }
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                className="rb-mini-btn"
                disabled={Boolean(busy)}
                onClick={() => setConfirmOp({ kind: "write_defaults" })}
              >
                写入默认参数
              </button>
            </div>
          </div>

          {selfCheck && (
            <div className="rb-table-wrap">
              <table className="rb-table">
                <thead>
                  <tr>
                    <th>检测项</th>
                    <th>状态</th>
                    <th>遥测详情</th>
                    <th>建议</th>
                  </tr>
                </thead>
                <tbody>
                  {selfCheck.items.map((it) => (
                    <tr key={it.name}>
                      <td className="rb-mono">{it.name}</td>
                      <td>
                        <span
                          className={`rb-pill ${
                            it.status === "OK"
                              ? "rb-pill-ok"
                              : it.status === "WARN"
                              ? "rb-pill-warn"
                              : "rb-pill-danger"
                          }`}
                        >
                          {it.status}
                        </span>
                      </td>
                      <td className="rb-mono" style={{ fontSize: 11 }}>{it.detail}</td>
                      <td className="rb-muted">{it.hint}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : (
        <div className="rb-card" style={{ gap: 10 }}>
          <div className="rb-card-head">
            <span className="rb-card-title">
              <Search size={14} className="rb-text-accent" />
              多厂商通用总线扫描 & 手动添加调试卡片（RobStride / Damiao / MyActuator / HighTorque / HexFellow）
            </span>
          </div>
          <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "flex-end" }}>
            <div className="rb-field" style={{ flex: "1 1 130px" }}>
              <label>厂商 (Vendor)</label>
              <select
                className="rb-select"
                value={scanVendor}
                onChange={(e) => {
                  const v = e.target.value;
                  setScanVendor(v);
                  if (v === "robstride") {
                    setScanModel("rs-00");
                    setScanHostIds("0xFD,0xFF,0xFE");
                  } else if (v === "damiao") {
                    setScanModel("4310");
                    setScanHostIds("0x10");
                  } else if (v === "myactuator") {
                    setScanModel("X8");
                    setScanHostIds("0x00");
                  } else {
                    setScanModel(v);
                    setScanHostIds("0x00");
                  }
                }}
              >
                <option value="robstride">RobStride (灵足)</option>
                <option value="damiao">Damiao (达妙)</option>
                <option value="myactuator">MyActuator</option>
                <option value="hightorque">HighTorque</option>
                <option value="hexfellow">HexFellow</option>
              </select>
            </div>
            <div className="rb-field" style={{ flex: "1 1 110px" }}>
              <label>默认型号</label>
              <input className="rb-input rb-mono" value={scanModel} onChange={(e) => setScanModel(e.target.value)} />
            </div>
            <div className="rb-field" style={{ width: 82 }}>
              <label>起始 ID</label>
              <input
                type="number"
                className="rb-input rb-mono"
                value={scanStart}
                min={1}
                max={127}
                onChange={(e) => setScanStart(Number(e.target.value))}
              />
            </div>
            <div className="rb-field" style={{ width: 82 }}>
              <label>结束 ID</label>
              <input
                type="number"
                className="rb-input rb-mono"
                value={scanEnd}
                min={1}
                max={127}
                onChange={(e) => setScanEnd(Number(e.target.value))}
              />
            </div>
            <div className="rb-field" style={{ flex: "1 1 140px" }}>
              <label>Master / Host IDs</label>
              <input className="rb-input rb-mono" value={scanHostIds} onChange={(e) => setScanHostIds(e.target.value)} />
            </div>
            <button type="button" className="rb-btn rb-btn-primary" disabled={Boolean(busy)} onClick={() => void runScan()}>
              <Search size={12} />
              扫描总线
            </button>
          </div>

          <div
            className="rb-row"
            style={{ gap: 8, flexWrap: "wrap", alignItems: "flex-end", paddingTop: 4, marginTop: 2 }}
          >
            <div className="rb-field" style={{ flex: "1 1 130px" }}>
              <label>手动添加卡片 · 厂商</label>
              <select
                className="rb-select"
                value={manualVendor}
                onChange={(e) => {
                  const v = e.target.value;
                  setManualVendor(v);
                  if (v === "robstride") {
                    setManualModel("rs-00");
                    setManualMasterId("0xFD");
                  } else if (v === "damiao") {
                    setManualModel("4310");
                    setManualMasterId(`0x${(manualId + 0x10).toString(16).toUpperCase()}`);
                  } else if (v === "myactuator") {
                    setManualModel("X8");
                    setManualMasterId("0x00");
                  } else {
                    setManualModel(v);
                    setManualMasterId("0x00");
                  }
                }}
              >
                <option value="robstride">robstride</option>
                <option value="damiao">damiao</option>
                <option value="myactuator">myactuator</option>
                <option value="hightorque">hightorque</option>
                <option value="hexfellow">hexfellow</option>
              </select>
            </div>
            <div className="rb-field" style={{ flex: "1 1 100px" }}>
              <label>型号</label>
              <input className="rb-input rb-mono" value={manualModel} onChange={(e) => setManualModel(e.target.value)} />
            </div>
            <div className="rb-field" style={{ width: 90 }}>
              <label>CAN ID</label>
              <input
                type="number"
                className="rb-input rb-mono"
                value={manualId}
                min={1}
                max={127}
                onChange={(e) => setManualId(Number(e.target.value))}
              />
            </div>
            <div className="rb-field" style={{ width: 100 }}>
              <label>Master ID</label>
              <input className="rb-input rb-mono" value={manualMasterId} onChange={(e) => setManualMasterId(e.target.value)} />
            </div>
            <button
              type="button"
              className="rb-btn"
              onClick={async () => {
                setErrMsg("");
                try {
                  const r = await client.addManualMotorCard({
                    vendor: manualVendor,
                    model: manualModel,
                    motor_id: manualId,
                    master_id: parseHexOrInt(manualMasterId, 0xfd),
                  });
                  await refresh();
                  setSelectedKey(r.motor.key);
                  setBannerMsg(`已添加手动调试卡片 ${r.motor.vendor} ${r.motor.can_id_hex}`);
                } catch (err) {
                  setErrMsg(`添加失败: ${formatApiErr(err)}`);
                }
              }}
            >
              <Plus size={12} />
              添加电机卡片
            </button>
          </div>
        </div>
      )}

      {errMsg && (
        <div className="rb-run-log rb-mono rb-text-danger" style={{ maxHeight: "none" }}>
          {errMsg}
        </div>
      )}
      {bannerMsg && (
        <div className="rb-run-log rb-mono" style={{ maxHeight: "none" }}>
          {bannerMsg}
        </div>
      )}

      {/* Motor Cards Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fill, minmax(215px, 1fr))",
          gap: 10,
        }}
      >
        {motors.map((m) => {
          const isSel = selectedMotor?.key === m.key;
          const hasFault = Boolean(m.fault_bits) || m.fault_messages.length > 0;
          return (
            <div
              key={m.key}
              className="rb-card"
              onClick={() => setSelectedKey(m.key)}
              style={{
                cursor: "pointer",
                padding: "10px 12px",
                gap: 7,
                borderColor: isSel ? "var(--accent)" : hasFault ? "var(--danger-border)" : undefined,
                boxShadow: isSel ? "0 0 0 2px var(--accent-soft)" : undefined,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                <span style={{ fontWeight: 650, fontSize: 12.5, display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <span className={`rb-status-dot ${hasFault ? "err" : m.online ? "ok" : "warn"}`} />
                  {m.joint_name || `ID ${m.can_id_hex}`}
                </span>
                <span className="rb-pill rb-mono">
                  {m.can_id_hex} · {m.model}
                </span>
              </div>
              <div className="rb-mono" style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, fontSize: 11 }}>
                <div>
                  <span className="rb-muted">角度 </span>
                  {reading(m.pos_rad, 3, " rad")}
                </div>
                <div>
                  <span className="rb-muted">力矩 </span>
                  {reading(m.torq_nm, 2, " Nm")}
                </div>
                <div>
                  <span className="rb-muted">MOS </span>
                  <span className={(m.t_mos_c ?? 0) >= 80 ? "rb-text-danger" : ""}>{reading(m.t_mos_c, 1, "°C")}</span>
                </div>
                <div>
                  <span className="rb-muted">VBUS </span>
                  {reading(m.vbus_v, 1, " V")}
                </div>
              </div>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                <span className={`rb-pill rb-mono ${hasFault ? "rb-pill-danger" : m.online && m.source === "real_can" ? "rb-pill-ok" : ""}`} style={{ fontSize: 10 }}>
                  {!m.online ? "未确认通信" : hasFault ? "FAULT" : m.source === "real_can" ? "REAL CAN" : "SIM PREVIEW"}
                </span>
                <div className="rb-row" style={{ gap: 4 }} onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))}
                    onClick={() => void runAction("refresh", m)}
                    title="刷新该电机遥测状态"
                  >
                    刷新
                  </button>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))}
                    onClick={() => {
                      setSelectedKey(m.key);
                      setZeroConfirmed(false);
                      setZeroModalIds([m.motor_id]);
                    }}
                    title="将当前机械位置设为零点并写入保存"
                  >
                    标零
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Selected Motor Detailed Inspector, Calibration & Register Table */}
      {selectedMotor && (
        <div className="rb-card" style={{ gap: 12 }}>
          <div className="rb-card-head" style={{ flexWrap: "wrap" }}>
            <span className="rb-card-title">
              <Activity size={14} className="rb-text-accent" />
              单电机详细信息与运维 · {selectedMotor.joint_name || selectedMotor.key}（{selectedMotor.vendor.toUpperCase()}{" "}
              {selectedMotor.model} · CAN {selectedMotor.can_id_hex} / Master {selectedMotor.master_id_hex}）
            </span>
            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
              <button type="button" className="rb-mini-btn" disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))} onClick={() => void runAction("ping")} title="发送 CAN Ping 读取电机在线状态与 MCU 芯片 ID">
                Ping
              </button>
              <button type="button" className="rb-mini-btn" disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))} onClick={() => void runAction("refresh")}>
                刷新状态
              </button>
              <button type="button" className="rb-mini-btn" disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))} onClick={() => void runAction("fault_report")}>
                查故障码
              </button>
              <button type="button" className="rb-mini-btn" disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))} onClick={() => void runAction("clear_fault")}>
                清除故障
              </button>
              <button type="button" className="rb-mini-btn" disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))} onClick={() => void runAction("store_params")}>
                保存 Flash
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-warn"
                disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))}
                onClick={() => {
                  setZeroConfirmed(false);
                  setZeroModalIds([selectedMotor.motor_id]);
                }}
              >
                <RotateCcw size={12} />
                Zero + Save 标零
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-ok"
                disabled={Boolean(busy) || real || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))}
                onClick={() => void runAction("enable")}
                title="单独使能该电机（请确认机械臂处于安全支撑姿态）"
              >
                <Power size={11} />
                使能
              </button>
              <button
                type="button"
                className="rb-btn"
                disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))}
                onClick={() => void runAction("stop")}
                title="发送零速度阻尼停止帧"
              >
                <Square size={11} />
                急停阻尼
              </button>
              <button type="button" className="rb-btn rb-btn-danger" disabled={Boolean(busy) || Boolean(status?.bus_locked_by_rt) || Boolean(setup && (setup.busy || setup.locked))} onClick={() => void runAction("disable")}>
                <Square size={11} />
                失能停止
              </button>
            </div>
          </div>

          {/* 8-cell Live Motor Telemetry Grid */}
          <div className="rb-kpi-grid">
            <div className="rb-kpi" style={{ padding: "8px 10px" }}>
              <span className="rb-kpi-label">状态 / 运行模式</span>
              <span className="rb-kpi-val rb-mono" style={{ fontSize: 13.5 }}>
                {selectedMotor.status_name} · {selectedMotor.run_mode.toUpperCase() || "—"}
              </span>
            </div>
            <div className="rb-kpi" style={{ padding: "8px 10px" }}>
              <span className="rb-kpi-label">位置 (rad / deg)</span>
              <span className="rb-kpi-val rb-mono" style={{ fontSize: 13.5 }}>
                {reading(selectedMotor.pos_rad, 4)} ({reading(selectedMotor.pos_deg, 1, "°")})
              </span>
            </div>
            <div className="rb-kpi" style={{ padding: "8px 10px" }}>
              <span className="rb-kpi-label">速度 / 实时力矩</span>
              <span className="rb-kpi-val rb-mono" style={{ fontSize: 13.5 }}>
                {reading(selectedMotor.vel_rad_s, 3, " rad/s")} · {reading(selectedMotor.torq_nm, 2, " Nm")}
              </span>
            </div>
            <div className="rb-kpi" style={{ padding: "8px 10px" }}>
              <span className="rb-kpi-label">MOS / 转子温度 / VBUS</span>
              <span className="rb-kpi-val rb-mono" style={{ fontSize: 13.5 }}>
                {reading(selectedMotor.t_mos_c, 1, "°C")} / {reading(selectedMotor.t_rotor_c, 1, "°C")} · {reading(selectedMotor.vbus_v, 1, "V")}
              </span>
            </div>
          </div>

          {/* Fault & MCU Strip */}
          <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", fontSize: 11.5 }}>
            <span className="rb-pill rb-mono">MCU ID: {selectedMotor.mcu_id || "未读取"}</span>
            <span className="rb-pill rb-mono">
              限位: [{selectedMotor.limits_rad[0]}, {selectedMotor.limits_rad[1]}] rad
            </span>
            {selectedMotor.fault_bits == null ? <span className="rb-pill">故障字未读取</span> :
            <span className={`rb-pill rb-mono ${selectedMotor.fault_bits ? "rb-pill-danger" : "rb-pill-ok"}`}>
              故障字 {selectedMotor.fault_hex}:{" "}
              {selectedMotor.fault_messages.length > 0 ? selectedMotor.fault_messages.join(" · ") : "无硬件故障"}
            </span>}
          </div>

          {/* Safe Single-Joint Step Test */}
          <div className="rb-sparkline-box" style={{ gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
              <span style={{ fontWeight: 600, fontSize: 12, display: "inline-flex", alignItems: "center", gap: 5 }}>
                <Sliders size={13} className="rb-text-accent" />
                单关节安全点动测试（硬限速 ≤ 0.50 rad/s · 单步 ≤ 0.15 rad · MIT 模式下禁用实时拖拽）
              </span>
              <div className="rb-row" style={{ gap: 6 }}>
                <select
                  className="rb-select rb-mono"
                  style={{ padding: "3px 24px 3px 8px", fontSize: 11 }}
                  value={ctrlMode}
                  onChange={(e) => setCtrlMode(e.target.value)}
                >
                  <option value="mit">mit</option>
                  <option value="pos_vel">pos_vel</option>
                  <option value="vel">vel</option>
                  {selectedMotor.vendor === "damiao" && <option value="force_pos">force_pos</option>}
                </select>
                <button type="button" className="rb-mini-btn" disabled={Boolean(busy)} onClick={() => void runAction("ensure_mode")}>
                  Ensure Mode
                </button>
              </div>
            </div>
            <div className="rb-row" style={{ gap: 10, flexWrap: "wrap", alignItems: "center" }}>
              <input
                type="range"
                style={{ flex: "1 1 200px" }}
                min={selectedMotor.limits_rad[0]}
                max={selectedMotor.limits_rad[1]}
                step={0.01}
                value={targetPos}
                onChange={(e) => setTargetPos(Number(e.target.value))}
              />
              <span className="rb-mono" style={{ width: 105, fontSize: 11.5 }}>
                目标 {targetPos.toFixed(2)} rad
              </span>
              <label className="rb-mono" style={{ fontSize: 11, display: "inline-flex", alignItems: "center", gap: 4 }}>
                KP
                <input
                  type="number"
                  className="rb-input rb-mono"
                  style={{ width: 58, padding: "3px 6px" }}
                  value={kpVal}
                  onChange={(e) => setKpVal(Number(e.target.value))}
                />
              </label>
              <label className="rb-mono" style={{ fontSize: 11, display: "inline-flex", alignItems: "center", gap: 4 }}>
                KD
                <input
                  type="number"
                  className="rb-input rb-mono"
                  style={{ width: 54, padding: "3px 6px" }}
                  value={kdVal}
                  step={0.5}
                  onChange={(e) => setKdVal(Number(e.target.value))}
                />
              </label>
              <button type="button" className="rb-btn rb-btn-primary" disabled={Boolean(busy) || real} onClick={() => void runAction("move")}>
                <Play size={12} />
                执行安全步进
              </button>
            </div>
          </div>

          {/* High-Risk Advanced Operations: Set CAN ID & Register Table */}
          <div style={{ paddingTop: 6, marginTop: 2, display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 12, display: "inline-flex", alignItems: "center", gap: 6 }}>
                <ShieldAlert size={13} className="rb-text-warn" />
                高级运维：CAN ID 改写校验 & 底层寄存器参数表（{selectedMotor.vendor === "damiao" ? "Damiao 26 项" : "RobStride 30 项"}）
              </span>
              <div className="rb-row" style={{ gap: 6 }}>
                <button
                  type="button"
                  className="rb-mini-btn"
                  onClick={() => setShowRawJson((v) => !v)}
                >
                  {showRawJson ? "隐藏快照 JSON" : "查看电机 JSON 快照"}
                </button>
                <button
                  type="button"
                  className={`rb-btn ${advancedUnlocked ? "rb-btn-warn" : ""}`}
                  onClick={() => setAdvancedUnlocked((v) => !v)}
                >
                  {advancedUnlocked ? <Unlock size={12} /> : <Lock size={12} />}
                  {advancedUnlocked ? "高级写入已解锁（可写寄存器/改 ID）" : "解锁高级写入操作"}
                </button>
              </div>
            </div>

            {showRawJson && (
              <pre className="rb-run-log rb-mono" style={{ maxHeight: 180 }}>
                {JSON.stringify(selectedMotor, null, 2)}
              </pre>
            )}

            {/* Set CAN ID row */}
            <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "flex-end" }}>
              <div className="rb-field" style={{ width: 110 }}>
                <label>新 CAN ID (1..127)</label>
                <input
                  type="number"
                  className="rb-input rb-mono"
                  value={newCanId}
                  min={1}
                  max={127}
                  onChange={(e) => setNewCanId(Number(e.target.value))}
                />
              </div>
              <div className="rb-field" style={{ width: 110 }}>
                <label>新 Master ID</label>
                <input className="rb-input rb-mono" value={newMasterId} onChange={(e) => setNewMasterId(e.target.value)} />
              </div>
              <button
                type="button"
                className="rb-btn rb-btn-warn"
                disabled={!advancedUnlocked || Boolean(busy)}
                title={advancedUnlocked ? "写入新 CAN ID 并 Ping 校验" : "请先点击右侧「解锁高级写入操作」"}
                onClick={async () => {
                  setBusy("set_id");
                  setErrMsg("");
                  try {
                    const r = await client.setMotorCanId({
                      vendor: selectedMotor.vendor,
                      channel,
                      old_id: selectedMotor.motor_id,
                      new_id: newCanId,
                      master_id: selectedMotor.master_id,
                      new_master_id: parseHexOrInt(newMasterId, selectedMotor.master_id),
                      confirm_high_risk: true,
                    });
                    await refresh();
                    setSelectedKey(`${selectedMotor.vendor}:${r.new_id}`);
                    setBannerMsg(
                      `CAN ID 改写完成：0x${r.old_id.toString(16).toUpperCase()} → 0x${r.new_id
                        .toString(16)
                        .toUpperCase()}（Ping 校验: ${r.verified ? "PASS" : "未响应"}）`
                    );
                  } catch (err) {
                    setErrMsg(`改写 CAN ID 失败: ${formatApiErr(err)}`);
                  } finally {
                    setBusy("");
                  }
                }}
              >
                写入 CAN ID & 校验
              </button>
            </div>

            {/* Register Read / Write Bar */}
            <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "flex-end" }}>
              <div className="rb-field" style={{ width: 110 }}>
                <label>参数地址 / RID</label>
                <input className="rb-input rb-mono" value={paramAddrHex} onChange={(e) => setParamAddrHex(e.target.value)} />
              </div>
              <div className="rb-field" style={{ width: 92 }}>
                <label>类型</label>
                <select className="rb-select rb-mono" value={paramType} onChange={(e) => setParamType(e.target.value)}>
                  <option value="f32">f32</option>
                  <option value="u32">u32</option>
                  <option value="u16">u16</option>
                  <option value="i16">i16</option>
                  <option value="u8">u8</option>
                  <option value="i8">i8</option>
                </select>
              </div>
              <div className="rb-field" style={{ width: 120 }}>
                <label>写入值</label>
                <input
                  className="rb-input rb-mono"
                  value={paramWriteVal}
                  onChange={(e) => setParamWriteVal(e.target.value)}
                  placeholder="先读取或填值"
                />
              </div>
              <label style={{ fontSize: 11.5, display: "inline-flex", alignItems: "center", gap: 4, paddingBottom: 6 }}>
                <input
                  type="checkbox"
                  checked={paramStoreFlash}
                  onChange={(e) => setParamStoreFlash(e.target.checked)}
                />
                同步写 Flash
              </label>
              <button type="button" className="rb-btn" disabled={Boolean(busy)} onClick={() => void handleReadParam()}>
                读取参数
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-warn"
                disabled={!advancedUnlocked || Boolean(busy)}
                onClick={() => void handleWriteParam()}
              >
                写入参数
              </button>
              {paramReadResult && (
                <span className="rb-pill rb-pill-ok rb-mono" style={{ padding: "4px 8px" }}>
                  {paramReadResult}
                </span>
              )}
            </div>

            {/* Searchable Parameter Catalog Table */}
            <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <input
                className="rb-input"
                style={{ flex: "1 1 220px" }}
                value={paramSearch}
                onChange={(e) => setParamSearch(e.target.value)}
                placeholder="搜索参数名、0x70xx 地址或中文说明（如 VBUS / mechPos / limit_torque / zero_sta）..."
              />
              <div className="rb-segmented">
                {(["ALL", "RW", "RO"] as const).map((f) => (
                  <button
                    key={f}
                    type="button"
                    className={`rb-seg-btn ${paramAccessFilter === f ? "active" : ""}`}
                    onClick={() => setParamAccessFilter(f)}
                  >
                    {f === "ALL" ? `全部 (${activeCatalog.length})` : f}
                  </button>
                ))}
              </div>
            </div>

            <div className="rb-table-wrap" style={{ maxHeight: 260, overflowY: "auto" }}>
              <table className="rb-table">
                <thead>
                  <tr>
                    <th>地址</th>
                    <th>参数名</th>
                    <th>类型</th>
                    <th>权限</th>
                    <th>范围</th>
                    <th>说明</th>
                    <th>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {activeCatalog.map((p) => (
                    <tr key={p.id}>
                      <td className="rb-mono">{p.id}</td>
                      <td className="rb-mono" style={{ fontWeight: 600 }}>{p.name}</td>
                      <td className="rb-mono">{p.data_type}</td>
                      <td>
                        <span className={`rb-pill rb-mono ${p.access === "RO" ? "" : "rb-pill-accent"}`}>{p.access}</span>
                      </td>
                      <td className="rb-mono rb-muted" style={{ fontSize: 11 }}>{p.range}</td>
                      <td>{p.description}</td>
                      <td>
                        <div className="rb-row" style={{ gap: 4 }}>
                          <button
                            type="button"
                            className="rb-mini-btn"
                            onClick={() => {
                              setParamAddrHex(p.id);
                              setParamType(p.data_type);
                              void handleReadParam(p.addr, p.data_type);
                            }}
                          >
                            读取
                          </button>
                          <button
                            type="button"
                            className="rb-mini-btn"
                            onClick={() => {
                              setParamAddrHex(p.id);
                              setParamType(p.data_type);
                            }}
                          >
                            选用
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
      )}

      {/* Collapsible Diagnostic Log Panel */}
      {status && status.logs.length > 0 && (
        <div className="rb-card" style={{ gap: 8 }}>
          <div className="rb-card-head">
            <span className="rb-card-title">
              <Terminal size={13} className="rb-text-accent" />
              MotorBridge 底层诊断日志（最近 {status.logs.length} 条）
            </span>
            <button type="button" className="rb-mini-btn" onClick={() => setShowLogs((v) => !v)}>
              {showLogs ? "收起日志" : "展开日志"}
            </button>
          </div>
          {showLogs && (
            <div className="rb-run-log rb-mono" style={{ maxHeight: 200 }}>
              {status.logs
                .slice(-40)
                .reverse()
                .map((entry, idx) => (
                  <div
                    key={`${entry.ts}_${idx}`}
                    className={
                      entry.level === "error"
                        ? "rb-text-danger"
                        : entry.level === "warn"
                        ? "rb-text-warn"
                        : undefined
                    }
                  >
                    [{new Date(entry.ts * 1000).toLocaleTimeString()}] [{entry.level.toUpperCase()}] {entry.message}
                  </div>
                ))}
            </div>
          )}
        </div>
      )}

      {/* Zero + Save Safety Confirmation Modal (portaled to body so scrolled .rb-workspace never clips fixed overlay) */}
      {zeroModalIds &&
        createPortal(
          <div className="rb-modal-backdrop" onClick={() => setZeroModalIds(null)}>
            <div className="rb-modal-card" style={{ maxWidth: 500 }} onClick={(e) => e.stopPropagation()}>
              <div className="rb-modal-head">
                <span className="rb-card-title">
                  <AlertTriangle size={15} className="rb-text-warn" />
                  机械零点标定安全确认（Zero + Save）
                </span>
                <button type="button" className="rb-icon-btn" onClick={() => setZeroModalIds(null)}>
                  <X size={15} />
                </button>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 12.5 }}>
                <p style={{ margin: 0 }}>
                  即将对关节 ID{" "}
                  <strong className="rb-mono">
                    [{zeroModalIds.map((id) => `0x${id.toString(16).toUpperCase().padStart(2, "0")}`).join(", ")}]
                  </strong>{" "}
                  执行 <code className="rb-inline-code">set_zero_position() + store_parameters()</code>。
                </p>
                <div className="rb-tip-banner" style={{ margin: 0 }}>
                  <span>
                    <strong>标零 vs 归位区别：</strong>「标零」会<strong>永久覆写</strong>电机编码器零点基准，不会驱动电机运动；执行前务必先将目标关节手动稳固摆放到 URDF 机械零位，并确保机械臂不会悬空跌落！
                  </span>
                </div>
                <label style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", fontWeight: 550 }}>
                  <input
                    type="checkbox"
                    checked={zeroConfirmed}
                    onChange={(e) => setZeroConfirmed(e.target.checked)}
                  />
                  我已确认上述关节已稳固摆放至安全机械零位，且不会发生跌落或碰撞
                </label>
                <div className="rb-row" style={{ justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
                  <button type="button" className="rb-btn" onClick={() => setZeroModalIds(null)}>
                    取消
                  </button>
                  <button
                    type="button"
                    className="rb-btn rb-btn-primary"
                    disabled={!zeroConfirmed || busy === "zero"}
                    onClick={() => void confirmAndZero()}
                  >
                    <CheckCircle2 size={13} />
                    {busy === "zero" ? "标零写入中..." : "确认执行 Zero + Save"}
                  </button>
                </div>
              </div>
            </div>
          </div>,
          document.body
        )}

      {/* First-time Safety Guide Modal */}
      {guideOpen &&
        createPortal(
          <div className="rb-modal-backdrop" onClick={() => setGuideOpen(false)}>
            <div className="rb-modal-card" style={{ maxWidth: 580 }} onClick={(e) => e.stopPropagation()}>
              <div className="rb-modal-head">
                <span className="rb-card-title">
                  <BookOpen size={15} className="rb-text-accent" />
                  首次上电与 7 关节安全标零标准流程（MotorBridge Studio 规范）
                </span>
                <button type="button" className="rb-icon-btn" onClick={() => setGuideOpen(false)}>
                  <X size={15} />
                </button>
              </div>
              <ol style={{ margin: 0, paddingLeft: 20, display: "flex", flexDirection: "column", gap: 8, fontSize: 12.5 }}>
                <li>
                  <strong>检查 SocketCAN 总线</strong>。插入 USB-CAN 后打开真机版，在 CAN 总线管理中确认接口就绪、实时服务已接管。必要时点击「一键初始化 / 重试」。
                </li>
                <li>
                  <strong>扫描并执行「7 关节一键自检」</strong>：确认{" "}
                  <code className="rb-inline-code">joint1..joint6</code>（RS-06/RS-00）与{" "}
                  <code className="rb-inline-code">gripper</code> 全部在线、母线电压约 48V、无欠压/磁编码器故障。
                </li>
                <li>
                  <strong>手动摆放机械零位</strong>：在电机失能状态下，用手扶稳并将 7 个关节摆放至 B601-RS URDF 机械零位标记处。
                </li>
                <li>
                  <strong>执行 Zero + Save 标零</strong>：点击单个关节「标零」或「全臂标零 (Zero All)」，确认安全检查项后将当前编码器位置写入 Flash 作为永久零点。
                </li>
                <li>
                  <strong>备份参数表 &amp; 小步验证</strong>：点击「导出参数 .tsv」备份当前参数，再使用单关节限速点动（≤0.5 rad/s）或前往「标定与调参」执行重力摩擦辨识与 MIT kp/kd 整定。
                </li>
              </ol>
            </div>
          </div>,
          document.body
        )}

      {/* High-Risk Batch Parameter Write Confirmation Modal */}
      {confirmOp &&
        createPortal(
          <div className="rb-modal-backdrop" onClick={() => setConfirmOp(null)}>
            <div className="rb-modal-card" style={{ maxWidth: 480 }} onClick={(e) => e.stopPropagation()}>
              <div className="rb-modal-head">
                <span className="rb-card-title">
                  <AlertTriangle size={15} className="rb-text-warn" />
                  {confirmOp.kind === "write_defaults"
                    ? "确认恢复 B601-RS 安全出厂默认参数"
                    : `确认差异导入参数表 (${confirmOp.filename})`}
                </span>
                <button type="button" className="rb-icon-btn" onClick={() => setConfirmOp(null)}>
                  <X size={15} />
                </button>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 12.5 }}>
                <p style={{ margin: 0 }}>
                  {confirmOp.kind === "write_defaults"
                    ? "该操作将把 7 个关节的力矩/速度/电流上限与环路增益写入安全基准值并保存至 Flash（仅改写与当前不同的参数项）。请确认电机已处于失能静止状态。"
                    : "系统将自动比对 TSV 文件与当前电机参数，仅写入存在差异的参数项并保存至 Flash。请确认电机处于失能静止状态。"}
                </p>
                <div className="rb-row" style={{ justifyContent: "flex-end", gap: 8 }}>
                  <button type="button" className="rb-btn" onClick={() => setConfirmOp(null)}>
                    取消
                  </button>
                  <button
                    type="button"
                    className="rb-btn rb-btn-primary"
                    disabled={Boolean(busy)}
                    onClick={async () => {
                      const op = confirmOp;
                      setConfirmOp(null);
                      if (op.kind === "write_defaults") {
                        setBusy("defaults");
                        setErrMsg("");
                        try {
                          const r = await client.writeDefaultMotorParams({ channel, confirm_high_risk: true });
                          await refresh();
                          setBannerMsg(
                            `已恢复 B601-RS 安全出厂默认参数（更新 ${r.updated_count} 项，跳过未变 ${r.skipped_count} 项）`
                          );
                        } catch (err) {
                          setErrMsg(`写入默认参数失败: ${formatApiErr(err)}`);
                        } finally {
                          setBusy("");
                        }
                      } else {
                        setBusy("import");
                        setErrMsg("");
                        try {
                          const res = await client.importMotorParamsTsv({
                            tsv_text: op.text,
                            channel,
                            confirm_high_risk: true,
                          });
                          await refresh();
                          setBannerMsg(
                            `TSV 差异导入完成：写入并保存 ${res.updated_count} 项差异参数，跳过未变化 ${res.skipped_count} 项。`
                          );
                        } catch (err) {
                          setErrMsg(`导入 TSV 失败: ${formatApiErr(err)}`);
                        } finally {
                          setBusy("");
                        }
                      }
                    }}
                  >
                    <CheckCircle2 size={13} />
                    确认写入并保存
                  </button>
                </div>
              </div>
            </div>
          </div>,
          document.body
        )}
    </div>
  );
};
