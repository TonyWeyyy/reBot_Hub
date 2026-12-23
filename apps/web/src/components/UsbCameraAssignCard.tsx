import React, { useCallback, useRef, useState } from "react";
import { AlertTriangle, Camera, CheckCircle2, RefreshCw, Search, Sparkles, Usb } from "lucide-react";
import type {
  CameraHardwareScanResult,
  CameraSlotAssignment,
  DetectedUsbCameraItem,
  HubCameraInfo,
  ReBotClient,
} from "@rebot/protocol-sdk";

interface UsbCameraAssignCardProps {
  client: ReBotClient;
  runtimeCameras?: HubCameraInfo[];
  onAssigned?: () => Promise<void>;
}

type SlotKey = "wrist" | "front" | "side";

const SLOT_META: Array<{ key: SlotKey; camId: string; title: string; badge: string; allowNone: boolean }> = [
  { key: "wrist", camId: "wrist_rgbd", title: "腕部相机 (Wrist)", badge: "眼在手上", allowNone: false },
  { key: "front", camId: "front_rgb", title: "前置相机 (Front)", badge: "眼在手外", allowNone: true },
  { key: "side", camId: "side_rgb", title: "侧视相机 (Side)", badge: "眼在手外", allowNone: true },
];

export const UsbCameraAssignCard: React.FC<UsbCameraAssignCardProps> = ({
  client,
  runtimeCameras,
  onAssigned,
}) => {
  const [hasScanned, setHasScanned] = useState(false);
  const [lastScanTime, setLastScanTime] = useState("");
  const [detected, setDetected] = useState<DetectedUsbCameraItem[]>([]);
  const [assignments, setAssignments] = useState<Record<SlotKey, CameraSlotAssignment> | null>(null);
  const [recommended, setRecommended] = useState<Record<SlotKey, string> | null>(null);
  const [awaitingManualSlots, setAwaitingManualSlots] = useState<Array<"front" | "side">>([]);
  const [offlineConfigured, setOfflineConfigured] = useState<Array<{
    cam_id: string;
    mount_slot: string;
    product_name: string;
    expected_serial: string;
    last_usb_port?: string;
    advice: string;
  }>>([]);
  const [selection, setSelection] = useState<Record<SlotKey, string>>({
    wrist: "mock",
    front: "none",
    side: "none",
  });
  const [previewTickByDevice, setPreviewTickByDevice] = useState<Record<string, number>>({});
  const [previewFailedByDevice, setPreviewFailedByDevice] = useState<Record<string, boolean>>({});
  const [scanning, setScanning] = useState(false);
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState("");
  const [errMsg, setErrMsg] = useState("");
  const scanningRef = useRef(false);

  const syncFromScan = useCallback((res: CameraHardwareScanResult) => {
    setDetected(res.detected);
    setAssignments(res.assignments);
    setRecommended(res.recommended);
    setAwaitingManualSlots(res.awaiting_manual_slots ?? []);
    setOfflineConfigured(res.offline_configured_cameras ?? []);
    setSelection({
      wrist: res.assignments.wrist?.hardware_id || "mock",
      front: res.assignments.front?.hardware_id || "none",
      side: res.assignments.side?.hardware_id || "none",
    });
    const now = Date.now();
    const ticks: Record<string, number> = {};
    for (const cam of res.detected) {
      if (cam.device) ticks[cam.device] = now;
    }
    setPreviewTickByDevice(ticks);
    setPreviewFailedByDevice({});
    setHasScanned(true);
    setLastScanTime(new Date().toLocaleTimeString([], { hour12: false }));
  }, []);

  const scan = useCallback(async () => {
    if (scanningRef.current) return;
    scanningRef.current = true;
    setScanning(true);
    setErrMsg("");
    setMsg("");
    try {
      const res = await client.scanUsbCameras();
      syncFromScan(res);
    } catch (err) {
      setErrMsg(`扫描本机 USB 相机失败: ${String(err)}`);
    } finally {
      scanningRef.current = false;
      setScanning(false);
    }
  }, [client, syncFromScan]);

  const handleSelectSlot = (slot: SlotKey, value: string) => {
    setSelection((prev) => {
      const next = { ...prev, [slot]: value };
      // If user picks a physical USB camera already assigned to another slot, release the old slot automatically
      if (value !== "mock" && value !== "none") {
        for (const other of ["wrist", "front", "side"] as SlotKey[]) {
          if (other !== slot && next[other] === value) {
            next[other] = other === "wrist" ? "mock" : "none";
          }
        }
      }
      return next;
    });
    setMsg("");
    setErrMsg("");
  };

  const applyAssign = async () => {
    setSaving(true);
    setMsg("");
    setErrMsg("");
    try {
      const res = await client.assignUsbCameras(selection);
      setDetected(res.detected);
      setAssignments(res.assignments);
      setAwaitingManualSlots(res.awaiting_manual_slots ?? []);
      setOfflineConfigured((res as { offline_configured_cameras?: typeof offlineConfigured }).offline_configured_cameras ?? []);
      const boundSummary = (["wrist", "front", "side"] as SlotKey[])
        .map((k) => {
          const a = res.assignments[k];
          if (!a || !a.enabled) return `${k}=未绑定`;
          return `${k}=${a.device || a.driver}`;
        })
        .join(" · ");
      const activeIds = res.active_camera_ids?.length ? ` · 热生效流 [${res.active_camera_ids.join(", ")}]` : "";
      setMsg(
        `相机角色已更新：${boundSummary}${activeIds}${
          res.changed_slots.length > 0 ? "（检测到相机物理更换，已标记手眼待重标）" : "（同机位同相机重启重绑，手眼标定保持有效）"
        }`
      );
      // Preserve loaded static previews; only retry devices whose previous snapshot had failed
      const now = Date.now();
      setPreviewTickByDevice((prev) => {
        const next = { ...prev };
        for (const cam of res.detected) {
          if (cam.device && (previewFailedByDevice[cam.device] || !next[cam.device])) {
            next[cam.device] = now;
          }
        }
        return next;
      });
      setPreviewFailedByDevice({});
      if (onAssigned) {
        await onAssigned();
      }
    } catch (err) {
      setErrMsg(`应用相机绑定失败: ${String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  const slotLabelForHw = (hwId: string): string => {
    if (selection.wrist === hwId) return "腕部 Wrist";
    if (selection.front === hwId) return "前置 Front";
    if (selection.side === hwId) return "侧视 Side";
    return "未分配";
  };

  const refreshSinglePreview = (device: string) => {
    setPreviewFailedByDevice((prev) => ({ ...prev, [device]: false }));
    setPreviewTickByDevice((prev) => ({ ...prev, [device]: Date.now() }));
  };

  const hasPendingChanges =
    assignments !== null &&
    (["wrist", "front", "side"] as SlotKey[]).some(
      (k) => (assignments[k]?.hardware_id || (k === "wrist" ? "mock" : "none")) !== selection[k]
    );

  const runtimeHasAwaiting = (runtimeCameras ?? []).some((c) => Boolean(c.awaiting_selection));

  const formatRuntimeStatus = (slotMeta: (typeof SLOT_META)[number]): { text: string; pillClass: string } => {
    const cam = (runtimeCameras ?? []).find(
      (c) => c.mount_slot === slotMeta.key || c.cam_id === slotMeta.camId
    );
    if (!cam) return { text: "未配置", pillClass: "" };
    if (cam.awaiting_selection) return { text: "待手动扫描绑定", pillClass: "rb-pill-warn" };
    if (cam.is_mock || cam.driver === "mock") return { text: "模拟相机 (Mock)", pillClass: "rb-pill-ok" };
    if (cam.active) {
      const node = cam.device ? `${cam.device} · ` : "";
      const name = cam.product_name || cam.driver;
      return { text: `已连接 · ${node}${name}`, pillClass: "rb-pill-ok" };
    }
    return { text: `未激活 · ${cam.product_name || cam.driver}`, pillClass: "rb-pill-warn" };
  };

  return (
    <div id="usb-camera-assign-card" className="rb-card">
      <div className="rb-card-head" style={{ flexWrap: "wrap" }}>
        <span className="rb-card-title">
          <Camera size={14} className="rb-text-accent" />
          USB 相机手动扫描与机位绑定（腕部 / Front / Side）
          {hasScanned ? (
            <span className={`rb-pill rb-mono ${detected.length > 0 ? "rb-pill-ok" : "rb-pill-warn"}`}>
              <Usb size={10} />
              已识别 {detected.length} 台{lastScanTime ? ` · ${lastScanTime}` : ""}
            </span>
          ) : (
            <span className="rb-pill rb-mono">
              <Usb size={10} />
              未扫描（点击右侧读取 /dev/video*）
            </span>
          )}
        </span>
        <div className="rb-row" style={{ gap: 6 }}>
          <button
            type="button"
            className={hasScanned ? "rb-mini-btn" : "rb-btn rb-btn-primary"}
            disabled={scanning || saving}
            onClick={() => void scan()}
            title="仅在点击时扫描一次本机 /dev/video* 设备节点并抓取单帧预览图"
          >
            {hasScanned ? <RefreshCw size={11} /> : <Search size={12} />}
            {scanning ? "扫描中..." : hasScanned ? "重新扫描 /dev/video*" : "扫描 /dev/video*"}
          </button>
          {hasScanned && recommended && detected.length > 0 && (
            <button
              type="button"
              className="rb-mini-btn"
              disabled={scanning || saving}
              onClick={() => {
                setSelection({
                  wrist: recommended.wrist || "mock",
                  front: recommended.front || "none",
                  side: recommended.side || "none",
                });
                setMsg("已按硬件类型预选推荐机位（RGB-D 优先腕部），请核对下方静态画面后点击「应用相机绑定」");
                setErrMsg("");
              }}
              title="自动将 RGB-D 深度相机优先分配给腕部，其余 UVC 分配给 Front / Side"
            >
              <Sparkles size={11} />
              智能一键分配
            </button>
          )}
          {hasScanned && (
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              disabled={scanning || saving}
              onClick={() => void applyAssign()}
            >
              <CheckCircle2 size={13} />
              {saving ? "应用中..." : hasPendingChanges ? "应用相机绑定 *" : "应用相机绑定"}
            </button>
          )}
        </div>
      </div>

      {!hasScanned ? (
        <>
          {runtimeHasAwaiting && (
            <div className="rb-fault-banner is-warn" style={{ marginBottom: 0 }}>
              <div className="rb-fault-row">
                <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                <span>
                  为避免重启后 `/dev/video*` 漂移接错视角，外置 UVC 相机启动时默认未绑定。
                  请点击右上角「扫描 /dev/video*」读取本机设备并手动指定 Front / Side。
                </span>
              </div>
            </div>
          )}

          <div className="rb-row" style={{ gap: 10, flexWrap: "wrap" }}>
            {SLOT_META.map((slot) => {
              const st = formatRuntimeStatus(slot);
              return (
                <div key={slot.key} className="rb-field" style={{ flex: "1 1 220px" }}>
                  <label style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                    <span>{slot.title}</span>
                    <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
                      {slot.badge}
                    </span>
                  </label>
                  <div className={`rb-pill rb-mono ${st.pillClass}`} style={{ justifyContent: "flex-start", padding: "6px 9px", fontSize: 11 }}>
                    {st.text}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="rb-muted" style={{ fontSize: 11.5 }}>
            未点击扫描按钮前，系统不会自动读取 /dev/video* 设备节点。
          </div>
        </>
      ) : (
        <>
          {offlineConfigured.length > 0 && (
            <div className="rb-fault-banner is-warn" style={{ marginBottom: 0 }}>
              <div className="rb-stack" style={{ gap: 4 }}>
                {offlineConfigured.map((oc) => (
                  <div key={oc.cam_id} className="rb-fault-row">
                    <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                    <span>
                      <strong>{oc.cam_id}</strong>（{oc.mount_slot} · {oc.product_name} · SN:{" "}
                      <span className="rb-mono">{oc.expected_serial}</span>
                      {oc.last_usb_port ? ` · 原端口 ${oc.last_usb_port}` : ""}）当前离线：{oc.advice}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {awaitingManualSlots.length > 0 && (
            <div className="rb-fault-banner is-warn" style={{ marginBottom: 0 }}>
              <div className="rb-fault-row">
                <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                <span>
                  为避免重启后 `/dev/video*` 漂移接错视角，外置 UVC 相机（{awaitingManualSlots.join(" / ")}）启动时默认未绑定。
                  请先查看下方各设备抓拍画面并指定 Front / Side，然后点击「应用相机绑定」。
                </span>
              </div>
            </div>
          )}

          <div className="rb-row" style={{ gap: 10, flexWrap: "wrap" }}>
            {SLOT_META.map((slot) => {
              const curVal = selection[slot.key];
              const curAssigned = assignments?.[slot.key];
              const isAwaiting = curAssigned?.awaiting_selection && curVal === "none";
              const isOfflineBound =
                curVal.startsWith("usb:offline:") && !detected.some((c) => c.hardware_id === curVal);
              return (
                <div key={slot.key} className="rb-field" style={{ flex: "1 1 240px" }}>
                  <label style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                    <span>{slot.title}</span>
                    <span className={`rb-pill rb-mono ${isAwaiting ? "rb-pill-warn" : ""}`} style={{ fontSize: 10 }}>
                      {isAwaiting ? "待手动选择" : slot.badge}
                    </span>
                  </label>
                  <select
                    className="rb-select"
                    aria-label={slot.title}
                    value={curVal}
                    onChange={(e) => handleSelectSlot(slot.key, e.target.value)}
                  >
                    {slot.allowNone && <option value="none">未绑定 / 待手动选择 (None)</option>}
                    <option value="mock">模拟虚拟相机 (Mock)</option>
                    {isOfflineBound && (
                      <option value={curVal}>
                        [已断开] {curAssigned?.product_name || curAssigned?.device || curVal}
                      </option>
                    )}
                    {detected.map((cam) => {
                      const usedByOther = (["wrist", "front", "side"] as SlotKey[]).find(
                        (k) => k !== slot.key && selection[k] === cam.hardware_id
                      );
                      const suffix = usedByOther ? `（当前在 ${usedByOther}，选择将自动切换）` : "";
                      return (
                        <option key={cam.hardware_id} value={cam.hardware_id}>
                          {cam.display_label}
                          {suffix}
                        </option>
                      );
                    })}
                  </select>
                </div>
              );
            })}
          </div>

          {detected.length > 0 ? (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
                gap: 10,
              }}
            >
              {detected.map((cam) => {
                const roleTag = slotLabelForHw(cam.hardware_id);
                const isBound = roleTag !== "未分配";
                const tick = previewTickByDevice[cam.device] || 1;
                const failed = Boolean(previewFailedByDevice[cam.device]);
                const isFront = selection.front === cam.hardware_id;
                const isSide = selection.side === cam.hardware_id;

                return (
                  <div
                    key={cam.hardware_id}
                    className="rb-cam-preview-box"
                    style={{ padding: "8px 10px", gap: 6 }}
                    title={`驱动: ${cam.recommended_driver} · 节点: ${cam.video_nodes.join(", ")} · VID:PID ${cam.vendor_id}:${cam.product_id} · SN: ${cam.serial || "N/A"}`}
                  >
                    <div className="rb-row" style={{ justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                      <span className="rb-pill rb-mono rb-pill-ok" style={{ fontSize: 10.5 }}>
                        {cam.device || "?"}
                      </span>
                      <span className={`rb-pill rb-mono ${isBound ? "rb-pill-ok" : "rb-pill-warn"}`} style={{ fontSize: 10 }}>
                        {roleTag}
                      </span>
                    </div>

                    <div className="rb-mono" style={{ fontSize: 11, fontWeight: 600 }}>
                      {cam.has_depth ? "RGB-D" : "UVC"} · {cam.product_name}
                    </div>
                    <div className="rb-muted rb-mono" style={{ fontSize: 10 }}>
                      USB {cam.usb_port || "?"} {cam.serial ? `· SN:${cam.serial.slice(-8)}` : ""}
                    </div>

                    {cam.device && (
                      failed ? (
                        <div
                          className="rb-mono rb-text-warn"
                          style={{
                            fontSize: 10.5,
                            padding: "18px 8px",
                            borderRadius: 6,
                            border: "1px dashed var(--border)",
                            textAlign: "center",
                          }}
                        >
                          无法抓取 {cam.device} 预览帧（点击下方重拍再试）
                        </div>
                      ) : (
                        <img
                          src={client.cameraPreviewUrl(cam.device, tick)}
                          alt={`${cam.product_name} (${cam.device})`}
                          style={{
                            width: "100%",
                            aspectRatio: "4 / 3",
                            objectFit: "cover",
                            borderRadius: 6,
                            border: "1px solid var(--border)",
                            display: "block",
                            background: "var(--bg-surface)",
                          }}
                          onError={() =>
                            setPreviewFailedByDevice((prev) => ({ ...prev, [cam.device]: true }))
                          }
                        />
                      )
                    )}

                    <div className="rb-row" style={{ gap: 5, flexWrap: "wrap", justifyContent: "space-between" }}>
                      <div className="rb-row" style={{ gap: 4 }}>
                        {!cam.has_depth && (
                          <>
                            <button
                              type="button"
                              className={`rb-mini-btn ${isFront ? "rb-btn-primary" : ""}`}
                              style={{ padding: "2px 7px", fontSize: 10.5 }}
                              onClick={() => handleSelectSlot("front", isFront ? "none" : cam.hardware_id)}
                            >
                              {isFront ? "✓ Front" : "设为 Front"}
                            </button>
                            <button
                              type="button"
                              className={`rb-mini-btn ${isSide ? "rb-btn-primary" : ""}`}
                              style={{ padding: "2px 7px", fontSize: 10.5 }}
                              onClick={() => handleSelectSlot("side", isSide ? "none" : cam.hardware_id)}
                            >
                              {isSide ? "✓ Side" : "设为 Side"}
                            </button>
                          </>
                        )}
                      </div>
                      {cam.device && (
                        <button
                          type="button"
                          className="rb-mini-btn"
                          style={{ padding: "2px 7px", fontSize: 10.5 }}
                          onClick={() => refreshSinglePreview(cam.device)}
                          title={`重新抓取 ${cam.device} 最新画面`}
                        >
                          <RefreshCw size={10} />
                          重拍
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="rb-muted" style={{ fontSize: 11.5 }}>
              未检测到物理 USB 相机节点（/dev/video*），插入相机后点击「重新扫描 /dev/video*」即可读取。
            </div>
          )}
        </>
      )}

      {errMsg && (
        <div className="rb-run-log rb-mono rb-text-danger" style={{ maxHeight: "none" }}>
          {errMsg}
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
