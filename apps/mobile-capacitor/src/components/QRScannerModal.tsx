import React, { useEffect, useRef, useState } from "react";
import { QrCode, X } from "lucide-react";

interface QRScannerModalProps {
  open: boolean;
  onClose: () => void;
  onDetected: (rawValue: string) => void;
}

interface BarcodeDetectorLike {
  detect: (src: ImageBitmapSource) => Promise<Array<{ rawValue?: string }>>;
}

export const QRScannerModal: React.FC<QRScannerModalProps> = ({ open, onClose, onDetected }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const onDetectedRef = useRef(onDetected);
  onDetectedRef.current = onDetected;
  const [status, setStatus] = useState("正在启动后置相机...");

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    let stream: MediaStream | null = null;
    let timer = 0;

    const start = async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setStatus("当前环境未开放摄像头权限，请返回粘贴 Pairing URI 或使用局域网自动发现。");
        return;
      }
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const vid = videoRef.current;
        if (vid) {
          vid.srcObject = stream;
          await vid.play().catch(() => {});
        }

        const DetectorCtor = (
          window as unknown as {
            BarcodeDetector?: new (opts: { formats: string[] }) => BarcodeDetectorLike;
          }
        ).BarcodeDetector;

        if (!DetectorCtor) {
          setStatus("相机已就绪，但当前 WebView 未内置 BarcodeDetector，请点击下方粘贴链接配对。");
          return;
        }
        const detector = new DetectorCtor({ formats: ["qr_code"] });
        setStatus("请将桌面端「手机伴侣配对二维码」对准取景框...");

        const scanTick = async () => {
          if (cancelled || !videoRef.current) return;
          try {
            if (videoRef.current.readyState >= 2) {
              const codes = await detector.detect(videoRef.current);
              const hit = codes.find((c) => c.rawValue && c.rawValue.trim().length > 0);
              if (hit?.rawValue) {
                onDetectedRef.current(hit.rawValue.trim());
                return;
              }
            }
          } catch {
            /* ignore single-frame decode error */
          }
          timer = window.setTimeout(() => void scanTick(), 220);
        };
        timer = window.setTimeout(() => void scanTick(), 300);
      } catch (err) {
        setStatus(`摄像头打开失败: ${String(err)}`);
      }
    };

    void start();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
      if (stream) stream.getTracks().forEach((t) => t.stop());
    };
  }, [open]);

  if (!open) return null;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 9999,
        background: "rgba(9, 13, 22, 0.86)",
        backdropFilter: "blur(8px)",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        padding: 16,
      }}
    >
      <div
        className="rm-card"
        style={{
          width: "100%",
          maxWidth: 380,
          display: "flex",
          flexDirection: "column",
          gap: 10,
          padding: 14,
        }}
      >
        <div className="rm-card-head">
          <span className="rm-card-title">
            <QrCode size={15} />
            扫描桌面端配对二维码
          </span>
          <button className="rm-btn" style={{ padding: "4px 8px" }} onClick={onClose} aria-label="关闭扫码器">
            <X size={14} />
          </button>
        </div>

        <div
          style={{
            position: "relative",
            width: "100%",
            aspectRatio: "4 / 3",
            borderRadius: 12,
            overflow: "hidden",
            background: "#0b0f18",
            border: "1px solid var(--border)",
          }}
        >
          <video
            ref={videoRef}
            playsInline
            muted
            style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
          />
          <div
            style={{
              position: "absolute",
              inset: "18% 22%",
              border: "2px solid #38bdf8",
              borderRadius: 12,
              boxShadow: "0 0 0 9999px rgba(0, 0, 0, 0.28)",
              pointerEvents: "none",
            }}
          />
        </div>

        <div className="rm-mono" style={{ fontSize: 11.5, color: "var(--muted)", textAlign: "center" }}>
          {status}
        </div>
        <button className="rm-btn" onClick={onClose}>
          返回手动配对
        </button>
      </div>
    </div>
  );
};
