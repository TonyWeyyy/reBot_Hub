import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Info, X } from "lucide-react";
import type { HardwarePreview } from "@rebot/protocol-sdk";

export type HubActionDialogState =
  | {
      mode: "confirm";
      title: string;
      description: string;
      confirmLabel?: string;
      cancelLabel?: string;
      tone?: "info" | "warning" | "danger";
      onConfirm: () => void;
      onCancel: () => void;
    }
  | {
      mode: "prompt";
      title: string;
      description?: string;
      placeholder?: string;
      initialValue?: string;
      confirmLabel?: string;
      cancelLabel?: string;
      onConfirm: (value: string) => void;
      onCancel: () => void;
    }
  | {
      mode: "diff";
      title: string;
      preview: HardwarePreview;
      confirmLabel?: string;
      cancelLabel?: string;
      onConfirm: () => void;
      onCancel: () => void;
    };

export const CALIB_LABELS_ZH: Record<string, string> = {
  gravity: "重力补偿",
  handeye: "手眼标定",
  tactile: "触觉归零与双指核验",
  mit_gains: "MIT kp/kd 增益",
  gripper: "夹爪行程",
};

export const HubActionDialog: React.FC<{ dialog: HubActionDialogState | null }> = ({ dialog }) => {
  const [text, setText] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (dialog?.mode === "prompt") {
      setText(dialog.initialValue ?? "");
      setError("");
    }
  }, [dialog]);

  useEffect(() => {
    if (!dialog) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") dialog.onCancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [dialog]);

  if (!dialog) return null;

  const tone = dialog.mode === "confirm" ? dialog.tone ?? "info" : dialog.mode === "diff" && !dialog.preview.ok ? "danger" : "info";
  const BadgeIcon = tone === "danger" || tone === "warning" ? AlertTriangle : dialog.mode === "diff" ? CheckCircle2 : Info;

  return (
    <div
      className="rb-confirm-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={dialog.title}
      onClick={(e) => {
        if (e.target === e.currentTarget) dialog.onCancel();
      }}
    >
      <div className="rb-confirm-card" style={{ width: dialog.mode === "diff" ? "min(640px, 94vw)" : "min(440px, 92vw)" }}>
        <div className="rb-confirm-head">
          <div className="rb-confirm-head-left">
            <span className={`rb-confirm-icon-badge ${tone}`}>
              <BadgeIcon size={16} />
            </span>
            <div className="rb-confirm-title-wrap">
              <div className="rb-confirm-title">{dialog.title}</div>
            </div>
          </div>
          <button type="button" className="rb-icon-btn" onClick={dialog.onCancel} aria-label="关闭">
            <X size={14} />
          </button>
        </div>

        <div className="rb-confirm-body">
          {dialog.mode === "confirm" && <div className="rb-confirm-desc">{dialog.description}</div>}

          {dialog.mode === "prompt" && (
            <div className="rb-stack" style={{ gap: 8 }}>
              {dialog.description && <div className="rb-confirm-desc">{dialog.description}</div>}
              <input
                className="rb-input"
                autoFocus
                placeholder={dialog.placeholder ?? "请输入名称"}
                value={text}
                maxLength={80}
                onChange={(e) => {
                  setText(e.target.value);
                  setError("");
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    const trimmed = text.trim();
                    if (!trimmed) {
                      setError("名称不能为空");
                      return;
                    }
                    dialog.onConfirm(trimmed);
                  }
                }}
              />
              {error && <div className="rb-text-danger" style={{ fontSize: 12 }}>{error}</div>}
            </div>
          )}

          {dialog.mode === "diff" && (
            <div className="rb-stack" style={{ gap: 10 }}>
              <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", fontSize: 12 }}>
                <span className="rb-pill rb-mono">目标版本 {dialog.preview.assembly_hash}</span>
                <span className="rb-pill">
                  负载 {(dialog.preview.mass_kg * 1000).toFixed(2)} g
                </span>
                <span className="rb-pill">
                  质心 [{dialog.preview.com_m.map((v) => (v * 1000).toFixed(1)).join(", ")}] mm
                </span>
                <span className={`rb-pill ${dialog.preview.parity ? "rb-pill-ok" : "rb-pill-warn"}`}>
                  {dialog.preview.parity ? "URDF/MJCF 一致" : "模型待核对"}
                </span>
              </div>

              {!dialog.preview.ok && dialog.preview.conflicts.length > 0 && (
                <div className="rb-text-danger" style={{ fontSize: 12, lineHeight: 1.7 }}>
                  <strong>检测到干涉冲突，暂不可应用：</strong>
                  {dialog.preview.conflicts.map((c, idx) => (
                    <div key={idx}>• {c}</div>
                  ))}
                </div>
              )}

              {dialog.preview.changes_readable && dialog.preview.changes_readable.length > 0 ? (
                <div className="rb-table-wrap" style={{ maxHeight: 240, overflow: "auto" }}>
                  <table className="rb-table" style={{ fontSize: 12 }}>
                    <thead>
                      <tr>
                        <th>项目</th>
                        <th>变更前</th>
                        <th>变更后</th>
                      </tr>
                    </thead>
                    <tbody>
                      {dialog.preview.changes_readable.map((item) => (
                        <tr key={item.field}>
                          <td><strong>{item.label}</strong></td>
                          <td className="rb-muted">{item.before}</td>
                          <td>{item.after}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="rb-muted" style={{ fontSize: 12 }}>
                  装配参数未发生变化，将按当前配置校验并重新编译。
                </div>
              )}

              <div className="rb-row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                <span className="rb-muted" style={{ fontSize: 12 }}>应用后建议核验：</span>
                {dialog.preview.recommended_calibrations.length > 0 ? (
                  dialog.preview.recommended_calibrations.map((k) => (
                    <span key={k} className="rb-pill rb-pill-warn" style={{ fontSize: 11.5 }}>
                      {CALIB_LABELS_ZH[k] ?? k}
                    </span>
                  ))
                ) : (
                  <span className="rb-pill rb-pill-ok" style={{ fontSize: 11.5 }}>无须重标</span>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="rb-confirm-foot">
          <button type="button" className="rb-btn" onClick={dialog.onCancel}>
            {dialog.cancelLabel ?? "取消"}
          </button>
          <button
            type="button"
            disabled={dialog.mode === "diff" && !dialog.preview.ok}
            className={`rb-btn ${tone === "danger" ? "rb-btn-danger" : "rb-btn-primary"}`}
            onClick={() => {
              if (dialog.mode === "prompt") {
                const trimmed = text.trim();
                if (!trimmed) {
                  setError("名称不能为空");
                  return;
                }
                dialog.onConfirm(trimmed);
              } else {
                dialog.onConfirm();
              }
            }}
          >
            {dialog.confirmLabel ?? (dialog.mode === "diff" ? "确认应用" : "确认")}
          </button>
        </div>
      </div>
    </div>
  );
};
