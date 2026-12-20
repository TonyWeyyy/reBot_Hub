import React, { useEffect, useRef } from "react";
import { AlertTriangle, CheckCircle2, Info, ShieldAlert, X } from "lucide-react";

export interface ConfirmDialogOptions {
  title: string;
  description: string;
  badge?: string;
  tone?: "danger" | "warning" | "info";
  checklist?: string[];
  confirmLabel?: string;
  cancelLabel?: string;
}

export interface ConfirmModalProps {
  open: boolean;
  options: ConfirmDialogOptions | null;
  onConfirm: () => void;
  onCancel: () => void;
}

export const ConfirmModal: React.FC<ConfirmModalProps> = ({ open, options, onConfirm, onCancel }) => {
  const cancelBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const rafId = window.requestAnimationFrame(() => {
      cancelBtnRef.current?.focus();
    });
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onCancel();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open, onCancel]);

  if (!open || !options) return null;

  const tone = options.tone ?? "warning";
  const badgeCls =
    tone === "danger"
      ? "rb-pill rb-mono rb-pill-danger"
      : tone === "warning"
      ? "rb-pill rb-mono rb-pill-warn"
      : "rb-pill rb-mono rb-pill-accent";

  const ToneIcon = tone === "danger" ? ShieldAlert : tone === "warning" ? AlertTriangle : Info;

  return (
    <div className="rb-confirm-backdrop" onClick={onCancel}>
      <div
        className="rb-confirm-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="rb-confirm-title"
        data-tone={tone}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="rb-confirm-head">
          <div className="rb-confirm-head-left">
            <span className={`rb-confirm-icon-badge ${tone}`}>
              <ToneIcon size={16} />
            </span>
            <div className="rb-confirm-title-wrap">
              <div className="rb-confirm-title-row">
                <h3 id="rb-confirm-title" className="rb-confirm-title">
                  {options.title}
                </h3>
                {options.badge && <span className={badgeCls}>{options.badge}</span>}
              </div>
            </div>
          </div>
          <button
            type="button"
            className="rb-icon-btn"
            aria-label="关闭确认框"
            onClick={onCancel}
            style={{ flexShrink: 0 }}
          >
            <X size={14} />
          </button>
        </div>

        <div className="rb-confirm-body">
          <p className="rb-confirm-desc">{options.description}</p>
          {options.checklist && options.checklist.length > 0 && (
            <ul className="rb-confirm-checklist">
              {options.checklist.map((item, idx) => (
                <li key={idx} className="rb-confirm-check-item">
                  <CheckCircle2 size={13} className="rb-confirm-check-icon" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rb-confirm-foot">
          <span className="rb-confirm-kbd rb-mono">Esc 取消</span>
          <div className="rb-row" style={{ gap: 8 }}>
            <button ref={cancelBtnRef} type="button" className="rb-btn" onClick={onCancel}>
              {options.cancelLabel || "取消"}
            </button>
            <button
              type="button"
              className={`rb-btn ${tone === "danger" ? "rb-btn-confirm-danger" : "rb-btn-primary"}`}
              onClick={onConfirm}
            >
              {options.confirmLabel || "确认继续"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
