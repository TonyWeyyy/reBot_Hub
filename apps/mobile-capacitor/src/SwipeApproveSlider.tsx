import React, { useRef, useState } from "react";
import { Check, ChevronRight } from "lucide-react";

interface SwipeApproveSliderProps {
  label?: string;
  disabled?: boolean;
  onConfirm: () => Promise<void>;
}

export const SwipeApproveSlider: React.FC<SwipeApproveSliderProps> = ({
  label = "滑动以执行模拟",
  disabled = false,
  onConfirm,
}) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [ratio, setRatio] = useState(0);
  const drag = useRef<{id: number; start: number; width: number} | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(false);
  React.useEffect(() => {
    if (disabled) { drag.current = null; setRatio(0); }
  }, [disabled]);
  const [confirmed, setConfirmed] = useState(false);

  const updateFromClientX = (clientX: number) => {
    const track = trackRef.current;
    if (!track) return 0;
    const rect = track.getBoundingClientRect();
    const thumbW = 46;
    const usable = Math.max(1, rect.width - thumbW - 8);
    const next = Math.max(0, Math.min(1, (clientX - rect.left - thumbW / 2 - 4) / usable));
    setRatio(next);
    return next;
  };

  const finishDrag = async () => {
    setPending(true);
    try {
      await onConfirm();
      setConfirmed(true);
      navigator.vibrate?.([35, 30, 50]);
    } catch {
      setError(true);
      setRatio(0);
    } finally {
      setPending(false);
    }
  };

  return (
    <div
      ref={trackRef}
      className={`rm-swipe-track ${confirmed ? "confirmed" : ""} ${disabled ? "disabled" : ""}`}
      role="slider"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(ratio * 100)}
      onPointerDown={(e) => {
        if (disabled || pending || confirmed || drag.current || !e.isPrimary || e.button !== 0) return;
        const rect = e.currentTarget.getBoundingClientRect();
        if (e.clientX - rect.left > 52 || rect.width < 110) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = {id: e.pointerId, start: e.clientX, width: rect.width};
        setError(false);
      }}
      onPointerMove={(e) => {
        if (drag.current?.id === e.pointerId) updateFromClientX(e.clientX);
      }}
      onPointerUp={(e) => {
        const d = drag.current;
        if (!d || d.id !== e.pointerId) return;
        drag.current = null;
        if (!disabled && !pending && e.clientX - d.start >= (d.width - 54) * .85 && updateFromClientX(e.clientX) >= .96)
          void finishDrag();
        else setRatio(0);
      }}
      onLostPointerCapture={() => { if (drag.current) { drag.current = null; setRatio(0); } }}
      onPointerCancel={() => { drag.current = null; setRatio(0); }}
    >
      <div className="rm-swipe-fill" style={{ width: `${Math.max(14, ratio * 100)}%` }} />
      <span className="rm-swipe-label">{confirmed ? "模拟已启动" : pending ? "等待工作站回执…" : error ? "提交失败，请重新滑动" : label}</span>
      <div
        className="rm-swipe-thumb"
        style={{ left: `calc(4px + ${ratio} * (100% - 54px))` }}
      >
        {confirmed ? <Check size={17} strokeWidth={2.5} /> : <ChevronRight size={18} strokeWidth={2.4} />}
      </div>
    </div>
  );
};
