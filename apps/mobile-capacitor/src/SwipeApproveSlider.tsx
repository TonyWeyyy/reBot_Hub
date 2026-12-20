import React, { useRef, useState } from "react";
import { Check, ChevronRight } from "lucide-react";

interface SwipeApproveSliderProps {
  label?: string;
  disabled?: boolean;
  onConfirm: () => void;
}

/**
 * Tactile right-swipe safety slider for L2/L3 real robot motion approval on mobile devices.
 * Prevents accidental pocket or single-finger taps.
 */
export const SwipeApproveSlider: React.FC<SwipeApproveSliderProps> = ({
  label = "向右滑动以批准真机执行",
  disabled = false,
  onConfirm,
}) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [ratio, setRatio] = useState(0);
  const [dragging, setDragging] = useState(false);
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

  const finishDrag = (finalRatio: number) => {
    setDragging(false);
    if (finalRatio >= 0.84) {
      setRatio(1);
      setConfirmed(true);
      if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
        navigator.vibrate([35, 30, 50]);
      }
      onConfirm();
      window.setTimeout(() => {
        setConfirmed(false);
        setRatio(0);
      }, 1200);
    } else {
      setRatio(0);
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
        if (disabled || confirmed) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        setDragging(true);
        updateFromClientX(e.clientX);
      }}
      onPointerMove={(e) => {
        if (!dragging) return;
        updateFromClientX(e.clientX);
      }}
      onPointerUp={(e) => {
        if (!dragging) return;
        const r = updateFromClientX(e.clientX);
        finishDrag(r);
      }}
      onPointerCancel={() => {
        setDragging(false);
        setRatio(0);
      }}
    >
      <div className="rm-swipe-fill" style={{ width: `${Math.max(14, ratio * 100)}%` }} />
      <span className="rm-swipe-label">{confirmed ? "已批准执行" : label}</span>
      <div
        className="rm-swipe-thumb"
        style={{ left: `calc(4px + ${ratio} * (100% - 54px))` }}
      >
        {confirmed ? <Check size={17} strokeWidth={2.5} /> : <ChevronRight size={18} strokeWidth={2.4} />}
      </div>
    </div>
  );
};
