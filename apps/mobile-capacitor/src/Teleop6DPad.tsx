import React, { useEffect, useRef, useState } from "react";
import { Move } from "lucide-react";

interface Teleop6DPadProps {
  armed: boolean;
  proposeOnly?: boolean;
  onDelta: (deltaXyz: [number, number, number]) => void;
}

export const Teleop6DPad: React.FC<Teleop6DPadProps> = ({ armed, onDelta, proposeOnly = false }) => {
  const padRef = useRef<HTMLDivElement | null>(null);
  const onDeltaRef = useRef(onDelta);
  onDeltaRef.current = onDelta;
  const [knob, setKnob] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [gyroOn, setGyroOn] = useState(false);
  const vecRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const draggingRef = useRef(false);

  // Stream bounded relative delta_xyz at 5 Hz while dragging or gyro tilt is active & armed
  useEffect(() => {
    if (!armed || proposeOnly) {
      setGyroOn(false);
      setKnob({ x: 0, y: 0 });
      vecRef.current = { x: 0, y: 0 };
      draggingRef.current = false;
      return;
    }
    const timer = window.setInterval(() => {
      const { x, y } = vecRef.current;
      if (Math.hypot(x, y) > 0.14) {
        // Map normalized joystick [-1, 1] -> conservative <= 1.2 cm per tick
        onDeltaRef.current([Number((-y * 0.012).toFixed(4)), Number((x * 0.012).toFixed(4)), 0]);
      }
    }, 200);
    return () => window.clearInterval(timer);
  }, [armed, proposeOnly]);

  // Optional Phone IMU tilt-to-XY mapping when gyro mode toggled on
  useEffect(() => {
    if (!gyroOn || !armed) return;
    const onOrient = (ev: DeviceOrientationEvent) => {
      const beta = Math.max(-35, Math.min(35, ev.beta ?? 0)); // front/back tilt
      const gamma = Math.max(-35, Math.min(35, ev.gamma ?? 0)); // left/right tilt
      const nx = gamma / 35;
      const ny = beta / 35;
      vecRef.current = { x: nx, y: ny };
      setKnob({ x: nx * 42, y: ny * 42 });
    };
    window.addEventListener("deviceorientation", onOrient);
    return () => {
      window.removeEventListener("deviceorientation", onOrient);
      vecRef.current = { x: 0, y: 0 };
      setKnob({ x: 0, y: 0 });
    };
  }, [gyroOn, armed]);

  const updateFromPointer = (clientX: number, clientY: number) => {
    const el = padRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const r = rect.width / 2 - 18;
    let dx = clientX - cx;
    let dy = clientY - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > r && dist > 0) {
      dx = (dx / dist) * r;
      dy = (dy / dist) * r;
    }
    setKnob({ x: dx, y: dy });
    vecRef.current = { x: dx / Math.max(1, r), y: dy / Math.max(1, r) };
  };

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 4 }}>
      <div
        ref={padRef}
        className={`rm-teleop-pad ${armed ? "armed" : ""}`}
        onPointerDown={(e) => {
          if (!armed) return;
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromPointer(e.clientX, e.clientY);
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current || !armed) return;
          updateFromPointer(e.clientX, e.clientY);
        }}
        onPointerUp={() => {
          const {x,y} = vecRef.current;
          if (armed && proposeOnly && draggingRef.current && Math.hypot(x,y) > .14) {
            onDeltaRef.current([Number((-y * .012).toFixed(4)), Number((x * .012).toFixed(4)), 0]);
          }
          draggingRef.current = false;
          vecRef.current = { x: 0, y: 0 };
          setKnob({ x: 0, y: 0 });
        }}
        onPointerCancel={() => {
          draggingRef.current = false;
          vecRef.current = { x: 0, y: 0 };
          setKnob({ x: 0, y: 0 });
        }}
      >
        <div
          className="rm-teleop-knob"
          style={{ transform: `translate(${knob.x.toFixed(1)}px, ${knob.y.toFixed(1)}px)` }}
        >
          <Move size={15} />
        </div>
      </div>

      <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 6 }}>
        <div style={{ fontSize: 11.5, fontWeight: 600 }}>平滑触控摇杆 / 陀螺仪 6D</div>
        <div style={{ fontSize: 11, color: "var(--muted)", lineHeight: 1.4 }}>
          {proposeOnly ? "拖动圆盘选择 XY 偏移，等待本机确认" : armed ? "按住拖动圆盘实时控制末端 XY（松手即停）" : "请先点击上方开启 300ms 安全武装"}
        </div>
        <button
          type="button"
          className={`rm-btn ${gyroOn ? "rm-btn-primary" : ""}`}
          style={{ fontSize: 11, padding: "6px 8px" }}
          disabled={!armed || proposeOnly}
          onClick={() => setGyroOn((v) => !v)}
        >
          {gyroOn ? "关闭手机倾角映射" : "开启手机陀螺仪倾角"}
        </button>
      </div>
    </div>
  );
};
