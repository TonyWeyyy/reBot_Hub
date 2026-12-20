/**
 * Dynamic High-Refresh-Rate Display Sync & Smooth Wheel Scroll Engine.
 *
 * - Automatically reads live OS monitor refresh rate from the Qt6 WebEngine desktop shell
 *   (`window.__REBOT_DISPLAY_HZ__` + `"rebot:display-hz"` CustomEvent whenever monitor / Hz changes).
 * - Automatically calibrates via a short one-shot `requestAnimationFrame` cadence probe when
 *   opened inside an external browser (Chrome / Edge / Firefox on 60 / 120 / 144 / 165 / 200 / 240 Hz).
 * - Drives mouse-wheel scrolling via a frame-rate-independent exponential spring synchronized to
 *   the live monitor refresh rate, stopping immediately on settle (0% idle CPU/GPU).
 */

declare global {
  interface Window {
    __REBOT_DISPLAY_HZ__?: number;
    __REBOT_DESKTOP_ENGINE__?: string;
    __rebotSetDisplayHz?: (hz: number) => void;
  }
}

const KNOWN_REFRESH_RATES = [60, 75, 90, 100, 120, 144, 165, 180, 200, 240, 300, 360];

let currentDisplayHz: number = clampHz(
  typeof window !== "undefined" ? window.__REBOT_DISPLAY_HZ__ : undefined
);
let probedExternalHz = false;
const listeners = new Set<(hz: number) => void>();

function clampHz(hz: number | undefined): number {
  if (typeof hz !== "number" || !Number.isFinite(hz) || hz < 30) {
    return 60;
  }
  return Math.max(30, Math.min(360, hz));
}

function snapRefreshRate(measuredHz: number): number {
  const clamped = clampHz(measuredHz);
  for (const nominal of KNOWN_REFRESH_RATES) {
    if (Math.abs(clamped - nominal) / nominal <= 0.035) {
      return nominal;
    }
  }
  return Math.round(clamped);
}

function notifyHz(hz: number): void {
  const next = clampHz(hz);
  if (Math.abs(next - currentDisplayHz) < 0.25) {
    return;
  }
  currentDisplayHz = next;
  for (const cb of listeners) {
    try {
      cb(currentDisplayHz);
    } catch {
      /* ignore subscriber error */
    }
  }
}

let eventBridgeBound = false;

function ensureDisplayHzSync(): void {
  if (typeof window === "undefined") return;

  if (typeof window.__REBOT_DISPLAY_HZ__ === "number" && window.__REBOT_DISPLAY_HZ__ >= 30) {
    currentDisplayHz = clampHz(window.__REBOT_DISPLAY_HZ__);
  }

  if (!eventBridgeBound) {
    eventBridgeBound = true;
    window.addEventListener("rebot:display-hz", (ev: Event) => {
      const detail = (ev as CustomEvent<{ hz?: number }>).detail;
      if (detail && typeof detail.hz === "number") {
        notifyHz(detail.hz);
      } else if (typeof window.__REBOT_DISPLAY_HZ__ === "number") {
        notifyHz(window.__REBOT_DISPLAY_HZ__);
      }
    });
  }

  // If running in a standard browser (not our Qt6 shell), measure actual rAF monitor Hz once
  if (!window.__REBOT_DESKTOP_ENGINE__ && !probedExternalHz) {
    probedExternalHz = true;
    const deltas: number[] = [];
    let lastTs = 0;
    const sample = (now: number) => {
      if (lastTs > 0) {
        const dt = now - lastTs;
        if (dt >= 2.0 && dt <= 40.0) {
          deltas.push(dt);
        }
      }
      lastTs = now;
      if (deltas.length < 32) {
        window.requestAnimationFrame(sample);
        return;
      }
      deltas.sort((a, b) => a - b);
      const medianDt = deltas[Math.floor(deltas.length / 2)] || 16.667;
      const estimated = snapRefreshRate(1000 / medianDt);
      // Only update if Qt6 desktop shell didn't inject an authoritative OS value in the meantime
      if (!window.__REBOT_DESKTOP_ENGINE__) {
        notifyHz(estimated);
      }
    };
    window.requestAnimationFrame(sample);
  }
}

export function getDisplayHz(): number {
  ensureDisplayHzSync();
  return currentDisplayHz;
}

export function getDesktopEngine(): string {
  if (typeof window === "undefined") return "browser";
  return window.__REBOT_DESKTOP_ENGINE__ || "browser";
}

export function subscribeDisplayHz(cb: (hz: number) => void): () => void {
  ensureDisplayHzSync();
  listeners.add(cb);
  cb(currentDisplayHz);
  return () => {
    listeners.delete(cb);
  };
}

interface ScrollSpringState {
  current: number;
  target: number;
  lastApplied: number;
  lastTs: number;
  rafId: number;
}

const BYPASS_SELECTOR =
  "canvas, .react-flow, .rb-twin-shell, [data-native-wheel='true']";

function isVerticallyScrollable(el: HTMLElement): boolean {
  if (el.scrollHeight <= el.clientHeight + 1) return false;
  const style = window.getComputedStyle(el);
  const oy = style.overflowY;
  return oy === "auto" || oy === "scroll" || oy === "overlay";
}

function findScrollTarget(start: EventTarget | null, deltaY: number): HTMLElement | null {
  let node = start instanceof HTMLElement ? start : null;
  while (node && node !== document.body && node !== document.documentElement) {
    if (isVerticallyScrollable(node)) {
      const maxScroll = node.scrollHeight - node.clientHeight;
      if (
        (deltaY > 0 && node.scrollTop < maxScroll - 0.5) ||
        (deltaY < 0 && node.scrollTop > 0.5)
      ) {
        return node;
      }
    }
    node = node.parentElement;
  }
  return null;
}

function normalizeWheelDeltaY(e: WheelEvent, container: HTMLElement): number {
  let dy = e.deltaY;
  if (e.deltaMode === 1) {
    // DOM_DELTA_LINE
    dy *= 38;
  } else if (e.deltaMode === 2) {
    // DOM_DELTA_PAGE
    dy *= Math.max(240, container.clientHeight * 0.85);
  }
  return dy;
}

/**
 * Installs a dynamic-Hz smooth wheel scroller across ReBot Hub scrollable containers.
 * Returns a cleanup disposer.
 */
export function installHighRefreshWheelScroll(): () => void {
  if (typeof window === "undefined") return () => {};
  ensureDisplayHzSync();

  const states = new Map<HTMLElement, ScrollSpringState>();

  const cancelElement = (el: HTMLElement) => {
    const st = states.get(el);
    if (!st) return;
    if (st.rafId) {
      window.cancelAnimationFrame(st.rafId);
    }
    states.delete(el);
  };

  const cancelAll = () => {
    for (const st of states.values()) {
      if (st.rafId) window.cancelAnimationFrame(st.rafId);
    }
    states.clear();
  };

  const onWheel = (e: WheelEvent) => {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.shiftKey) return;
    if (Math.abs(e.deltaY) < 0.01) return;
    // Allow horizontal touchpad swipes natively
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;

    const targetEl = e.target instanceof Element ? e.target : null;
    if (targetEl && targetEl.closest(BYPASS_SELECTOR)) {
      return;
    }

    const scroller = findScrollTarget(e.target, e.deltaY);
    if (!scroller) return;

    const deltaPx = normalizeWheelDeltaY(e, scroller);
    const maxScroll = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
    if (maxScroll <= 0) return;

    e.preventDefault();

    const now = performance.now();
    let st = states.get(scroller);
    if (!st) {
      st = {
        current: scroller.scrollTop,
        target: scroller.scrollTop,
        lastApplied: scroller.scrollTop,
        lastTs: now,
        rafId: 0,
      };
      states.set(scroller, st);
    } else if (Math.abs(scroller.scrollTop - st.lastApplied) > 3.5) {
      // External scroll jump (e.g. scrollbar drag or programmatic scroll) -> resync
      st.current = scroller.scrollTop;
      st.target = scroller.scrollTop;
    }

    st.target = Math.max(0, Math.min(maxScroll, st.target + deltaPx));

    if (!st.rafId) {
      st.lastTs = now;
      const step = (ts: number) => {
        const cur = states.get(scroller);
        if (!cur) return;

        // Abort immediately if the element detached or user dragged the scrollbar
        if (!scroller.isConnected || Math.abs(scroller.scrollTop - cur.lastApplied) > 3.5) {
          cancelElement(scroller);
          return;
        }

        const dt = Math.min(0.05, Math.max(0.001, (ts - cur.lastTs) / 1000));
        cur.lastTs = ts;

        const maxNow = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
        cur.target = Math.max(0, Math.min(maxNow, cur.target));

        const diff = cur.target - cur.current;
        if (Math.abs(diff) < 0.35) {
          scroller.scrollTop = cur.target;
          cur.current = cur.target;
          cur.lastApplied = scroller.scrollTop;
          cur.rafId = 0;
          states.delete(scroller);
          return;
        }

        // Frame-rate-independent critically-damped exponential response (~56 ms tau)
        // Automatically renders at live OS Hz (200 Hz -> 5 ms steps, 144 Hz -> 6.9 ms, 60 Hz -> 16.7 ms)
        const alpha = 1 - Math.exp(-18.0 * dt);
        cur.current += diff * alpha;
        scroller.scrollTop = cur.current;
        cur.lastApplied = scroller.scrollTop;
        cur.rafId = window.requestAnimationFrame(step);
      };
      st.rafId = window.requestAnimationFrame(step);
    }
  };

  const onPointerDown = () => {
    // Release wheel spring immediately if user grabs a scrollbar thumb or interacts
    cancelAll();
  };

  const onKeyDown = (e: KeyboardEvent) => {
    if (
      e.key === "PageDown" ||
      e.key === "PageUp" ||
      e.key === "Home" ||
      e.key === "End" ||
      e.key === "ArrowUp" ||
      e.key === "ArrowDown"
    ) {
      cancelAll();
    }
  };

  document.addEventListener("wheel", onWheel, { passive: false });
  document.addEventListener("pointerdown", onPointerDown, { passive: true });
  document.addEventListener("keydown", onKeyDown, { passive: true });

  return () => {
    cancelAll();
    document.removeEventListener("wheel", onWheel);
    document.removeEventListener("pointerdown", onPointerDown);
    document.removeEventListener("keydown", onKeyDown);
  };
}
