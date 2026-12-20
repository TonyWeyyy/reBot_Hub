/**
 * Global Editorial Floating Tooltip System for ReBot Hub Studio.
 *
 * Replaces clunky native OS/Chromium `title="..."` tooltips across the entire app
 * with a refined, theme-aware, GPU-composited floating tooltip featuring:
 * - Crisp editorial typography (Inter / PingFang SC / Noto Sans SC)
 * - Automatic title/subtitle hierarchy & monospace <kbd> shortcut badge extraction
 * - Smart viewport collision flipping (top / bottom / right) with centered caret
 * - Intent delay (220 ms) + instant warm handoff (40 ms) when gliding across toolbar/nav buttons
 */

type Placement = "top" | "bottom" | "right";

const TIP_ID = "rb-studio-tooltip";
const FIRST_DELAY_MS = 220;
const WARM_DELAY_MS = 40;
const WARM_WINDOW_MS = 320;
const VIEWPORT_PAD = 10;
const OFFSET_PX = 8;

function extractTipText(el: HTMLElement): string {
  const liveTitle = el.getAttribute("title");
  if (liveTitle && liveTitle.trim()) {
    const text = liveTitle.trim();
    el.setAttribute("data-rb-tip", text);
    if (!el.getAttribute("aria-label")) {
      el.setAttribute("aria-label", text);
    }
    el.removeAttribute("title");
    return text;
  }
  return (el.getAttribute("data-tooltip") || el.getAttribute("data-rb-tip") || "").trim();
}

function findTipTarget(start: EventTarget | null): HTMLElement | null {
  let node = start instanceof HTMLElement ? start : start instanceof Element ? start.parentElement : null;
  while (node && node !== document.body && node !== document.documentElement) {
    if (
      node.hasAttribute("title") ||
      node.hasAttribute("data-rb-tip") ||
      node.hasAttribute("data-tooltip")
    ) {
      const txt = extractTipText(node);
      if (txt) return node;
    }
    node = node.parentElement;
  }
  return null;
}

function renderTipContent(body: HTMLElement, rawText: string): void {
  body.textContent = "";

  // Extract shortcut hint like "（快捷键: F12 / Pause）" into a sleek <kbd> badge
  let shortcut = "";
  let cleaned = rawText.replace(/[（(]\s*快捷键\s*[:：]\s*([^）)]+)\s*[）)]/u, (_m, key: string) => {
    shortcut = key.trim();
    return " ";
  });
  cleaned = cleaned.replace(/\s*·\s*/g, " · ").replace(/\s{2,}/g, " ").replace(/\s+·\s*$/, "").trim();

  // Smart primary + secondary split for readable micro-documentation
  let primary = cleaned;
  let secondary = "";
  const dotIdx = cleaned.indexOf(" · ");
  if (dotIdx > 0 && cleaned.length > 18) {
    primary = cleaned.slice(0, dotIdx).trim();
    secondary = cleaned.slice(dotIdx + 3).trim();
  } else {
    const colonMatch = cleaned.match(/^([^：:]{2,18})[：:]\s*(.+)$/u);
    if (colonMatch && cleaned.length > 26) {
      primary = colonMatch[1].trim();
      secondary = colonMatch[2].trim();
    }
  }

  const head = document.createElement("div");
  head.className = "rb-tip-head";

  const titleSpan = document.createElement("span");
  titleSpan.className = secondary ? "rb-tip-title" : "rb-tip-single";
  titleSpan.textContent = primary;
  head.appendChild(titleSpan);

  if (shortcut) {
    const kbd = document.createElement("kbd");
    kbd.className = "rb-tip-kbd";
    kbd.textContent = shortcut;
    head.appendChild(kbd);
  }

  body.appendChild(head);

  if (secondary) {
    const desc = document.createElement("div");
    desc.className = "rb-tip-desc";
    desc.textContent = secondary;
    body.appendChild(desc);
  }
}

export function installStudioTooltips(): () => void {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return () => {};
  }

  let tipEl = document.getElementById(TIP_ID);
  if (!tipEl) {
    tipEl = document.createElement("div");
    tipEl.id = TIP_ID;
    tipEl.className = "rb-studio-tip";
    tipEl.setAttribute("role", "tooltip");
    tipEl.setAttribute("aria-hidden", "true");

    const arrow = document.createElement("div");
    arrow.className = "rb-studio-tip-arrow";
    const body = document.createElement("div");
    body.className = "rb-studio-tip-body";
    tipEl.appendChild(body);
    tipEl.appendChild(arrow);
    document.body.appendChild(tipEl);
  }

  const bodyEl = tipEl.querySelector(".rb-studio-tip-body") as HTMLElement;
  const arrowEl = tipEl.querySelector(".rb-studio-tip-arrow") as HTMLElement;

  let activeTarget: HTMLElement | null = null;
  let showTimer: number | null = null;
  let lastHideTs = 0;

  const clearTimer = () => {
    if (showTimer !== null) {
      window.clearTimeout(showTimer);
      showTimer = null;
    }
  };

  const hide = (recordWarm = true) => {
    clearTimer();
    if (tipEl && tipEl.classList.contains("visible")) {
      tipEl.classList.remove("visible");
      tipEl.setAttribute("aria-hidden", "true");
      if (recordWarm) lastHideTs = performance.now();
    }
    activeTarget = null;
  };

  const positionAndShow = (target: HTMLElement) => {
    if (!tipEl || !target.isConnected) {
      hide(false);
      return;
    }
    const text = extractTipText(target);
    if (!text) {
      hide(false);
      return;
    }

    renderTipContent(bodyEl, text);

    // Measure off-frame while keeping invisible
    tipEl.style.left = "0px";
    tipEl.style.top = "0px";
    const tipRect = tipEl.getBoundingClientRect();
    const tRect = target.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    const inCollapsedNav = Boolean(target.closest('.rb-nav[data-collapsed="true"]'));
    let placement: Placement = inCollapsedNav ? "right" : tRect.top < 68 ? "bottom" : "top";

    if (placement === "top" && tRect.top - tipRect.height - OFFSET_PX < VIEWPORT_PAD) {
      placement = "bottom";
    } else if (placement === "bottom" && tRect.bottom + tipRect.height + OFFSET_PX > vh - VIEWPORT_PAD) {
      placement = "top";
    } else if (placement === "right" && tRect.right + tipRect.width + OFFSET_PX > vw - VIEWPORT_PAD) {
      placement = "bottom";
    }

    let left = 0;
    let top = 0;

    if (placement === "right") {
      left = tRect.right + OFFSET_PX;
      top = tRect.top + tRect.height / 2 - tipRect.height / 2;
      top = Math.max(VIEWPORT_PAD, Math.min(vh - VIEWPORT_PAD - tipRect.height, top));
      const arrowY = Math.max(10, Math.min(tipRect.height - 10, tRect.top + tRect.height / 2 - top));
      arrowEl.style.left = "-4px";
      arrowEl.style.top = `${arrowY - 4}px`;
    } else {
      left = tRect.left + tRect.width / 2 - tipRect.width / 2;
      left = Math.max(VIEWPORT_PAD, Math.min(vw - VIEWPORT_PAD - tipRect.width, left));
      top = placement === "top" ? tRect.top - tipRect.height - OFFSET_PX : tRect.bottom + OFFSET_PX;
      top = Math.max(VIEWPORT_PAD, Math.min(vh - VIEWPORT_PAD - tipRect.height, top));
      const arrowX = Math.max(12, Math.min(tipRect.width - 12, tRect.left + tRect.width / 2 - left));
      arrowEl.style.left = `${arrowX - 4}px`;
      arrowEl.style.top = placement === "top" ? `${tipRect.height - 4}px` : "-4px";
    }

    tipEl.setAttribute("data-placement", placement);
    tipEl.style.left = `${Math.round(left)}px`;
    tipEl.style.top = `${Math.round(top)}px`;
    tipEl.setAttribute("aria-hidden", "false");
    tipEl.classList.add("visible");
  };

  const scheduleShow = (target: HTMLElement) => {
    if (activeTarget === target && tipEl?.classList.contains("visible")) return;
    clearTimer();
    activeTarget = target;
    const isWarm =
      tipEl?.classList.contains("visible") || performance.now() - lastHideTs < WARM_WINDOW_MS;
    const delay = isWarm ? WARM_DELAY_MS : FIRST_DELAY_MS;
    showTimer = window.setTimeout(() => {
      showTimer = null;
      if (activeTarget === target) {
        positionAndShow(target);
      }
    }, delay);
  };

  const onPointerOver = (e: PointerEvent) => {
    if (e.pointerType === "touch") return;
    const target = findTipTarget(e.target);
    if (!target) {
      if (activeTarget) hide(true);
      return;
    }
    scheduleShow(target);
  };

  const onPointerOut = (e: PointerEvent) => {
    if (!activeTarget) return;
    const related = e.relatedTarget instanceof Node ? e.relatedTarget : null;
    if (related && activeTarget.contains(related)) return;
    const nextTarget = findTipTarget(related);
    if (nextTarget) {
      scheduleShow(nextTarget);
    } else {
      hide(true);
    }
  };

  const onFocusIn = (e: FocusEvent) => {
    const target = findTipTarget(e.target);
    if (target && target.matches(":focus-visible")) {
      scheduleShow(target);
    }
  };

  const onImmediateDismiss = () => hide(false);

  document.addEventListener("pointerover", onPointerOver, true);
  document.addEventListener("pointerout", onPointerOut, true);
  document.addEventListener("focusin", onFocusIn, true);
  document.addEventListener("focusout", onImmediateDismiss, true);
  document.addEventListener("pointerdown", onImmediateDismiss, true);
  document.addEventListener("wheel", onImmediateDismiss, { capture: true, passive: true });
  document.addEventListener("keydown", onImmediateDismiss, true);
  window.addEventListener("blur", onImmediateDismiss);

  return () => {
    clearTimer();
    document.removeEventListener("pointerover", onPointerOver, true);
    document.removeEventListener("pointerout", onPointerOut, true);
    document.removeEventListener("focusin", onFocusIn, true);
    document.removeEventListener("focusout", onImmediateDismiss, true);
    document.removeEventListener("pointerdown", onImmediateDismiss, true);
    document.removeEventListener("wheel", onImmediateDismiss, true);
    document.removeEventListener("keydown", onImmediateDismiss, true);
    window.removeEventListener("blur", onImmediateDismiss);
    tipEl?.remove();
  };
}
