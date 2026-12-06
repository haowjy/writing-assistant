// Esc on a world screen steps back one layer. An open overlay (dialog, menu, sheet, popover)
// takes the press for itself; a passive tooltip doesn't, even though Radix's tooltip calls
// preventDefault() on Escape (it opens on a trigger whenever focus returns there).
import { isTypingTarget } from "@/screens/world/utils"

const OPEN_OVERLAY_SELECTOR = [
  '[role="dialog"][data-state="open"]',
  '[role="alertdialog"][data-state="open"]',
  '[role="menu"][data-state="open"]',
  '[role="listbox"][data-state="open"]',
  '[data-slot="dialog-content"][data-state="open"]',
  '[data-slot="sheet-content"][data-state="open"]',
  '[data-slot="popover-content"][data-state="open"]',
  '[data-slot="select-content"][data-state="open"]',
  '[data-slot="dropdown-menu-content"][data-state="open"]',
].join(", ")

const OPEN_TOOLTIP_SELECTOR = '[data-slot="tooltip-content"]:not([data-state="closed"])'

export function hasOpenOverlay(): boolean {
  return Boolean(document.querySelector(OPEN_OVERLAY_SELECTOR))
}

/** Call `run` on an Esc no overlay or text field takes. Returns the cleanup. */
export function listenForEscape(run: (e: KeyboardEvent) => void): () => void {
  // Capture what was open before Radix's document-level listeners close it.
  let overlay = false
  let tooltipOnly = false
  const onCapture = (e: KeyboardEvent) => {
    if (e.key !== "Escape") return
    overlay = hasOpenOverlay()
    tooltipOnly = !overlay && Boolean(document.querySelector(OPEN_TOOLTIP_SELECTOR))
  }
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape") return
    const [wasOverlay, wasTooltipOnly] = [overlay, tooltipOnly]
    overlay = tooltipOnly = false
    if (wasOverlay || (e.defaultPrevented && !wasTooltipOnly) || hasOpenOverlay() || isTypingTarget(e.target)) return
    run(e)
  }
  window.addEventListener("keydown", onCapture, true)
  window.addEventListener("keydown", onKey)
  return () => {
    window.removeEventListener("keydown", onCapture, true)
    window.removeEventListener("keydown", onKey)
  }
}
