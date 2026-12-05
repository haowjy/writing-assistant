// Keyboard navigation and pane shortcuts for the World Reader.
// Guards against firing through open Radix overlays, typing targets, and arrow-navigated controls.
import { useEffect } from "react"

import type { WorldSideTab } from "@/router"
import {
  stepFlaggedItem,
  stepNavItem,
  stepSituationItem,
  type ActiveSelection,
  type TimelineNavItem,
  type WorldTimelineModel,
} from "@/screens/world/timeline-model"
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

function hasOpenOverlay(): boolean {
  return Boolean(document.querySelector(OPEN_OVERLAY_SELECTOR))
}

function isArrowControlTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  return Boolean(
    target.closest(
      '[role="tablist"], [role="tab"], [role="radiogroup"], [role="radio"], [data-slot="toggle-group"], [data-slot="toggle-group-item"], [role="slider"]',
    ),
  )
}

export function useReaderKeyboard({
  timeline,
  selection,
  goNavItem,
  goOverview,
  rolloutTab,
  stateTab,
  hasStateGate,
  onToggleSideTab,
  onToggleFullscreen,
  onToggleTimeline,
  turnCount,
  onStepTurn,
}: {
  timeline: WorldTimelineModel | null
  selection: ActiveSelection
  goNavItem: (item: TimelineNavItem | null) => void
  goOverview: () => void
  rolloutTab: "primary" | "findings"
  stateTab: "gate" | "situations"
  hasStateGate: boolean
  onToggleSideTab: (next: WorldSideTab | undefined) => void
  onToggleFullscreen: (pane: "writing" | "side") => void
  onToggleTimeline: () => void
  turnCount: number
  onStepTurn: (dir: -1 | 1) => void
}) {
  useEffect(() => {
    // Capture whether an overlay was open when Escape started, before Radix's document-level
    // DismissableLayer closes and unmounts it in the bubble phase.
    let escapeConsumedByOverlay = false

    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        escapeConsumedByOverlay = hasOpenOverlay()
      }
    }

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        const wasOverlay = escapeConsumedByOverlay
        escapeConsumedByOverlay = false
        if (wasOverlay || e.defaultPrevented || hasOpenOverlay() || isTypingTarget(e.target)) return
        e.preventDefault()
        goOverview()
        return
      }

      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || isTypingTarget(e.target) || hasOpenOverlay()) {
        return
      }

      if (e.key === "ArrowRight") {
        if (isArrowControlTarget(e.target)) return
        e.preventDefault()
        if (!timeline) return
        if (e.shiftKey) goNavItem(stepSituationItem(timeline, selection, 1))
        else goNavItem(stepNavItem(timeline.navItems, selection, 1))
      } else if (e.key === "ArrowLeft") {
        if (isArrowControlTarget(e.target)) return
        e.preventDefault()
        if (!timeline) return
        if (e.shiftKey) goNavItem(stepSituationItem(timeline, selection, -1))
        else goNavItem(stepNavItem(timeline.navItems, selection, -1))
      } else if (e.key === ".") {
        e.preventDefault()
        if (timeline) goNavItem(stepFlaggedItem(timeline.navItems, selection, 1))
      } else if (e.key === ",") {
        e.preventDefault()
        if (timeline) goNavItem(stepFlaggedItem(timeline.navItems, selection, -1))
      } else if (e.key === "w" || e.key === "W") {
        e.preventDefault()
        onToggleFullscreen("writing")
      } else if (e.key === "c" || e.key === "C") {
        e.preventDefault()
        onToggleFullscreen("side")
      } else if (e.key === "t" || e.key === "T") {
        e.preventDefault()
        onToggleTimeline()
      } else if (e.key === "Tab") {
        e.preventDefault()
        if (selection.kind === "rollout") {
          onToggleSideTab(rolloutTab === "findings" ? undefined : "findings")
        } else if (hasStateGate) {
          onToggleSideTab(stateTab === "gate" ? "situations" : "gate")
        }
      } else if (e.key === "[" && selection.kind === "rollout" && turnCount > 1) {
        e.preventDefault()
        onStepTurn(-1)
      } else if (e.key === "]" && selection.kind === "rollout" && turnCount > 1) {
        e.preventDefault()
        onStepTurn(1)
      }
    }

    window.addEventListener("keydown", onKeyCapture, true)
    window.addEventListener("keydown", onKey)
    return () => {
      window.removeEventListener("keydown", onKeyCapture, true)
      window.removeEventListener("keydown", onKey)
    }
  }, [
    timeline,
    selection,
    goNavItem,
    goOverview,
    rolloutTab,
    stateTab,
    hasStateGate,
    onToggleSideTab,
    onToggleFullscreen,
    onToggleTimeline,
    turnCount,
    onStepTurn,
  ])
}
