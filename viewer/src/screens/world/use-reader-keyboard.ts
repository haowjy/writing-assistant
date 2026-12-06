// Capability-driven keyboard navigation and pane shortcuts for the World Reader.
// Builds one active shortcut list from the current view so the keydown handler and KeysDialog always agree.
// Guards against firing through open Radix overlays, typing targets, and arrow-navigated controls.
import { useEffect, useRef } from "react"

import type { RolloutTab, StateTab } from "@/router"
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

const OPEN_TOOLTIP_SELECTOR = '[data-slot="tooltip-content"]:not([data-state="closed"])'

function hasOpenOverlay(): boolean {
  return Boolean(document.querySelector(OPEN_OVERLAY_SELECTOR))
}

function hasOpenTooltip(): boolean {
  return Boolean(document.querySelector(OPEN_TOOLTIP_SELECTOR))
}

function isArrowControlTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  return Boolean(
    target.closest(
      '[role="tablist"], [role="tab"], [role="radiogroup"], [role="radio"], [data-slot="toggle-group"], [data-slot="toggle-group-item"], [role="slider"]',
    ),
  )
}

export type ReaderShortcut = {
  id: string
  move: string
  keys: string[]
  click: string
}

type BoundShortcut = ReaderShortcut & {
  /** Escape is dispatched separately so Radix overlays can consume it first. */
  isEscape?: boolean
  /** Skip when focus is inside an arrow-navigated widget (tablist, radiogroup, slider). */
  skipInArrowControl?: boolean
  match: (e: KeyboardEvent) => boolean
  run: (e: KeyboardEvent) => void
}

export function useReaderKeyboard({
  timeline,
  selection,
  goNavItem,
  goOverview,
  goState,
  conversationPrimary,
  isProposeTrace,
  rolloutTab,
  stateTab,
  hasStateGate,
  openItem,
  onCloseOpen,
  onToggleSideTab,
  fullscreen,
  onExitFullscreen,
  onToggleFullscreen,
  turnCount,
  onStepTurn,
  hasError = false,
}: {
  timeline: WorldTimelineModel | null
  selection: ActiveSelection
  goNavItem: (item: TimelineNavItem | null) => void
  goOverview: () => void
  goState: (stateId: string, open?: string) => void
  conversationPrimary: boolean
  isProposeTrace: boolean
  rolloutTab: "primary" | "findings"
  stateTab: "gate" | "situations"
  hasStateGate: boolean
  openItem: string | undefined
  onCloseOpen: () => void
  onToggleSideTab: (next: StateTab | RolloutTab | undefined) => void
  fullscreen: "writing" | "side" | null
  onExitFullscreen: () => void
  onToggleFullscreen: (pane: "writing" | "side") => void
  turnCount: number
  onStepTurn: (dir: -1 | 1) => void
  hasError?: boolean
}): ReaderShortcut[] {
  const inTimeline = Boolean(
    timeline?.navItems.some((item) =>
      selection.kind === "rollout"
        ? item.kind === "rollout" && item.rollout.ep_id === selection.epId
        : item.kind === "state" && item.state.ep_id === selection.stateId,
    ),
  )

  const runnableSituationCount = timeline
    ? timeline.sections.reduce(
        (sum, sec) => sum + sec.situations.filter((s) => s.rollouts.length > 0).length,
        0,
      )
    : 0

  const activeStateSection =
    timeline && selection.kind === "state"
      ? (timeline.sections.find((s) => s.state.ep_id === selection.stateId) ?? null)
      : null

  const hasOpenItem = Boolean(
    selection.kind === "state" &&
      stateTab === "situations" &&
      openItem &&
      activeStateSection &&
      (activeStateSection.situations.some((s) => s.situation.name === openItem) ||
        activeStateSection.state.proposals.some((r) => r.ep_id === openItem)),
  )

  const proposeRunStateId =
    timeline && selection.kind === "rollout"
      ? (timeline.sections.find((s) =>
          s.state.proposals.some((p) => p.ep_id === selection.epId),
        )?.state.ep_id ?? null)
      : null

  const isTaskMakerTrace =
    selection.kind === "rollout" && (Boolean(proposeRunStateId) || isProposeTrace)

  const bound: BoundShortcut[] = []

  if (!hasError && timeline && inTimeline && timeline.navItems.length > 1) {
    bound.push({
      id: "step-nav",
      move: "Next / previous rollout or state",
      keys: ["→", "←"],
      click: "Any dot or state node",
      skipInArrowControl: true,
      match: (e) => !e.shiftKey && (e.key === "ArrowRight" || e.key === "ArrowLeft"),
      run: (e) => goNavItem(stepNavItem(timeline.navItems, selection, e.key === "ArrowRight" ? 1 : -1)),
    })
  }

  if (!hasError && timeline && inTimeline && timeline.flaggedCount > 0) {
    bound.push({
      id: "step-flagged",
      move: "Next / previous rollout marked !",
      keys: [".", ","],
      click: "Dot marked !",
      match: (e) => e.key === "." || e.key === ",",
      run: (e) => goNavItem(stepFlaggedItem(timeline.navItems, selection, e.key === "." ? 1 : -1)),
    })
  }

  if (!hasError && timeline && inTimeline && runnableSituationCount > 1) {
    bound.push({
      id: "step-situation",
      move: "Next / previous situation (same rollout #)",
      keys: ["Shift+→", "Shift+←"],
      click: "Situation label",
      skipInArrowControl: true,
      match: (e) => e.shiftKey && (e.key === "ArrowRight" || e.key === "ArrowLeft"),
      run: (e) => goNavItem(stepSituationItem(timeline, selection, e.key === "ArrowRight" ? 1 : -1)),
    })
  }

  if (!hasError) {
    bound.push({
      id: "fullscreen-writing",
      move:
        selection.kind === "state"
          ? "Files full screen, and back"
          : conversationPrimary
            ? "Conversation full screen, and back"
            : "Writing full screen, and back",
      keys: ["W"],
      click:
        selection.kind === "state"
          ? "⤢ on Files pane"
          : conversationPrimary
            ? "⤢ on Conversation pane"
            : "⤢ on writing pane",
      match: (e) => e.key === "w" || e.key === "W",
      run: () => onToggleFullscreen("writing"),
    })

    bound.push({
      id: "fullscreen-side",
      move: "Side pane full screen, and back",
      keys: ["C"],
      click: "⤢ on side pane",
      match: (e) => e.key === "c" || e.key === "C",
      run: () => onToggleFullscreen("side"),
    })

    if (fullscreen !== "writing") {
      if (selection.kind === "rollout" && !isTaskMakerTrace) {
        bound.push({
          id: "side-tab",
          move: conversationPrimary
            ? "Switch side tab (Files ↔ Findings)"
            : "Switch side tab (Conversation ↔ Findings)",
          keys: ["T"],
          click: "Side tab",
          match: (e) => e.key === "t" || e.key === "T",
          run: () => onToggleSideTab(rolloutTab === "findings" ? undefined : "findings"),
        })
      } else if (selection.kind === "state" && hasStateGate) {
        bound.push({
          id: "side-tab",
          move: "Switch side tab (Gate ↔ Placed here)",
          keys: ["T"],
          click: "Side tab",
          match: (e) => e.key === "t" || e.key === "T",
          run: () => onToggleSideTab(stateTab === "gate" ? "situations" : "gate"),
        })
      }
    }

    if (fullscreen !== "side" && selection.kind === "rollout" && !conversationPrimary && turnCount > 1) {
      bound.push({
        id: "step-turn",
        move: "Step files through turns",
        keys: ["[", "]"],
        click: "Turn buttons above the file",
        match: (e) => e.key === "[" || e.key === "]",
        run: (e) => onStepTurn(e.key === "[" ? -1 : 1),
      })
    }
  }

  if (!hasError && fullscreen !== null) {
    bound.push({
      id: "escape",
      move: "Exit full screen",
      keys: ["Esc"],
      click: "⤢ or side rail",
      isEscape: true,
      match: (e) => e.key === "Escape",
      run: () => onExitFullscreen(),
    })
  } else if (!hasError && hasOpenItem) {
    bound.push({
      id: "escape",
      move: "Back to Placed here",
      keys: ["Esc"],
      click: "← Placed here",
      isEscape: true,
      match: (e) => e.key === "Escape",
      run: () => onCloseOpen(),
    })
  } else if (!hasError && selection.kind === "rollout" && proposeRunStateId) {
    const epId = selection.epId
    bound.push({
      id: "escape",
      move: "Back to Task Maker run",
      keys: ["Esc"],
      click: "Task Maker run in top bar",
      isEscape: true,
      match: (e) => e.key === "Escape",
      run: () => goState(proposeRunStateId, epId),
    })
  } else {
    bound.push({
      id: "escape",
      move: "Back to overview",
      keys: ["Esc"],
      click: "Overview button",
      isEscape: true,
      match: (e) => e.key === "Escape",
      run: () => goOverview(),
    })
  }

  const boundRef = useRef(bound)
  useEffect(() => {
    boundRef.current = bound
  })

  useEffect(() => {
    // Capture whether an overlay (or only a passive tooltip) was open when Escape started,
    // before Radix's document-level DismissableLayer closes it in the bubble phase.
    // Radix Tooltip's DismissableLayer calls preventDefault() on Escape, which would otherwise
    // eat the Escape press after focus returns to a tooltipped trigger button.
    let escapeConsumedByOverlay = false
    let escapeHadTooltipOnly = false

    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        escapeConsumedByOverlay = hasOpenOverlay()
        escapeHadTooltipOnly = !escapeConsumedByOverlay && hasOpenTooltip()
      }
    }

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        const wasOverlay = escapeConsumedByOverlay
        const wasTooltipOnly = escapeHadTooltipOnly
        escapeConsumedByOverlay = false
        escapeHadTooltipOnly = false
        if (wasOverlay || (e.defaultPrevented && !wasTooltipOnly) || hasOpenOverlay() || isTypingTarget(e.target)) return
        const esc = boundRef.current.find((s) => s.isEscape && s.match(e))
        if (!esc) return
        e.preventDefault()
        esc.run(e)
        return
      }

      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || isTypingTarget(e.target) || hasOpenOverlay()) {
        return
      }

      for (const s of boundRef.current) {
        if (s.isEscape || !s.match(e)) continue
        if (s.skipInArrowControl && isArrowControlTarget(e.target)) return
        e.preventDefault()
        s.run(e)
        return
      }
    }

    window.addEventListener("keydown", onKeyCapture, true)
    window.addEventListener("keydown", onKey)
    return () => {
      window.removeEventListener("keydown", onKeyCapture, true)
      window.removeEventListener("keydown", onKey)
    }
  }, [])

  return bound
}
