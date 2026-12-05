// Shared ordered model of a world's states, situations, and rollouts.
// Drives the vertical overview, the horizontal timeline, and keyboard flipping so all three
// agree on order, numbering, and "!" flags.
import type { World, WorldGroup, WorldRollout, WorldSituation, WorldState } from "@/lib/api"
import {
  buildErrorSummary,
  rolloutProblems,
  situationName,
  situationRollouts,
  stateLabel,
  statesInOrder,
} from "@/screens/world/utils"

export type TimelineStateItem = {
  kind: "state"
  state: WorldState
  label: string
  stateIndex: number
}

export type TimelineRolloutItem = {
  kind: "rollout"
  rollout: WorldRollout
  group: WorldGroup
  index: number
  total: number
  modelLabel: string | null
  situation: WorldSituation
  situationLabel: string
  state: WorldState
  stateIndex: number
  flagged: boolean
  problems: string[]
  /** If this rollout's end became a child state, that state's ep_id. */
  makesStateId: string | null
}

export type TimelineNavItem = TimelineStateItem | TimelineRolloutItem

export type TimelineSituationEntry = {
  situation: WorldSituation
  label: string
  rollouts: TimelineRolloutItem[]
  /** True if any rollout in this situation produced the immediately following state. */
  makesNextStateId: string | null
  /** Non-null when this is a build_world situation that errored without producing a rollout. */
  buildError: string | null
}

export type TimelineStateSection = {
  state: WorldState
  label: string
  stateIndex: number
  madeBy: { situation: WorldSituation; rolloutIndex: number; epId: string; label: string } | null
  situations: TimelineSituationEntry[]
}

export type WorldTimelineModel = {
  sections: TimelineStateSection[]
  navItems: TimelineNavItem[]
  flaggedItems: TimelineRolloutItem[]
  totalRollouts: number
  flaggedCount: number
  buildError: string | null
}

export function buildWorldTimeline(world: World): WorldTimelineModel {
  const orderedStates = statesInOrder(world.states)
  const stateIds = new Set(orderedStates.map((s) => s.ep_id))
  const bySitName = new Map(world.situations.map((s) => [s.name, s]))

  // Map rollout ep_id -> { situation, rolloutIndex } so continued states know who made them.
  const rolloutMaker = new Map<string, { situation: WorldSituation; rolloutIndex: number; epId: string; label: string }>()
  for (const sit of world.situations) {
    const sitLabel = situationName(sit, world)
    for (const item of situationRollouts(sit)) {
      rolloutMaker.set(item.rollout.ep_id, {
        situation: sit,
        rolloutIndex: item.index,
        epId: item.rollout.ep_id,
        label: `${sitLabel} · rollout ${item.index}`,
      })
    }
  }

  const sections: TimelineStateSection[] = []
  const navItems: TimelineNavItem[] = []
  const flaggedItems: TimelineRolloutItem[] = []
  let totalRollouts = 0
  const worldBuildError = !world.build_rollout ? buildErrorSummary(world) : null

  orderedStates.forEach((st, stateIndex) => {
    const label = stateLabel(st, world)
    const stateItem: TimelineStateItem = { kind: "state", state: st, label, stateIndex }
    navItems.push(stateItem)

    const sits = st.situations
      .map((n) => bySitName.get(n))
      .filter((x): x is WorldSituation => Boolean(x))

    const sitEntries: TimelineSituationEntry[] = sits.map((sit) => {
      const sitLabel = situationName(sit, world)
      const indexed = situationRollouts(sit)
      let makesNextStateId: string | null = null
      const rollouts: TimelineRolloutItem[] = indexed.map((item) => {
        const problems = rolloutProblems(item.rollout, world)
        const flagged = problems.length > 0
        const makesStateId = stateIds.has(item.rollout.ep_id) ? item.rollout.ep_id : null
        if (makesStateId) makesNextStateId = makesStateId
        const entry: TimelineRolloutItem = {
          kind: "rollout",
          rollout: item.rollout,
          group: item.group,
          index: item.index,
          total: item.total,
          modelLabel: item.modelLabel,
          situation: sit,
          situationLabel: sitLabel,
          state: st,
          stateIndex,
          flagged,
          problems,
          makesStateId,
        }
        navItems.push(entry)
        totalRollouts += 1
        if (flagged) flaggedItems.push(entry)
        return entry
      })

      const buildError =
        sit.kind === "build_world" && rollouts.length === 0 ? worldBuildError : null
      return { situation: sit, label: sitLabel, rollouts, makesNextStateId, buildError }
    })

    sections.push({
      state: st,
      label,
      stateIndex,
      madeBy: st.kind !== "root" ? (rolloutMaker.get(st.ep_id) ?? null) : null,
      situations: sitEntries,
    })
  })

  return {
    sections,
    navItems,
    flaggedItems,
    totalRollouts,
    flaggedCount: flaggedItems.length,
    buildError: worldBuildError,
  }
}

export type ActiveSelection = { kind: "rollout"; epId: string } | { kind: "state"; stateId: string }

function findActiveNavIndex(navItems: TimelineNavItem[], selection: ActiveSelection): number {
  return navItems.findIndex((item) =>
    selection.kind === "rollout"
      ? item.kind === "rollout" && item.rollout.ep_id === selection.epId
      : item.kind === "state" && item.state.ep_id === selection.stateId,
  )
}

export function stepNavItem(
  navItems: TimelineNavItem[],
  selection: ActiveSelection,
  dir: 1 | -1,
): TimelineNavItem | null {
  const idx = findActiveNavIndex(navItems, selection)
  if (idx < 0) return null
  const next = idx + dir
  if (next < 0 || next >= navItems.length) return null
  return navItems[next]
}

export function stepFlaggedItem(
  navItems: TimelineNavItem[],
  selection: ActiveSelection,
  dir: 1 | -1,
): TimelineRolloutItem | null {
  const idx = findActiveNavIndex(navItems, selection)
  const flaggedIndices = navItems
    .map((item, i) => (item.kind === "rollout" && item.flagged ? i : -1))
    .filter((i) => i >= 0)
  if (flaggedIndices.length === 0) return null

  if (dir === 1) {
    const after = flaggedIndices.find((i) => i > idx)
    const target = after !== undefined ? after : flaggedIndices[0]
    return navItems[target] as TimelineRolloutItem
  } else {
    const before = [...flaggedIndices].reverse().find((i) => i < idx)
    const target = before !== undefined ? before : flaggedIndices[flaggedIndices.length - 1]
    return navItems[target] as TimelineRolloutItem
  }
}

export function stepSituationItem(
  model: WorldTimelineModel,
  selection: ActiveSelection,
  dir: 1 | -1,
): TimelineRolloutItem | null {
  const runnableSits = model.sections.flatMap((sec) =>
    sec.situations.filter((s) => s.rollouts.length > 0),
  )
  if (runnableSits.length === 0) return null

  let currentSitIdx = -1
  let preferredNumber = 1
  if (selection.kind === "rollout") {
    for (let i = 0; i < runnableSits.length; i++) {
      const hit = runnableSits[i].rollouts.find((r) => r.rollout.ep_id === selection.epId)
      if (hit) {
        currentSitIdx = i
        preferredNumber = hit.index
        break
      }
    }
  } else {
    const secIdx = model.sections.findIndex((s) => s.state.ep_id === selection.stateId)
    if (secIdx >= 0) {
      const firstInSec = model.sections[secIdx].situations.find((s) => s.rollouts.length > 0)
      if (firstInSec) currentSitIdx = runnableSits.indexOf(firstInSec)
    }
  }

  const nextSitIdx = currentSitIdx < 0 ? 0 : currentSitIdx + dir
  if (nextSitIdx < 0 || nextSitIdx >= runnableSits.length) return null
  const targetSit = runnableSits[nextSitIdx]
  const pickIdx = Math.min(preferredNumber, targetSit.rollouts.length) - 1
  return targetSit.rollouts[pickIdx] ?? targetSit.rollouts[0] ?? null
}
