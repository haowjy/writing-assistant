// Collapsible docked vertical Metro-Line rail for navigating World States.
// Renders lightweight SVG rail lanes + cubic Bezier fork curves beside each state row,
// highlights the active lineage, mutes off-path branches, and supports Up/Down keyboard nav.
import { GitBranch, X } from "lucide-react"
import { useMemo } from "react"

import { Button } from "@/components/ui/button"
import type { World, WorldState } from "@/lib/api"
import { stateLabel, stateLineage } from "@/screens/world/utils"

type RailRow = {
  state: WorldState
  lane: number
  parentLane: number | null
  parentRowIdx: number | null
  hasChildren: boolean
  passingLanesTop: number[]
  passingLanesBottom: number[]
}

const ROW_H = 48
const LANE_W = 16
const PAD_X = 11

function buildMetroRows(states: WorldState[]): { rows: RailRow[]; maxLane: number } {
  const byId = new Map(states.map((s) => [s.ep_id, s]))
  const childrenMap = new Map<string, WorldState[]>()
  const roots: WorldState[] = []

  for (const st of states) {
    if (st.parent_state && byId.has(st.parent_state)) {
      const list = childrenMap.get(st.parent_state) ?? []
      list.push(st)
      childrenMap.set(st.parent_state, list)
    } else {
      roots.push(st)
    }
  }

  // DFS ordering: primary branch stays on parent's lane; secondary branches fork onto new lanes.
  const ordered: {
    state: WorldState
    lane: number
    parentLane: number | null
    parentRowIdx: number | null
    hasChildren: boolean
  }[] = []
  let nextLane = 0

  const visit = (node: WorldState, lane: number, parentLane: number | null, parentRowIdx: number | null) => {
    const kids = childrenMap.get(node.ep_id) ?? []
    const myIdx = ordered.length
    ordered.push({
      state: node,
      lane,
      parentLane,
      parentRowIdx,
      hasChildren: kids.length > 0,
    })
    if (kids.length > 0) {
      // First child continues straight on `lane`
      visit(kids[0], lane, lane, myIdx)
      // Forked siblings each claim a fresh lane
      for (let i = 1; i < kids.length; i++) {
        nextLane += 1
        visit(kids[i], nextLane, lane, myIdx)
      }
    }
  }

  for (let i = 0; i < roots.length; i++) {
    const lane = i === 0 ? 0 : ++nextLane
    visit(roots[i], lane, null, null)
  }

  // Compute which parent-to-child vertical rails pass through each row's top and bottom halves.
  // An edge from parentRowIdx (at parentLane) to childIdx (at childLane):
  // - If same lane: runs straight down `parentLane` from parentRowIdx+0.5 to childIdx+0.5.
  // - If forked lane: runs down `parentLane` from parentRowIdx+0.5 to childIdx (top half of childIdx),
  //   then curves smoothly from parentLane to childLane inside childIdx's top half.
  const topSets = ordered.map(() => new Set<number>())
  const bottomSets = ordered.map(() => new Set<number>())

  for (let idx = 0; idx < ordered.length; idx++) {
    const row = ordered[idx]
    if (row.parentRowIdx === null || row.parentLane === null) continue
    const pIdx = row.parentRowIdx
    const pLane = row.parentLane
    bottomSets[pIdx].add(pLane)
    for (let r = pIdx + 1; r < idx; r++) {
      topSets[r].add(pLane)
      bottomSets[r].add(pLane)
    }
    if (row.lane === pLane) {
      topSets[idx].add(pLane)
    }
  }

  const rows: RailRow[] = ordered.map((row, idx) => ({
    ...row,
    passingLanesTop: [...topSets[idx]].sort((a, b) => a - b),
    passingLanesBottom: [...bottomSets[idx]].sort((a, b) => a - b),
  }))

  const maxLane = ordered.reduce((acc, r) => Math.max(acc, r.lane), 0)
  return { rows, maxLane }
}

export function WorldStateRail({
  world,
  activeStateId,
  onSelectState,
  onClose,
}: {
  world: World
  activeStateId: string
  onSelectState: (epId: string) => void
  onClose: () => void
}) {
  const states = useMemo(() => world.states ?? [], [world.states])
  const { rows, maxLane } = useMemo(() => buildMetroRows(states), [states])

  const activeLineageIds = useMemo(
    () => new Set(stateLineage(activeStateId, states).map((s) => s.ep_id)),
    [activeStateId, states],
  )

  const activeRowIndex = rows.findIndex((r) => r.state.ep_id === activeStateId)
  const svgWidth = Math.max(28, (maxLane + 1) * LANE_W + PAD_X)

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (rows.length === 0) return
    if (e.key === "ArrowDown") {
      e.preventDefault()
      const next = Math.min(rows.length - 1, (activeRowIndex < 0 ? 0 : activeRowIndex) + 1)
      onSelectState(rows[next].state.ep_id)
    } else if (e.key === "ArrowUp") {
      e.preventDefault()
      const prev = Math.max(0, (activeRowIndex < 0 ? 0 : activeRowIndex) - 1)
      onSelectState(rows[prev].state.ep_id)
    }
  }

  return (
    <aside
      aria-label="World state timeline"
      className="flex w-72 shrink-0 flex-col border-r bg-muted/15 xl:w-80"
    >
      <div className="flex h-10 shrink-0 items-center justify-between border-b px-3">
        <div className="flex items-center gap-1.5 text-xs font-medium text-foreground">
          <GitBranch className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <span>World states</span>
          <span className="font-mono text-[11px] font-normal text-muted-foreground tabular-nums">
            {states.length}
          </span>
        </div>
        <Button
          variant="ghost"
          size="icon-xs"
          onClick={onClose}
          aria-label="Close world states rail"
        >
          <X className="size-3.5" />
        </Button>
      </div>

      <div
        role="listbox"
        tabIndex={0}
        aria-label="World states"
        aria-activedescendant={activeStateId ? `state-opt-${activeStateId}` : undefined}
        onKeyDown={handleKeyDown}
        className="min-h-0 flex-1 overflow-y-auto py-1 outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        {rows.map((row) => {
          const isSelected = row.state.ep_id === activeStateId
          const onActivePath = activeLineageIds.has(row.state.ep_id)
          const myX = PAD_X + row.lane * LANE_W
          const midY = ROW_H / 2
          const isFork = row.parentLane !== null && row.parentLane !== row.lane
          const parentX = row.parentLane !== null ? PAD_X + row.parentLane * LANE_W : myX

          const label =
            row.state.kind === "root" ? "Initial state" : stateLabel(row.state, world)
          const filesWord = row.state.files_count === 1 ? "file" : "files"
          const sitWord = row.state.situations.length === 1 ? "situation" : "situations"
          const sub =
            row.state.kind === "root"
              ? `${row.state.files_count} ${filesWord} · ${row.state.situations.length} ${sitWord}`
              : `Step ${row.state.depth} · ${row.state.files_count} ${filesWord} · ${row.state.situations.length} ${sitWord}`

          return (
            <button
              key={row.state.ep_id}
              id={`state-opt-${row.state.ep_id}`}
              type="button"
              role="option"
              aria-selected={isSelected}
              onClick={() => onSelectState(row.state.ep_id)}
              style={{ height: ROW_H }}
              className={`group flex w-full items-center pr-3 pl-2 text-left transition-colors ${
                isSelected
                  ? "bg-secondary/90 text-foreground"
                  : onActivePath
                    ? "text-foreground hover:bg-muted/60"
                    : "text-muted-foreground opacity-70 hover:bg-muted/50 hover:text-foreground hover:opacity-100"
              }`}
            >
              <svg
                width={svgWidth}
                height={ROW_H}
                viewBox={`0 0 ${svgWidth} ${ROW_H}`}
                className="shrink-0 overflow-visible"
                aria-hidden="true"
              >
                {/* Passing vertical rail lines (top half) */}
                {row.passingLanesTop.map((lane) => {
                  const x = PAD_X + lane * LANE_W
                  const laneActive = onActivePath && lane === row.lane
                  return (
                    <line
                      key={`t-${lane}`}
                      x1={x}
                      y1={0}
                      x2={x}
                      y2={midY}
                      stroke="currentColor"
                      strokeWidth={laneActive ? 2 : 1.5}
                      className={laneActive ? "text-foreground" : "text-border"}
                    />
                  )
                })}

                {/* Passing vertical rail lines (bottom half) */}
                {row.passingLanesBottom.map((lane) => {
                  const x = PAD_X + lane * LANE_W
                  const laneActive = onActivePath && !isSelected && lane === row.lane
                  return (
                    <line
                      key={`b-${lane}`}
                      x1={x}
                      y1={midY}
                      x2={x}
                      y2={ROW_H}
                      stroke="currentColor"
                      strokeWidth={laneActive ? 2 : 1.5}
                      className={laneActive ? "text-foreground" : "text-border"}
                    />
                  )
                })}

                {/* Smooth cubic Bezier fork curve when branching onto a new lane */}
                {isFork && (
                  <path
                    d={`M ${parentX} 0 C ${parentX} ${midY * 0.72}, ${myX} ${midY * 0.28}, ${myX} ${midY}`}
                    fill="none"
                    stroke="currentColor"
                    strokeWidth={onActivePath ? 2 : 1.5}
                    className={onActivePath ? "text-foreground" : "text-border"}
                  />
                )}

                {/* Active selection halo */}
                {isSelected && (
                  <circle
                    cx={myX}
                    cy={midY}
                    r={7}
                    fill="none"
                    stroke="currentColor"
                    strokeWidth={1.5}
                    className="text-foreground/30"
                  />
                )}

                {/* Metro station node */}
                <circle
                  cx={myX}
                  cy={midY}
                  r={isSelected ? 4.25 : 3.5}
                  stroke="currentColor"
                  strokeWidth={1.75}
                  className={
                    onActivePath
                      ? "fill-foreground text-foreground"
                      : "fill-background text-muted-foreground/70 group-hover:text-foreground"
                  }
                />
              </svg>

              <div className="min-w-0 flex-1 pl-1">
                <div className={`truncate text-xs leading-tight ${isSelected ? "font-semibold" : "font-medium"}`}>
                  {label}
                </div>
                <div className="mt-0.5 truncate font-mono text-[10.5px] leading-tight text-muted-foreground tabular-nums">
                  {sub}
                </div>
              </div>
            </button>
          )
        })}
      </div>
    </aside>
  )
}
