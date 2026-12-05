// World Reader (frames 1–6): top bar, collapsible one-row horizontal timeline,
// writing pane (left, larger) with file explorer + Read/Diff + turn stepper, and
// side pane (right) with Conversation/Findings for rollouts or Gate/Placed here for states.
import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  ArrowLeft,
  Brain,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Eye,
  Maximize2,
  MessagesSquare,
  Minimize2,
  PanelRight,
  Scale,
  ShieldCheck,
  X,
} from "lucide-react"
import { useCallback, useEffect, useMemo, useState } from "react"
import { useDefaultLayout } from "react-resizable-panels"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Toggle } from "@/components/ui/toggle"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { rolloutQuery, worldsQuery, type World } from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import type { WorldSearch, WorldSideTab } from "@/router"
import { rolloutCapabilityScores } from "@/screens/world/capability-scores"
import { DetailsSidebar, type DetailsTab } from "@/screens/world/details-sidebar"
import { HorizontalTimeline } from "@/screens/world/horizontal-timeline"
import { InspectorJudging } from "@/screens/world/inspector-judging"
import { KeysDialog } from "@/screens/world/keys-dialog"
import { narrow, useMedia } from "@/screens/world/split"
import { TrajectoryTimeline } from "@/screens/world/timeline"
import {
  buildWorldTimeline,
  stepFlaggedItem,
  stepNavItem,
  stepSituationItem,
  type ActiveSelection,
  type TimelineNavItem,
} from "@/screens/world/timeline-model"
import {
  actorName,
  isTypingTarget,
  metricValueClass,
  normalizeRecipients,
  rolloutName,
  situationBrief,
  situationRollouts,
  statusDotClass,
  statusLabel,
  taskKindShort,
} from "@/screens/world/utils"
import { WorkspacePanel } from "@/screens/world/workspace-panel"
import { rolloutWorkspaceFiles, WorkspaceView, type WorkspaceViewMode } from "@/screens/world/workspace-view"
import { WorldSwitcher } from "@/screens/world/world-switcher"
import { WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const

function hasOpenModal(): boolean {
  return Boolean(document.querySelector('[role="dialog"][data-state="open"], [role="menu"][data-state="open"]'))
}

export function WorldReader({
  worldName,
  world,
  search,
  judges,
}: {
  worldName: string
  world?: World
  search: WorldSearch
  judges?: string
}) {
  const navigate = useNavigate({ from: FROM })
  const { data: worlds = [] } = useQuery(worldsQuery)
  const stacked = useMedia(narrow)

  const selection: ActiveSelection = search.ep
    ? { kind: "rollout", epId: search.ep }
    : { kind: "state", stateId: search.state! }

  const timeline = useMemo(() => (world ? buildWorldTimeline(world) : null), [world])

  // Load episode data only when a rollout is selected.
  const rolloutQ = useQuery({
    ...rolloutQuery(worldName, search.ep ?? "", judges),
    enabled: Boolean(search.ep),
  })
  const family = search.ep ? rolloutQ.data : undefined
  const episode = family?.episodes[0]

  const [timelineHidden, setTimelineHidden] = useState(false)
  const [fullscreen, setFullscreen] = useState<"writing" | "side" | null>(null)
  const [turnStep, setTurnStep] = useState<number | null>(null)
  const [showThinking, setShowThinking] = useState(false)
  const [pendingTurn, setPendingTurn] = useState<number | null>(null)
  const [highlightTick, setHighlightTick] = useState(0)
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [detailsTab, setDetailsTab] = useState<DetailsTab>("run")
  const [selectedCallIdx, setSelectedCallIdx] = useState<number | null>(null)

  // Reset per-rollout ephemeral state when switching rollouts.
  useEffect(() => {
    setTurnStep(null)
    setSelectedCallIdx(null)
  }, [search.ep])

  const split = useDefaultLayout({
    id: stacked ? "reader-split-stacked" : "reader-split",
    storage: localStorage,
    panelIds: ["reader-writing", "reader-side"],
  })

  const updateSearch = useCallback(
    (patch: Partial<WorldSearch & { judges?: string }>) => {
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: (prev) => ({ ...prev, ...patch }),
      })
    },
    [navigate, worldName],
  )

  const goOverview = useCallback(() => {
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges }),
    })
  }, [navigate, worldName])

  // Keep file, Read/Diff mode, and rollout side tab steady when flipping!
  const goRollout = useCallback(
    (epId: string) => {
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: (prev) => ({
          judges: prev.judges,
          ep: epId,
          file: prev.file,
          mode: prev.mode,
          tab: prev.tab === "findings" || prev.tab === "conversation" ? prev.tab : undefined,
          actor: prev.actor,
        }),
      })
    },
    [navigate, worldName],
  )

  const goState = useCallback(
    (stateId: string) => {
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: (prev) => ({
          judges: prev.judges,
          state: stateId,
          file: prev.file,
          mode: prev.mode,
        }),
      })
    },
    [navigate, worldName],
  )

  const goNavItem = useCallback(
    (item: TimelineNavItem | null) => {
      if (!item) return
      if (item.kind === "rollout") goRollout(item.rollout.ep_id)
      else goState(item.state.ep_id)
    },
    [goRollout, goState],
  )

  const openCompare = (otherEp: string) => {
    if (!search.ep) return
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges, ep: search.ep, compare: otherEp }),
    })
  }

  // Locate current rollout or state in the timeline model.
  const activeRolloutItem = useMemo(() => {
    if (!timeline || selection.kind !== "rollout") return null
    for (const sec of timeline.sections) {
      for (const sit of sec.situations) {
        const hit = sit.rollouts.find((r) => r.rollout.ep_id === selection.epId)
        if (hit) return hit
      }
    }
    return null
  }, [timeline, selection])

  const activeStateSection = useMemo(() => {
    if (!timeline || selection.kind !== "state") return null
    return timeline.sections.find((s) => s.state.ep_id === selection.stateId) ?? null
  }, [timeline, selection])

  const viewMode: WorkspaceViewMode = search.mode === "diff" ? "diff" : "read"
  const setViewMode = (mode: WorkspaceViewMode) => {
    updateSearch({ mode: mode === "diff" ? "diff" : undefined })
  }

  const actorLens = search.actor

  // Side pane tab resolution
  const hasStateGate = Boolean(
    selection.kind === "state" && world && selection.stateId === world.build_rollout && world.gate,
  )
  const rolloutTab: "conversation" | "findings" =
    search.verdict || search.rubric || search.tab === "findings" ? "findings" : "conversation"
  const stateTab: "gate" | "situations" =
    search.tab === "situations" ? "situations" : hasStateGate ? "gate" : "situations"

  // Turn stepper metadata for rollouts
  const turnCount = useMemo(() => {
    if (!episode) return 0
    const numbered = episode.turns.filter((t) => t.turn_idx !== null)
    return numbered.length > 0 ? numbered.length : episode.turns.length
  }, [episode])

  const turnsWithWrites = useMemo(() => {
    const set = new Set<number>()
    for (const w of family?.workspace?.writes ?? []) {
      if (w.turn_idx !== null) set.add(w.turn_idx)
    }
    return set
  }, [family?.workspace?.writes])

  const rolloutFiles = useMemo(
    () =>
      family?.workspace
        ? rolloutWorkspaceFiles(family.workspace, {
            upToTurn: turnStep,
            actorLens,
            actorNames: episode?.actor_names,
          })
        : [],
    [family?.workspace, turnStep, actorLens, episode?.actor_names],
  )

  const allActors = useMemo(() => (episode ? Object.keys(episode.actors) : []), [episode])
  const showActorLens = useMemo(() => {
    if (!episode) return false
    const modelActors = Object.values(episode.actors).filter((cast) => cast !== "scripted").length
    const hasPrivate = episode.events.some(
      (ev) => ev.kind === "say" && normalizeRecipients(ev.to).length > 0,
    )
    const hasAcl = Object.keys(family?.world_meta?.file_acl ?? {}).length > 0
    return modelActors > 1 || hasPrivate || (allActors.length > 2 && hasAcl)
  }, [episode, family?.world_meta?.file_acl, allActors.length])

  const hasAnyThinking = useMemo(
    () => Boolean(episode?.turns.some((t) => t.calls.some((c) => Boolean(c.reasoning?.trim())))),
    [episode],
  )

  const siblings = useMemo(() => {
    if (!activeRolloutItem) return []
    return situationRollouts(activeRolloutItem.situation).filter(
      (item) => item.rollout.ep_id !== activeRolloutItem.rollout.ep_id,
    )
  }, [activeRolloutItem])

  const topScores = useMemo(() => {
    if (!activeRolloutItem) return []
    return rolloutCapabilityScores(activeRolloutItem.rollout, activeRolloutItem.situation)
  }, [activeRolloutItem])

  const prevNav = timeline ? stepNavItem(timeline.navItems, selection, -1) : null
  const nextNav = timeline ? stepNavItem(timeline.navItems, selection, 1) : null

  // Keyboard shortcuts from mockup D
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || isTypingTarget(e.target) || hasOpenModal()) return

      if (e.key === "ArrowRight") {
        e.preventDefault()
        if (!timeline) return
        if (e.shiftKey) goNavItem(stepSituationItem(timeline, selection, 1))
        else goNavItem(stepNavItem(timeline.navItems, selection, 1))
      } else if (e.key === "ArrowLeft") {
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
        setFullscreen((f) => (f === "writing" ? null : "writing"))
      } else if (e.key === "c" || e.key === "C") {
        e.preventDefault()
        setFullscreen((f) => (f === "side" ? null : "side"))
      } else if (e.key === "t" || e.key === "T") {
        e.preventDefault()
        setTimelineHidden((h) => !h)
      } else if (e.key === "Tab") {
        e.preventDefault()
        if (selection.kind === "rollout") {
          const nextTab: WorldSideTab = rolloutTab === "conversation" ? "findings" : "conversation"
          updateSearch({
            tab: nextTab === "findings" ? "findings" : undefined,
            verdict: undefined,
            rubric: undefined,
          })
        } else if (hasStateGate) {
          const nextTab: WorldSideTab = stateTab === "gate" ? "situations" : "gate"
          updateSearch({ tab: nextTab })
        }
      } else if (e.key === "[" && selection.kind === "rollout" && turnCount > 0) {
        e.preventDefault()
        setTurnStep((cur) => {
          const idx = cur === null ? turnCount - 1 : cur
          return Math.max(0, idx - 1)
        })
      } else if (e.key === "]" && selection.kind === "rollout" && turnCount > 0) {
        e.preventDefault()
        setTurnStep((cur) => {
          if (cur === null) return null
          return cur + 1 >= turnCount - 1 ? null : cur + 1
        })
      } else if (e.key === "Escape") {
        e.preventDefault()
        if (detailsOpen) {
          setDetailsOpen(false)
        } else {
          goOverview()
        }
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [
    timeline,
    selection,
    goNavItem,
    rolloutTab,
    stateTab,
    hasStateGate,
    updateSearch,
    turnCount,
    detailsOpen,
    goOverview,
  ])

  const handleSelectFile = useCallback(
    (path: string) => {
      updateSearch({ file: path })
      setHighlightTick((n) => n + 1)
      if (fullscreen === "side") setFullscreen(null)
    },
    [updateSearch, fullscreen],
  )

  const handleInspectCall = (callIdx: number) => {
    setSelectedCallIdx(callIdx)
    setDetailsTab("calls")
    setDetailsOpen(true)
  }

  const handleSelectFinding = (findingId: string) => {
    updateSearch({ tab: "findings", verdict: findingId })
  }

  const handleJumpToTurn = (turnIdx: number) => {
    if (fullscreen === "writing") setFullscreen(null)
    if (rolloutTab !== "conversation") {
      updateSearch({ tab: undefined, verdict: undefined, rubric: undefined })
      setPendingTurn(turnIdx)
      return
    }
    scrollToTurn(turnIdx)
  }

  useEffect(() => {
    if (pendingTurn === null || rolloutTab !== "conversation") return
    const frame = requestAnimationFrame(() => {
      scrollToTurn(pendingTurn)
      setPendingTurn(null)
    })
    return () => cancelAnimationFrame(frame)
  }, [pendingTurn, rolloutTab])

  const findingCount = episode?.judgments?.length ?? 0
  const judgeErrorCount = Object.values(family?.rubric_scores ?? {}).filter((sc) => sc.error).length

  // Top bar title & facts
  const activeTitle =
    selection.kind === "rollout"
      ? activeRolloutItem
        ? `${activeRolloutItem.situationLabel} · rollout ${activeRolloutItem.index}${
            timelineHidden ? ` of ${activeRolloutItem.total}` : ""
          }`
        : "Rollout"
      : (activeStateSection?.label ?? "State")

  const activeFacts = (() => {
    if (selection.kind === "rollout" && activeRolloutItem) {
      const r = activeRolloutItem.rollout
      return [
        activeRolloutItem.modelLabel,
        r.turns > 0 ? `${r.turns} ${r.turns === 1 ? "turn" : "turns"}` : null,
        r.words > 0 ? `${r.words.toLocaleString()} words` : null,
        r.status !== "completed" ? statusLabel(r.status).toLowerCase() : null,
      ]
        .filter(Boolean)
        .join(" · ")
    }
    if (selection.kind === "state" && activeStateSection && world) {
      const st = activeStateSection.state
      const isBuilt = st.ep_id === world.build_rollout
      return [
        activeStateSection.madeBy ? `the end of ${activeStateSection.madeBy.label}` : null,
        `${st.files_count} ${st.files_count === 1 ? "file" : "files"}`,
        isBuilt && world.gate ? (world.gate.passed ? "gate passed" : "gate failed") : null,
      ]
        .filter(Boolean)
        .join(" · ")
    }
    return ""
  })()

  // Render the writing pane (left)
  const writingPane =
    selection.kind === "rollout" ? (
      rolloutQ.error ? (
        <div className="p-6 text-sm text-destructive">{String(rolloutQ.error.message)}</div>
      ) : rolloutQ.isPending || !family || !episode ? (
        <div className="p-4">
          <Skeleton className="h-96 w-full" />
        </div>
      ) : (
        <WorkspaceView
          title="What it wrote"
          files={rolloutFiles}
          selectedPath={search.file ?? null}
          onSelectPath={(path) => updateSearch({ file: path })}
          viewMode={viewMode}
          onViewModeChange={setViewMode}
          turnCount={turnCount}
          turnsWithWrites={turnsWithWrites}
          turnStep={turnStep}
          onTurnStepChange={setTurnStep}
          fullscreen={fullscreen === "writing"}
          onToggleFullscreen={() => setFullscreen((f) => (f === "writing" ? null : "writing"))}
          highlightTick={highlightTick}
          empty="No workspace files recorded."
        />
      )
    ) : world ? (
      <WorkspacePanel
        world={world}
        at={selection.stateId}
        selectedPath={search.file ?? null}
        onSelectPath={(path) => updateSearch({ file: path })}
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        fullscreen={fullscreen === "writing"}
        onToggleFullscreen={() => setFullscreen((f) => (f === "writing" ? null : "writing"))}
      />
    ) : (
      <div className="p-4">
        <Skeleton className="h-96 w-full" />
      </div>
    )

  // Render the side pane (right)
  const sidePane =
    selection.kind === "rollout" ? (
      rolloutQ.error ? (
        <div className="p-6 text-sm text-destructive">{String(rolloutQ.error.message)}</div>
      ) : rolloutQ.isPending || !family || !episode ? (
        <div className="p-4">
          <Skeleton className="h-96 w-full" />
        </div>
      ) : (
        <Tabs
          value={rolloutTab}
          onValueChange={(v) =>
            updateSearch({
              tab: v === "findings" ? "findings" : undefined,
              verdict: v === "findings" ? search.verdict : undefined,
              rubric: v === "findings" ? search.rubric : undefined,
            })
          }
          className="flex h-full min-h-0 flex-col gap-0 bg-background"
        >
          <div className="flex h-9 shrink-0 items-center gap-1.5 border-b bg-muted/25 px-2">
            <TabsList variant="line" aria-label="Rollout details" className="h-9 gap-1 border-0 p-0">
              <TabsTrigger value="conversation" className="h-9 gap-1.5 px-2.5 text-xs">
                <MessagesSquare className="size-3.5" aria-hidden="true" />
                <span>Conversation</span>
                <span className="font-mono text-[11px] font-normal text-muted-foreground tabular-nums">
                  {episode.turns.length}
                </span>
              </TabsTrigger>
              <TabsTrigger value="findings" className="h-9 gap-1.5 px-2.5 text-xs">
                <Scale className="size-3.5" aria-hidden="true" />
                <span>Findings</span>
                {judgeErrorCount > 0 ? (
                  <Badge variant="destructive" className="h-4.5 px-1.5 font-mono text-[11px] tabular-nums">
                    {judgeErrorCount} err
                  </Badge>
                ) : (
                  <span className="font-mono text-[11px] font-normal text-muted-foreground tabular-nums">
                    {findingCount}
                  </span>
                )}
              </TabsTrigger>
            </TabsList>

            <div className="ml-auto flex shrink-0 items-center gap-1">
              {rolloutTab === "conversation" && showActorLens && (
                <Select
                  value={actorLens ?? "__all__"}
                  onValueChange={(v) => updateSearch({ actor: v === "__all__" ? undefined : v })}
                >
                  <SelectTrigger
                    size="sm"
                    className="h-6 w-28 gap-1 px-1.5 text-xs"
                    aria-label="Filter conversation by actor"
                  >
                    <Eye className="size-3 shrink-0 text-muted-foreground" aria-hidden="true" />
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent align="end">
                    <SelectItem value="__all__" className="text-xs">
                      All actors
                    </SelectItem>
                    {allActors.map((a) => (
                      <SelectItem key={a} value={a} className="text-xs">
                        {actorName(a, episode.actor_names)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}

              {rolloutTab === "conversation" && hasAnyThinking && (
                <Tooltip>
                  <TooltipTrigger asChild>
                    <Toggle
                      variant="outline"
                      size="sm"
                      className="h-6 gap-1 px-1.5 text-xs"
                      pressed={showThinking}
                      onPressedChange={setShowThinking}
                      aria-label="Show thinking inline"
                    >
                      <Brain className="size-3" aria-hidden="true" />
                      <span className="hidden xl:inline">Thinking</span>
                    </Toggle>
                  </TooltipTrigger>
                  <TooltipContent>Show thinking inline</TooltipContent>
                </Tooltip>
              )}

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant={detailsOpen ? "secondary" : "ghost"}
                    size="icon-xs"
                    className="size-6"
                    onClick={() => setDetailsOpen((o) => !o)}
                    aria-pressed={detailsOpen}
                    aria-label="Raw call inspector"
                  >
                    <PanelRight className="size-3.5" aria-hidden="true" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Run details &amp; raw calls</TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant={fullscreen === "side" ? "secondary" : "outline"}
                    size="icon-xs"
                    className="size-6"
                    onClick={() => setFullscreen((f) => (f === "side" ? null : "side"))}
                    aria-pressed={fullscreen === "side"}
                    aria-label={fullscreen === "side" ? "Restore split view" : "Full screen conversation"}
                  >
                    {fullscreen === "side" ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
                  </Button>
                </TooltipTrigger>
                <TooltipContent>{fullscreen === "side" ? "Restore split (C)" : "Full screen (C)"}</TooltipContent>
              </Tooltip>
            </div>
          </div>

          <TabsContent value="conversation" className="mt-0 min-h-0 flex-1 overflow-y-auto">
            <TrajectoryTimeline
              key={search.ep}
              family={family}
              episode={episode}
              actorLens={actorLens}
              showThinking={showThinking}
              onSelectFile={handleSelectFile}
              onInspectCall={handleInspectCall}
              onSelectFinding={handleSelectFinding}
              onJumpToTurn={handleJumpToTurn}
            />
          </TabsContent>

          <TabsContent value="findings" className="mt-0 min-h-0 flex-1 overflow-y-auto">
            <InspectorJudging
              key={`${search.ep}-${family.profile}`}
              worldName={worldName}
              epId={search.ep!}
              family={family}
              episode={episode}
              profiles={family.profiles ?? world?.profiles ?? []}
              onSelectProfile={(p) => updateSearch({ judges: p })}
              highlightedFindingId={search.verdict ?? null}
              highlightedRubric={search.rubric ?? null}
              onJumpToTurn={handleJumpToTurn}
              onSelectFile={handleSelectFile}
            />
          </TabsContent>
        </Tabs>
      )
    ) : (
      // State side pane: Gate checks + Placed here situations
      <Tabs
        value={stateTab}
        onValueChange={(v) => updateSearch({ tab: v as WorldSideTab })}
        className="flex h-full min-h-0 flex-col gap-0 bg-background"
      >
        <div className="flex h-9 shrink-0 items-center gap-1.5 border-b bg-muted/25 px-2">
          <TabsList variant="line" aria-label="State details" className="h-9 gap-1 border-0 p-0">
            {hasStateGate && world?.gate && (
              <TabsTrigger value="gate" className="h-9 gap-1.5 px-2.5 text-xs">
                <ShieldCheck className="size-3.5" aria-hidden="true" />
                <span>
                  Gate{" "}
                  {Object.values(world.gate.checks).filter(Boolean).length}/
                  {Object.keys(world.gate.checks).length}
                </span>
              </TabsTrigger>
            )}
            <TabsTrigger value="situations" className="h-9 gap-1.5 px-2.5 text-xs">
              <span>Placed here</span>
              <span className="font-mono text-[11px] font-normal text-muted-foreground tabular-nums">
                {activeStateSection?.situations.length ?? 0}
              </span>
            </TabsTrigger>
          </TabsList>

          <div className="ml-auto flex shrink-0 items-center gap-1">
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant={fullscreen === "side" ? "secondary" : "outline"}
                  size="icon-xs"
                  className="size-6"
                  onClick={() => setFullscreen((f) => (f === "side" ? null : "side"))}
                  aria-pressed={fullscreen === "side"}
                  aria-label={fullscreen === "side" ? "Restore split view" : "Full screen state details"}
                >
                  {fullscreen === "side" ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
                </Button>
              </TooltipTrigger>
              <TooltipContent>{fullscreen === "side" ? "Restore split (C)" : "Full screen (C)"}</TooltipContent>
            </Tooltip>
          </div>
        </div>

        {hasStateGate && world?.gate && (
          <TabsContent value="gate" className="mt-0 min-h-0 flex-1 overflow-y-auto p-4">
            <div className="space-y-2">
              {Object.entries(world.gate.checks)
                .sort(([, a], [, b]) => Number(a) - Number(b))
                .map(([name, ok]) => (
                  <div
                    key={name}
                    className={`flex items-center gap-2 rounded-md border px-3 py-2 text-xs ${
                      ok
                        ? "border-border bg-card text-foreground"
                        : "border-destructive/35 bg-destructive/8 text-destructive"
                    }`}
                  >
                    {ok ? (
                      <Check className="size-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                    ) : (
                      <X className="size-3.5 shrink-0 text-destructive" aria-hidden="true" />
                    )}
                    <span className="font-medium">{readable(name)}</span>
                  </div>
                ))}

              {activeStateSection?.madeBy && (
                <button
                  type="button"
                  onClick={() => goRollout(activeStateSection.madeBy!.epId)}
                  className="mt-3 flex w-full items-center justify-between rounded-md border bg-muted/35 px-3 py-2 text-left text-xs transition-colors hover:bg-muted"
                >
                  <span>
                    Made by <strong className="font-semibold text-foreground">{activeStateSection.madeBy.label}</strong>
                  </span>
                  <span className="text-muted-foreground">Open rollout →</span>
                </button>
              )}
            </div>
          </TabsContent>
        )}

        <TabsContent value="situations" className="mt-0 min-h-0 flex-1 overflow-y-auto p-4">
          {!activeStateSection || activeStateSection.situations.length === 0 ? (
            <p className="text-xs text-muted-foreground">No situations placed on this state yet.</p>
          ) : (
            <div className="space-y-2">
              {activeStateSection.situations.map((s) => {
                const firstEp = s.rollouts[0]?.rollout.ep_id
                const brief = situationBrief(s.situation)
                return (
                  <div
                    key={s.situation.name}
                    role={firstEp ? "button" : undefined}
                    tabIndex={firstEp ? 0 : undefined}
                    onClick={firstEp ? () => goRollout(firstEp) : undefined}
                    onKeyDown={
                      firstEp
                        ? (e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault()
                              goRollout(firstEp)
                            }
                          }
                        : undefined
                    }
                    className={`space-y-1 rounded-md border bg-card px-3 py-2.5 text-xs ${
                      firstEp ? "cursor-pointer transition-colors hover:border-foreground/35 hover:bg-muted/35" : ""
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-foreground">{s.label}</span>
                      <span className="text-muted-foreground">
                        {taskKindShort(s.situation.kind)} ·{" "}
                        {s.rollouts.length > 0
                          ? `${s.rollouts.length} ${s.rollouts.length === 1 ? "rollout" : "rollouts"}`
                          : "not run yet"}
                      </span>
                    </div>
                    {brief && <p className="line-clamp-3 text-muted-foreground">{brief}</p>}
                  </div>
                )
              })}

              {!hasStateGate && activeStateSection.madeBy && (
                <button
                  type="button"
                  onClick={() => goRollout(activeStateSection.madeBy!.epId)}
                  className="mt-2 flex w-full items-center justify-between rounded-md border bg-muted/35 px-3 py-2 text-left text-xs transition-colors hover:bg-muted"
                >
                  <span>
                    Made by <strong className="font-semibold text-foreground">{activeStateSection.madeBy.label}</strong>
                  </span>
                  <span className="text-muted-foreground">Open rollout →</span>
                </button>
              )}
            </div>
          )}
        </TabsContent>
      </Tabs>
    )

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-background">
      <WorldTopBar
        left={
          <>
            <Button variant="outline" size="xs" className="h-7 shrink-0 gap-1 px-2 text-xs" asChild>
              <Link to="/worlds">
                <ArrowLeft className="size-3.5" aria-hidden="true" />
                <span>Worlds</span>
              </Link>
            </Button>

            {worlds.length > 1 && worlds.some((w) => w.name === worldName) ? (
              <WorldSwitcher
                worlds={worlds}
                current={worldName}
                onSelect={(v) => void navigate({ to: FROM, params: { world: v } })}
              />
            ) : (
              <span className="shrink-0 px-1 text-sm font-semibold tracking-tight text-foreground">
                {worldName}
              </span>
            )}

            <div className="flex min-w-0 items-center gap-2 overflow-hidden">
              {timelineHidden && (
                <div className="flex shrink-0 items-center gap-0.5">
                  <Button
                    variant="outline"
                    size="icon-xs"
                    className="size-6"
                    disabled={!prevNav}
                    onClick={() => goNavItem(prevNav)}
                    aria-label="Previous in timeline"
                  >
                    <ChevronLeft className="size-3.5" aria-hidden="true" />
                  </Button>
                  <span className="px-1.5 text-xs font-semibold whitespace-nowrap text-foreground tabular-nums">
                    {activeTitle}
                  </span>
                  <Button
                    variant="outline"
                    size="icon-xs"
                    className="size-6"
                    disabled={!nextNav}
                    onClick={() => goNavItem(nextNav)}
                    aria-label="Next in timeline"
                  >
                    <ChevronRight className="size-3.5" aria-hidden="true" />
                  </Button>
                </div>
              )}

              {!timelineHidden && (
                <span className="shrink-0 text-xs font-semibold whitespace-nowrap text-foreground tabular-nums">
                  {activeTitle}
                </span>
              )}

              {activeFacts && (
                <span className="min-w-0 truncate text-xs text-muted-foreground tabular-nums">
                  {activeFacts}
                </span>
              )}
            </div>
          </>
        }
        right={
          <>
            {topScores.length > 0 && (
              <div className="hidden items-center gap-2 font-mono text-xs tabular-nums lg:flex">
                {topScores.map((sc) => (
                  <span key={sc.id} className="whitespace-nowrap">
                    <span className="font-sans text-muted-foreground">{sc.label} </span>
                    {sc.mean !== null ? (
                      <span className={metricValueClass(sc.mean)}>{fmt(sc.mean, 2)}</span>
                    ) : (
                      <span className="text-destructive">err</span>
                    )}
                  </span>
                ))}
              </div>
            )}

            {timelineHidden && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="outline"
                    size="xs"
                    className="h-7 gap-1 px-2 text-xs"
                    onClick={() => setTimelineHidden(false)}
                  >
                    <ChevronDown className="size-3.5" aria-hidden="true" />
                    <span>Timeline</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Show timeline (T)</TooltipContent>
              </Tooltip>
            )}

            {selection.kind === "rollout" && activeRolloutItem && siblings.length > 0 && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="outline" size="xs" className="h-7 gap-1 px-2 text-xs">
                    <Columns2 className="size-3.5" aria-hidden="true" />
                    <span>Compare</span>
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-60">
                  <DropdownMenuLabel className="text-xs">Compare with</DropdownMenuLabel>
                  <DropdownMenuSeparator />
                  {siblings.map((item) => (
                    <DropdownMenuItem
                      key={item.rollout.ep_id}
                      onClick={() => openCompare(item.rollout.ep_id)}
                      className="flex items-center gap-2 text-xs"
                    >
                      <span className={`size-1.5 shrink-0 rounded-full ${statusDotClass(item.rollout.status)}`} />
                      <span className="truncate font-mono">
                        {rolloutName(activeRolloutItem.situation, item.rollout.ep_id, { withModel: true })}
                      </span>
                    </DropdownMenuItem>
                  ))}
                </DropdownMenuContent>
              </DropdownMenu>
            )}

            <KeysDialog />
          </>
        }
      />

      {!timelineHidden && world && timeline && (
        <HorizontalTimeline
          world={world}
          model={timeline}
          selection={selection}
          onSelectRollout={goRollout}
          onSelectState={goState}
          onOverview={goOverview}
          onHide={() => setTimelineHidden(true)}
        />
      )}

      <div className="flex min-h-0 flex-1 overflow-hidden">
        {fullscreen === "writing" ? (
          <>
            <div className="min-h-0 min-w-0 flex-1">{writingPane}</div>
            <button
              type="button"
              onClick={() => setFullscreen(null)}
              aria-label="Restore side pane"
              title="Restore side pane (W)"
              className="flex w-9 shrink-0 cursor-pointer items-center justify-center border-l bg-muted/40 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground [writing-mode:vertical-rl]"
            >
              {selection.kind === "rollout" ? "Conversation · Findings ◂" : "Gate · Placed here ◂"}
            </button>
          </>
        ) : fullscreen === "side" ? (
          <>
            <button
              type="button"
              onClick={() => setFullscreen(null)}
              aria-label="Restore writing pane"
              title="Restore writing pane (C)"
              className="flex w-9 shrink-0 cursor-pointer items-center justify-center border-r bg-muted/40 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground [writing-mode:vertical-rl]"
            >
              {selection.kind === "rollout" ? "▸ What it wrote" : "▸ Files"}
            </button>
            <div className="min-h-0 min-w-0 flex-1">{sidePane}</div>
          </>
        ) : (
          <ResizablePanelGroup
            orientation={stacked ? "vertical" : "horizontal"}
            className="min-h-0 min-w-0 flex-1"
            defaultLayout={split.defaultLayout}
            onLayoutChanged={split.onLayoutChanged}
          >
            <ResizablePanel id="reader-writing" defaultSize="62%" minSize={stacked ? "25%" : "30%"}>
              {writingPane}
            </ResizablePanel>
            <ResizableHandle withHandle />
            <ResizablePanel id="reader-side" defaultSize="38%" minSize={stacked ? "25%" : "22%"}>
              {sidePane}
            </ResizablePanel>
          </ResizablePanelGroup>
        )}
      </div>

      {selection.kind === "rollout" && family && episode && (
        <DetailsSidebar
          key={`details-${search.ep}`}
          docked={false}
          open={detailsOpen}
          onOpenChange={setDetailsOpen}
          worldName={worldName}
          epId={search.ep!}
          gate={world && search.ep === world.build_rollout ? world.gate : undefined}
          family={family}
          episode={episode}
          activeTab={detailsTab}
          onTabChange={setDetailsTab}
          selectedCallIdx={selectedCallIdx}
          onSelectCallIdx={setSelectedCallIdx}
        />
      )}
    </div>
  )
}

function scrollToTurn(turnIdx: number) {
  const el = document.getElementById(`turn-${turnIdx}`)
  if (!el) return
  el.scrollIntoView({ behavior: "smooth", block: "center" })
  el.classList.add("ring-2", "ring-ring")
  window.setTimeout(() => el.classList.remove("ring-2", "ring-ring"), 1500)
}
