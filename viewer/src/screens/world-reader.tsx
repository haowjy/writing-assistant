// World Reader (frames 1–6): top bar, collapsible one-row horizontal timeline,
// primary writing pane (left, 62%) and side pane (right, 38%).
// Rollouts that changed files show "What it wrote" on the left and Conversation/Findings on the right.
// Rollouts that changed no files (e.g. roleplay) show Conversation on the left and Files/Findings on the right.
import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import { ArrowLeft, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Columns2, Menu } from "lucide-react"
import { useCallback, useEffect, useMemo, useState } from "react"
import { useDefaultLayout } from "react-resizable-panels"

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
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { rolloutQuery, worldsQuery, type World } from "@/lib/api"
import { fmt } from "@/lib/view"
import type { WorldSearch, WorldSideTab } from "@/router"
import { rolloutCapabilityScores } from "@/screens/world/capability-scores"
import { DetailsSidebar, type DetailsTab } from "@/screens/world/details-sidebar"
import { HorizontalTimeline } from "@/screens/world/horizontal-timeline"
import { KeysDialog } from "@/screens/world/keys-dialog"
import {
  ConversationPrimaryPane,
  RolloutSidePane,
  type FileCiteOptions,
} from "@/screens/world/rollout-side-pane"
import { narrow, useMedia } from "@/screens/world/split"
import { StateSidePane } from "@/screens/world/state-side-pane"
import {
  buildWorldTimeline,
  stepNavItem,
  type ActiveSelection,
  type TimelineNavItem,
  type TimelineRolloutItem,
} from "@/screens/world/timeline-model"
import { useReaderKeyboard } from "@/screens/world/use-reader-keyboard"
import {
  metricValueClass,
  normalizeRecipients,
  stateProblems,
  statusLabel,
} from "@/screens/world/utils"
import { WorkspacePanel } from "@/screens/world/workspace-panel"
import { rolloutWorkspaceFiles, WorkspaceView, type WorkspaceViewMode } from "@/screens/world/workspace-view"
import { WorldSwitcher } from "@/screens/world/world-switcher"
import { WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const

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

  const selection = useMemo<ActiveSelection>(
    () => (search.ep ? { kind: "rollout", epId: search.ep } : { kind: "state", stateId: search.state! }),
    [search.ep, search.state],
  )

  const timeline = useMemo(() => (world ? buildWorldTimeline(world) : null), [world])

  // Map ep_id -> situation name so we know when navigation crosses a situation boundary.
  const epToSituation = useMemo(() => {
    const map = new Map<string, string>()
    if (!timeline) return map
    for (const sec of timeline.sections) {
      for (const sit of sec.situations) {
        for (const r of sit.rollouts) map.set(r.rollout.ep_id, sit.situation.name)
      }
    }
    return map
  }, [timeline])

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
  const [highlightQuote, setHighlightQuote] = useState<string | null>(null)
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [detailsTab, setDetailsTab] = useState<DetailsTab>("run")
  const [selectedCallIdx, setSelectedCallIdx] = useState<number | null>(null)

  // Reset per-rollout ephemeral state when switching rollouts.
  useEffect(() => {
    setTurnStep(null)
    setSelectedCallIdx(null)
    setHighlightQuote(null)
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

  // Keep file, Read/Diff mode, and rollout side tab steady when flipping; keep actor only within the same situation.
  const goRollout = useCallback(
    (epId: string) => {
      const targetSit = epToSituation.get(epId)
      const currentSit = search.ep ? epToSituation.get(search.ep) : undefined
      const sameSituation = Boolean(targetSit && currentSit && targetSit === currentSit)
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: (prev) => ({
          judges: prev.judges,
          ep: epId,
          file: prev.file,
          mode: prev.mode,
          tab: prev.tab === "findings" || prev.tab === "conversation" ? prev.tab : undefined,
          actor: sameSituation ? prev.actor : undefined,
        }),
      })
    },
    [navigate, worldName, epToSituation, search.ep],
  )

  // Preserve Findings tab preference across state boundaries so flipping rollout -> state -> rollout stays on Findings.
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
          tab: prev.tab === "findings" ? "findings" : undefined,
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
  const activeRolloutContext = useMemo(() => {
    if (!timeline || selection.kind !== "rollout") return null
    for (const sec of timeline.sections) {
      for (const sit of sec.situations) {
        const hit = sit.rollouts.find((r) => r.rollout.ep_id === selection.epId)
        if (hit) return { item: hit, siblings: sit.rollouts.filter((r) => r.rollout.ep_id !== selection.epId) }
      }
    }
    return null
  }, [timeline, selection])

  const activeRolloutItem = activeRolloutContext?.item ?? null
  const siblings: TimelineRolloutItem[] = activeRolloutContext?.siblings ?? []

  const activeStateSection = useMemo(() => {
    if (!timeline || selection.kind !== "state") return null
    return timeline.sections.find((s) => s.state.ep_id === selection.stateId) ?? null
  }, [timeline, selection])

  // When a rollout changed no files (e.g. roleplay), the writing is the conversation,
  // so Conversation takes the wide left pane and Files/Findings take the narrow right pane.
  const conversationPrimary =
    selection.kind === "rollout" &&
    (activeRolloutItem
      ? activeRolloutItem.rollout.files_changed.length === 0
      : (family?.workspace?.writes.length ?? 0) === 0)

  const viewMode: WorkspaceViewMode = search.mode === "diff" ? "diff" : "read"
  const setViewMode = (mode: WorkspaceViewMode) => {
    updateSearch({ mode: mode === "diff" ? "diff" : undefined })
  }

  const allActors = useMemo(() => (episode ? Object.keys(episode.actors) : []), [episode])
  const actorLens = search.actor && allActors.includes(search.actor) ? search.actor : undefined

  // Side pane tab resolution
  const hasStateGate = Boolean(
    selection.kind === "state" && world && selection.stateId === world.build_rollout && world.gate,
  )
  const rolloutTab: "primary" | "findings" =
    search.verdict || search.tab === "findings" ? "findings" : "primary"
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

  const topScores = useMemo(() => {
    if (!activeRolloutItem) return []
    return rolloutCapabilityScores(activeRolloutItem.rollout, activeRolloutItem.situation)
  }, [activeRolloutItem])

  const activeProblems = useMemo(() => {
    if (selection.kind === "rollout") return activeRolloutItem?.problems ?? []
    if (activeStateSection) return stateProblems(activeStateSection.state, world)
    return []
  }, [selection.kind, activeRolloutItem, activeStateSection, world])

  const prevNav = timeline ? stepNavItem(timeline.navItems, selection, -1) : null
  const nextNav = timeline ? stepNavItem(timeline.navItems, selection, 1) : null

  const handleToggleSideTab = useCallback(
    (next: WorldSideTab | undefined) => {
      updateSearch({ tab: next, verdict: undefined })
    },
    [updateSearch],
  )

  const handleToggleFullscreen = useCallback((pane: "writing" | "side") => {
    setFullscreen((f) => (f === pane ? null : pane))
  }, [])

  const handleToggleTimeline = useCallback(() => {
    setTimelineHidden((h) => !h)
  }, [])

  const handleStepTurn = useCallback(
    (dir: -1 | 1) => {
      setHighlightQuote(null)
      if (dir === -1) {
        setTurnStep((cur) => {
          const idx = cur === null ? turnCount - 1 : cur
          return Math.max(0, idx - 1)
        })
      } else {
        setTurnStep((cur) => {
          if (cur === null) return null
          return cur + 1 >= turnCount - 1 ? null : cur + 1
        })
      }
    },
    [turnCount],
  )

  useReaderKeyboard({
    timeline,
    selection,
    goNavItem,
    goOverview,
    rolloutTab,
    stateTab,
    hasStateGate,
    onToggleSideTab: handleToggleSideTab,
    onToggleFullscreen: handleToggleFullscreen,
    onToggleTimeline: handleToggleTimeline,
    turnCount,
    onStepTurn: handleStepTurn,
  })

  const handleSelectFile = useCallback(
    (path: string, opts?: FileCiteOptions) => {
      let nextTurnStep: number | null | undefined = undefined
      if (opts?.revision !== undefined && family?.workspace) {
        const write = family.workspace.writes.find((w) => w.path === path && w.rev === opts.revision)
        if (write && write.turn_idx !== null) {
          nextTurnStep = write.turn_idx >= turnCount - 1 ? null : write.turn_idx
        }
      }
      if (nextTurnStep !== undefined) {
        setTurnStep(nextTurnStep)
      }

      // Highlight the first finding quote that actually appears in the cited file text.
      let matchedQuote: string | null = null
      if (opts?.quotes?.length && family?.workspace) {
        const targetText =
          opts.revision !== undefined
            ? (family.workspace.writes.find((w) => w.path === path && w.rev === opts.revision)?.after ??
              family.workspace.final_files[path] ??
              family.workspace.initial_files[path] ??
              "")
            : (family.workspace.final_files[path] ?? family.workspace.initial_files[path] ?? "")
        const lower = targetText.toLowerCase()
        for (const q of opts.quotes) {
          const trimmed = q.trim()
          if (trimmed.length >= 4 && lower.includes(trimmed.toLowerCase())) {
            matchedQuote = trimmed
            break
          }
        }
      }
      setHighlightQuote(matchedQuote)
      setHighlightTick((n) => n + 1)

      if (conversationPrimary) {
        updateSearch({ file: path, tab: undefined, verdict: undefined })
        if (fullscreen === "writing") setFullscreen(null)
      } else {
        updateSearch({ file: path })
        if (fullscreen === "side") setFullscreen(null)
      }
    },
    [family?.workspace, turnCount, conversationPrimary, updateSearch, fullscreen],
  )

  const handleSelectFilePath = useCallback(
    (path: string) => {
      setHighlightQuote(null)
      updateSearch({ file: path })
    },
    [updateSearch],
  )

  const handleTurnStepChange = useCallback((step: number | null) => {
    setHighlightQuote(null)
    setTurnStep(step)
  }, [])

  const handleInspectCall = (callIdx: number) => {
    setSelectedCallIdx(callIdx)
    setDetailsTab("calls")
    setDetailsOpen(true)
  }

  const handleSelectFinding = (findingId: string) => {
    updateSearch({ tab: "findings", verdict: findingId })
  }

  const handleJumpToTurn = (turnIdx: number) => {
    if (conversationPrimary) {
      if (fullscreen === "side") setFullscreen(null)
      scrollToTurn(turnIdx)
      return
    }
    if (fullscreen === "writing") setFullscreen(null)
    if (rolloutTab !== "primary") {
      updateSearch({ tab: undefined, verdict: undefined })
      setPendingTurn(turnIdx)
      return
    }
    scrollToTurn(turnIdx)
  }

  useEffect(() => {
    if (pendingTurn === null || rolloutTab !== "primary") return
    const frame = requestAnimationFrame(() => {
      scrollToTurn(pendingTurn)
      setPendingTurn(null)
    })
    return () => cancelAnimationFrame(frame)
  }, [pendingTurn, rolloutTab])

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
        isBuilt && world.gate && world.gate.passed ? "gate passed" : null,
      ]
        .filter(Boolean)
        .join(" · ")
    }
    return ""
  })()

  // Primary left pane (62%)
  const writingPane =
    selection.kind === "rollout" ? (
      rolloutQ.error ? (
        <div className="p-6 text-sm text-destructive">{String(rolloutQ.error.message)}</div>
      ) : rolloutQ.isPending || !family || !episode ? (
        <div className="p-4">
          <Skeleton className="h-96 w-full" />
        </div>
      ) : conversationPrimary ? (
        <ConversationPrimaryPane
          epId={search.ep!}
          family={family}
          episode={episode}
          allActors={allActors}
          showActorLens={showActorLens}
          actorLens={actorLens}
          onActorLensChange={(actor) => updateSearch({ actor })}
          hasAnyThinking={hasAnyThinking}
          showThinking={showThinking}
          onShowThinkingChange={setShowThinking}
          detailsOpen={detailsOpen}
          onToggleDetails={() => setDetailsOpen((o) => !o)}
          fullscreen={fullscreen === "writing"}
          onToggleFullscreen={() => handleToggleFullscreen("writing")}
          onSelectFile={handleSelectFile}
          onInspectCall={handleInspectCall}
          onSelectFinding={handleSelectFinding}
          onJumpToTurn={handleJumpToTurn}
        />
      ) : (
        <WorkspaceView
          title="What it wrote"
          files={rolloutFiles}
          selectedPath={search.file ?? null}
          onSelectPath={handleSelectFilePath}
          viewMode={viewMode}
          onViewModeChange={setViewMode}
          turnCount={turnCount}
          turnsWithWrites={turnsWithWrites}
          turnStep={turnStep}
          onTurnStepChange={handleTurnStepChange}
          fullscreen={fullscreen === "writing"}
          onToggleFullscreen={() => handleToggleFullscreen("writing")}
          highlightTick={highlightTick}
          highlightQuote={highlightQuote}
          empty="No workspace files recorded."
        />
      )
    ) : world ? (
      <WorkspacePanel
        world={world}
        at={selection.stateId}
        selectedPath={search.file ?? null}
        onSelectPath={handleSelectFilePath}
        viewMode={viewMode}
        onViewModeChange={setViewMode}
        fullscreen={fullscreen === "writing"}
        onToggleFullscreen={() => handleToggleFullscreen("writing")}
      />
    ) : (
      <div className="p-4">
        <Skeleton className="h-96 w-full" />
      </div>
    )

  // Secondary right pane (38%)
  const sidePane =
    selection.kind === "rollout" ? (
      rolloutQ.error ? (
        <div className="p-6 text-sm text-destructive">{String(rolloutQ.error.message)}</div>
      ) : rolloutQ.isPending || !family || !episode ? (
        <div className="p-4">
          <Skeleton className="h-96 w-full" />
        </div>
      ) : (
        <RolloutSidePane
          worldName={worldName}
          epId={search.ep!}
          family={family}
          episode={episode}
          profiles={family.profiles ?? world?.profiles ?? []}
          onSelectProfile={(p) => updateSearch({ judges: p })}
          conversationPrimary={conversationPrimary}
          activeTab={rolloutTab}
          onTabChange={(v) =>
            updateSearch({
              tab: v === "findings" ? "findings" : undefined,
              verdict: v === "findings" ? search.verdict : undefined,
            })
          }
          rolloutFiles={rolloutFiles}
          selectedFilePath={search.file ?? null}
          onSelectFilePath={handleSelectFilePath}
          viewMode={viewMode}
          onViewModeChange={setViewMode}
          highlightTick={highlightTick}
          highlightQuote={highlightQuote}
          allActors={allActors}
          showActorLens={showActorLens}
          actorLens={actorLens}
          onActorLensChange={(actor) => updateSearch({ actor })}
          hasAnyThinking={hasAnyThinking}
          showThinking={showThinking}
          onShowThinkingChange={setShowThinking}
          detailsOpen={detailsOpen}
          onToggleDetails={() => setDetailsOpen((o) => !o)}
          fullscreen={fullscreen === "side"}
          onToggleFullscreen={() => handleToggleFullscreen("side")}
          highlightedFindingId={search.verdict ?? null}
          onSelectFile={handleSelectFile}
          onInspectCall={handleInspectCall}
          onSelectFinding={handleSelectFinding}
          onJumpToTurn={handleJumpToTurn}
        />
      )
    ) : (
      <StateSidePane
        world={world}
        section={activeStateSection}
        hasStateGate={hasStateGate}
        activeTab={stateTab}
        onTabChange={(tab) => updateSearch({ tab })}
        onSelectRollout={goRollout}
        fullscreen={fullscreen === "side"}
        onToggleFullscreen={() => handleToggleFullscreen("side")}
      />
    )

  const rightRailLabel =
    selection.kind === "rollout"
      ? conversationPrimary
        ? "Files · Findings"
        : "Conversation · Findings"
      : "Gate · Placed here"

  const leftRailLabel =
    selection.kind === "rollout"
      ? conversationPrimary
        ? "Conversation"
        : "What it wrote"
      : "Files"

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

            <div className="flex shrink-0 items-center gap-1">
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button variant="outline" size="xs" className="h-7 gap-1 px-2 text-xs" onClick={goOverview}>
                    <Menu className="size-3.5" aria-hidden="true" />
                    <span>Overview</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent>World overview (Esc)</TooltipContent>
              </Tooltip>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="outline"
                    size="icon-xs"
                    className="size-7"
                    onClick={handleToggleTimeline}
                    aria-label={timelineHidden ? "Show timeline" : "Hide timeline"}
                    aria-expanded={!timelineHidden}
                  >
                    {timelineHidden ? (
                      <ChevronDown className="size-3.5" aria-hidden="true" />
                    ) : (
                      <ChevronUp className="size-3.5" aria-hidden="true" />
                    )}
                  </Button>
                </TooltipTrigger>
                <TooltipContent>{timelineHidden ? "Show timeline (T)" : "Hide timeline (T)"}</TooltipContent>
              </Tooltip>
            </div>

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

              {activeProblems.length > 0 && (
                <span
                  title={activeProblems.join(" · ")}
                  className="inline-flex max-w-64 shrink-0 items-center gap-1 truncate rounded-full border border-destructive/35 bg-destructive/10 px-2 py-0.5 text-[11px] font-medium text-destructive"
                >
                  <span className="font-mono font-bold" aria-hidden="true">
                    !
                  </span>
                  <span className="truncate">{activeProblems.join(" · ")}</span>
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

            {selection.kind === "rollout" && activeRolloutItem && siblings.length > 0 && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="outline" size="xs" className="h-7 gap-1 px-2 text-xs">
                    <Columns2 className="size-3.5" aria-hidden="true" />
                    <span>Compare</span>
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-64">
                  <DropdownMenuLabel className="text-xs">Compare with</DropdownMenuLabel>
                  <DropdownMenuSeparator />
                  {siblings.map((item) => (
                    <DropdownMenuItem
                      key={item.rollout.ep_id}
                      onClick={() => openCompare(item.rollout.ep_id)}
                      title={item.problems.length ? item.problems.join(" · ") : undefined}
                      className="flex items-center gap-2 text-xs"
                    >
                      {item.flagged ? (
                        <span
                          aria-label={item.problems.join(", ")}
                          className="inline-flex size-3.5 shrink-0 items-center justify-center rounded-full border-[1.5px] border-destructive bg-destructive/10 font-mono text-[9px] font-bold leading-none text-destructive"
                        >
                          !
                        </span>
                      ) : (
                        <span className="size-2.5 shrink-0 rounded-full border border-muted-foreground/60 bg-background" />
                      )}
                      <span className="truncate font-mono">
                        rollout {item.index}
                        {item.modelLabel ? ` · ${item.modelLabel}` : ""}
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
              className="flex w-9 shrink-0 cursor-pointer flex-col items-center justify-center gap-2 border-l bg-muted/40 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            >
              <span aria-hidden="true">◂</span>
              <span className="[writing-mode:vertical-rl]">{rightRailLabel}</span>
            </button>
          </>
        ) : fullscreen === "side" ? (
          <>
            <button
              type="button"
              onClick={() => setFullscreen(null)}
              aria-label="Restore writing pane"
              title="Restore writing pane (C)"
              className="flex w-9 shrink-0 cursor-pointer flex-col items-center justify-center gap-2 border-r bg-muted/40 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            >
              <span aria-hidden="true">▸</span>
              <span className="[writing-mode:vertical-rl]">{leftRailLabel}</span>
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
