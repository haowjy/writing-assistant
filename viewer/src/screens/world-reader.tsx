// World Reader (frames 1–6): top bar with the world path (state › situation › rollouts),
// primary writing pane (left, 62%) and side pane (right, 38%).
// Rollouts that changed files show "What it wrote" on the left and Conversation/Findings on the right.
// Rollouts that changed no files (e.g. roleplay) show Conversation on the left and Files/Findings on the right.
import { useQuery } from "@tanstack/react-query"
import { useNavigate } from "@tanstack/react-router"
import { Columns2, Info, LayoutList } from "lucide-react"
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
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { rolloutQuery, worldsQuery, type World } from "@/lib/api"
import { fmt } from "@/lib/view"
import {
  compareSearch,
  overviewSearch,
  rolloutSearch,
  stateSearch,
  type RolloutTab,
  type StateTab,
  type WorldRolloutSearch,
  type WorldStateSearch,
} from "@/router"
import { rolloutCapabilityScores } from "@/screens/world/capability-scores"
import { DetailsSidebar, type DetailsTab } from "@/screens/world/details-sidebar"
import { WorldPath } from "@/screens/world/world-path"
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
import { SelectionError, WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const

export function WorldReader({
  worldName,
  world,
  worldError,
  search,
  judges,
}: {
  worldName: string
  world?: World
  worldError?: Error
  search: WorldStateSearch | WorldRolloutSearch
  judges?: string
}) {
  const navigate = useNavigate({ from: FROM })
  const { data: worlds = [] } = useQuery(worldsQuery)
  const stacked = useMedia(narrow)

  const selection = useMemo<ActiveSelection>(
    () => (search.ep !== undefined ? { kind: "rollout", epId: search.ep } : { kind: "state", stateId: search.state }),
    [search.ep, search.state],
  )

  const timeline = useMemo(() => (world ? buildWorldTimeline(world) : null), [world])

  // Map ep_id -> situation name and whether it wrote files, so navigation drops stale actor/mode.
  const epMeta = useMemo(() => {
    const map = new Map<string, { situationName: string; hasWrites: boolean }>()
    if (!timeline) return map
    for (const sec of timeline.sections) {
      for (const sit of sec.situations) {
        for (const r of sit.rollouts) {
          map.set(r.rollout.ep_id, {
            situationName: sit.situation.name,
            hasWrites: r.rollout.files_changed.length > 0,
          })
        }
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

  const [fullscreen, setFullscreen] = useState<"writing" | "side" | null>(null)
  const [turnStep, setTurnStep] = useState<number | null>(null)
  const [showThinking, setShowThinking] = useState(false)
  const [pendingTurn, setPendingTurn] = useState<number | null>(null)
  const [highlightTick, setHighlightTick] = useState(0)
  const [highlightQuote, setHighlightQuote] = useState<string | null>(null)
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [detailsTab, setDetailsTab] = useState<DetailsTab>("run")
  const [selectedCallIdx, setSelectedCallIdx] = useState<number | null>(null)

  // Reset per-selection ephemeral state when switching selection kind or rollout.
  useEffect(() => {
    setTurnStep(null)
    setSelectedCallIdx(null)
    setHighlightQuote(null)
    setDetailsOpen(false)
  }, [selection.kind, search.ep])

  const split = useDefaultLayout({
    id: stacked ? "reader-split-stacked" : "reader-split",
    storage: localStorage,
    panelIds: ["reader-writing", "reader-side"],
  })

  const updateStateSearch = useCallback(
    (
      patch: Partial<{
        tab: StateTab | undefined
        file: string | undefined
        mode: "diff" | undefined
        open: string | undefined
        judges: string | undefined
      }>,
    ) => {
      if (!search.state) return
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: stateSearch({
          state: search.state,
          tab: "tab" in patch ? patch.tab : search.tab,
          file: "file" in patch ? patch.file : search.file,
          mode: "mode" in patch ? patch.mode : search.mode,
          open: "open" in patch ? patch.open : search.open,
          judges: "judges" in patch ? patch.judges : judges,
        }),
      })
    },
    [navigate, worldName, search, judges],
  )

  const updateRolloutSearch = useCallback(
    (
      patch: Partial<{
        tab: RolloutTab | undefined
        file: string | undefined
        mode: "diff" | undefined
        actor: string | undefined
        verdict: string | undefined
        judges: string | undefined
      }>,
      opts?: { replace?: boolean },
    ) => {
      if (!search.ep) return
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: rolloutSearch({
          ep: search.ep,
          tab: "tab" in patch ? patch.tab : search.tab,
          file: "file" in patch ? patch.file : search.file,
          mode: "mode" in patch ? patch.mode : search.mode,
          actor: "actor" in patch ? patch.actor : search.actor,
          verdict: "verdict" in patch ? patch.verdict : search.verdict,
          judges: "judges" in patch ? patch.judges : judges,
        }),
        replace: opts?.replace,
      })
    },
    [navigate, worldName, search, judges],
  )

  const goOverview = useCallback(() => {
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: overviewSearch(judges),
    })
  }, [navigate, worldName, judges])

  // Keep file, Read/Diff mode (when target wrote files), and Findings tab when flipping; keep actor only within the same situation.
  const goRollout = useCallback(
    (epId: string) => {
      const target = epMeta.get(epId)
      const current = search.ep ? epMeta.get(search.ep) : undefined
      const sameSituation = Boolean(target && current && target.situationName === current.situationName)
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: rolloutSearch({
          ep: epId,
          file: search.file,
          mode: target?.hasWrites ? search.mode : undefined,
          tab: search.ep && search.tab === "findings" ? "findings" : undefined,
          actor: sameSituation && search.ep ? search.actor : undefined,
          judges,
        }),
      })
    },
    [navigate, worldName, epMeta, search, judges],
  )

  const goState = useCallback(
    (stateId: string, open?: string) => {
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: stateSearch({
          state: stateId,
          file: search.file,
          mode: search.mode,
          tab: open ? "situations" : undefined,
          open,
          judges,
        }),
      })
    },
    [navigate, worldName, search.file, search.mode, judges],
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
    if (!search.ep || otherEp === search.ep) return
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: compareSearch({ ep: search.ep, compare: otherEp, judges }),
      state: { compareFrom: search.ep },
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

  // Strip stale mode=diff from the URL once we know a rollout changed no files.
  const rolloutKnownNoWrites =
    selection.kind === "rollout" &&
    (activeRolloutItem
      ? activeRolloutItem.rollout.files_changed.length === 0
      : family?.workspace !== undefined && family.workspace.writes.length === 0)

  useEffect(() => {
    if (rolloutKnownNoWrites && search.mode === "diff") {
      updateRolloutSearch({ mode: undefined }, { replace: true })
    }
  }, [rolloutKnownNoWrites, search.mode, updateRolloutSearch])

  const viewMode: WorkspaceViewMode = search.mode === "diff" && !conversationPrimary ? "diff" : "read"
  const setViewMode = (mode: WorkspaceViewMode) => {
    const next = mode === "diff" ? "diff" : undefined
    if (search.ep) updateRolloutSearch({ mode: next })
    else updateStateSearch({ mode: next })
  }

  const allActors = useMemo(() => (episode ? Object.keys(episode.actors) : []), [episode])
  const actorLens = search.ep && search.actor && allActors.includes(search.actor) ? search.actor : undefined

  // Side pane tab resolution
  const hasStateGate = Boolean(
    selection.kind === "state" && world && selection.stateId === world.build_rollout && world.gate,
  )
  const rolloutTab: "primary" | "findings" =
    search.ep && (search.verdict || search.tab === "findings") ? "findings" : "primary"
  const stateTab: StateTab =
    search.state && (search.open || search.tab === "situations")
      ? "situations"
      : hasStateGate
        ? "gate"
        : "situations"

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
          })
        : [],
    [family?.workspace, turnStep],
  )

  const showActorLens = useMemo(() => {
    if (!episode) return false
    const modelActors = Object.values(episode.actors).filter((cast) => cast !== "scripted").length
    const hasPrivate = episode.events.some(
      (ev) => ev.kind === "say" && normalizeRecipients(ev.to).length > 0,
    )
    return modelActors > 1 || hasPrivate
  }, [episode])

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


  const handleToggleSideTab = useCallback(
    (next: StateTab | RolloutTab | undefined) => {
      if (search.ep) {
        updateRolloutSearch({ tab: next === "findings" ? "findings" : undefined, verdict: undefined })
      } else {
        updateStateSearch({ tab: next === "gate" || next === "situations" ? next : undefined })
      }
    },
    [search.ep, updateRolloutSearch, updateStateSearch],
  )

  const handleToggleFullscreen = useCallback((pane: "writing" | "side") => {
    setFullscreen((f) => (f === pane ? null : pane))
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

  const selectionError =
    selection.kind === "state" && world && timeline && !activeStateSection
      ? { title: "State not found", detail: selection.stateId }
      : selection.kind === "rollout" && rolloutQ.error
        ? { title: "Rollout not found", detail: rolloutQ.error.message }
        : worldError
          ? { title: "Could not load world", detail: worldError.message }
          : null

  const shortcuts = useReaderKeyboard({
    timeline,
    selection,
    goNavItem,
    goOverview,
    goState,
    conversationPrimary,
    isProposeTrace: Boolean(family?.propose),
    rolloutTab,
    stateTab,
    hasStateGate,
    openItem: search.state ? search.open : undefined,
    onCloseOpen: () => updateStateSearch({ open: undefined }),
    onToggleSideTab: handleToggleSideTab,
    fullscreen,
    onExitFullscreen: () => setFullscreen(null),
    onToggleFullscreen: handleToggleFullscreen,
    turnCount,
    onStepTurn: handleStepTurn,
    hasError: Boolean(selectionError),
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
        updateRolloutSearch({ file: path, tab: undefined, verdict: undefined })
        if (fullscreen === "writing") setFullscreen(null)
      } else {
        updateRolloutSearch({ file: path })
        if (fullscreen === "side") setFullscreen(null)
      }
    },
    [family?.workspace, turnCount, conversationPrimary, updateRolloutSearch, fullscreen],
  )

  const handleSelectFilePath = useCallback(
    (path: string) => {
      setHighlightQuote(null)
      if (search.ep) updateRolloutSearch({ file: path })
      else updateStateSearch({ file: path })
    },
    [search.ep, updateRolloutSearch, updateStateSearch],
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
    updateRolloutSearch({ tab: "findings", verdict: findingId })
  }

  const handleJumpToTurn = (turnIdx: number) => {
    if (conversationPrimary) {
      if (fullscreen === "side") setFullscreen(null)
      scrollToTurn(turnIdx)
      return
    }
    if (fullscreen === "writing") setFullscreen(null)
    if (rolloutTab !== "primary") {
      updateRolloutSearch({ tab: undefined, verdict: undefined })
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
        ? `${activeRolloutItem.situationLabel} · rollout ${activeRolloutItem.index} of ${activeRolloutItem.total}`
        : family?.propose
          ? (family.title ?? "Task Maker run")
          : "Rollout"
      : (activeStateSection?.label ?? "State")

  // What the info bubble beside the world name says about the selection.
  const activeFacts: string[] = (() => {
    const rolloutFacts = (item: TimelineRolloutItem) =>
      [
        item.modelLabel,
        item.rollout.words > 0 ? `${item.rollout.words.toLocaleString()} words` : null,
        item.rollout.status !== "completed" ? statusLabel(item.rollout.status).toLowerCase() : null,
      ]
        .filter(Boolean)
        .join(" · ")
    if (selection.kind === "rollout") {
      if (activeRolloutItem) return [rolloutFacts(activeRolloutItem)]
      return family?.world_meta?.endpoint ? [family.world_meta.endpoint] : []
    }
    if (!activeStateSection || !world || !timeline) return []
    const st = activeStateSection.state
    const madeBy = activeStateSection.madeBy
    const maker = madeBy
      ? timeline.navItems.find((n): n is TimelineRolloutItem => n.kind === "rollout" && n.rollout.ep_id === madeBy.epId)
      : undefined
    return [
      madeBy ? `Made by ${madeBy.label}` : null,
      maker ? rolloutFacts(maker) : null,
      `${st.files_count} files`,
      st.ep_id === world.build_rollout && world.gate ? (world.gate.passed ? "Gate passed" : "Gate failed") : null,
    ].filter((v): v is string => Boolean(v))
  })()

  // Primary left pane (62%)
  const writingPane = selectionError ? null :
    selection.kind === "rollout" ? (
      rolloutQ.isPending || !family || !episode ? (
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
          onActorLensChange={(actor) => updateRolloutSearch({ actor })}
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
  const sidePane = selectionError ? null :
    selection.kind === "rollout" ? (
      rolloutQ.isPending || !family || !episode ? (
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
          onSelectProfile={(p) => updateRolloutSearch({ judges: p })}
          conversationPrimary={conversationPrimary}
          activeTab={rolloutTab}
          onTabChange={(v) =>
            updateRolloutSearch({
              tab: v === "findings" ? "findings" : undefined,
              verdict: v === "findings" && search.ep ? search.verdict : undefined,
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
          onActorLensChange={(actor) => updateRolloutSearch({ actor })}
          hasAnyThinking={hasAnyThinking}
          showThinking={showThinking}
          onShowThinkingChange={setShowThinking}
          detailsOpen={detailsOpen}
          onToggleDetails={() => setDetailsOpen((o) => !o)}
          fullscreen={fullscreen === "side"}
          onToggleFullscreen={() => handleToggleFullscreen("side")}
          highlightedFindingId={search.ep ? (search.verdict ?? null) : null}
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
        onTabChange={(tab) => updateStateSearch({ tab })}
        onSelectRollout={goRollout}
        open={search.state ? search.open : undefined}
        onOpen={(open) => updateStateSearch({ open, tab: "situations" })}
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

            <Popover>
              <PopoverTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon-xs"
                  className="-ml-1 size-6 shrink-0 text-muted-foreground"
                  aria-label={`About ${activeTitle}`}
                >
                  <Info className="size-3.5" aria-hidden="true" />
                </Button>
              </PopoverTrigger>
              <PopoverContent align="start" className="w-auto max-w-80 space-y-0.5 p-2.5 text-xs">
                <p className="font-semibold text-foreground">{activeTitle}</p>
                {activeFacts.map((line) => (
                  <p key={line} className="text-muted-foreground">
                    {line}
                  </p>
                ))}
              </PopoverContent>
            </Popover>

            <div className="flex shrink-0 items-center gap-1">
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="outline"
                    size="icon-xs"
                    className="size-7"
                    onClick={goOverview}
                    aria-label="World overview"
                  >
                    <LayoutList className="size-3.5" aria-hidden="true" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>World overview (Esc)</TooltipContent>
              </Tooltip>
            </div>

            <div className="flex min-w-0 flex-wrap items-center gap-2">
              {world && timeline && (
                <WorldPath
                  open={search.state && stateTab === "situations" ? search.open : undefined}
                  world={world}
                  model={timeline}
                  selection={selection}
                  onSelectRollout={goRollout}
                  onSelectState={goState}
                />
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
                <Tooltip>
                  <TooltipTrigger asChild>
                    <DropdownMenuTrigger asChild>
                      <Button variant="outline" size="icon-xs" className="size-7" aria-label="Compare rollouts">
                        <Columns2 className="size-3.5" aria-hidden="true" />
                      </Button>
                    </DropdownMenuTrigger>
                  </TooltipTrigger>
                  <TooltipContent>Compare rollouts</TooltipContent>
                </Tooltip>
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

            <KeysDialog shortcuts={shortcuts} />
          </>
        }
      />

      <div className="flex min-h-0 flex-1 overflow-hidden">
        {selectionError ? (
          <SelectionError
            title={selectionError.title}
            detail={selectionError.detail}
            onBack={goOverview}
          />
        ) : fullscreen === "writing" ? (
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
