import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  Brain,
  ChevronDown,
  ChevronRight,
  Columns2,
  Eye,
  FolderOpen,
  MessagesSquare,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRight,
  Scale,
} from "lucide-react"
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react"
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
import { rolloutQuery, type World, type WorldRollout, type WorldSituation } from "@/lib/api"
import type { WorldRolloutTab, WorldSearch } from "@/router"
import { DetailsSidebar, type DetailsTab } from "@/screens/world/details-sidebar"
import { InspectorJudging } from "@/screens/world/inspector-judging"
import { FinalKbPane } from "@/screens/world/kb-pane"
import { TaskTypePill } from "@/screens/world/task-type-pill"
import { TrajectoryTimeline } from "@/screens/world/timeline"
import {
  actorName,
  normalizeRecipients,
  rolloutLabel,
  situationHeadline,
  statusDotClass,
  statusLabel,
  isTypingTarget,
  taskTitle,
} from "@/screens/world/utils"
import { WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const
const narrow = window.matchMedia("(max-width: 767px)")
// Wide enough to dock Details beside the rollout without squeezing the files pane.
const wide = window.matchMedia("(min-width: 1800px)")

function useMedia(query: MediaQueryList): boolean {
  return useSyncExternalStore(
    useCallback((onChange) => {
      query.addEventListener("change", onChange)
      return () => query.removeEventListener("change", onChange)
    }, [query]),
    () => query.matches,
  )
}

export function WorldWorkbench({
  worldName,
  world,
  ep,
  search,
  judges,
}: {
  worldName: string
  world?: World
  ep: string
  search: WorldSearch
  judges?: string
}) {
  const navigate = useNavigate({ from: FROM })
  const stacked = useMedia(narrow)
  const dockable = useMedia(wide) && !stacked
  const { data: family, isPending, error } = useQuery(rolloutQuery(worldName, ep, judges))

  const [selectedFile, setSelectedFile] = useState<string | null>(null)
  const [selectedCallIdx, setSelectedCallIdx] = useState<number | null>(null)
  const [showThinking, setShowThinking] = useState(false)
  const [hideConversation, setHideConversation] = useState(false)
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [detailsTab, setDetailsTab] = useState<DetailsTab>("run")
  const docked = dockable && detailsOpen
  const panelIds = [
    ...(!hideConversation ? ["rollout-conversation"] : []),
    "rollout-right",
    ...(docked ? ["rollout-details"] : []),
  ]
  const split = useDefaultLayout({
    id: stacked ? "rollout-split-stacked" : "rollout-split",
    storage: localStorage,
    panelIds,
  })

  const episode = family?.episodes[0]
  const actorLens = search.actor

  const changedFileCount = useMemo(() => {
    const ws = family?.workspace
    if (!ws) return 0
    return Object.keys(ws.final_files).filter((p) => {
      const init = ws.initial_files[p]
      return init === undefined || init !== ws.final_files[p]
    }).length
  }, [family?.workspace])

  // Open on Final KB when the rollout edited files; otherwise open on Judging (e.g. roleplay or 0-edit rollouts).
  const defaultTab: WorldRolloutTab = changedFileCount > 0 ? "kb" : "judging"
  const activeTab: WorldRolloutTab = search.verdict || search.rubric ? "judging" : (search.tab ?? defaultTab)

  // Locate sibling rollouts of the same situation.
  const { situation, siblings } = useMemo(() => {
    const sit = world?.situations.find((s) =>
      s.groups.some((g) => g.rollouts.some((r) => r.ep_id === ep)),
    )
    const list: WorldRollout[] = sit ? sit.groups.flatMap((g) => g.rollouts) : []
    return { situation: sit, siblings: list }
  }, [world, ep])

  const currentIdx = siblings.findIndex((r) => r.ep_id === ep)
  const title = situation
    ? situationHeadline(situation).shortTitle
    : taskTitle(family?.task_id ?? "Rollout", family?.title)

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

  const goRollout = useCallback(
    (nextEp: string) => {
      setSelectedFile(null)
      setSelectedCallIdx(null)
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: (prev) => ({
          judges: prev.judges,
          state: prev.state,
          ep: nextEp,
          actor: prev.actor,
          tab: prev.tab,
        }),
      })
    },
    [navigate, worldName],
  )

  const goSituation = useCallback(
    (sit: WorldSituation) => {
      const firstEp = sit.groups.flatMap((g) => g.rollouts)[0]?.ep_id
      if (firstEp) {
        goRollout(firstEp)
      } else {
        void navigate({
          to: FROM,
          params: { world: worldName },
          search: (prev) => ({ judges: prev.judges, state: sit.parent_ep ?? prev.state }),
        })
      }
    },
    [goRollout, navigate, worldName],
  )

  const openCompare = (otherEp: string) => {
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges, state: prev.state, ep, compare: otherEp }),
    })
  }

  // Keyboard shortcuts: j/k step sibling rollouts, t toggles thinking, Escape closes details or clears lens.
  // ([ belongs to World Detail: it hides the section nav.)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || isTypingTarget(e.target)) return
      if (e.key === "j" && currentIdx >= 0 && currentIdx < siblings.length - 1) {
        e.preventDefault()
        goRollout(siblings[currentIdx + 1].ep_id)
      } else if (e.key === "k" && currentIdx > 0) {
        e.preventDefault()
        goRollout(siblings[currentIdx - 1].ep_id)
      } else if (e.key === "t") {
        e.preventDefault()
        setShowThinking((v) => !v)
      } else if (e.key === "Escape") {
        if (detailsOpen) {
          setDetailsOpen(false)
        } else if (actorLens) {
          updateSearch({ actor: undefined })
        }
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [currentIdx, siblings, goRollout, detailsOpen, actorLens, updateSearch])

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

  const totalFileCount = Object.keys(family?.workspace?.final_files ?? {}).length
  const findingCount = episode?.judgments?.length ?? 0
  const judgeErrorCount = Object.values(family?.rubric_scores ?? {}).filter((sc) => sc.error).length
  const otherSiblings = siblings.filter((r) => r.ep_id !== ep)

  const handleSelectFile = (path: string) => {
    setSelectedFile(path)
    if (activeTab !== "kb") updateSearch({ tab: "kb", verdict: undefined, rubric: undefined })
  }

  const handleInspectCall = (callIdx: number) => {
    setSelectedCallIdx(callIdx)
    setDetailsTab("calls")
    setDetailsOpen(true)
  }

  const handleSelectFinding = (findingId: string) => {
    updateSearch({ tab: "judging", verdict: findingId })
  }

  const handleJumpToTurn = (turnIdx: number) => {
    const el = document.getElementById(`turn-${turnIdx}`)
    if (!el) return
    el.scrollIntoView({ behavior: "smooth", block: "center" })
    // a brief ring so the jump shows even when the turn was already on screen
    el.classList.add("ring-2", "ring-ring")
    window.setTimeout(() => el.classList.remove("ring-2", "ring-ring"), 1500)
  }

  const details = (dock: boolean) => family && episode && (
    <DetailsSidebar
      key={`details-${ep}`}
      docked={dock}
      open={detailsOpen}
      onOpenChange={setDetailsOpen}
      worldName={worldName}
      epId={ep}
      gate={ep === world?.build_rollout ? world.gate : undefined}
      family={family}
      episode={episode}
      activeTab={detailsTab}
      onTabChange={setDetailsTab}
      selectedCallIdx={selectedCallIdx}
      onSelectCallIdx={setSelectedCallIdx}
    />
  )

  const pillSituation = situation ?? (family ? {
    kind: family.kind,
    rubrics: family.rubrics ?? [],
  } : null)

  return (
    <div className="flex h-full min-w-0 flex-col overflow-hidden bg-background">
      <WorldTopBar
        left={
          <>
            <Link
              to={FROM}
              params={{ world: worldName }}
              search={(prev) => ({ judges: prev.judges, state: situation?.parent_ep ?? prev.state, wtab: "situations" })}
              className="shrink-0 text-sm font-semibold tracking-tight text-foreground hover:underline"
            >
              {worldName}
            </Link>
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />

            {pillSituation && (
              <div className="shrink-0">
                <TaskTypePill situation={pillSituation} />
              </div>
            )}

            {world && world.situations.length > 1 ? (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button
                    variant="ghost"
                    size="xs"
                    className="h-7 min-w-0 gap-1 px-1.5 text-sm font-medium text-foreground"
                  >
                    <span className="truncate">{title}</span>
                    <ChevronDown className="size-3 shrink-0 text-muted-foreground" aria-hidden="true" />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="start" className="w-72">
                  <DropdownMenuLabel className="text-xs">Switch situation</DropdownMenuLabel>
                  <DropdownMenuSeparator />
                  {world.situations.map((s) => (
                    <DropdownMenuItem
                      key={s.name}
                      onClick={() => goSituation(s)}
                      className="flex items-center justify-between gap-2 text-xs"
                    >
                      <span className="truncate font-medium">{situationHeadline(s).shortTitle}</span>
                      <span className="shrink-0 font-mono text-xs text-muted-foreground">
                        {s.groups.reduce((n, g) => n + g.rollouts.length, 0)} rollouts
                      </span>
                    </DropdownMenuItem>
                  ))}
                </DropdownMenuContent>
              </DropdownMenu>
            ) : (
              <span className="truncate text-sm font-medium text-foreground">{title}</span>
            )}

            {/* Sibling rollout switcher pills */}
            {siblings.length > 1 && (
              <nav
                aria-label="Sibling rollouts"
                className="ml-1 flex shrink-0 items-center gap-0.5 rounded-md border bg-muted/30 p-0.5"
              >
                {siblings.map((r, i) => {
                  const active = r.ep_id === ep
                  return (
                    <Tooltip key={r.ep_id}>
                      <TooltipTrigger asChild>
                        <button
                          type="button"
                          onClick={() => goRollout(r.ep_id)}
                          className={`inline-flex h-6 items-center gap-1 rounded px-1.5 font-mono text-xs tabular-nums transition-colors ${
                            active
                              ? "bg-background font-semibold text-foreground shadow-2xs"
                              : "text-muted-foreground hover:text-foreground"
                          }`}
                          aria-current={active ? "page" : undefined}
                        >
                          <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} />
                          <span>{rolloutLabel(r.ep_id, i)}</span>
                        </button>
                      </TooltipTrigger>
                      <TooltipContent>
                        {`${rolloutLabel(r.ep_id, i)} · ${statusLabel(r.status)}${r.failure ? ` · ${r.failure}` : ""}`}
                      </TooltipContent>
                    </Tooltip>
                  )
                })}
              </nav>
            )}
          </>
        }
        right={
          <>
            {showActorLens && episode && (
              <div className="flex items-center gap-1">
                <Tooltip>
                  <TooltipTrigger asChild>
                    <span className="inline-flex cursor-help items-center p-0.5 text-muted-foreground">
                      <Eye className="size-3.5" aria-hidden="true" />
                    </span>
                  </TooltipTrigger>
                  <TooltipContent>Filter the transcript and KB to what this actor could perceive.</TooltipContent>
                </Tooltip>
                <Select
                  value={actorLens ?? "__all__"}
                  onValueChange={(v) => updateSearch({ actor: v === "__all__" ? undefined : v })}
                >
                  <SelectTrigger
                    size="sm"
                    className="h-7 w-36 text-xs"
                    aria-label="View conversation as actor"
                  >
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
              </div>
            )}

            {hasAnyThinking && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Toggle
                    variant="outline"
                    size="sm"
                    className="h-7 gap-1 px-2 text-xs"
                    pressed={showThinking}
                    onPressedChange={setShowThinking}
                    aria-label="Show thinking inline"
                  >
                    <Brain className="size-3.5" aria-hidden="true" />
                    <span className="hidden md:inline">Thinking</span>
                  </Toggle>
                </TooltipTrigger>
                <TooltipContent>Show thinking inline (t)</TooltipContent>
              </Tooltip>
            )}

            {otherSiblings.length > 0 && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="outline" size="xs" className="h-7 gap-1 px-2 text-xs">
                    <Columns2 className="size-3.5" aria-hidden="true" />
                    <span className="hidden lg:inline">Compare</span>
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-56">
                  <DropdownMenuLabel className="text-xs">Compare with</DropdownMenuLabel>
                  <DropdownMenuSeparator />
                  {otherSiblings.map((r) => {
                    const idx = siblings.findIndex((x) => x.ep_id === r.ep_id)
                    return (
                      <DropdownMenuItem
                        key={r.ep_id}
                        onClick={() => openCompare(r.ep_id)}
                        className="flex items-center gap-2 text-xs"
                      >
                        <span className={`size-1.5 shrink-0 rounded-full ${statusDotClass(r.status)}`} />
                        <span className="font-mono font-medium">{rolloutLabel(r.ep_id, idx)}</span>
                        <span className="truncate text-muted-foreground">{statusLabel(r.status)}</span>
                      </DropdownMenuItem>
                    )
                  })}
                </DropdownMenuContent>
              </DropdownMenu>
            )}

            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant={detailsOpen ? "secondary" : "outline"}
                  size="xs"
                  className="h-7 gap-1 px-2 text-xs"
                  onClick={() => setDetailsOpen((o) => !o)}
                  aria-pressed={detailsOpen}
                  aria-label="Run details"
                >
                  <PanelRight className="size-3.5" aria-hidden="true" />
                  <span className="hidden sm:inline">Details</span>
                </Button>
              </TooltipTrigger>
              <TooltipContent>Run details</TooltipContent>
            </Tooltip>
          </>
        }
      />

      {/* Full-height main workspace */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {error ? (
          <div className="p-6 text-sm text-destructive">{String(error.message)}</div>
        ) : isPending || !family || !episode ? (
          <div className="grid flex-1 grid-cols-1 gap-4 p-5 lg:grid-cols-2">
            <Skeleton className="h-full min-h-80" />
            <Skeleton className="h-full min-h-80" />
          </div>
        ) : (
          <>
            <ResizablePanelGroup
              orientation={stacked ? "vertical" : "horizontal"}
              className="min-w-0 flex-1 bg-muted px-2 pt-1"
              defaultLayout={split.defaultLayout}
              onLayoutChanged={split.onLayoutChanged}
            >
              {!hideConversation && (
                <>
                  {/* Left pane: the conversation */}
                  <ResizablePanel
                    id="rollout-conversation"
                    defaultSize="50%"
                    minSize={stacked ? "20%" : "18rem"}
                  >
                    <section aria-label="Conversation" className="flex h-full min-h-0 flex-col">
                      <div className="flex h-9 shrink-0 items-end pl-1">
                        <div className="relative z-10 -mb-px flex h-8 items-center gap-1.5 rounded-t-md border border-b-transparent bg-background px-3 text-sm font-medium">
                          <MessagesSquare className="size-3.5 text-muted-foreground" aria-hidden="true" />
                          Conversation
                          <span className="text-xs font-normal text-muted-foreground tabular-nums">{episode.turns.length === 1 ? "1 turn" : `${episode.turns.length} turns`}</span>
                        </div>
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <Button
                              variant="ghost"
                              size="icon-xs"
                              className="mb-1 ml-auto size-7 shrink-0 text-muted-foreground"
                              onClick={() => setHideConversation(true)}
                              aria-label="Hide conversation"
                            >
                              <PanelLeftClose className="size-3.5" />
                            </Button>
                          </TooltipTrigger>
                          <TooltipContent>Hide conversation</TooltipContent>
                        </Tooltip>
                      </div>
                      <div className="min-h-0 flex-1 overflow-y-auto rounded-t-lg border border-b-0 bg-background">
                        <TrajectoryTimeline
                          key={ep}
                          family={family}
                          episode={episode}
                          actorLens={actorLens}
                          showThinking={showThinking}
                          onSelectFile={handleSelectFile}
                          onInspectCall={handleInspectCall}
                          onSelectFinding={handleSelectFinding}
                          onJumpToTurn={handleJumpToTurn}
                        />
                      </div>
                    </section>
                  </ResizablePanel>

                  <ResizableHandle className="w-2 bg-transparent aria-[orientation=horizontal]:h-2" />
                </>
              )}

              {/* Right pane: Final KB | Judging */}
              <ResizablePanel id="rollout-right" minSize={stacked ? "20%" : "18rem"}>
                <Tabs
                  value={activeTab}
                  onValueChange={(v) =>
                    updateSearch({
                      tab: v as WorldRolloutTab,
                      verdict: v === "judging" ? search.verdict : undefined,
                      rubric: v === "judging" ? search.rubric : undefined,
                    })
                  }
                  className="flex h-full min-h-0 flex-col gap-0"
                >
                  <TabsList
                    variant="folder"
                    aria-label="Rollout artifacts and judging"
                    className="h-9 w-full shrink-0 justify-start overflow-hidden"
                  >
                    {hideConversation && <Tooltip>
                      <TooltipTrigger asChild>
                        <Button
                          variant="ghost"
                          size="icon-xs"
                          className="mb-1 mr-0.5 size-7 shrink-0 self-end text-muted-foreground"
                          onClick={() => setHideConversation(false)}
                          aria-label="Show conversation"
                        >
                          <PanelLeftOpen className="size-3.5" />
                        </Button>
                      </TooltipTrigger>
                      <TooltipContent>Show conversation</TooltipContent>
                    </Tooltip>}
                    <TabsTrigger value="kb" className="gap-1.5 text-sm">
                      <FolderOpen className="size-3.5" aria-hidden="true" />
                      <span>Files</span>
                      <Badge variant="secondary" className="min-h-5 px-1.5 font-mono text-xs tabular-nums">
                        {changedFileCount > 0 ? `${changedFileCount} edited` : totalFileCount}
                      </Badge>
                    </TabsTrigger>
                    <TabsTrigger value="judging" className="gap-1.5 text-sm">
                      <Scale className="size-3.5" aria-hidden="true" />
                      <span>Findings</span>
                      {judgeErrorCount > 0 ? (
                        <Badge variant="destructive" className="min-h-5 px-1.5 font-mono text-xs tabular-nums">
                          {judgeErrorCount} err
                        </Badge>
                      ) : (
                        <Badge variant="secondary" className="min-h-5 px-1.5 font-mono text-xs tabular-nums">
                          {findingCount}
                        </Badge>
                      )}
                    </TabsTrigger>
                  </TabsList>

                  <TabsContent value="kb" className="mt-0 min-h-0 flex-1 overflow-hidden rounded-t-lg border border-b-0 bg-background">
                    {family.workspace ? (
                      <FinalKbPane
                        key={ep}
                        workspace={family.workspace}
                        selectedPath={selectedFile}
                        onSelectPath={setSelectedFile}
                        actorLens={actorLens}
                        actorNames={episode.actor_names}
                      />
                    ) : (
                      <div className="p-4 text-xs text-muted-foreground">No workspace files recorded.</div>
                    )}
                  </TabsContent>

                  <TabsContent value="judging" className="mt-0 min-h-0 flex-1 overflow-y-auto rounded-t-lg border border-b-0 bg-background">
                    <InspectorJudging
                      key={`${ep}-${family.profile}`}
                      worldName={worldName}
                      epId={ep}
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
              </ResizablePanel>

              {docked && (
                <>
                  <ResizableHandle withHandle />
                  <ResizablePanel id="rollout-details" defaultSize="28rem" minSize="22rem" maxSize="40rem">
                    {details(true)}
                  </ResizablePanel>
                </>
              )}
            </ResizablePanelGroup>

            {!dockable && details(false)}
          </>
        )}
      </div>
    </div>
  )
}
