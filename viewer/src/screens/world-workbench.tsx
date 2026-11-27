import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  BookOpen,
  Brain,
  Columns2,
  Eye,
  FileCode2,
  Microscope,
  PanelRight,
  Scale,
  Terminal,
} from "lucide-react"
import { useCallback, useEffect, useMemo, useState } from "react"

import { PageHeader } from "@/components/frame"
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
import { Kbd } from "@/components/ui/kbd"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { rolloutQuery, type World, type WorldFamily, type WorldRollout } from "@/lib/api"
import type { WorldMode, WorldSearch, WorldTab } from "@/router"
import { InspectorCall } from "@/screens/world/inspector-call"
import { InspectorFiles } from "@/screens/world/inspector-files"
import { InspectorJudging } from "@/screens/world/inspector-judging"
import { TrajectoryTimeline } from "@/screens/world/timeline"
import { rolloutLabel, seatName, statusDotClass, taskTitle } from "@/screens/world/utils"

const FROM = "/world/$world" as const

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
  const { data: family, isPending, error } = useQuery(rolloutQuery(worldName, ep, judges))

  const mode: WorldMode = search.mode ?? "inspect"
  const tab: WorldTab = search.tab ?? (search.verdict ? "judging" : "files")
  const seatLens = search.seat

  const situation = useMemo(
    () => world?.situations.find((s) => s.groups.some((g) => g.rollouts.some((r) => r.ep_id === ep))),
    [world, ep],
  )
  const siblings: WorldRollout[] = useMemo(
    () => situation?.groups.flatMap((g) => g.rollouts) ?? [],
    [situation],
  )
  const siblingIds = useMemo(() => siblings.map((r) => r.ep_id), [siblings])
  const activeIdx = siblingIds.indexOf(ep)

  const patchSearch = useCallback(
    (patch: Partial<WorldSearch> & { judges?: string }) => {
      navigate({
        to: FROM,
        params: { world: worldName },
        search: (prev) => ({ ...prev, ...patch }),
      })
    },
    [navigate, worldName],
  )

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (
        target?.closest("input, textarea, select, [contenteditable='true'], [role='dialog']") ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey
      ) {
        return
      }
      if (e.key === "j" && activeIdx >= 0 && activeIdx < siblingIds.length - 1) {
        e.preventDefault()
        patchSearch({ ep: siblingIds[activeIdx + 1], verdict: undefined })
      } else if (e.key === "k" && activeIdx > 0) {
        e.preventDefault()
        patchSearch({ ep: siblingIds[activeIdx - 1], verdict: undefined })
      } else if (e.key === "i") {
        e.preventDefault()
        patchSearch({ mode: mode === "inspect" ? "read" : "inspect" })
      }
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [activeIdx, siblingIds, mode, patchSearch])

  const title = taskTitle(situation?.name ?? family?.task_id ?? ep, family?.title ?? situation?.title)
  const home = () => <Link to={FROM} params={{ world: worldName }} search={{ judges }} />

  const [inspectorOpen, setInspectorOpen] = useState(true)

  return (
    <div className="flex h-screen flex-col overflow-hidden">
      <PageHeader crumbs={[{ label: `World ${worldName}`, to: home }, { label: title }]}>
        {/* Rollout switcher pills */}
        {siblings.length > 1 && (
          <nav aria-label="Sibling rollouts" className="flex items-center gap-1">
            {siblings.map((r, i) => {
              const current = r.ep_id === ep
              return (
                <Link
                  key={r.ep_id}
                  from={FROM}
                  to={FROM}
                  params={{ world: worldName }}
                  search={(prev) => ({
                    ...prev,
                    ep: r.ep_id,
                    verdict: undefined,
                  })}
                  className={`inline-flex h-6 items-center gap-1.5 rounded-md border px-2 font-mono text-xs transition-colors tabular-nums ${
                    current
                      ? "border-foreground/40 bg-secondary font-semibold text-foreground"
                      : "border-transparent bg-transparent text-muted-foreground hover:border-border hover:bg-muted/60 hover:text-foreground"
                  }`}
                >
                  <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} aria-hidden="true" />
                  <span>{rolloutLabel(r.ep_id, i)}</span>
                </Link>
              )
            })}
          </nav>
        )}

        {/* Compare picker */}
        {siblings.length > 1 && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="outline" size="xs" className="gap-1.5">
                <Columns2 className="size-3.5" aria-hidden="true" />
                Compare
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-52">
              <DropdownMenuLabel>Compare against</DropdownMenuLabel>
              <DropdownMenuSeparator />
              {siblings
                .map((r, i) => ({ r, i }))
                .filter(({ r }) => r.ep_id !== ep)
                .map(({ r, i }) => (
                  <DropdownMenuItem
                    key={r.ep_id}
                    onSelect={() => patchSearch({ compare: r.ep_id })}
                  >
                    <span className={`size-2 rounded-full ${statusDotClass(r.status)}`} aria-hidden="true" />
                    <span className="font-mono text-xs tabular-nums">{rolloutLabel(r.ep_id, i)}</span>
                    <span className="ml-auto text-xs text-muted-foreground">{r.status}</span>
                  </DropdownMenuItem>
                ))}
            </DropdownMenuContent>
          </DropdownMenu>
        )}

        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant={inspectorOpen ? "secondary" : "ghost"}
              size="icon-sm"
              onClick={() => setInspectorOpen((o) => !o)}
              aria-label={inspectorOpen ? "Hide inspector pane" : "Show inspector pane"}
              aria-pressed={inspectorOpen}
            >
              <PanelRight />
            </Button>
          </TooltipTrigger>
          <TooltipContent>{inspectorOpen ? "Hide inspector" : "Show inspector"}</TooltipContent>
        </Tooltip>
      </PageHeader>

      {error ? (
        <div className="p-6">
          <p className="rounded-md border border-destructive/30 bg-destructive/10 p-4 text-sm text-destructive">
            {String(error.message)}
          </p>
        </div>
      ) : isPending || !family || !family.episodes[0] ? (
        <div className="flex flex-1 gap-4 p-5">
          <Skeleton className="h-full flex-1" />
          <Skeleton className="hidden h-full w-[38%] md:block" />
        </div>
      ) : (
        <WorkbenchBody
          key={ep}
          worldName={worldName}
          ep={ep}
          family={family}
          mode={mode}
          tab={tab}
          seatLens={seatLens}
          initialFindingId={search.verdict ?? null}
          inspectorOpen={inspectorOpen}
          onOpenInspector={() => setInspectorOpen(true)}
          onPatchSearch={patchSearch}
        />
      )}
    </div>
  )
}

function WorkbenchBody({
  worldName,
  ep,
  family,
  mode,
  tab,
  seatLens,
  initialFindingId,
  inspectorOpen,
  onOpenInspector,
  onPatchSearch,
}: {
  worldName: string
  ep: string
  family: WorldFamily
  mode: WorldMode
  tab: WorldTab
  seatLens?: string
  initialFindingId: string | null
  inspectorOpen: boolean
  onOpenInspector: () => void
  onPatchSearch: (patch: Partial<WorldSearch> & { judges?: string }) => void
}) {
  const episode = family.episodes[0]
  const seats = useMemo(() => Object.keys(episode.actors), [episode.actors])
  const turnIndices = useMemo(
    () =>
      [...new Set(episode.turns.map((t) => t.turn_idx).filter((n): n is number => n !== null))].sort(
        (a, b) => a - b,
      ),
    [episode.turns],
  )
  const hasAnyThinking = useMemo(
    () => episode.turns.some((t) => t.calls.some((c) => Boolean(c.reasoning))),
    [episode.turns],
  )

  const [activeTurn, setActiveTurn] = useState<number | null>(null)
  const [selectedFile, setSelectedFile] = useState<string | null>(null)
  const [selectedCallIdx, setSelectedCallIdx] = useState<number | null>(null)
  const [highlightedFindingId, setHighlightedFindingId] = useState<string | null>(initialFindingId)
  const [thinkingExpanded, setThinkingExpanded] = useState(false)
  const [thinkingVersion, setThinkingVersion] = useState(0)

  const handleSelectFile = (path: string) => {
    setSelectedFile(path)
    onOpenInspector()
    if (tab !== "files") onPatchSearch({ tab: "files" })
  }

  const handleInspectCall = (callIdx: number) => {
    setSelectedCallIdx(callIdx)
    onOpenInspector()
    if (tab !== "call") onPatchSearch({ tab: "call" })
  }

  const handleSelectFinding = (findingId: string) => {
    setHighlightedFindingId(findingId)
    onOpenInspector()
    onPatchSearch({ tab: "judging", verdict: findingId })
  }

  const handleJumpToTurn = (turnIdx: number) => {
    setActiveTurn(turnIdx)
    const el = document.getElementById(`turn-${turnIdx}`)
    el?.scrollIntoView({ behavior: "smooth", block: "start" })
  }

  const toggleAllThinking = () => {
    setThinkingExpanded((prev) => !prev)
    setThinkingVersion((v) => v + 1)
  }

  const findingsCount = episode.judgments?.length ?? 0
  const changedCount = Object.keys(family.workspace?.final_files ?? {}).length
  const totalCalls = episode.turns.reduce((a, t) => a + t.calls.length, 0)

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Slim fixed-height secondary toolbar */}
      <div className="flex shrink-0 flex-wrap items-center gap-2 border-b bg-background px-4 py-1.5">
        <Tooltip>
          <TooltipTrigger asChild>
            <div>
              <ToggleGroup
                type="single"
                variant="outline"
                size="sm"
                spacing={0}
                value={mode}
                onValueChange={(v) => v && onPatchSearch({ mode: v as WorldMode })}
                aria-label="Trajectory display mode"
              >
                <ToggleGroupItem value="inspect" className="h-7 gap-1.5 px-2.5 text-xs">
                  <Microscope className="size-3.5" aria-hidden="true" />
                  Inspect
                </ToggleGroupItem>
                <ToggleGroupItem value="read" className="h-7 gap-1.5 px-2.5 text-xs">
                  <BookOpen className="size-3.5" aria-hidden="true" />
                  Read
                </ToggleGroupItem>
              </ToggleGroup>
            </div>
          </TooltipTrigger>
          <TooltipContent>
            Switch mode <Kbd>i</Kbd>
          </TooltipContent>
        </Tooltip>

        {/* Seat Perspective Lens */}
        <div className="flex items-center gap-1.5">
          <Eye className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <Select
            value={seatLens ?? "__all__"}
            onValueChange={(v) => onPatchSearch({ seat: v === "__all__" ? undefined : v })}
          >
            <SelectTrigger size="sm" className="h-7 w-40 text-xs" aria-label="Seat perspective lens">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="__all__" className="text-xs">
                All seats
              </SelectItem>
              {seats.map((seat) => (
                <SelectItem key={seat} value={seat} className="text-xs">
                  {seatName(seat, episode.actor_names)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {mode === "inspect" && hasAnyThinking && (
          <Button variant="outline" size="xs" className="h-7 gap-1.5 text-xs" onClick={toggleAllThinking}>
            <Brain className="size-3.5" aria-hidden="true" />
            {thinkingExpanded ? "Collapse all thinking" : "Expand all thinking"}
          </Button>
        )}

        <span className="ml-auto hidden font-mono text-[11px] text-muted-foreground sm:inline">
          {ep}
        </span>
      </div>

      {/* Resizable split panes */}
      <div className="min-h-0 flex-1 overflow-hidden">
        <ResizablePanelGroup key={inspectorOpen ? "split" : "single"} orientation="horizontal">
          <ResizablePanel id="trajectory" defaultSize={inspectorOpen ? "58%" : "100%"} minSize="32%">
            <div className="h-full overflow-y-auto">
              <TrajectoryTimeline
                family={family}
                episode={episode}
                mode={mode}
                seatLens={seatLens}
                activeTurn={activeTurn}
                thinkingExpanded={thinkingExpanded}
                thinkingVersion={thinkingVersion}
                onSelectTurn={setActiveTurn}
                onSelectFile={handleSelectFile}
                onInspectCall={handleInspectCall}
                onSelectFinding={handleSelectFinding}
              />
            </div>
          </ResizablePanel>

          {inspectorOpen && (
            <>
              <ResizableHandle withHandle />
              <ResizablePanel id="inspector" defaultSize="42%" minSize="26%">
                <Tabs
                  value={tab}
                  onValueChange={(v) => onPatchSearch({ tab: v as WorldTab })}
                  className="flex h-full flex-col gap-0 overflow-hidden"
                >
                  <div className="shrink-0 border-b bg-muted/20 px-2 pt-1">
                    <TabsList variant="line" className="h-9 w-full justify-start gap-1">
                      <TabsTrigger value="files" className="flex-none gap-1.5 px-2.5 text-xs">
                        <FileCode2 className="size-3.5" aria-hidden="true" />
                        Files
                        <Badge variant="secondary" className="h-4 px-1 font-mono text-[10px] tabular-nums">
                          {changedCount}
                        </Badge>
                      </TabsTrigger>
                      <TabsTrigger value="judging" className="flex-none gap-1.5 px-2.5 text-xs">
                        <Scale className="size-3.5" aria-hidden="true" />
                        Judging
                        <Badge variant="secondary" className="h-4 px-1 font-mono text-[10px] tabular-nums">
                          {findingsCount}
                        </Badge>
                      </TabsTrigger>
                      <TabsTrigger value="call" className="flex-none gap-1.5 px-2.5 text-xs">
                        <Terminal className="size-3.5" aria-hidden="true" />
                        Raw Call
                        <Badge variant="secondary" className="h-4 px-1 font-mono text-[10px] tabular-nums">
                          {totalCalls}
                        </Badge>
                      </TabsTrigger>
                    </TabsList>
                  </div>

                  <TabsContent value="files" className="min-h-0 flex-1 overflow-hidden">
                    <InspectorFiles
                      workspace={family.workspace}
                      turnIndices={turnIndices}
                      activeTurn={activeTurn}
                      selectedPath={selectedFile}
                      onSelectPath={setSelectedFile}
                      seatLens={seatLens}
                      actorNames={episode.actor_names}
                    />
                  </TabsContent>

                  <TabsContent value="judging" className="min-h-0 flex-1 overflow-y-auto">
                    <InspectorJudging
                      worldName={worldName}
                      epId={ep}
                      family={family}
                      episode={episode}
                      profiles={family.profiles}
                      onSelectProfile={(p) => onPatchSearch({ judges: p })}
                      highlightedFindingId={highlightedFindingId}
                      onJumpToTurn={handleJumpToTurn}
                      onSelectFile={handleSelectFile}
                    />
                  </TabsContent>

                  <TabsContent value="call" className="min-h-0 flex-1 overflow-hidden">
                    <InspectorCall
                      worldName={worldName}
                      epId={ep}
                      episode={episode}
                      selectedCallIdx={selectedCallIdx}
                      onSelectCallIdx={setSelectedCallIdx}
                    />
                  </TabsContent>
                </Tabs>
              </ResizablePanel>
            </>
          )}
        </ResizablePanelGroup>
      </div>
    </div>
  )
}
