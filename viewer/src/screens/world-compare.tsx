import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  ArrowLeft,
  ArrowLeftRight,
  Brain,
  ChevronRight,
  Eye,
  FolderOpen,
  MessageSquare,
  Scale,
} from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Toggle } from "@/components/ui/toggle"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  rolloutQuery,
  type Episode,
  type World,
  type WorldFamily,
  type WorldRollout,
} from "@/lib/api"
import { fmt } from "@/lib/view"
import { DiffView } from "@/screens/world/diff-view"
import { MarkdownView } from "@/screens/world/markdown-view"
import { InspectorJudging, JudgeProfilePicker } from "@/screens/world/inspector-judging"
import { TaskTypePill } from "@/screens/world/task-type-pill"
import { TrajectoryTimeline } from "@/screens/world/timeline"
import {
  actorName,
  basename,
  computeUnifiedDiff,
  metricLabel,
  rolloutLabel,
  situationHeadline,
  statusBadgeClass,
  statusDotClass,
  statusLabel,
  taskTitle,
} from "@/screens/world/utils"
import { WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const

type FileMode = "read" | "diff"

type RolloutStats = { turns: number; changed: number; judgeErr: number }

function compactRolloutChip(ep: Episode, family: WorldFamily): RolloutStats {
  const ws = family.workspace
  const changed = ws
    ? Object.keys(ws.final_files).filter((p) => ws.initial_files[p] !== ws.final_files[p]).length
    : 0
  const judgeErr = Object.values(family.rubric_scores ?? {}).filter((s) => s.error).length
  const turns = ep.turns.filter((t) => t.turn_idx !== null).length
  return { turns, changed, judgeErr }
}

function CompareScoreDiffBar({
  famA,
  famB,
  actorNames,
  activeRubric,
  onSelectRubric,
}: {
  famA: WorldFamily
  famB: WorldFamily
  actorNames: Record<string, string>
  activeRubric: string | null
  onSelectRubric: (rubric: string) => void
}) {
  const rows = useMemo(() => {
    const rubrics = [
      ...new Set([
        ...Object.keys(famA.rubric_scores ?? {}),
        ...Object.keys(famB.rubric_scores ?? {}),
      ]),
    ]
    const out: {
      key: string
      rubric: string
      label: string
      aVal: number | null
      bVal: number | null
      aErr: boolean
      bErr: boolean
    }[] = []
    for (const rubric of rubrics) {
      const scA = famA.rubric_scores?.[rubric]
      const scB = famB.rubric_scores?.[rubric]
      const metrics = [
        ...new Set([
          ...Object.keys(scA?.metrics ?? {}),
          ...Object.keys(scB?.metrics ?? {}),
        ]),
      ]
      if (metrics.length === 0) continue
      for (const metric of metrics) {
        out.push({
          key: `${rubric}:${metric}`,
          rubric,
          label: metricLabel(metric, actorNames),
          aVal: scA?.metrics?.[metric] ?? null,
          bVal: scB?.metrics?.[metric] ?? null,
          aErr: Boolean(scA?.error),
          bErr: Boolean(scB?.error),
        })
      }
    }
    return out
  }, [famA.rubric_scores, famB.rubric_scores, actorNames])

  if (rows.length === 0) return null

  return (
    <div className="flex flex-wrap items-center gap-2 border-b bg-muted/20 px-4 py-2 text-xs">
      <span className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
        Score diff (A → B)
      </span>
      {rows.map((row) => {
        const aTxt = row.aErr ? "err" : row.aVal !== null ? fmt(row.aVal, 2) : "–"
        const bTxt = row.bErr ? "err" : row.bVal !== null ? fmt(row.bVal, 2) : "–"
        const delta = row.aVal !== null && row.bVal !== null ? row.bVal - row.aVal : null
        const deltaEl =
          delta === null ? null : Math.abs(delta) < 0.005 ? (
            <span className="font-mono text-[11px] text-muted-foreground">=</span>
          ) : delta > 0 ? (
            <span className="font-mono text-[11px] font-semibold text-emerald-700 dark:text-emerald-400">
              +{fmt(delta, 2)}
            </span>
          ) : (
            <span className="font-mono text-[11px] font-semibold text-rose-700 dark:text-rose-400">
              {fmt(delta, 2)}
            </span>
          )
        return (
          <button
            key={row.key}
            type="button"
            onClick={() => onSelectRubric(row.rubric)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 tabular-nums transition-colors hover:bg-muted ${
              activeRubric === row.rubric ? "border-foreground/50 bg-muted" : "bg-background"
            }`}
          >
            <span className="font-medium text-foreground">{row.label}</span>
            <span className="font-mono text-[11px] text-muted-foreground">
              {aTxt} → {bTxt}
            </span>
            {deltaEl}
          </button>
        )
      })}
    </div>
  )
}

function CompareColumnHeader({
  side,
  label,
  status,
  stats,
  fileName,
  fileStatus,
}: {
  side: string
  label: string
  status: string
  stats: RolloutStats
  fileName?: string
  fileStatus?: "new" | "modified" | "unchanged"
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-muted/15 px-4 py-1.5 text-xs">
      <div className="flex min-w-0 items-center gap-1.5 font-mono font-semibold">
        <span className="truncate">
          {side} · {label}
          {fileName ? ` · ${fileName}` : ""}
        </span>
        {fileStatus && (
          <span
            className={`font-sans text-[11px] font-normal ${
              fileStatus === "new"
                ? "text-emerald-700 dark:text-emerald-400"
                : fileStatus === "modified"
                  ? "text-amber-700 dark:text-amber-400"
                  : "text-muted-foreground"
            }`}
          >
            {fileStatus}
          </span>
        )}
      </div>
      <div className="flex shrink-0 items-center gap-1.5 text-[11px] text-muted-foreground tabular-nums">
        <Badge variant="outline" className={`h-4.5 px-1.5 font-sans text-[10px] font-normal ${statusBadgeClass(status)}`}>
          {statusLabel(status)}
        </Badge>
        <span>
          {stats.turns} {stats.turns === 1 ? "turn" : "turns"}
        </span>
        <span aria-hidden="true">·</span>
        <span>
          {stats.changed} {stats.changed === 1 ? "file" : "files"}
        </span>
        {stats.judgeErr > 0 && (
          <>
            <span aria-hidden="true">·</span>
            <span className="text-destructive">
              {stats.judgeErr} {stats.judgeErr === 1 ? "judge failure" : "judge failures"}
            </span>
          </>
        )}
      </div>
    </div>
  )
}

export function WorldCompare({
  worldName,
  world,
  epA,
  epB,
  judges,
}: {
  worldName: string
  world?: World
  epA: string
  epB: string
  judges?: string
}) {
  const navigate = useNavigate({ from: FROM })
  const qA = useQuery(rolloutQuery(worldName, epA, judges))
  const qB = useQuery(rolloutQuery(worldName, epB, judges))

  const { situation, siblings } = useMemo(() => {
    const sit = world?.situations.find((s) =>
      s.groups.some((g) => g.rollouts.some((r) => r.ep_id === epA || r.ep_id === epB)),
    )
    const list: WorldRollout[] = sit ? sit.groups.flatMap((g) => g.rollouts) : []
    return { situation: sit, siblings: list }
  }, [world, epA, epB])

  const roleplaySituation = (situation?.kind ?? qA.data?.kind) === "roleplay"
  const defaultTab: "kb" | "conversation" | "judging" =
    roleplaySituation ? "conversation" : "kb"
  const [userTab, setUserTab] = useState<"kb" | "conversation" | "judging" | null>(null)
  const tab = userTab ?? defaultTab
  const [userFileMode, setUserFileMode] = useState<FileMode | null>(null)
  const [selectedPath, setSelectedPath] = useState<string | null>(null)
  const [showThinking, setShowThinking] = useState(false)
  const [actorLens, setActorLens] = useState<string | undefined>(undefined)
  const [highlightedRubric, setHighlightedRubric] = useState<string | null>(null)

  const idxA = siblings.findIndex((r) => r.ep_id === epA)
  const idxB = siblings.findIndex((r) => r.ep_id === epB)
  const labelA = rolloutLabel(epA, idxA >= 0 ? idxA : undefined)
  const labelB = rolloutLabel(epB, idxB >= 0 ? idxB : undefined)
  const title = situation
    ? situationHeadline(situation).shortTitle
    : taskTitle(qA.data?.task_id ?? "Compare", qA.data?.title)

  const setPair = (nextA: string, nextB: string) => {
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges, state: prev.state, ep: nextA, compare: nextB }),
    })
  }

  const famA = qA.data
  const famB = qB.data
  const episodeA = famA?.episodes[0]
  const episodeB = famB?.episodes[0]

  const allPaths = useMemo(() => {
    if (!famA?.workspace || !famB?.workspace) return []
    const changed = new Set<string>()
    for (const ws of [famA.workspace, famB.workspace]) {
      for (const p of Object.keys(ws.final_files)) {
        if (ws.initial_files[p] !== ws.final_files[p]) changed.add(p)
      }
    }
    if (changed.size > 0) return [...changed].sort()
    return [...new Set([...Object.keys(famA.workspace.final_files), ...Object.keys(famB.workspace.final_files)])].sort()
  }, [famA, famB])

  const activePath = selectedPath && allPaths.includes(selectedPath) ? selectedPath : (allPaths[0] ?? null)
  // Default to readable prose when comparing new files or manuscript drafts; diff for edited notes/outlines.
  const defaultFileMode: FileMode =
    activePath &&
    (activePath.startsWith("manuscript/") ||
      (!famA?.workspace?.initial_files[activePath] && !famB?.workspace?.initial_files[activePath]))
      ? "read"
      : "diff"
  const fileMode = userFileMode ?? defaultFileMode

  const statsA = episodeA && famA ? compactRolloutChip(episodeA, famA) : null
  const statsB = episodeB && famB ? compactRolloutChip(episodeB, famB) : null

  const allActors = useMemo(() => {
    const seen = new Set<string>()
    for (const ep of [episodeA, episodeB]) {
      if (!ep) continue
      for (const a of Object.keys(ep.actors)) seen.add(a)
    }
    return [...seen]
  }, [episodeA, episodeB])

  const mergedActorNames = useMemo(
    () => ({ ...(episodeB?.actor_names ?? {}), ...(episodeA?.actor_names ?? {}) }),
    [episodeA?.actor_names, episodeB?.actor_names],
  )

  const showActorLens = roleplaySituation && allActors.length > 1
  const activeActorLens = actorLens && allActors.includes(actorLens) ? actorLens : undefined

  return (
    <div className="flex h-full min-w-0 flex-col overflow-hidden bg-background">
      <WorldTopBar
        left={
          <>
            <Link
              to={FROM}
              params={{ world: worldName }}
              search={(prev) => ({ judges: prev.judges, state: situation?.parent_ep ?? prev.state })}
              className="shrink-0 text-xs font-semibold text-foreground hover:underline"
            >
              {worldName}
            </Link>
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
            {situation && <TaskTypePill situation={situation} />}
            <span className="truncate text-xs font-medium text-foreground">{title}</span>
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
            <span className="shrink-0 text-xs text-muted-foreground">Compare</span>

            <div className="ml-2 flex items-center gap-1">
              <Select value={epA} onValueChange={(next) => setPair(next, epB)}>
                <SelectTrigger size="sm" className="h-7 w-auto min-w-44 font-mono text-xs" aria-label="Left rollout A">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {siblings.map((r, i) => (
                    <SelectItem key={r.ep_id} value={r.ep_id} className="font-mono text-xs">
                      <span className="flex items-center gap-1.5">
                        <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} />
                        <span>A: {rolloutLabel(r.ep_id, i)}</span>
                        <span className="text-muted-foreground">{statusLabel(r.status)}</span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>

              <Button
                variant="ghost"
                size="icon-xs"
                className="size-7"
                onClick={() => setPair(epB, epA)}
                aria-label="Swap rollouts A and B"
              >
                <ArrowLeftRight className="size-3.5" />
              </Button>

              <Select value={epB} onValueChange={(next) => setPair(epA, next)}>
                <SelectTrigger size="sm" className="h-7 w-auto min-w-44 font-mono text-xs" aria-label="Right rollout B">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {siblings.map((r, i) => (
                    <SelectItem key={r.ep_id} value={r.ep_id} className="font-mono text-xs">
                      <span className="flex items-center gap-1.5">
                        <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} />
                        <span>B: {rolloutLabel(r.ep_id, i)}</span>
                        <span className="text-muted-foreground">{statusLabel(r.status)}</span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </>
        }
        right={
          <Button variant="outline" size="xs" className="h-7 gap-1 px-2 text-xs" asChild>
            <Link
              to={FROM}
              params={{ world: worldName }}
              search={(prev) => ({ judges: prev.judges, state: prev.state, ep: epA })}
            >
              <ArrowLeft className="size-3" />
              Back to {labelA}
            </Link>
          </Button>
        }
      />

      {qA.error || qB.error ? (
        <div className="p-6 text-sm text-destructive">
          {String((qA.error ?? qB.error)?.message)}
        </div>
      ) : qA.isPending || qB.isPending || !famA || !famB || !episodeA || !episodeB ? (
        <div className="grid flex-1 grid-cols-2 gap-4 p-5">
          <Skeleton className="h-full" />
          <Skeleton className="h-full" />
        </div>
      ) : (
        <Tabs
          value={tab}
          onValueChange={(v) => setUserTab(v as "kb" | "conversation" | "judging")}
          className="flex min-h-0 flex-1 flex-col gap-0"
        >
          {/* Compact 1-line mode bar */}
          <div className="flex flex-wrap items-center gap-3 border-b bg-muted/20 px-4 py-1.5">
            <TabsList variant="line" className="h-7 gap-1 border-0 p-0">
              <TabsTrigger value="kb" className="h-7 gap-1.5 px-2.5 text-xs">
                <FolderOpen className="size-3.5" aria-hidden="true" />
                Final KB
              </TabsTrigger>
              <TabsTrigger value="conversation" className="h-7 gap-1.5 px-2.5 text-xs">
                <MessageSquare className="size-3.5" aria-hidden="true" />
                Conversation
              </TabsTrigger>
              <TabsTrigger value="judging" className="h-7 gap-1.5 px-2.5 text-xs">
                <Scale className="size-3.5" aria-hidden="true" />
                Judging
              </TabsTrigger>
            </TabsList>

            <div className="ml-auto flex items-center gap-2">
              {tab === "kb" && allPaths.length > 0 && (
                <>
                  <Select value={activePath ?? ""} onValueChange={setSelectedPath}>
                    <SelectTrigger size="sm" className="h-7 w-48 font-mono text-xs" aria-label="Compare file">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent align="end">
                      {allPaths.map((p) => (
                        <SelectItem key={p} value={p} className="font-mono text-xs">
                          {p}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  <ToggleGroup
                    type="single"
                    variant="outline"
                    size="sm"
                    spacing={0}
                    value={fileMode}
                    onValueChange={(v) => v && setUserFileMode(v as FileMode)}
                    aria-label="Compare file view"
                  >
                    <ToggleGroupItem value="diff" className="h-7 px-2 text-xs">
                      Diff vs start
                    </ToggleGroupItem>
                    <ToggleGroupItem value="read" className="h-7 px-2 text-xs">
                      Read
                    </ToggleGroupItem>
                  </ToggleGroup>
                </>
              )}
              {tab === "conversation" && (
                <>
                  {showActorLens && (
                    <div className="flex items-center gap-1">
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span className="inline-flex cursor-help items-center p-0.5 text-muted-foreground">
                            <Eye className="size-3.5" aria-hidden="true" />
                          </span>
                        </TooltipTrigger>
                        <TooltipContent side="top">
                          Filter both transcripts to what this actor could perceive.
                        </TooltipContent>
                      </Tooltip>
                      <Select
                        value={activeActorLens ?? "__all__"}
                        onValueChange={(v) => setActorLens(v === "__all__" ? undefined : v)}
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
                              {actorName(a, mergedActorNames)}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  )}
                  <Toggle
                    variant="outline"
                    size="sm"
                    className="h-7 gap-1 px-2 text-xs"
                    pressed={showThinking}
                    onPressedChange={setShowThinking}
                    aria-label="Show thinking inline"
                  >
                    <Brain className="size-3.5" aria-hidden="true" />
                    Thinking
                  </Toggle>
                </>
              )}
            </div>
          </div>

          {/* 2-column comparison body */}
          <TabsContent value="kb" className="mt-0 min-h-0 flex-1 overflow-hidden">
            {!activePath || !famA.workspace || !famB.workspace ? (
              <div className="p-6 text-xs text-muted-foreground">No workspace files to compare.</div>
            ) : (
              <div className="grid h-full grid-cols-1 divide-y overflow-hidden lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                {[
                  { side: "A", label: labelA, ws: famA.workspace, ep: episodeA, stats: statsA! },
                  { side: "B", label: labelB, ws: famB.workspace, ep: episodeB, stats: statsB! },
                ].map(({ side, label, ws, ep, stats }) => {
                  const isNew = !(activePath in ws.initial_files)
                  const init = ws.initial_files[activePath] ?? ""
                  const final = ws.final_files[activePath] ?? ""
                  const changed = isNew || init !== final
                  const fileStatus = isNew ? "new" : changed ? "modified" : "unchanged"
                  return (
                    <div key={side} className="flex min-h-0 flex-col overflow-hidden">
                      <CompareColumnHeader
                        side={side}
                        label={label}
                        status={ep.status}
                        stats={stats}
                        fileName={basename(activePath)}
                        fileStatus={fileStatus}
                      />
                      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3.5">
                        {fileMode === "diff" && changed ? (
                          <DiffView lines={computeUnifiedDiff(init, final, 3)} />
                        ) : (
                          <MarkdownView content={final} path={activePath} />
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </TabsContent>

          {(["conversation", "judging"] as const).map((pane) => {
            const compareProfiles = famA.profiles ?? world?.profiles ?? []
            return (
            <TabsContent key={pane} value={pane} className="mt-0 flex min-h-0 flex-1 flex-col overflow-hidden">
              {pane === "judging" && compareProfiles.length > 1 && (
                <div className="border-b px-4 py-1.5">
                  <JudgeProfilePicker
                    profile={famA.profile}
                    profiles={compareProfiles}
                    onSelect={(p) =>
                      void navigate({ to: FROM, params: { world: worldName }, search: (prev) => ({ ...prev, judges: p }) })
                    }
                  />
                </div>
              )}
              {pane === "judging" && (
                <CompareScoreDiffBar
                  famA={famA}
                  famB={famB}
                  actorNames={{ ...episodeA.actor_names, ...episodeB.actor_names }}
                  activeRubric={highlightedRubric}
                  onSelectRubric={(r) => setHighlightedRubric(r)}
                />
              )}
              <div className="grid min-h-0 flex-1 grid-cols-1 divide-y overflow-hidden lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                {[
                  { side: "A", label: labelA, id: epA, fam: famA, ep: episodeA, stats: statsA! },
                  { side: "B", label: labelB, id: epB, fam: famB, ep: episodeB, stats: statsB! },
                ].map(({ side, label, id, fam, ep, stats }) => (
                  <div key={side} className="flex min-h-0 flex-col overflow-hidden">
                    <CompareColumnHeader side={side} label={label} status={ep.status} stats={stats} />
                    <div className="min-h-0 flex-1 overflow-y-auto">
                      {pane === "conversation" ? (
                        <TrajectoryTimeline
                          family={fam}
                          episode={ep}
                          actorLens={activeActorLens}
                          showThinking={showThinking}
                          compact
                        />
                      ) : (
                        <InspectorJudging
                          worldName={worldName}
                          epId={id}
                          family={fam}
                          episode={ep}
                          highlightedFindingId={null}
                          highlightedRubric={highlightedRubric}
                          onJumpToTurn={() => setUserTab("conversation")}
                          onSelectFile={(path) => {
                            setSelectedPath(path)
                            setUserTab("kb")
                          }}
                        />
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </TabsContent>
            )
          })}
        </Tabs>
      )}
    </div>
  )
}
