import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  AlertCircle,
  ArrowLeft,
  ArrowLeftRight,
  Brain,
  ChevronRight,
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
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import {
  rolloutQuery,
  type Episode,
  type World,
  type WorldFamily,
  type WorldRollout,
} from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import { DiffView } from "@/screens/world/diff-view"
import { MarkdownView } from "@/screens/world/markdown-view"
import { TaskTypePill } from "@/screens/world/task-type-pill"
import { TrajectoryTimeline } from "@/screens/world/timeline"
import {
  actorName,
  basename,
  computeUnifiedDiff,
  findingActor,
  findingResultText,
  findingScoreBadgeClass,
  isRoleplay,
  metricLabel,
  metricValueClass,
  rolloutLabel,
  shortErrorBadge,
  situationHeadline,
  statusBadgeClass,
  statusDotClass,
  statusLabel,
  taskTitle,
} from "@/screens/world/utils"
import { WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/world/$world" as const

type FileMode = "read" | "diff"

function compactRolloutChip(ep: Episode, family: WorldFamily) {
  const ws = family.workspace
  const changed = ws
    ? Object.keys(ws.final_files).filter((p) => ws.initial_files[p] !== ws.final_files[p]).length
    : 0
  const judgeErr = Object.values(family.rubric_scores ?? {}).filter((s) => s.error).length
  const turns = ep.turns.filter((t) => t.turn_idx !== null).length
  return { turns, changed, judgeErr }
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

  const defaultTab: "kb" | "conversation" | "judging" =
    situation && isRoleplay(situation) ? "conversation" : "kb"
  const [userTab, setUserTab] = useState<"kb" | "conversation" | "judging" | null>(null)
  const tab = userTab ?? defaultTab
  const [userFileMode, setUserFileMode] = useState<FileMode | null>(null)
  const [selectedPath, setSelectedPath] = useState<string | null>(null)
  const [showThinking, setShowThinking] = useState(false)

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

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-background">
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
          {/* Compact 1-line summary + mode bar */}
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

            <div className="flex flex-wrap items-center gap-2 text-xs tabular-nums">
              <Badge variant="outline" className={`h-5 font-mono text-[11px] ${statusBadgeClass(episodeA.status)}`}>
                A {labelA}: {statusLabel(episodeA.status)} · {statsA?.turns} {statsA?.turns === 1 ? "turn" : "turns"} · {statsA?.changed} edited
                {statsA && statsA.judgeErr > 0
                  ? ` · ${statsA.judgeErr} ${statsA.judgeErr === 1 ? "judge error" : "judge errors"}`
                  : ""}
              </Badge>
              <span className="text-muted-foreground">vs</span>
              <Badge variant="outline" className={`h-5 font-mono text-[11px] ${statusBadgeClass(episodeB.status)}`}>
                B {labelB}: {statusLabel(episodeB.status)} · {statsB?.turns} {statsB?.turns === 1 ? "turn" : "turns"} · {statsB?.changed} edited
                {statsB && statsB.judgeErr > 0
                  ? ` · ${statsB.judgeErr} ${statsB.judgeErr === 1 ? "judge error" : "judge errors"}`
                  : ""}
              </Badge>
            </div>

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
                <Button
                  variant={showThinking ? "secondary" : "outline"}
                  size="xs"
                  className="h-7 gap-1 px-2 text-xs"
                  onClick={() => setShowThinking((v) => !v)}
                >
                  <Brain className="size-3.5" aria-hidden="true" />
                  Thinking
                </Button>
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
                  { side: "A", label: labelA, ws: famA.workspace },
                  { side: "B", label: labelB, ws: famB.workspace },
                ].map(({ side, label, ws }) => {
                  const init = ws.initial_files[activePath] ?? ""
                  const final = ws.final_files[activePath] ?? ""
                  const changed = init !== final
                  return (
                    <div key={side} className="flex min-h-0 flex-col overflow-hidden">
                      <div className="flex items-center justify-between border-b bg-muted/15 px-4 py-1.5 text-xs">
                        <span className="font-mono font-semibold">
                          {side} · {label} · {basename(activePath)}
                        </span>
                        <span className="text-[11px] text-muted-foreground">
                          {changed ? "modified" : "unchanged"}
                        </span>
                      </div>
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

          <TabsContent value="conversation" className="mt-0 min-h-0 flex-1 overflow-hidden">
            <div className="grid h-full grid-cols-1 divide-y overflow-hidden lg:grid-cols-2 lg:divide-x lg:divide-y-0">
              <div className="flex min-h-0 flex-col overflow-hidden">
                <div className="border-b bg-muted/15 px-4 py-1.5 font-mono text-xs font-semibold">
                  A · {labelA}
                </div>
                <div className="min-h-0 flex-1 overflow-y-auto">
                  <TrajectoryTimeline family={famA} episode={episodeA} showThinking={showThinking} compact />
                </div>
              </div>
              <div className="flex min-h-0 flex-col overflow-hidden">
                <div className="border-b bg-muted/15 px-4 py-1.5 font-mono text-xs font-semibold">
                  B · {labelB}
                </div>
                <div className="min-h-0 flex-1 overflow-y-auto">
                  <TrajectoryTimeline family={famB} episode={episodeB} showThinking={showThinking} compact />
                </div>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="judging" className="mt-0 min-h-0 flex-1 overflow-hidden">
            <div className="grid h-full grid-cols-1 divide-y overflow-hidden lg:grid-cols-2 lg:divide-x lg:divide-y-0">
              {[
                { side: "A", label: labelA, fam: famA, ep: episodeA },
                { side: "B", label: labelB, fam: famB, ep: episodeB },
              ].map(({ side, label, fam, ep }) => (
                <div key={side} className="flex min-h-0 flex-col overflow-hidden">
                  <div className="border-b bg-muted/15 px-4 py-1.5 font-mono text-xs font-semibold">
                    {side} · {label}
                  </div>
                  <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-4 text-xs">
                    {Object.entries(fam.rubric_scores ?? {}).map(([rubric, sc]) => (
                      <div
                        key={rubric}
                        className={`rounded-md border p-2.5 ${
                          sc.error ? "border-destructive/35 bg-destructive/5" : "bg-card"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-semibold">{readable(rubric)}</span>
                          {sc.error && (
                            <Badge variant="destructive" className="h-4 px-1.5 font-mono text-[10px]">
                              {shortErrorBadge(sc.not_scored)}
                            </Badge>
                          )}
                        </div>
                        {sc.error ? (
                          <div className="mt-1.5 flex items-start gap-1.5 text-destructive">
                            <AlertCircle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                            <span className="line-clamp-3 font-mono text-[11px]">{sc.not_scored}</span>
                          </div>
                        ) : (
                          <dl className="mt-1.5 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-xs tabular-nums">
                            {Object.entries(sc.metrics ?? {}).map(([m, v]) => (
                              <div key={m} className="contents">
                                <dt className="truncate text-muted-foreground" title={m}>
                                  {metricLabel(m, ep.actor_names)}
                                </dt>
                                <dd className={`font-mono ${metricValueClass(v)}`}>{fmt(v, 2)}</dd>
                              </div>
                            ))}
                          </dl>
                        )}
                      </div>
                    ))}

                    {(ep.judgments ?? []).map((f) => (
                      <div key={f.id} className="space-y-1 rounded-md border bg-card p-2.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium text-foreground">
                            {readable(f.criterion ?? f.metric)}
                            {findingActor(f) ? ` · ${actorName(findingActor(f)!, ep.actor_names)}` : ""}
                          </span>
                          <Badge
                            variant="outline"
                            className={`h-5 font-mono text-[11px] tabular-nums ${findingScoreBadgeClass(f)}`}
                          >
                            {findingResultText(f)}
                          </Badge>
                        </div>
                        {(f.turn_cites ?? []).map((c, i) => (
                          <p key={i} className="leading-relaxed text-muted-foreground">
                            <span className="mr-1 font-mono text-[10px] text-foreground">T{c.turn + 1}:</span>
                            {c.note}
                          </p>
                        ))}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </TabsContent>
        </Tabs>
      )}
    </div>
  )
}
