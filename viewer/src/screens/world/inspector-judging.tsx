import { useQuery } from "@tanstack/react-query"
import { AlertCircle, Check, ChevronDown, Copy, FileCode2, Scale } from "lucide-react"
import { useEffect, useMemo, useState } from "react"

import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { judgeRecordQuery, type Episode, type Judgment, type WorldFamily } from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import { MarkdownView } from "@/screens/world/markdown-view"
import {
  actorName,
  findingResultText,
  findingScoreBadgeClass,
  metricLabel,
  metricValueClass,
  type RolloutEvidence,
  unbackedQuotes,
  rolloutEvidence,
  rubricBody,
  rubricPath,
  shortErrorBadge,
} from "@/screens/world/utils"

export function JudgeProfilePicker({
  profile,
  profiles,
  onSelect,
}: {
  profile: string | null | undefined
  profiles: string[]
  onSelect: (profile: string) => void
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <Tooltip>
        <TooltipTrigger asChild>
          <div className="flex cursor-help items-center gap-1.5 text-xs font-medium text-muted-foreground">
            <Scale className="size-3.5" aria-hidden="true" />
            <span>Judge profile</span>
          </div>
        </TooltipTrigger>
        <TooltipContent>Named set of judge models and rubrics run over these rollouts.</TooltipContent>
      </Tooltip>
      {profiles.length > 1 ? (
        <Select value={profile || profiles[0]} onValueChange={onSelect}>
          <SelectTrigger size="sm" className="h-7 w-40 font-mono text-xs" aria-label="Judge profile">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {profiles.map((p) => (
              <SelectItem key={p} value={p} className="font-mono text-xs">
                {p}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      ) : (
        <span className="font-mono text-xs text-foreground">{profile || "unscored"}</span>
      )}
    </div>
  )
}

export function InspectorJudging({
  worldName,
  epId,
  family,
  episode,
  profiles,
  onSelectProfile,
  highlightedFindingId,
  highlightedRubric,
  onJumpToTurn,
  onSelectFile,
}: {
  worldName: string
  epId: string
  family: WorldFamily
  episode: Episode
  /** the judge-profile picker; left out where one picker drives several panes (Compare) */
  profiles?: string[]
  onSelectProfile?: (profile: string) => void
  highlightedFindingId: string | null
  highlightedRubric: string | null
  onJumpToTurn: (turnIdx: number) => void
  onSelectFile: (path: string) => void
}) {
  const findings = episode.judgments ?? []
  const evidence = useMemo(() => rolloutEvidence(episode, family), [episode, family])
  const rubricEntries = useMemo(() => Object.entries(family.rubric_scores ?? {}), [family.rubric_scores])
  const okRubricEntries = useMemo(() => rubricEntries.filter(([, sc]) => !sc.error), [rubricEntries])
  const errorGroups = useMemo(() => {
    const groups = new Map<string, { errorText: string; rubrics: string[] }>()
    for (const [rubric, sc] of rubricEntries) {
      if (!sc.error) continue
      const errorText = (sc.not_scored || "Scorer error").trim()
      const existing = groups.get(errorText)
      if (existing) existing.rubrics.push(rubric)
      else groups.set(errorText, { errorText, rubrics: [rubric] })
    }
    return [...groups.values()]
  }, [rubricEntries])

  useEffect(() => {
    if (!highlightedFindingId) return
    const el = document.getElementById(`finding-${highlightedFindingId}`)
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" })
  }, [highlightedFindingId])

  useEffect(() => {
    if (!highlightedRubric || highlightedFindingId) return
    document.getElementById(`rubric-${highlightedRubric}`)?.scrollIntoView({ behavior: "smooth", block: "start" })
  }, [highlightedRubric, highlightedFindingId])

  return (
    <div className="space-y-5 p-3">
      {profiles && onSelectProfile && (
        <JudgeProfilePicker profile={family.profile} profiles={profiles} onSelect={onSelectProfile} />
      )}

      {/* Rubric score cards */}
      <section className="space-y-2.5">
        <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">Rubrics</h3>
        {rubricEntries.length === 0 ? (
          <p className="rounded-md border border-dashed px-3 py-3 text-xs text-muted-foreground">
            {episode.score.not_scored || "No rubric scores recorded."}
          </p>
        ) : (
          <div className="space-y-2">
            {errorGroups.map((grp) => {
              const titles = grp.rubrics
                .map((r) => family.rubric_docs?.[r]?.title || readable(r))
                .join(", ")
              const code = shortErrorBadge(grp.errorText)
              const summary = code !== "Judge error" ? `Judge error (${code})` : "Judge error"
              const isHighlighted = Boolean(highlightedRubric && grp.rubrics.includes(highlightedRubric))
              const anchorId = isHighlighted ? `rubric-${highlightedRubric}` : `rubric-${grp.rubrics[0]}`
              return (
                <Collapsible
                  key={grp.rubrics.join(",")}
                  id={anchorId}
                  className={`group/jerr scroll-mt-3 rounded-md border border-destructive/40 bg-destructive/5 text-xs ${
                    isHighlighted ? "ring-1 ring-ring" : ""
                  }`}
                >
                  <CollapsibleTrigger className="flex w-full items-center gap-2 px-2.5 py-2 text-left">
                    <AlertCircle className="size-3.5 shrink-0 text-destructive" aria-hidden="true" />
                    <span className="min-w-0 truncate font-semibold text-foreground">{titles}</span>
                    <span className="shrink-0 text-destructive">· {summary}</span>
                    <span className="ml-auto inline-flex shrink-0 items-center gap-1 text-[11px] text-muted-foreground">
                      <span>Error</span>
                      <ChevronDown
                        className="size-3 -rotate-90 transition-transform group-data-[state=open]/jerr:rotate-0"
                        aria-hidden="true"
                      />
                    </span>
                  </CollapsibleTrigger>
                  <CollapsibleContent className="border-t border-destructive/20 px-2.5 py-2">
                    <pre className="max-h-48 overflow-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-destructive wrap-break-word">
                      {grp.errorText}
                    </pre>
                  </CollapsibleContent>
                </Collapsible>
              )
            })}
            {okRubricEntries.map(([rubric, sc]) => {
              const metricPairs = Object.entries(sc.metrics ?? {})
              const doc = family.rubric_docs?.[rubric]
              return (
                <div
                  key={rubric}
                  id={`rubric-${rubric}`}
                  className={`scroll-mt-3 rounded-md border bg-card p-2.5 text-xs ${
                    highlightedRubric === rubric ? "ring-1 ring-ring" : ""
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-foreground">{doc?.title || readable(rubric)}</span>
                    {sc.judges.length > 0 && (
                      <span className="truncate font-mono text-[11px] text-muted-foreground">
                        judged by{" "}
                        {sc.judges
                          .map((j) => {
                            const model = j.model || j.endpoint || j.use || ""
                            const ver = j.prompt_version ? `@${String(j.prompt_version).slice(0, 7)}` : ""
                            return `${model}${ver}`
                          })
                          .filter(Boolean)
                          .join(", ")}
                      </span>
                    )}
                  </div>

                  {metricPairs.length > 0 ? (
                    <dl className="mt-2 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-xs tabular-nums">
                      {metricPairs.map(([metric, val]) => (
                        <div key={metric} className="contents">
                          <dt className="truncate text-muted-foreground">{metricLabel(metric, episode.actor_names)}</dt>
                          <dd className={`font-mono ${metricValueClass(val)}`}>
                            {sc.points?.[metric] ? `${sc.points[metric].value}/${sc.points[metric].max}` : fmt(val, 2)}
                          </dd>
                        </div>
                      ))}
                    </dl>
                  ) : sc.not_scored ? (
                    <p className="mt-1.5 text-muted-foreground">{sc.not_scored}</p>
                  ) : (
                    <p className="mt-1.5 text-muted-foreground">No outcome metrics.</p>
                  )}

                  {doc && (
                    <Accordion type="single" collapsible className="mt-2 border-t">
                      <AccordionItem value="prompt">
                        <AccordionTrigger className="py-1.5 text-xs font-normal text-muted-foreground hover:text-foreground hover:no-underline">
                          Rubric prompt
                        </AccordionTrigger>
                        <AccordionContent className="space-y-2 pb-1">
                          <Badge variant="outline" className="h-4.5 px-1.5 font-mono text-[10px] font-normal">
                            {rubricPath(rubric, doc)}
                          </Badge>
                          <MarkdownView content={rubricBody(doc.markdown)} variant="note" />
                        </AccordionContent>
                      </AccordionItem>
                    </Accordion>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </section>

      {/* Findings list */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
            Findings
          </h3>
          <span className="font-mono text-xs text-muted-foreground tabular-nums">{findings.length}</span>
        </div>
        {findings.length === 0 ? (
          <p className="rounded-md border border-dashed px-3 py-3 text-xs text-muted-foreground">
            No findings recorded under this profile.
          </p>
        ) : (
          <ul className="space-y-2">
            {findings.map((finding) => (
              <FindingCard
                key={finding.id}
                finding={finding}
                evidence={evidence}
                multiCriteria={new Set(findings.filter((f) => f.rubric === finding.rubric).map((f) => f.criterion)).size > 1}
                highlighted={highlightedFindingId === finding.id}
                actorNames={episode.actor_names}
                onJumpToTurn={onJumpToTurn}
                onSelectFile={onSelectFile}
              />
            ))}
          </ul>
        )}
      </section>

      {/* What the judge saw */}
      <JudgeInputInspector
        worldName={worldName}
        epId={epId}
        family={family}
        episode={episode}
      />
    </div>
  )
}

function FindingCard({
  finding,
  evidence,
  multiCriteria,
  highlighted,
  actorNames,
  onJumpToTurn,
  onSelectFile,
}: {
  finding: Judgment
  evidence: RolloutEvidence
  /** its rubric scores more than one criterion, so the criterion alone doesn't say which rubric */
  multiCriteria: boolean
  highlighted: boolean
  actorNames: Record<string, string>
  onJumpToTurn: (turnIdx: number) => void
  onSelectFile: (path: string) => void
}) {
  const scope =
    finding.covers && typeof finding.covers === "object" && "turn" in finding.covers
      ? `Turn ${finding.covers.turn + 1}`
      : "Whole task"
  const turnCites = finding.turn_cites ?? []
  const fileRefs = (finding.evidence_refs ?? []).filter((r) => typeof r.path === "string" && r.path)
  const actor = finding.actor

  return (
    <li
      id={`finding-${finding.id}`}
      className={`rounded-md border p-2.5 text-xs transition-colors ${
        highlighted ? "border-foreground/50 bg-muted/50 ring-1 ring-ring" : "bg-card"
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-1.5">
            {finding.rubric && multiCriteria && (
              <span className="text-[11px] text-muted-foreground">{readable(finding.rubric)}</span>
            )}
            <span className="font-medium text-foreground">
              {readable(finding.criterion ?? finding.metric)}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
            <Tooltip>
              <TooltipTrigger asChild>
                <span className="cursor-help">{scope}</span>
              </TooltipTrigger>
              <TooltipContent>
                {scope === "Whole task" ? "Scored once across the rollout." : "Scored on this turn alone."}
              </TooltipContent>
            </Tooltip>
            {actor && <span>· {actorName(actor, actorNames)}</span>}
            {finding.dimension && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="cursor-help">· from the {finding.dimension.replace(/_/g, " ")}</span>
                </TooltipTrigger>
                <TooltipContent>
                  {finding.dimension === "thinking"
                    ? "Graded on the model's hidden reasoning."
                    : "Graded on the model's visible dialogue or saved prose."}
                </TooltipContent>
              </Tooltip>
            )}
          </div>
        </div>

        <Badge
          variant="outline"
          className={`shrink-0 font-mono text-[11px] tabular-nums ${findingScoreBadgeClass(finding)}`}
        >
          {findingResultText(finding)}
        </Badge>
      </div>

      {/* Turn citations */}
      {turnCites.length > 0 && (
        <ul className="mt-2 space-y-1.5 border-t pt-2">
          {turnCites.map((cite, idx) => (
            <li key={idx} className="flex items-start gap-2">
              <button
                type="button"
                disabled={!evidence.turns.has(cite.turn)}
                onClick={() => onJumpToTurn(cite.turn)}
                className="mt-0.5 shrink-0 rounded border bg-muted/60 px-1.5 py-0.5 font-mono text-[10px] font-medium text-foreground hover:bg-muted tabular-nums disabled:pointer-events-none disabled:opacity-50"
              >
                Turn {cite.turn + 1}
              </button>
              <span className="min-w-0 flex-1 space-y-1 leading-relaxed text-foreground/85 wrap-break-word">
                <span className="block">{cite.note}</span>
                {!evidence.turns.has(cite.turn) && (
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <span className="block cursor-help text-amber-700 dark:text-amber-400">
                        This rollout has no turn {cite.turn + 1}
                      </span>
                    </TooltipTrigger>
                    <TooltipContent>
                      Automated check flagging a judge citation error, not a model error.
                    </TooltipContent>
                  </Tooltip>
                )}
                {unbackedQuotes(cite.note, evidence).map(({ quote, inThinking }) => (
                  <Tooltip key={quote}>
                    <TooltipTrigger asChild>
                      <span className="block cursor-help text-amber-700 dark:text-amber-400">
                        {inThinking ? "Only in the thinking, not the output" : "Not in this rollout"}: “{quote}”
                      </span>
                    </TooltipTrigger>
                    <TooltipContent>
                      Automated check flagging a judge citation error, not a model error.
                    </TooltipContent>
                  </Tooltip>
                ))}
              </span>
            </li>
          ))}
        </ul>
      )}

      {/* File evidence refs */}
      {fileRefs.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5 border-t pt-2">
          {fileRefs.map((ref, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => ref.path && onSelectFile(ref.path)}
              className="inline-flex items-center gap-1 rounded border bg-muted/40 px-1.5 py-0.5 font-mono text-[11px] text-foreground hover:bg-muted"
            >
              <FileCode2 className="size-3 text-muted-foreground" aria-hidden="true" />
              <span>{ref.path}</span>
              {ref.revision !== undefined && (
                <span className="text-muted-foreground">save {ref.revision}</span>
              )}
            </button>
          ))}
        </div>
      )}

      {/* Raw judge reply */}
      {finding.replies && finding.replies.length > 0 && (
        <Collapsible className="group/reply mt-2 border-t pt-1.5">
          <CollapsibleTrigger className="flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground">
            <ChevronDown
              className="size-3 -rotate-90 transition-transform group-data-[state=open]/reply:rotate-0"
              aria-hidden="true"
            />
            {finding.replies.length === 1 ? "Judge's full reply" : `Judge's full replies (${finding.replies.length})`}
          </CollapsibleTrigger>
          <CollapsibleContent className="mt-1.5 space-y-1.5">
            {finding.replies.map((reply, i) => (
              <pre
                key={i}
                className="max-h-60 overflow-auto rounded border bg-muted/40 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word"
              >
                {reply}
              </pre>
            ))}
          </CollapsibleContent>
        </Collapsible>
      )}
    </li>
  )
}

export function JudgeInputInspector({
  worldName,
  epId,
  family,
  episode,
}: {
  worldName: string
  epId: string
  family: WorldFamily
  episode: Episode
}) {
  const actors = useMemo(() => {
    const all = Object.keys(episode.actors)
    const nonScripted = all.filter((a) => episode.actors[a] !== "scripted")
    return nonScripted.length > 0 ? nonScripted : all
  }, [episode.actors])
  const modelActor = actors[0] ?? ""
  const turnIndices = useMemo(
    () =>
      [...new Set(episode.turns.map((t) => t.turn_idx).filter((n): n is number => n !== null))].sort(
        (a, b) => a - b,
      ),
    [episode.turns],
  )
  const rubrics = useMemo(
    () => [...new Set([...(family.rubrics ?? []), ...Object.keys(family.rubric_scores ?? {})])],
    [family.rubrics, family.rubric_scores],
  )

  const [actor, setActor] = useState(modelActor)
  const [scope, setScope] = useState("all")
  const [rubric, setRubric] = useState(rubrics[0] ?? "")
  const [requested, setRequested] = useState(false)
  const [copied, setCopied] = useState(false)

  const parsedTurn = scope === "all" ? undefined : Number(scope)

  const { data, isFetching, error, refetch } = useQuery({
    ...judgeRecordQuery(worldName, epId, actor, parsedTurn, rubric || undefined),
    enabled: requested && !!actor,
  })

  const tokenWarningClass =
    data && data.approx_tokens > 28_000
      ? "border-destructive/40 bg-destructive/10 text-destructive"
      : data && data.approx_tokens > 16_000
        ? "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-400"
        : "border-border bg-muted/50 text-foreground"

  const copyRecord = () => {
    if (!data) return
    void navigator.clipboard.writeText(data.record).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    })
  }

  return (
    <section className="space-y-2.5 border-t pt-4">
      <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
        What the judge saw
      </h3>
      <div className="grid grid-cols-2 gap-2">
        <Select value={actor} onValueChange={(v) => setActor(v)}>
          <SelectTrigger size="sm" className="h-7 w-full text-xs" aria-label="Judge record actor">
            <SelectValue placeholder="Actor" />
          </SelectTrigger>
          <SelectContent>
            {actors.map((a) => (
              <SelectItem key={a} value={a} className="text-xs">
                {actorName(a, episode.actor_names)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>

        <Select value={scope} onValueChange={(v) => setScope(v)}>
          <SelectTrigger size="sm" className="h-7 w-full text-xs" aria-label="Judge record scope">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all" className="text-xs">
              Whole task
            </SelectItem>
            {turnIndices.map((t) => (
              <SelectItem key={t} value={String(t)} className="text-xs">
                Turn {t + 1}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>

        {rubrics.length > 0 && (
          <Select value={rubric} onValueChange={(v) => setRubric(v)}>
            <SelectTrigger size="sm" className="col-span-2 h-7 w-full text-xs" aria-label="Rubric for judge input">
              <SelectValue placeholder="Rubric" />
            </SelectTrigger>
            <SelectContent>
              {rubrics.map((r) => (
                <SelectItem key={r} value={r} className="text-xs">
                  {readable(r)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        )}
      </div>

      <Button
        size="sm"
        variant="outline"
        className="w-full text-xs"
        disabled={!actor || isFetching}
        onClick={() => {
          if (requested) void refetch()
          else setRequested(true)
        }}
      >
        {isFetching ? "Loading…" : requested ? "Reload" : "Show judge input"}
      </Button>

      {error && (
        <p className="rounded border border-destructive/30 bg-destructive/10 p-2 text-xs text-destructive">
          {String(error.message)}
        </p>
      )}

      {isFetching && !data && <Skeleton className="h-32 w-full" />}

      {data && (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs tabular-nums">
            <div className="flex flex-wrap items-center gap-1.5">
              <Badge variant="outline" className={`font-mono text-[11px] ${tokenWarningClass}`}>
                ~{data.approx_tokens.toLocaleString("en")} tokens
              </Badge>
            </div>
            <Button variant="ghost" size="icon-xs" onClick={copyRecord} aria-label="Copy judge record">
              {copied ? <Check className="size-3 text-emerald-600" /> : <Copy className="size-3" />}
            </Button>
          </div>

          {data.prompt && (
            <Collapsible className="group/prompt rounded-md border">
              <CollapsibleTrigger className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left text-xs font-medium hover:bg-muted/50">
                <ChevronDown
                  className="size-3.5 -rotate-90 text-muted-foreground transition-transform group-data-[state=open]/prompt:rotate-0"
                  aria-hidden="true"
                />
                <span>Rubric prompt</span>
                <span className="ml-auto font-mono text-[11px] text-muted-foreground tabular-nums">
                  {data.prompt.length.toLocaleString("en")} chars
                </span>
              </CollapsibleTrigger>
              <CollapsibleContent className="border-t p-2.5">
                <pre className="max-h-72 overflow-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
                  {data.prompt}
                </pre>
              </CollapsibleContent>
            </Collapsible>
          )}

          <pre className="max-h-[28rem] overflow-auto rounded-md border bg-muted/30 p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
            {data.record}
          </pre>
        </div>
      )}
    </section>
  )
}
