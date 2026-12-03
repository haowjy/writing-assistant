import { useQuery } from "@tanstack/react-query"
import { AlertCircle, Check, ChevronDown, Copy, ExternalLink, FileCode2, Scale } from "lucide-react"
import { useEffect, useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  judgeRecordQuery,
  type Episode,
  type Judgment,
  type RawCallRecord,
  type RubricScore,
  type WorkspaceHistory,
  type WorldFamily,
} from "@/lib/api"
import { readable } from "@/lib/view"
import { MarkdownView } from "@/screens/world/markdown-view"
import {
  actorName,
  findingResultText,
  findingScoreBadgeClass,
  formatCharsCompact,
  formatTokens,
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
  if (profiles.length <= 1) return null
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
    </div>
  )
}

function humanNotScored(text: string | null | undefined, profile: string | null | undefined): string {
  if (!text) return profile ? `Not judged yet under '${profile}'.` : "Not judged yet."
  const trimmed = text.trim()
  if (/^no score row under the judge profile/i.test(trimmed)) {
    return profile ? `Not judged yet under '${profile}'.` : "Not judged yet."
  }
  return trimmed
}

function unscoredExplanation(reason: string): string {
  if (reason === "unverified_citation") {
    return "Not scored: its citations could not be checked against the rollout."
  }
  return `Not scored: ${readable(reason).toLowerCase()}.`
}

function formatFindingForFeedback({
  worldName,
  epId,
  rubricTitle,
  rubricFilePath,
  finding,
  actorNames,
}: {
  worldName: string
  epId: string
  rubricTitle: string
  rubricFilePath: string | null
  finding: Judgment
  actorNames: Record<string, string>
}): string {
  const lines: string[] = [
    `**World:** ${worldName} · **Rollout:** \`${epId}\``,
    `**Rubric:** ${rubricTitle}${rubricFilePath ? ` (\`${rubricFilePath}\`)` : ""}`,
    `**Finding:** ${readable(finding.criterion ?? finding.metric)}${finding.actor ? ` (${actorName(finding.actor, actorNames)})` : ""} — **${findingResultText(finding)}**`,
  ]
  if (finding.unscored) {
    lines.push(unscoredExplanation(finding.unscored))
  }
  if (finding.summary) {
    lines.push(`> ${finding.summary}`)
  }
  for (const cite of finding.turn_cites ?? []) {
    lines.push(`- Turn ${cite.turn + 1}: “${cite.quote}”${cite.note ? ` — ${cite.note}` : ""}`)
    if (!cite.turn_exists) lines.push(`  - Warning: rollout has no turn ${cite.turn + 1}`)
    for (const u of cite.unbacked) {
      lines.push(`  - Warning (${u.in_thinking ? "only in thinking" : "not in rollout"}): “${u.quote}”`)
    }
  }
  for (const ref of finding.evidence_refs ?? []) {
    lines.push(`- File: \`${ref.path}\` (save ${ref.revision})`)
  }
  return lines.join("\n")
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
  const findings = episode.judgments
  const rubricEntries = useMemo(() => Object.entries(family.rubric_scores ?? {}), [family.rubric_scores])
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

  const rubricSections = useMemo(() => {
    const order: string[] = []
    const byRubric = new Map<string, { score: RubricScore | null; findings: Judgment[] }>()
    const ensure = (key: string, score: RubricScore | null = null) => {
      let entry = byRubric.get(key)
      if (!entry) {
        entry = { score, findings: [] }
        byRubric.set(key, entry)
        order.push(key)
      } else if (score && !entry.score) {
        entry.score = score
      }
      return entry
    }
    for (const [rubric, sc] of rubricEntries) {
      if (sc.error) continue
      ensure(rubric, sc)
    }
    for (const f of findings) {
      ensure(f.rubric || "__other__").findings.push(f)
    }
    return order.map((rubric) => ({ rubric, ...byRubric.get(rubric)! }))
  }, [rubricEntries, findings])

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
    <div className="space-y-4 p-3">
      {profiles && onSelectProfile && (
        <JudgeProfilePicker profile={family.profile} profiles={profiles} onSelect={onSelectProfile} />
      )}

      {errorGroups.length > 0 && (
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
        </div>
      )}

      {rubricSections.length === 0 && errorGroups.length === 0 ? (
        <p className="rounded-md border border-dashed px-3 py-3 text-xs text-muted-foreground">
          {humanNotScored(episode.score.not_scored, family.profile)}
        </p>
      ) : (
        <div className="space-y-4">
          {rubricSections.map(({ rubric, score, findings: rubricFindings }) => {
            const doc = rubric !== "__other__" ? family.rubric_docs?.[rubric] : undefined
            const title = rubric === "__other__" ? "Findings" : doc?.title || readable(rubric)
            const judgesText = (score?.judges ?? [])
              .map((j) => {
                const model = j.model || j.endpoint || j.use || ""
                const ver = j.prompt_version ? `@${String(j.prompt_version).slice(0, 7)}` : ""
                return `${model}${ver}`
              })
              .filter(Boolean)
              .join(", ")

            return (
              <section
                key={rubric}
                id={`rubric-${rubric}`}
                className={`scroll-mt-3 space-y-2 rounded-lg border bg-card/40 p-2.5 ${
                  highlightedRubric === rubric ? "ring-1 ring-ring" : ""
                }`}
              >
                <Collapsible className="group/rprompt">
                  <div className="flex flex-wrap items-center justify-between gap-2 px-0.5">
                    <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5">
                      <h3 className="text-xs font-semibold text-foreground">{title}</h3>
                      {judgesText && (
                        <span className="truncate font-mono text-[11px] text-muted-foreground">
                          judged by {judgesText}
                        </span>
                      )}
                    </div>
                    {doc && (
                      <CollapsibleTrigger className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-muted-foreground hover:bg-muted hover:text-foreground">
                        <span>Rubric prompt</span>
                        <ChevronDown
                          className="size-3 -rotate-90 transition-transform group-data-[state=open]/rprompt:rotate-0"
                          aria-hidden="true"
                        />
                      </CollapsibleTrigger>
                    )}
                  </div>
                  {doc && (
                    <CollapsibleContent className="mt-2 space-y-2 rounded-md border bg-background p-2.5 text-xs">
                      <Badge variant="outline" className="h-4.5 px-1.5 font-mono text-[10px] font-normal">
                        {rubricPath(rubric, doc)}
                      </Badge>
                      <MarkdownView content={rubricBody(doc.markdown)} variant="note" />
                    </CollapsibleContent>
                  )}
                </Collapsible>

                {rubricFindings.length > 0 ? (
                  <ul className="space-y-2">
                    {rubricFindings.map((finding) => (
                      <FindingCard
                        key={finding.id}
                        worldName={worldName}
                        epId={epId}
                        rubricTitle={title}
                        rubricFilePath={doc ? rubricPath(rubric, doc) : null}
                        finding={finding}
                        highlighted={highlightedFindingId === finding.id}
                        actorNames={episode.actor_names}
                        workspace={family.workspace}
                        onJumpToTurn={onJumpToTurn}
                        onSelectFile={onSelectFile}
                      />
                    ))}
                  </ul>
                ) : (
                  <p className="rounded-md border border-dashed px-2.5 py-2 text-xs text-muted-foreground">
                    {score?.not_scored || "No findings recorded for this rubric."}
                  </p>
                )}
              </section>
            )
          })}
        </div>
      )}

      {/* Readable judge trace */}
      <JudgeInputInspector
        worldName={worldName}
        epId={epId}
        family={family}
        episode={episode}
      />
    </div>
  )
}

function resolveFileRevision(workspace: WorkspaceHistory, path: string, revision: number): string | null {
  if (revision === 0) {
    return workspace.initial_files[path] ?? workspace.final_files[path] ?? null
  }
  const write = workspace.writes.find((w) => w.path === path && w.rev === revision)
  if (write) return write.after
  return workspace.final_files[path] ?? workspace.initial_files[path] ?? null
}

function FindingCard({
  worldName,
  epId,
  rubricTitle,
  rubricFilePath,
  finding,
  highlighted,
  actorNames,
  workspace,
  onJumpToTurn,
  onSelectFile,
}: {
  worldName: string
  epId: string
  rubricTitle: string
  rubricFilePath: string | null
  finding: Judgment
  highlighted: boolean
  actorNames: Record<string, string>
  workspace: WorkspaceHistory
  onJumpToTurn: (turnIdx: number) => void
  onSelectFile: (path: string) => void
}) {
  const [openFileKey, setOpenFileKey] = useState<string | null>(null)
  const [copiedFinding, setCopiedFinding] = useState(false)
  const copyFeedback = () => {
    const text = formatFindingForFeedback({
      worldName,
      epId,
      rubricTitle,
      rubricFilePath,
      finding,
      actorNames,
    })
    void navigator.clipboard.writeText(text).then(() => {
      setCopiedFinding(true)
      window.setTimeout(() => setCopiedFinding(false), 1500)
    })
  }
  const scope =
    finding.covers && typeof finding.covers === "object" && "turn" in finding.covers
      ? `Turn ${finding.covers.turn + 1}`
      : "Whole task"
  const turnCites = finding.turn_cites ?? []
  const fileRefs = finding.evidence_refs ?? []
  const actor = finding.actor
  const activeFileRef = fileRefs.find((r, idx) => `${r.path}#${r.revision}#${idx}` === openFileKey) ?? null
  const activeFileText = activeFileRef
    ? resolveFileRevision(workspace, activeFileRef.path, activeFileRef.revision)
    : null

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

        <div className="flex shrink-0 items-center gap-1">
          {finding.unscored ? (
            <Tooltip>
              <TooltipTrigger asChild>
                <Badge
                  variant="outline"
                  className={`cursor-help font-mono text-[11px] tabular-nums ${findingScoreBadgeClass(finding)}`}
                >
                  {findingResultText(finding)}
                </Badge>
              </TooltipTrigger>
              <TooltipContent className="max-w-xs">
                {unscoredExplanation(finding.unscored)}
              </TooltipContent>
            </Tooltip>
          ) : (
            <Badge
              variant="outline"
              className={`font-mono text-[11px] tabular-nums ${findingScoreBadgeClass(finding)}`}
            >
              {findingResultText(finding)}
            </Badge>
          )}
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon-xs"
                className="size-6 text-muted-foreground hover:text-foreground"
                onClick={copyFeedback}
                aria-label="Copy finding for rubric or environment feedback"
              >
                {copiedFinding ? <Check className="size-3 text-emerald-600" /> : <Copy className="size-3" />}
              </Button>
            </TooltipTrigger>
            <TooltipContent>Copy finding context for judge / env feedback</TooltipContent>
          </Tooltip>
        </div>
      </div>

      {finding.summary && (
        <p className="mt-2 leading-relaxed text-foreground/85 wrap-break-word">{finding.summary}</p>
      )}

      {/* Turn citations */}
      {turnCites.length > 0 && (
        <ul className="mt-2 space-y-1.5 border-t pt-2">
          {turnCites.map((cite, idx) => (
            <li key={idx} className="flex items-start gap-2">
              <button
                type="button"
                disabled={!cite.turn_exists}
                onClick={() => onJumpToTurn(cite.turn)}
                className="mt-0.5 shrink-0 rounded border bg-muted/60 px-1.5 py-0.5 font-mono text-[10px] font-medium text-foreground hover:bg-muted tabular-nums disabled:pointer-events-none disabled:opacity-50"
              >
                Turn {cite.turn + 1}
              </button>
              <span className="min-w-0 flex-1 space-y-1 leading-relaxed text-foreground/85 wrap-break-word">
                <span className="block">“{cite.quote}”</span>
                {cite.note && <span className="block text-muted-foreground">{cite.note}</span>}
                {!cite.turn_exists && (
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
                {cite.unbacked.map(({ quote, in_thinking }) => (
                  <Tooltip key={quote}>
                    <TooltipTrigger asChild>
                      <span className="block cursor-help text-amber-700 dark:text-amber-400">
                        {in_thinking ? "Only in the thinking, not the output" : "Not in this rollout"}: “{quote}”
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

      {/* File evidence refs — clicking expands the cited revision inline under the finding */}
      {fileRefs.length > 0 && (
        <div className="mt-2 space-y-2 border-t pt-2">
          <div className="flex flex-wrap gap-1.5">
            {fileRefs.map((ref, idx) => {
              const key = `${ref.path}#${ref.revision}#${idx}`
              const isOpen = openFileKey === key
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setOpenFileKey(isOpen ? null : key)}
                  className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[11px] transition-colors ${
                    isOpen
                      ? "border-foreground/50 bg-foreground text-background"
                      : "bg-muted/40 text-foreground hover:bg-muted"
                  }`}
                >
                  <FileCode2
                    className={`size-3 ${isOpen ? "text-background/80" : "text-muted-foreground"}`}
                    aria-hidden="true"
                  />
                  <span>{ref.path}</span>
                  <span className={isOpen ? "text-background/75" : "text-muted-foreground"}>
                    save {ref.revision}
                  </span>
                </button>
              )
            })}
          </div>

          {activeFileRef && (
            <div className="overflow-hidden rounded-md border bg-muted/20">
              <div className="flex items-center justify-between gap-2 border-b bg-muted/40 px-2.5 py-1.5 font-mono text-[11px] text-muted-foreground">
                <span className="truncate">
                  {activeFileRef.path} · save {activeFileRef.revision}
                </span>
                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onSelectFile(activeFileRef.path)}
                    className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-sans text-[11px] text-foreground hover:bg-muted"
                  >
                    <span>Final KB</span>
                    <ExternalLink className="size-2.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setOpenFileKey(null)}
                    className="rounded px-1.5 py-0.5 font-sans text-[11px] text-muted-foreground hover:bg-muted hover:text-foreground"
                  >
                    Hide
                  </button>
                </div>
              </div>
              <div className="max-h-72 overflow-y-auto px-3 py-2.5">
                {activeFileText !== null ? (
                  <MarkdownView content={activeFileText} path={activeFileRef.path} />
                ) : (
                  <p className="text-xs text-muted-foreground">
                    Saved text for {activeFileRef.path} (save {activeFileRef.revision}) is not in this workspace snapshot.
                  </p>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </li>
  )
}

type JudgeCallItem = Omit<RawCallRecord, "ep_id" | "call_idx">

function parseToolArgs(args: unknown): Record<string, unknown> | null {
  if (!args) return null
  if (typeof args === "object" && !Array.isArray(args)) return args as Record<string, unknown>
  if (typeof args === "string") {
    try {
      const parsed = JSON.parse(args)
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as Record<string, unknown>
    } catch {
      return null
    }
  }
  return null
}

function formatJudgeToolCall(tc: { name?: string; arguments?: unknown }): string {
  const name = tc.name || "tool"
  const obj = parseToolArgs(tc.arguments)
  if (!obj) return name
  const path = obj.path ?? obj.file ?? obj.filename
  if (typeof path === "string" && path) {
    const rev = typeof obj.revision === "number" ? ` @${obj.revision}` : ""
    return `${name}(${path}${rev})`
  }
  if (typeof obj.turn === "number") return `${name}(turn ${obj.turn + 1})`
  if (typeof obj.turn_idx === "number") return `${name}(turn ${obj.turn_idx + 1})`
  if (typeof obj.actor === "string" && obj.actor) return `${name}(${obj.actor})`
  const keys = Object.keys(obj)
  if (keys.length === 0) return `${name}()`
  const first = obj[keys[0]]
  if (typeof first === "string" && first.length <= 36) return `${name}(${first})`
  if (typeof first === "number" || typeof first === "boolean") return `${name}(${String(first)})`
  return name
}

function summarizeJudgeInspected(calls: JudgeCallItem[]): string[] {
  const seen = new Set<string>()
  const items: string[] = []
  const add = (label: string) => {
    if (!seen.has(label)) {
      seen.add(label)
      items.push(label)
    }
  }
  for (const call of calls) {
    for (const tc of call.tool_calls ?? []) {
      const obj = parseToolArgs(tc.arguments)
      if (!obj) continue
      const path = obj.path ?? obj.file ?? obj.filename
      if (typeof path === "string" && path) {
        add(path)
        continue
      }
      if (typeof obj.turn === "number") add(`turn ${obj.turn + 1}`)
      else if (typeof obj.turn_idx === "number") add(`turn ${obj.turn_idx + 1}`)
    }
  }
  return items
}

function JudgeInputInspector({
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
    ...judgeRecordQuery(worldName, epId, actor, parsedTurn, rubric || undefined, family.profile),
    enabled: requested && !!actor,
  })

  const inspected = useMemo(() => (data ? summarizeJudgeInspected(data.calls) : []), [data])

  const copyRecord = () => {
    if (!data) return
    void navigator.clipboard.writeText(JSON.stringify(data.calls, null, 2)).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    })
  }

  return (
    <section className="space-y-2.5 border-t pt-4">
      <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
        Judge trace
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
            <SelectTrigger size="sm" className="col-span-2 h-7 w-full text-xs" aria-label="Judge record rubric">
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
        {isFetching ? "Loading judge trace…" : requested ? "Reload judge trace" : "Load judge trace"}
      </Button>

      {error && (
        <p className="rounded border border-destructive/30 bg-destructive/10 p-2 text-xs text-destructive">
          {String(error.message)}
        </p>
      )}

      {isFetching && !data && <Skeleton className="h-28 w-full" />}

      {data && (data.calls.length ? (
        <div className="space-y-2">
          <div className="flex items-start justify-between gap-2 text-xs">
            <div className="min-w-0 space-y-0.5">
              {inspected.length > 0 && (
                <p className="text-foreground/90">
                  <span className="font-medium text-muted-foreground">Inspected: </span>
                  <span className="font-mono text-[11px]">{inspected.join(", ")}</span>
                </p>
              )}
              <p className="text-[11px] text-muted-foreground">
                {data.calls.length} judge {data.calls.length === 1 ? "call" : "calls"}
              </p>
            </div>
            <Button variant="ghost" size="icon-xs" onClick={copyRecord} aria-label="Copy judge trace JSON" title="Copy judge trace JSON">
              {copied ? <Check className="size-3 text-emerald-600" /> : <Copy className="size-3" />}
            </Button>
          </div>
          {data.calls.map((call, i) => {
            const callSummary =
              call.tool_calls.length > 0
                ? call.tool_calls.map(formatJudgeToolCall).join(", ")
                : call.response?.trim()
                  ? "Final judgment"
                  : call.endpoint
            const tokens =
              call.usage && (call.usage.input_tokens || call.usage.output_tokens)
                ? `${formatTokens(call.usage.input_tokens)} in · ${formatTokens(call.usage.output_tokens)} out`
                : null
            return (
              <Collapsible key={i} className="group/call rounded-md border bg-card">
                <CollapsibleTrigger className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left text-xs hover:bg-muted/40">
                  <ChevronDown
                    className="size-3.5 shrink-0 -rotate-90 text-muted-foreground transition-transform group-data-[state=open]/call:rotate-0"
                    aria-hidden="true"
                  />
                  <span className="shrink-0 font-mono text-[11px] text-muted-foreground">#{i + 1}</span>
                  <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-foreground">
                    {callSummary}
                  </span>
                  {tokens && (
                    <span className="shrink-0 font-mono text-[10px] text-muted-foreground tabular-nums">
                      {tokens}
                    </span>
                  )}
                </CollapsibleTrigger>
                <CollapsibleContent className="space-y-2.5 border-t p-2.5 text-xs">
                  {call.reasoning?.trim() && (
                    <Collapsible className="group/jreason">
                      <CollapsibleTrigger className="inline-flex items-center gap-1 text-[11px] font-medium text-muted-foreground hover:text-foreground">
                        <ChevronDown
                          className="size-3 -rotate-90 transition-transform group-data-[state=open]/jreason:rotate-0"
                          aria-hidden="true"
                        />
                        <span>Reasoning ({formatCharsCompact(call.reasoning.length)} chars)</span>
                      </CollapsibleTrigger>
                      <CollapsibleContent>
                        <pre className="mt-1.5 max-h-56 overflow-auto rounded bg-muted/40 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-muted-foreground wrap-break-word">
                          {call.reasoning}
                        </pre>
                      </CollapsibleContent>
                    </Collapsible>
                  )}
                  {call.tool_calls.length > 0 && (
                    <div className="space-y-1.5">
                      {call.tool_calls.map((tc, tIdx) => (
                        <div key={tc.id ?? tIdx} className="rounded border bg-muted/20 p-2">
                          <div className="font-mono text-[11px] font-medium text-foreground">
                            {formatJudgeToolCall(tc)}
                          </div>
                          {tc.arguments !== undefined && (
                            <pre className="mt-1 max-h-40 overflow-auto font-mono text-[10px] leading-relaxed whitespace-pre-wrap text-muted-foreground wrap-break-word">
                              {typeof tc.arguments === "string"
                                ? tc.arguments
                                : JSON.stringify(tc.arguments, null, 2)}
                            </pre>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                  {call.response?.trim() && (
                    <pre className="max-h-60 overflow-auto rounded bg-muted/30 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-foreground/90 wrap-break-word">
                      {call.response}
                    </pre>
                  )}
                  <Collapsible className="group/jraw">
                    <CollapsibleTrigger className="inline-flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground">
                      <ChevronDown
                        className="size-3 -rotate-90 transition-transform group-data-[state=open]/jraw:rotate-0"
                        aria-hidden="true"
                      />
                      <span>Raw JSON</span>
                    </CollapsibleTrigger>
                    <CollapsibleContent>
                      <pre className="mt-1.5 max-h-64 overflow-auto rounded bg-muted/40 p-2 font-mono text-[10px] leading-relaxed whitespace-pre-wrap wrap-break-word">
                        {JSON.stringify(call, null, 2)}
                      </pre>
                    </CollapsibleContent>
                  </Collapsible>
                </CollapsibleContent>
              </Collapsible>
            )
          })}
        </div>
      ) : <p className="text-xs text-muted-foreground">No judge calls were stored for this selection.</p>)}
    </section>
  )
}
