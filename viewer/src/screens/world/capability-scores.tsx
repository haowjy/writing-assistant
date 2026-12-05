// Rubric scores as the timeline shows them: which capabilities a situation was judged on,
// a model's average on each, and one rollout's own score.
import { AlertTriangle } from "lucide-react"
import { useState } from "react"

import { Badge } from "@/components/ui/badge"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import type { WorldGroup, WorldRollout, WorldSituation } from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import { actorName, metricValueClass, rubricExcerpt, unscoredLabel, unscoredProblems } from "@/screens/world/utils"

type CapabilityColumn = {
  id: string
  label: string
  rubric: string
}

type CapabilityCell = {
  mean: number | null
  min: number | null
  max: number | null
  judged: number
  expected: number
  judgeErrors: number
  breakdown: { label: string; mean: number; n: number; total: number }[]
  unscored: { reason: string; count: number }[]
}


function parseCapability(metric: string): { id: string; actor: string | null } {
  const parts = metric.split(".")
  const start = parts[0] === "output" || parts[0] === "thinking" ? 1 : 0
  const id = parts[start] || metric
  const actor = parts[start + 1] ?? null
  return { id, actor }
}

function capabilityId(metric: string): string {
  return parseCapability(metric).id
}

function capabilityLabel(id: string): string {
  if (id === "voice_consistency") return "Voice"
  if (id === "writing_decision") return "Writing decision"
  return readable(id)
}

export function collectCapabilities(situations: WorldSituation[]): CapabilityColumn[] {
  const seen = new Map<string, CapabilityColumn>()
  for (const sit of situations) {
    for (const group of sit.groups) {
      for (const [rubric, metrics] of Object.entries(group.metric_stats ?? {})) {
        for (const metric of Object.keys(metrics)) {
          const id = capabilityId(metric)
          if (!seen.has(id)) {
            seen.set(id, { id, label: capabilityLabel(id), rubric })
          }
        }
      }
      for (const r of group.rollouts) {
        for (const [rubric, sc] of Object.entries(r.scores ?? {})) {
          for (const metric of Object.keys(sc.metrics ?? {})) {
            const id = capabilityId(metric)
            if (!seen.has(id)) {
              seen.set(id, { id, label: capabilityLabel(id), rubric })
            }
          }
        }
      }
    }
  }
  return [...seen.values()]
}

export function summarizeGroupCapability(
  group: WorldGroup,
  capId: string,
  actorNames: Record<string, string>,
): CapabilityCell | null {
  const totalRollouts = group.rollouts.length
  if (totalRollouts === 0) return null

  const matchingRubrics = new Set<string>()
  const breakdown: CapabilityCell["breakdown"] = []
  let sum = 0
  let judged = 0
  let expected = 0
  let min = Infinity
  let max = -Infinity

  for (const [rubric, metrics] of Object.entries(group.metric_stats ?? {})) {
    for (const [metric, stat] of Object.entries(metrics)) {
      const parsed = parseCapability(metric)
      if (parsed.id !== capId) continue
      matchingRubrics.add(rubric)
      const subLabel = parsed.actor ? actorName(parsed.actor, actorNames) : capabilityLabel(capId)
      breakdown.push({ label: subLabel, mean: stat.mean, n: stat.n, total: totalRollouts })
      sum += stat.mean * stat.n
      judged += stat.n
      expected += totalRollouts
      if (stat.min < min) min = stat.min
      if (stat.max > max) max = stat.max
    }
  }

  let judgeErrors = 0
  const unscoredCounts = new Map<string, number>()
  for (const r of group.rollouts) {
    for (const [rubric, sc] of Object.entries(r.scores ?? {})) {
      const hasMetric = Object.keys(sc.metrics ?? {}).some((m) => capabilityId(m) === capId)
      const hasUnscored = Object.keys(sc.unscored ?? {}).some((m) => capabilityId(m) === capId)
      if (hasMetric || hasUnscored || matchingRubrics.has(rubric)) {
        matchingRubrics.add(rubric)
        if (sc.error) judgeErrors += 1
        for (const [metric, reasons] of Object.entries(sc.unscored ?? {})) {
          if (capabilityId(metric) !== capId) continue
          for (const [reason, count] of Object.entries(reasons ?? {})) {
            if (count > 0) {
              unscoredCounts.set(reason, (unscoredCounts.get(reason) ?? 0) + count)
            }
          }
        }
      }
    }
  }

  if (matchingRubrics.size === 0 && breakdown.length === 0) return null
  if (expected === 0) expected = totalRollouts

  return {
    mean: judged > 0 ? sum / judged : null,
    min: judged > 0 && Number.isFinite(min) ? min : null,
    max: judged > 0 && Number.isFinite(max) ? max : null,
    judged,
    expected,
    judgeErrors,
    breakdown,
    unscored: [...unscoredCounts.entries()].map(([reason, count]) => ({ reason, count })),
  }
}

/** One rollout's score on a capability: the mean over its actors, or why there is none. */
export function RolloutScore({ r, capId }: { r: WorldRollout; capId: string }) {
  const values: number[] = []
  let problem: string | null = null
  for (const sc of Object.values(r.scores ?? {})) {
    for (const [metric, v] of Object.entries(sc.metrics ?? {})) if (capabilityId(metric) === capId) values.push(v)
    for (const [metric, reasons] of Object.entries(sc.unscored ?? {})) {
      if (capabilityId(metric) === capId) problem ??= unscoredProblems(reasons)[0] ?? null
    }
  }
  if (values.length) {
    const mean = values.reduce((x, y) => x + y, 0) / values.length
    if (!problem) return <span className={`font-mono text-xs ${metricValueClass(mean)}`}>{fmt(mean, 2)}</span>
    // some actors scored, some not: the mean covers only the scored ones
    return (
      <span title={`Mean of the scored actors only; the rest: ${unscoredLabel(problem).toLowerCase()}`}
        className="inline-flex cursor-help items-center gap-1 font-mono text-xs text-amber-700 dark:text-amber-400">
        <AlertTriangle className="size-3 shrink-0" aria-hidden="true" />{fmt(mean, 2)}
      </span>
    )
  }
  if (problem) return <span className="text-xs text-destructive">{unscoredLabel(problem)}</span>
  return <span className="font-mono text-xs text-muted-foreground/45">–</span>
}

export function CapabilityScoreCell({ cell }: { cell: CapabilityCell | null }) {
  if (!cell) {
    return <span className="font-mono text-xs text-muted-foreground/45">–</span>
  }
  if (cell.mean === null) {
    if (cell.judgeErrors > 0 || cell.unscored.length > 0) {
      const label =
        cell.unscored.length > 0 && cell.judgeErrors === 0
          ? unscoredLabel(cell.unscored[0].reason)
          : "Judge error"
      return (
        <Badge
          variant="outline"
          className="h-5 border-destructive/40 bg-destructive/10 px-1.5 font-normal text-xs text-destructive"
        >
          {label}
        </Badge>
      )
    }
    return <span className="font-mono text-xs text-muted-foreground/45">–</span>
  }

  const partial = cell.judged < cell.expected
  const valueClass = partial ? "text-amber-700 dark:text-amber-400" : metricValueClass(cell.mean)

  return (
    <HoverCard openDelay={120} closeDelay={80}>
      <HoverCardTrigger asChild>
        <span className={`inline-flex cursor-help items-center justify-end gap-1 font-mono text-xs font-medium tabular-nums ${valueClass}`}>
          {partial && <AlertTriangle className="size-3 shrink-0" aria-hidden="true" />}
          <span>{fmt(cell.mean, 2)}</span>
        </span>
      </HoverCardTrigger>
      <HoverCardContent align="end" className="w-64 space-y-2 text-xs">
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-medium text-foreground">Group average</span>
          <span className="font-mono text-muted-foreground tabular-nums">
            {cell.judged}/{cell.expected} judged
          </span>
        </div>
        {cell.min !== null && cell.max !== null && (
          <div className="text-muted-foreground tabular-nums">
            Range: {fmt(cell.min, 2)}–{fmt(cell.max, 2)}
          </div>
        )}
        {cell.breakdown.length > 1 && (
          <dl className="space-y-1 border-t pt-1.5">
            {cell.breakdown.map((b) => (
              <div key={b.label} className="flex items-center justify-between gap-2 tabular-nums">
                <dt className="text-muted-foreground">{b.label}</dt>
                <dd className="font-mono text-foreground">
                  {fmt(b.mean, 2)} <span className="text-muted-foreground">({b.n}/{b.total})</span>
                </dd>
              </div>
            ))}
          </dl>
        )}
        {cell.unscored.length > 0 && (
          <div className="space-y-0.5 border-t pt-1.5 text-amber-700 dark:text-amber-400">
            {cell.unscored.map((u) => (
              <div key={u.reason}>
                {u.count} {unscoredLabel(u.reason).toLowerCase()}
              </div>
            ))}
          </div>
        )}
      </HoverCardContent>
    </HoverCard>
  )
}

/** A rubric column's name: hover shows the rubric's gist, click opens the whole rubric. */
export function RubricHeader({ cap, doc, onOpen }: {
  cap: CapabilityColumn
  doc?: { title: string; markdown: string }
  onOpen: () => void
}) {
  const [hover, setHover] = useState(false)
  return (
    <HoverCard open={hover} onOpenChange={setHover} openDelay={120} closeDelay={80}>
      <HoverCardTrigger asChild>
        <button type="button" onClick={doc ? () => { setHover(false); onOpen() } : undefined}
          className="cursor-pointer border-b border-dotted border-muted-foreground/40 text-xs font-medium text-foreground hover:text-foreground/80">
          {cap.label}
        </button>
      </HoverCardTrigger>
      {doc && (
        <HoverCardContent align="end" className="w-72 space-y-1.5 text-xs">
          <div className="font-semibold text-foreground">{doc.title}</div>
          <p className="text-muted-foreground">{rubricExcerpt(doc.markdown, cap.id)}</p>
        </HoverCardContent>
      )}
    </HoverCard>
  )
}

/** A group's rubric scores averaged into one 0–1 number, null when nothing was scored. */
export function groupAverage(group: WorldGroup, sit: WorldSituation): number | null {
  const means = collectCapabilities([sit])
    .map((cap) => summarizeGroupCapability(group, cap.id, sit.actor_names)?.mean)
    .filter((m): m is number => m != null)
  return means.length ? means.reduce((a, b) => a + b, 0) / means.length : null
}

