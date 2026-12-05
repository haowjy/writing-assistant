// Rubric scores as the overview and reader show them: per-model averages on a situation line,
// and one rollout's capability scores in the reader top bar.
import type { WorldGroup, WorldRollout, WorldSituation } from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import { actorName, rolloutHasJudgeError, unscoredProblems } from "@/screens/world/utils"

export type CapabilityColumn = {
  id: string
  label: string
  rubric: string
}

export type CapabilityCell = {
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
  if (id === "writing_decision") return "Prose"
  if (id === "continuity") return "Continuity"
  if (id === "visibility") return "Visibility"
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

export type RolloutCapabilityScore = {
  id: string
  label: string
  mean: number | null
  problem: string | null
}

/** One rollout's per-capability scores for the reader top bar (e.g. Prose 0.80 · Continuity 0.90). */
export function rolloutCapabilityScores(r: WorldRollout, sit?: WorldSituation): RolloutCapabilityScore[] {
  const caps = sit ? collectCapabilities([sit]) : []
  const byId = new Map<string, { label: string; values: number[]; problem: string | null }>()
  for (const c of caps) byId.set(c.id, { label: c.label, values: [], problem: null })

  for (const sc of Object.values(r.scores ?? {})) {
    for (const [metric, v] of Object.entries(sc.metrics ?? {})) {
      const id = capabilityId(metric)
      let entry = byId.get(id)
      if (!entry) {
        entry = { label: capabilityLabel(id), values: [], problem: null }
        byId.set(id, entry)
      }
      entry.values.push(v)
    }
    for (const [metric, reasons] of Object.entries(sc.unscored ?? {})) {
      const prob = unscoredProblems(reasons)[0]
      if (!prob) continue
      const id = capabilityId(metric)
      let entry = byId.get(id)
      if (!entry) {
        entry = { label: capabilityLabel(id), values: [], problem: null }
        byId.set(id, entry)
      }
      entry.problem ??= prob
    }
  }

  const out: RolloutCapabilityScore[] = []
  for (const [id, entry] of byId) {
    if (entry.values.length === 0 && !entry.problem) continue
    out.push({
      id,
      label: entry.label,
      mean: entry.values.length ? entry.values.reduce((a, b) => a + b, 0) / entry.values.length : null,
      problem: entry.problem,
    })
  }
  return out
}

/** One-line summary of a situation for the overview: rollouts per model with averages,
 *  plus judge failures and cut-off/failed counts. */
export function situationSummaryParts(
  sit: WorldSituation,
  gate?: { passed: boolean; failed_checks: string[] } | null,
): { models: string[]; issues: string[] } {
  const caps = collectCapabilities([sit])
  const models: string[] = []
  let judgeFailures = 0
  let cutoff = 0
  let failed = 0

  for (const g of sit.groups) {
    if (g.rollouts.length === 0) continue
    const label = g.endpoint || g.model || "model"
    const countPart = `${label} ×${g.rollouts.length}`
    const capParts: string[] = []
    // Show the primary capability average per model so the overview line stays scannable.
    for (const cap of caps.slice(0, 1)) {
      const cell = summarizeGroupCapability(g, cap.id, sit.actor_names)
      if (cell?.mean !== null && cell?.mean !== undefined) {
        capParts.push(`${cap.label.toLowerCase()} ${fmt(cell.mean, 2)}`)
      }
    }
    models.push(capParts.length ? `${countPart} · ${capParts.join(" · ")}` : countPart)

    for (const r of g.rollouts) {
      if (rolloutHasJudgeError(r)) judgeFailures += 1
      if (r.status === "truncated" || r.ended_by === "truncated") cutoff += 1
      else if (r.status === "failed" || r.failure) failed += 1
    }
  }

  const issues: string[] = []
  if (judgeFailures > 0) issues.push(`${judgeFailures} ${judgeFailures === 1 ? "judge failure" : "judge failures"}`)
  if (cutoff > 0) issues.push(`${cutoff} cut off`)
  if (failed > 0) issues.push(`${failed} failed`)
  if (sit.kind === "build_world" && gate) {
    if (!gate.passed) {
      issues.push(gate.failed_checks.length ? `gate failed (${gate.failed_checks.join(", ")})` : "gate failed")
    }
  }

  return { models, issues }
}
