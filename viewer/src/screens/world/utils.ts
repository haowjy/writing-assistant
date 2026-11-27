import type {
  DiffLine,
  Judgment,
  WorldGroup,
  WorldRollout,
  WorldSituation,
  WorkspaceHistory,
  WorkspaceRead,
  WorkspaceWrite,
} from "@/lib/api"
import { readable } from "@/lib/view"

export function taskTitle(name: string, title?: string | null): string {
  return title || readable(name.split("/").at(-1) ?? name)
}

/** Last dot-separated suffix of an ep_id, or index label `#i`. */
export function rolloutLabel(epId: string, index?: number): string {
  if (index !== undefined) return `#${index}`
  return epId.split(".").at(-1) ?? epId
}

export function seatName(seat: string, actorNames?: Record<string, string> | null): string {
  const alias = actorNames?.[seat]
  return alias ? alias : readable(seat)
}

export function seatWithRole(seat: string, actorNames?: Record<string, string> | null): string {
  const alias = actorNames?.[seat]
  const role = readable(seat)
  if (!alias || alias.toLowerCase() === role.toLowerCase()) return role
  return `${alias} (${role})`
}

export function formatTokens(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "–"
  return n.toLocaleString("en")
}

export function formatTokensCompact(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "–"
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}k`
  return n.toLocaleString("en")
}

export function formatErrorValue(err: unknown): string {
  if (err === null || err === undefined) return ""
  if (typeof err === "string") return err
  try {
    return JSON.stringify(err, null, 2)
  } catch {
    return String(err)
  }
}

export function statusDotClass(status: string): string {
  if (status === "completed") return "bg-emerald-500"
  if (status === "truncated") return "bg-amber-500"
  if (status === "failed") return "bg-destructive"
  return "bg-muted-foreground"
}

export function statusBadgeClass(status: string): string {
  if (status === "completed") {
    return "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
  }
  if (status === "truncated") {
    return "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
  }
  if (status === "failed") {
    return "border-destructive/30 bg-destructive/10 text-destructive"
  }
  return "border-border bg-muted text-muted-foreground"
}

export function finishReasonBadgeClass(reason: string): string {
  if (reason === "length") {
    return "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
  }
  if (reason === "unparseable_tool_call" || reason === "error") {
    return "border-destructive/30 bg-destructive/10 text-destructive"
  }
  if (reason === "stop") {
    return "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
  }
  return "border-border bg-muted/60 text-muted-foreground"
}

/** Semantic score coloring for normalized [0, 1] metrics. */
export function metricValueClass(value: number): string {
  if (value <= 0) return "text-destructive font-semibold"
  if (value < 0.75) return "text-amber-700 dark:text-amber-400 font-semibold"
  return "text-emerald-700 dark:text-emerald-400 font-semibold"
}

export function findingScoreBadgeClass(finding: Judgment): string {
  if (finding.model === null) return "border-border bg-muted text-muted-foreground"
  if (typeof finding.model === "boolean") {
    return finding.model
      ? "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
      : "border-destructive/30 bg-destructive/10 text-destructive"
  }
  if (finding.criterion) {
    if (finding.model <= 0) return "border-destructive/30 bg-destructive/10 text-destructive"
    if (finding.model < 2) return "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
    return "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
  }
  if (finding.model <= 0) return "border-destructive/30 bg-destructive/10 text-destructive"
  if (finding.model < 0.75) return "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
  return "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
}

export function findingResultText(finding: Judgment): string {
  if (finding.model === null) return finding.unscored ? readable(finding.unscored) : "Unscored"
  if (typeof finding.model === "boolean") return finding.model ? "Yes" : "No"
  return finding.criterion ? `${finding.model}/2` : finding.model.toFixed(2)
}

export type GroupMetricColumn = {
  key: string
  rubric: string
  metric: string | null
  label: string
}

/** Ordered rubric/metric columns for a rollout triage table. Surfaces judge errors even when no metrics succeeded. */
export function groupMetricColumns(group: WorldGroup): GroupMetricColumn[] {
  const judgedRubrics = new Set<string>()
  const allRubrics = new Set<string>()
  const metricsByRubric = new Map<string, Set<string>>()

  for (const r of group.rollouts) {
    for (const [rubric, sc] of Object.entries(r.scores)) {
      allRubrics.add(rubric)
      if (sc.judged || sc.error || sc.not_scored) judgedRubrics.add(rubric)
      const set = metricsByRubric.get(rubric) ?? new Set<string>()
      for (const m of Object.keys(sc.metrics)) set.add(m)
      metricsByRubric.set(rubric, set)
    }
  }

  const targetRubrics = judgedRubrics.size > 0 ? [...judgedRubrics] : [...allRubrics]
  const cols: GroupMetricColumn[] = []
  const multipleRubrics = targetRubrics.length > 1

  for (const rubric of targetRubrics) {
    const metrics = [...(metricsByRubric.get(rubric) ?? [])]
    if (metrics.length === 0) {
      cols.push({
        key: `${rubric}::__status`,
        rubric,
        metric: null,
        label: readable(rubric),
      })
    } else {
      for (const metric of metrics) {
        cols.push({
          key: `${rubric}::${metric}`,
          rubric,
          metric,
          label: multipleRubrics && metric === "score" ? `${rubric}.${metric}` : metric,
        })
      }
    }
  }
  return cols
}

export function situationHealth(s: WorldSituation): {
  completed: number
  total: number
  truncated: number
  failed: number
  judgeErrors: number
  toolErrors: number
  dotClass: string
} {
  let completed = 0
  let total = 0
  let truncated = 0
  let failed = 0
  let judgeErrors = 0
  let toolErrors = 0
  for (const g of s.groups) {
    total += g.rollouts.length
    completed += g.stats.completed
    truncated += g.stats.truncated
    failed += g.stats.failed
    judgeErrors += g.stats.judge_errors
    toolErrors += g.stats.tool_errors
  }
  const dotClass =
    total === 0
      ? "bg-muted-foreground/40"
      : failed > 0 || judgeErrors > 0
        ? "bg-destructive"
        : truncated > 0 || toolErrors > 0
          ? "bg-amber-500"
          : "bg-emerald-500"
  return { completed, total, truncated, failed, judgeErrors, toolErrors, dotClass }
}

export function rolloutHasJudgeError(r: WorldRollout): boolean {
  return Object.values(r.scores).some((sc) => sc.error)
}

export type TurnScrubberValue = "final" | "initial" | number

export type WorkspaceFileSnapshot = {
  path: string
  content: string
  initialContent: string | null
  status: "created" | "modified" | "unchanged"
  writes: WorkspaceWrite[]
  reads: WorkspaceRead[]
  lastWrite: WorkspaceWrite | null
  diff: DiffLine[] | null
}

/** Reconstruct workspace state at initial, final, or after turn N (0-indexed). */
export function reconstructWorkspaceAtTurn(
  workspace: WorkspaceHistory,
  at: TurnScrubberValue,
): WorkspaceFileSnapshot[] {
  const activeWrites =
    at === "initial"
      ? []
      : at === "final"
        ? workspace.writes
        : workspace.writes.filter((w) => w.turn_idx === null || w.turn_idx <= at)

  const activeReads =
    at === "initial"
      ? []
      : at === "final"
        ? workspace.reads
        : workspace.reads.filter((r) => r.turn_idx === null || r.turn_idx <= at)

  const files: Record<string, string> = { ...workspace.initial_files }
  for (const w of activeWrites) {
    files[w.path] = w.after
  }

  const allPaths = [...new Set([...Object.keys(workspace.initial_files), ...Object.keys(files)])].sort()

  return allPaths
    .filter((p) => p in files)
    .map((path) => {
      const content = files[path]
      const initialContent = path in workspace.initial_files ? workspace.initial_files[path] : null
      const writes = activeWrites.filter((w) => w.path === path)
      const reads = activeReads.filter((r) => r.path === path)
      const lastWrite = writes.at(-1) ?? null
      const status: WorkspaceFileSnapshot["status"] =
        initialContent === null ? "created" : writes.length > 0 && content !== initialContent ? "modified" : "unchanged"
      const diff = writes.length === 1 ? writes[0].diff : lastWrite?.diff ?? null
      return { path, content, initialContent, status, writes, reads, lastWrite, diff }
    })
}

export function normalizeRecipients(to?: string[] | string): string[] {
  if (!to) return []
  return Array.isArray(to) ? to : [to]
}

/** Compute a compact unified diff between two texts for multi-write or compare views. */
export function computeUnifiedDiff(before: string, after: string, context = 3): DiffLine[] {
  const a = before ? before.split("\n") : []
  const b = after ? after.split("\n") : []
  if (a.length === 0 && b.length === 0) return []
  if (before === after) return a.map((line) => [" ", line])

  if (a.length * b.length > 400_000) {
    return [
      ...a.map((line): DiffLine => ["-", line]),
      ...b.map((line): DiffLine => ["+", line]),
    ]
  }

  const n = a.length
  const m = b.length
  const dp: Uint32Array[] = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1))
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1])
    }
  }

  const raw: DiffLine[] = []
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      raw.push([" ", a[i]])
      i++
      j++
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      raw.push(["-", a[i]])
      i++
    } else {
      raw.push(["+", b[j]])
      j++
    }
  }
  while (i < n) raw.push(["-", a[i++]])
  while (j < m) raw.push(["+", b[j++]])

  const keep = new Uint8Array(raw.length)
  for (let idx = 0; idx < raw.length; idx++) {
    if (raw[idx][0] !== " ") {
      const start = Math.max(0, idx - context)
      const end = Math.min(raw.length - 1, idx + context)
      for (let k = start; k <= end; k++) keep[k] = 1
    }
  }

  const out: DiffLine[] = []
  let skipping = false
  for (let idx = 0; idx < raw.length; idx++) {
    if (keep[idx]) {
      if (skipping && out.length > 0) out.push(["@", ""])
      skipping = false
      out.push(raw[idx])
    } else {
      skipping = true
    }
  }
  return out
}
