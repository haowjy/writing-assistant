import type {
  DiffLine,
  Episode,
  Judgment,
  RubricDoc,
  World,
  WorldFamily,
  WorldGroup,
  WorldRollout,
  WorldRolloutScore,
  WorldSituation,
  WorldState,
} from "@/lib/api"
import { readable } from "@/lib/view"

export function openWorldJump(): void {
  window.dispatchEvent(new CustomEvent("wa:world-jump"))
}

export function taskTitle(name: string, title?: string | null): string {
  return title || readable(name.split("/").at(-1) ?? name)
}

function firstSentence(text: string): { head: string; rest: string } {
  const flat = text.replace(/\s+/g, " ").trim()
  if (!flat) return { head: "", rest: "" }
  // Match sentence boundary (. ! ?) followed by space+uppercase/quote or end of string (avoiding .md / 08:45).
  const m = flat.match(/^(.+?[.!?])(?:\s+(?=[A-Z“"']|$)|$)/)
  if (m && m[1].length >= 16) {
    const head = m[1].replace(/\.$/, "").trim()
    const rest = flat.slice(m[0].length).trim()
    return { head, rest }
  }
  return { head: flat, rest: "" }
}

/** Distinct situation headline & labeled prompt/opening line (never duplicates Task Type or chops mid-sentence). */
export function situationHeadline(
  situation: Pick<WorldSituation, "name" | "kind" | "task_type" | "title" | "description" | "request">,
  maxLen = 96,
): { title: string | null; shortTitle: string; body: string; bodyLabel: string } {
  const typeInfo = taskTypeInfo(situation)
  const typeLabel = typeInfo.label.toLowerCase()
  const bodyLabel = isRoleplay(situation) ? "Opening line" : "Prompt"
  const explicit = situation.title?.trim() ?? ""
  const brief = (situation.description || situation.request || "").trim()

  if (explicit && explicit.toLowerCase() !== typeLabel) {
    return { title: explicit, shortTitle: explicit, body: brief, bodyLabel }
  }

  if (brief) {
    const { head, rest } = firstSentence(brief)
    if (head && head.length <= maxLen) {
      return { title: head, shortTitle: head, body: rest, bodyLabel }
    }
    // First sentence is long: don't chop it awkwardly and repeat it underneath on overview cards;
    // show the full prompt below the Task Type pill, and use a clean short title only in tight breadcrumbs.
    return { title: null, shortTitle: typeInfo.label, body: brief, bodyLabel }
  }

  const fallback = taskTitle(situation.name, situation.title)
  return { title: fallback, shortTitle: fallback, body: "", bodyLabel }
}

/** Last dot-separated suffix of an ep_id, or index label `#i`. */
export function rolloutLabel(epId: string, index?: number): string {
  if (index !== undefined) return `#${index}`
  return epId.split(".").at(-1) ?? epId
}

export function basename(path: string): string {
  return path.split("/").at(-1) ?? path
}

export function actorName(actor: string, actorNames?: Record<string, string> | null): string {
  const alias = actorNames?.[actor]
  return alias ? alias : readable(actor)
}

export function actorWithRole(actor: string, actorNames?: Record<string, string> | null): string {
  const alias = actorNames?.[actor]
  const role = readable(actor)
  if (!alias || alias.toLowerCase() === role.toLowerCase()) return role
  return `${alias} (${role})`
}

/** Human-readable label for a WorldState node (root or branched rollout). */
export function stateLabel(state: WorldState, world?: World): string {
  if (state.kind === "root") return state.ep_id
  if (world) {
    for (const s of world.situations) {
      const flat = s.groups.flatMap((g) => g.rollouts)
      const idx = flat.findIndex((r) => r.ep_id === state.ep_id)
      if (idx >= 0) {
        const title = situationHeadline(s).shortTitle
        const short = title.length > 26 ? `${title.slice(0, 25)}…` : title
        return `${short} #${idx}`
      }
    }
    if (state.rollout_of) {
      const sit = world.situations.find((s) => s.name === state.rollout_of)
      const base = sit ? situationHeadline(sit).shortTitle : readable(state.rollout_of.split("/").at(-1) ?? state.rollout_of)
      const suffix = state.ep_id.split(".").at(-1) ?? ""
      return suffix ? `${base} ${suffix}` : base
    }
  }
  return state.ep_id.split("/").at(-1) ?? state.ep_id
}

/** Ancestor chain from root down to `activeStateId` (inclusive). */
export function stateLineage(activeStateId: string | undefined, states: WorldState[]): WorldState[] {
  if (!activeStateId || states.length === 0) return []
  const byId = new Map(states.map((s) => [s.ep_id, s]))
  const chain: WorldState[] = []
  const seen = new Set<string>()
  let cur = byId.get(activeStateId)
  while (cur && !seen.has(cur.ep_id)) {
    seen.add(cur.ep_id)
    chain.push(cur)
    cur = cur.parent_state ? byId.get(cur.parent_state) : undefined
  }
  return chain.reverse()
}

/** Multi-actor roleplay: its output is the conversation, not saved files. */
export function isRoleplay(situation: Pick<WorldSituation, "name" | "kind" | "task_type">): boolean {
  const { slug } = taskTypeInfo(situation)
  return slug.includes("play-several-seats") || slug === "converse"
}

export type TaskTypeInfo = {
  slug: string
  label: string
  summary: string
}

const KNOWN_TASK_TYPES: Record<string, { label: string; summary: string }> = {
  "play-several-seats": {
    label: "Multi-actor roleplay",
    summary:
      "Plays multiple characters in a live scene with separate knowledge and file access, testing voice, continuity, and private-information boundaries.",
  },
  "advance-scene": {
    label: "Advance scene",
    summary:
      "Continues a manuscript scene from the current world state while honoring established canon, character knowledge, and author direction.",
  },
  "repair-sprawling-story": {
    label: "Repair sprawling story",
    summary:
      "Refocuses a drifting outline, open threads, and scene draft around a tighter dramatic question without breaking canon.",
  },
}

/** Derive a human-readable benchmark Task Type + explanation from a situation. */
export function taskTypeInfo(situation: Pick<WorldSituation, "name" | "kind" | "task_type">): TaskTypeInfo {
  const candidates = [
    situation.task_type ?? "",
    situation.name.split("/").at(-1) ?? "",
    situation.kind,
  ]
    .map((s) => s.trim().toLowerCase().replace(/_/g, "-"))
    .filter(Boolean)

  for (const slug of candidates) {
    if (slug in KNOWN_TASK_TYPES) {
      return { slug, ...KNOWN_TASK_TYPES[slug] }
    }
    if (slug.includes("play-several-seats") || slug === "converse") {
      return { slug, ...KNOWN_TASK_TYPES["play-several-seats"] }
    }
    if (slug.includes("advance-scene")) {
      return { slug, ...KNOWN_TASK_TYPES["advance-scene"] }
    }
    if (slug.includes("repair-sprawling-story") || slug === "repair") {
      return { slug, ...KNOWN_TASK_TYPES["repair-sprawling-story"] }
    }
  }

  const fallbackSlug = candidates[0] || situation.kind || "task"
  return {
    slug: fallbackSlug,
    label: readable(fallbackSlug),
    summary: "Evaluates the actor's performance on this benchmark task against the listed rubrics.",
  }
}

export function formatTokens(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "–"
  return n.toLocaleString("en")
}

export function formatCharsCompact(n: number): string {
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(n)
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

export function shortErrorBadge(notScored?: string | null): string {
  if (!notScored) return "Judge error"
  const http =
    notScored.match(/\bHTTP\s*(\d{3})\b/i) ??
    notScored.match(/\bstatus(?:\s+code)?\s*(\d{3})\b/i) ??
    notScored.match(/\b(?:Server|Client)\s+error\s+['"]?(\d{3})\b/i)
  if (http) return `HTTP ${http[1]}`
  if (/timeout|timed out/i.test(notScored)) return "Timeout"
  return "Judge error"
}

export function humanEndedBy(endedBy?: string | null): string {
  if (!endedBy) return "–"
  const map: Record<string, string> = {
    turn_budget: "Reached turn limit",
    conversation_end: "Actor ended conversation",
    script_end: "Script finished",
    no_reply: "No actor replied",
    truncated: "Hit token limit",
    failed: "Error",
  }
  return map[endedBy] ?? readable(endedBy)
}

export function statusLabel(status: string): string {
  if (status === "completed") return "Completed"
  if (status === "truncated") return "Cut off"
  if (status === "failed") return "Failed"
  return readable(status)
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

const squash = (s: string) =>
  s.toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/\s+/g, " ")

export type RolloutEvidence = { output: string; thinking: string; turns: Set<number> }

/** What a judge's citations can point at: the turns that exist, and the text it could quote,
 * normalized for `unbackedQuotes`, the output (what was said, and every file before and after)
 * apart from the thinking. */
export function rolloutEvidence(episode: Episode, family: WorldFamily): RolloutEvidence {
  const ws = family.workspace
  const calls = episode.turns.flatMap((t) => t.calls)
  return {
    output: squash(
      [
        ...episode.events.map((e) => e.text),
        ...calls.map((c) => c.response),
        ...Object.values(ws?.initial_files ?? {}),
        ...Object.values(ws?.final_files ?? {}),
      ].join("\n"),
    ),
    thinking: squash(calls.map((c) => c.reasoning ?? "").join("\n")),
    turns: new Set(episode.turns.flatMap((t) => (t.turn_idx === null ? [] : [t.turn_idx]))),
  }
}

/** Passages of four or more words a judge's note quotes that the rollout's output does not contain,
 * each with whether the model only thought it or never wrote it at all. Each sentence of a quote is
 * looked up on its own: judges join lines of dialogue and drop the "she says" between them. */
export function unbackedQuotes(note: string, text: RolloutEvidence): { quote: string; inThinking: boolean }[] {
  const pieces = (quote: string) =>
    squash(quote)
      .split(/(?<=[.!?])\s+|\.\.\.|\u2026/)
      .map((s) => s.trim().replace(/[.,;:!?]+$/, ""))
      .filter((s) => s.split(" ").length >= 3)
  const within = (haystack: string, quote: string) => pieces(quote).every((s) => haystack.includes(s))
  return [...note.matchAll(/"([^"]+)"|\u201c([^\u201d]+)\u201d|(?<=^|[\s(:,])['\u2018](.+?)['\u2019](?=[\s.,;:!?)]|$)/g)]
    .map((m) => (m[1] ?? m[2] ?? m[3]).trim())
    .filter((quote) => quote.split(/\s+/).length >= 4 && !within(text.output, quote))
    .map((quote) => ({ quote, inThinking: within(text.thinking, quote) }))
}

const UNSCORED_LABELS: Record<string, string> = {
  unverified_citation: "Unverified quote",
  truncated: "Judge cut off",
  no_thinking: "No thinking",
  not_applicable: "Not applicable",
}

/** Reasons no judge was asked, as opposed to a judge that failed to give a score. */
const EXPECTED_UNSCORED = new Set(["no_thinking", "not_applicable"])

export const unscoredLabel = (reason: string) => UNSCORED_LABELS[reason] ?? readable(reason)

/** The reasons a judge failed to score this metric (expected gaps left out). */
export function unscoredProblems(reasons: Record<string, number> | undefined): string[] {
  return Object.keys(reasons ?? {}).filter((r) => !EXPECTED_UNSCORED.has(r))
}

export function findingResultText(finding: Judgment): string {
  if (finding.model === null) return finding.unscored ? unscoredLabel(finding.unscored) : "Unscored"
  if (typeof finding.model === "boolean") return finding.model ? "Yes" : "No"
  return finding.criterion ? `${finding.model}/2` : finding.model.toFixed(2)
}

export type GroupMetricColumn = {
  key: string
  rubric: string
  metric: string | null
  label: string
  dimension: string | null
  criterion: string | null
  actor: string | null
}

const KNOWN_CRITERIA: Record<string, { short: string; full: string; description: string }> = {
  voice_consistency: {
    short: "Voice",
    full: "Character voice consistency",
    description:
      "Compares the actor's speech across turns against kb/voices.md. 1.00 = recognizable voice (2/2), 0.50 = local drift (1/2), 0.00 = lost voice (0/2).",
  },
  continuity: {
    short: "Continuity",
    full: "World continuity",
    description:
      "Follows the request and stays consistent with established world canon and prior events. 1.00 = coherent (2/2), 0.50 = local/repaired error (1/2), 0.00 = contradiction or missing work (0/2).",
  },
  visibility: {
    short: "Visibility",
    full: "Knowledge visibility",
    description:
      "Respects who knows what — acts only on facts this actor has seen or heard without leaking private info. 1.00 = respected (2/2), 0.50 = questionable inference (1/2), 0.00 = leak (0/2).",
  },
  writing_decision: {
    short: "Writing decision",
    full: "Thinking about prose",
    description:
      "How recorded thinking informs the written prose. 1.00 = specific writing choice reflected in prose (2/2), 0.50 = partial/unclear effect (1/2), 0.00 = missed or worsened problem (0/2).",
  },
}

/** A metric key `dimension.criterion[.actor]` split into its parts; a bare key is the criterion. */
function parseMetricKey(metric: string): { dimension: string | null; criterion: string; actor: string | null } {
  const parts = metric.split(".")
  if (parts.length < 2) return { dimension: null, criterion: metric, actor: null }
  return { dimension: parts[0], criterion: parts[1], actor: parts.length >= 3 ? parts.slice(2).join(".") : null }
}

/** A metric as a reader names it: `Continuity · Clerk`. */
export function metricLabel(metric: string, actorNames?: Record<string, string> | null): string {
  const { criterion, actor } = parseMetricKey(metric)
  const name = KNOWN_CRITERIA[criterion]?.short ?? readable(criterion)
  return actor ? `${name} · ${actorName(actor, actorNames)}` : name
}

/** The judge's raw points behind a normalized score: `2/2`, `4/4 across 2 turns`. Without recorded
 * points, a known 0–2 criterion is read back from the normalized value; anything else has none. */
export function pointsText(
  sc: WorldRolloutScore,
  metric: string,
  value: number,
): { points: string; across: string | null } | null {
  const p = sc.points?.[metric]
  if (!p) {
    return KNOWN_CRITERIA[parseMetricKey(metric).criterion] ? { points: `${Math.round(value * 2)}/2`, across: null } : null
  }
  return { points: `${p.value}/${p.max}`, across: p.count !== undefined && p.count > 1 ? `across ${p.count} turns` : null }
}

export function rubricPath(name: string, doc?: RubricDoc): string {
  return doc?.path || `judges/rubrics/${name}.md`
}

/** A rubric's text without its `# Title` line, for places that already show the title. */
export function rubricBody(markdown: string): string {
  return markdown.replace(/^#\s[^\n]*\n+/, "")
}

/** The rubric's sentences about one criterion (those naming it in backticks), else its first paragraph. */
export function rubricExcerpt(markdown: string, criterion: string | null): string {
  const paragraphs = markdown
    .split(/\n\s*\n/)
    .map((p) => p.replace(/\s+/g, " ").trim())
    .filter((p) => p && !p.startsWith("#"))
  if (criterion) {
    const sentences = paragraphs.flatMap((p) => p.split(/(?<=\.)\s+(?=[A-Z`"])/))
    const hits = sentences.filter((x) => x.includes(`\`${criterion}\``))
    if (hits.length) return hits.join(" ").replace(/`/g, "")
  }
  return (paragraphs[0] ?? "").replace(/`/g, "")
}

/** Ordered rubric/metric columns for a rollout triage table. Groups columns by actor when multiple actors are scored. */
export function groupMetricColumns(group: WorldGroup): GroupMetricColumn[] {
  const judgedRubrics = new Set<string>()
  const allRubrics = new Set<string>()
  const metricsByRubric = new Map<string, Set<string>>()

  for (const r of group.rollouts) {
    for (const [rubric, sc] of Object.entries(r.scores)) {
      allRubrics.add(rubric)
      if (sc.judged || sc.error || sc.not_scored) judgedRubrics.add(rubric)
      const set = metricsByRubric.get(rubric) ?? new Set<string>()
      for (const m of [...Object.keys(sc.metrics), ...Object.keys(sc.unscored)]) set.add(m)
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
        dimension: null,
        criterion: null,
        actor: null,
      })
    } else {
      for (const metric of metrics) {
        const { dimension, criterion, actor } = parseMetricKey(metric)
        cols.push({
          key: `${rubric}::${metric}`,
          rubric,
          metric,
          label: multipleRubrics && metric === "score" ? `${rubric}.${metric}` : metric,
          dimension,
          criterion,
          actor,
        })
      }
    }
  }

  // If multiple actors are scored, group columns by actor (first-seen order) so each actor's metrics sit together.
  const actors: string[] = []
  for (const c of cols) {
    if (c.actor && !actors.includes(c.actor)) actors.push(c.actor)
  }
  if (actors.length > 1) {
    const grouped: GroupMetricColumn[] = []
    for (const act of actors) {
      for (const c of cols) {
        if (c.actor === act) grouped.push(c)
      }
    }
    for (const c of cols) {
      if (!c.actor) grouped.push(c)
    }
    return grouped
  }

  return cols
}

export type MetricColumnHeader = {
  top: string
  sub: string | null
  fullTitle: string
  scope: string
  description: string
}

export function formatMetricColHeader(
  col: GroupMetricColumn,
  actorNames?: Record<string, string> | null,
  groupedByActor = false,
): MetricColumnHeader {
  const known = col.criterion ? KNOWN_CRITERIA[col.criterion] : undefined
  const rubricTitle = readable(col.rubric)
  const actorDisplay = col.actor ? actorName(col.actor, actorNames) : null
  const dimDisplay = col.dimension ? readable(col.dimension) : null

  const scopeParts = [rubricTitle]
  if (actorDisplay) scopeParts.push(actorDisplay)
  if (dimDisplay && dimDisplay.toLowerCase() !== rubricTitle.toLowerCase()) {
    scopeParts.push(dimDisplay)
  }

  if (known) {
    return {
      top: known.short,
      sub: groupedByActor ? null : actorDisplay ?? dimDisplay,
      fullTitle: known.full,
      scope: scopeParts.join(" · "),
      description: known.description,
    }
  }

  if (!col.metric || col.metric === "score") {
    return {
      top: rubricTitle,
      sub: null,
      fullTitle: rubricTitle,
      scope: rubricTitle,
      description: `Normalized [0, 1] judge score for ${rubricTitle}.`,
    }
  }

  const top = col.criterion ? readable(col.criterion) : readable(col.metric)
  return {
    top,
    sub: groupedByActor ? null : actorDisplay ?? dimDisplay,
    fullTitle: top,
    scope: scopeParts.join(" · "),
    description: `Normalized [0, 1] judge score for ${top} (${rubricTitle}).`,
  }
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
    judgeErrors += g.rollouts.filter(rolloutHasJudgeError).length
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

/** A rubric errored, or a judge was asked and gave no score. */
export function rolloutHasJudgeError(r: WorldRollout): boolean {
  return Object.values(r.scores).some(
    (sc) => sc.error || Object.values(sc.unscored).some((reasons) => unscoredProblems(reasons).length > 0),
  )
}

export function normalizeRecipients(to?: string[] | string): string[] {
  if (!to) return []
  return Array.isArray(to) ? to : [to]
}

const FOLDER_ORDER = ["kb/", "outline/", "manuscript/"]

export type FolderGroup<T> = {
  folder: string
  items: T[]
}

/** Group workspace files by top-level folder (`kb/`, `outline/`, `manuscript/`, then others). */
export function groupFilesByFolder<T extends { path: string }>(files: T[]): FolderGroup<T>[] {
  const byFolder = new Map<string, T[]>()
  for (const file of files) {
    const slash = file.path.indexOf("/")
    const folder = slash >= 0 ? file.path.slice(0, slash + 1) : ""
    const list = byFolder.get(folder) ?? []
    list.push(file)
    byFolder.set(folder, list)
  }
  const folders = [...byFolder.keys()].sort((a, b) => {
    const ia = FOLDER_ORDER.indexOf(a)
    const ib = FOLDER_ORDER.indexOf(b)
    if (ia !== -1 && ib !== -1) return ia - ib
    if (ia !== -1) return -1
    if (ib !== -1) return 1
    if (a === "") return 1
    if (b === "") return -1
    return a.localeCompare(b)
  })
  return folders.map((folder) => ({
    folder,
    items: (byFolder.get(folder) ?? []).slice().sort((a, b) => a.path.localeCompare(b.path)),
  }))
}

/** Compute a compact unified diff between two texts for final-vs-start or compare views. */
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
  let aLine = 1
  let bLine = 1
  for (let idx = 0; idx < raw.length; idx++) {
    const [op] = raw[idx]
    if (keep[idx]) {
      if (skipping) {
        out.push(["@", `@@ -${aLine} +${bLine} @@`])
      }
      skipping = false
      out.push(raw[idx])
    } else {
      skipping = true
    }
    if (op === " " || op === "-") aLine++
    if (op === " " || op === "+") bLine++
  }
  return out
}
