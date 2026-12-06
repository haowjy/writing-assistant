import type {
  DiffLine,
  Judgment,
  RubricDoc,
  World,
  WorldGroup,
  WorldRollout,
  WorldSituation,
  WorldState,
} from "@/lib/api"
import { readable } from "@/lib/view"

/** A key typed into a field is text, not a shortcut. */
export function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  const tag = target.tagName
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable
}

/** States in tree order: each state, then the states that continue from it. */
export function statesInOrder(states: WorldState[]): WorldState[] {
  const kids = new Map<string | null, WorldState[]>()
  for (const st of states) kids.set(st.parent_state, [...(kids.get(st.parent_state) ?? []), st])
  const ids = new Set(states.map((st) => st.ep_id))
  const out: WorldState[] = []
  const walk = (st: WorldState) => { out.push(st); for (const k of kids.get(st.ep_id) ?? []) walk(k) }
  for (const st of states) if (!st.parent_state || !ids.has(st.parent_state)) walk(st)
  return out
}

const numbering = new WeakMap<World, Map<string, number>>()

/** A situation's name everywhere it shows: "Build" for the build, else "Situation N", numbered
 *  down the timeline. Model-written titles and request openings read as noise, so none are used. */
export function situationName(sit: Pick<WorldSituation, "name" | "kind">, world?: World): string {
  if (sit.kind === "build_world") return "Build"
  if (!world) return "Situation"
  let numbers = numbering.get(world)
  if (!numbers) {
    numbers = new Map()
    for (const st of statesInOrder(world.states)) {
      for (const name of st.situations) {
        if (world.situations.find((x) => x.name === name)?.kind !== "build_world") numbers.set(name, numbers.size + 1)
      }
    }
    numbering.set(world, numbers)
  }
  const n = numbers.get(sit.name)
  return n ? `Situation ${n}` : "Situation"
}

/** What a situation asks for: its description, else the request the actors were given. */
export function situationBrief(sit: Pick<WorldSituation, "description" | "request">): string {
  return (sit.description || sit.request || "").trim()
}

/** An actor's name in a situation: its brief's name, else its alias, else its role. */
export function situationActorName(sit: Pick<WorldSituation, "actors_info" | "actor_names">, id: string): string {
  return sit.actors_info.find((a) => a.id === id)?.name || actorName(id, sit.actor_names)
}

/** The file a situation asks the writer to change, when its payload names one. */
export function situationTarget(sit: Pick<WorldSituation, "pen_scope" | "seed">): string | null {
  const bind = sit.seed?.bind as { target_paths?: string[] } | undefined
  const path = sit.pen_scope?.path ?? bind?.target_paths?.[0]
  return path ? basename(path) : null
}

/** Who speaks first and who the model plays: "Tom Rook → Mara Sen, Iona Vale (model)". */
export function situationCastLine(
  sit: Pick<WorldSituation, "actors_info" | "actor_names" | "opening">,
): string | null {
  const subjects = sit.actors_info.filter((a) => a.cast === "subject")
  const opener = sit.opening ?? sit.actors_info.find((a) => a.cast !== "subject")?.id
  if (!subjects.length || !opener || subjects.some((a) => a.id === opener)) return null
  const played = subjects.map((a) => situationActorName(sit, a.id)).join(", ")
  return `${situationActorName(sit, opener)} → ${played} (model)`
}

export type IndexedRollout = {
  /** 1-based rollout number within the situation (1..N). */
  index: number
  total: number
  rollout: WorldRollout
  group: WorldGroup
  modelLabel: string | null
}

/** Every rollout of a situation in stable 1..N order, with its model as a label. */
export function situationRollouts(sit: Pick<WorldSituation, "groups"> | undefined): IndexedRollout[] {
  if (!sit) return []
  const flat: { rollout: WorldRollout; group: WorldGroup }[] = []
  for (const g of sit.groups) {
    for (const r of g.rollouts) flat.push({ rollout: r, group: g })
  }
  const total = flat.length
  return flat.map(({ rollout, group }, i) => ({
    index: i + 1,
    total,
    rollout,
    group,
    modelLabel: group.endpoint || group.model || null,
  }))
}

export function rolloutIndex(
  sit: Pick<WorldSituation, "groups"> | undefined,
  epId: string,
): IndexedRollout | null {
  return situationRollouts(sit).find((item) => item.rollout.ep_id === epId) ?? null
}

/** One canonical rollout name everywhere: "rollout 1", or with model "rollout 1 · gemma-4-26b". */
export function rolloutName(
  sit: Pick<WorldSituation, "groups"> | undefined,
  epId: string,
  opts?: { withModel?: boolean },
): string {
  const hit = rolloutIndex(sit, epId)
  if (!hit) return epId.split(".").at(-1) ?? epId
  const base = `rollout ${hit.index}`
  return opts?.withModel && hit.modelLabel ? `${base} · ${hit.modelLabel}` : base
}

/** Short situation label for the world path ("Build", "S1", "S2", ...). */
export function situationShortName(sit: Pick<WorldSituation, "name" | "kind">, world?: World): string {
  if (sit.kind === "build_world") return "Build"
  const full = situationName(sit, world)
  const m = full.match(/^Situation\s+(\d+)$/)
  return m ? `S${m[1]}` : full
}

/** Short task kind label for overview rows. */
export function taskKindShort(kind: string): string {
  if (kind === "roleplay") return "roleplay"
  if (kind === "advance_scene") return "advance scene"
  if (kind === "repair_story") return "repair story"
  if (kind === "build_world") return "build world"
  return readable(kind).toLowerCase()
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

/** A state's name everywhere it shows: "Initial state", "Built world", or the rollout it
 *  continues from. */
export function stateLabel(state: WorldState, world?: World): string {
  if (state.kind === "root") return "Initial state"
  if (world && state.ep_id === world.build_rollout) return "Built world"
  if (world) {
    const made = world.situations.find((s) => s.groups.some((g) => g.rollouts.some((r) => r.ep_id === state.ep_id)))
    if (made) return `${situationName(made, world)} · ${rolloutName(made, state.ep_id)}`
    if (state.rollout_of) {
      const sit = world.situations.find((s) => s.name === state.rollout_of)
      const base = sit ? situationName(sit, world) : readable(state.rollout_of.split("/").at(-1) ?? state.rollout_of)
      const suffix = state.ep_id.split(".").at(-1) ?? ""
      return suffix ? `${base} ${suffix}` : base
    }
  }
  return state.ep_id.split("/").at(-1) ?? state.ep_id
}

export const TASK_KIND_INFO: Record<string, { label: string; summary: string }> = {
  roleplay: {
    label: "Multi-actor roleplay",
    summary:
      "Plays multiple characters in a live scene with separate knowledge and file access, testing voice, continuity, and private-information boundaries.",
  },
  advance_scene: {
    label: "Advance scene",
    summary:
      "Continues a manuscript scene from the current world state while honoring established canon, character knowledge, and author direction.",
  },
  build_world: {
    label: "Build world",
    summary: "Turns a list of ideas into a story project: setting, cast, voices, timeline, outline, private notes and an opening scene.",
  },
  repair_story: {
    label: "Repair sprawling story",
    summary:
      "Refocuses a drifting outline, open threads, and scene draft around a tighter dramatic question without breaking canon.",
  },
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

export function rubricPath(name: string, doc?: RubricDoc): string {
  return doc?.path || `judges/rubrics/${name}.md`
}

/** A rubric's text without its `# Title` line, for places that already show the title. */
export function rubricBody(markdown: string): string {
  return markdown.replace(/^#\s[^\n]*\n+/, "")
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

/** Short error summary when a world's build failed without producing a completed rollout. */
export function buildErrorSummary(world?: World): string | null {
  if (!world) return null
  const buildErr = world.errors?.find((e) => e.phase === "build" && e.severity === "error")
  if (buildErr?.summary) return buildErr.summary
  if (world.status === "error" && world.error) return world.error
  if (world.status === "error") return "Build error"
  return null
}

/** Human-readable reasons why a rollout dot is marked "!" (empty when clean). */
export function rolloutProblems(r: WorldRollout, world?: World): string[] {
  const reasons: string[] = []
  if (r.status === "truncated" || r.ended_by === "truncated") {
    reasons.push("cut off")
  }
  if (r.status === "failed" || r.failure) {
    reasons.push(r.failure ? `error: ${r.failure}` : "failed")
  } else if (
    world?.errors?.some(
      (e) => e.ep_id === r.ep_id && e.severity === "error" && (e.phase === "rollout" || e.phase === "build"),
    )
  ) {
    reasons.push("run error")
  }
  const judgeReasons = new Set<string>()
  let hasScorerError = false
  for (const sc of Object.values(r.scores ?? {})) {
    if (sc.error) hasScorerError = true
    for (const reasonsMap of Object.values(sc.unscored ?? {})) {
      for (const reason of unscoredProblems(reasonsMap)) {
        judgeReasons.add(unscoredLabel(reason).toLowerCase())
      }
    }
  }
  if (judgeReasons.size > 0) {
    reasons.push(`judge failed: ${[...judgeReasons].join(", ")}`)
  } else if (hasScorerError) {
    reasons.push("judge failed")
  }
  if (world && r.ep_id === world.build_rollout && world.gate?.passed === false) {
    const failed = world.gate.failed_checks.length ? `: ${world.gate.failed_checks.join(", ")}` : ""
    reasons.push(`gate failed${failed}`)
  }
  return reasons
}

/** Human-readable reasons why a state is marked (empty when clean). */
export function stateProblems(state: WorldState, world?: World): string[] {
  if (!world) return []
  const reasons: string[] = []
  if (state.ep_id === world.build_rollout && world.gate?.passed === false) {
    const failed = world.gate.failed_checks.length ? `: ${world.gate.failed_checks.join(", ")}` : ""
    reasons.push(`gate failed${failed}`)
  }
  if (state.kind === "root" && !world.build_rollout) {
    const err = buildErrorSummary(world)
    if (err) reasons.push(`build error: ${err}`)
  }
  return reasons
}

export function normalizeRecipients(to?: string[] | string): string[] {
  if (!to) return []
  return Array.isArray(to) ? to : [to]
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
