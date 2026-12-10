// The JSON the server (`src/writing_assistant/cli/view.py`) answers with, and one query per
// endpoint. The page asks for one thing at a time: call records load on demand.
import { queryOptions } from "@tanstack/react-query"

export type DiffLine = [op: " " | "-" | "+" | "@", text: string]

export type Judgment = {
  id: string
  metric: string
  /** the judge's answer: yes/no, or a probability for A/B items, or 0/1/2 for criterion; null when unscored */
  model: boolean | number | null
  unscored: string | null
  rubric?: string
  dimension?: string | null
  evidence_refs?: { path: string; revision: number }[]
  criterion?: string
  covers?: "task" | { turn: number }
  actor?: string | null
  summary?: string | null
  turn_cites?: {
    turn: number
    quote: string
    note: string
    turn_exists: boolean
    unbacked: { quote: string; in_thinking: boolean }[]
  }[]
}

export type ToolCall = {
  name: string
  arguments: unknown
  result: { ok: boolean | null; error: string | null; summary: string; text: string } | null
}

export type Call = {
  call_idx: number
  at_event: number
  actor: string
  endpoint: string
  finish_reason: string | null
  usage: Record<string, number> | null
  reasoning: string | null
  response: string
  tool_calls: ToolCall[]
  served: string | null
  error: unknown
  reasoning_chars: number
  response_chars: number
}

export type Turn = { actor: string; turn_idx: number | null; message: string | null; available_tools: string[]; calls: Call[] }

export type EventView = {
  idx: number
  actor: string
  kind: string
  text: string
  seen_by: string[]
  turn_idx?: number
  to?: string[] | string
  path?: string
  rev?: number
  tool_name?: string
}

export type Score = {
  not_scored?: string
  metrics?: Record<string, number>
  prose?: Record<string, number>
  counts?: Record<string, number>
  code?: string
}

export type Episode = {
  ep_id: string
  status: string
  failure: string | null
  actors: Record<string, string>
  actor_names: Record<string, string>
  meta: Record<string, unknown>
  system: Record<string, string>
  turns: Turn[]
  events: EventView[]
  score: Score
  judgments: Judgment[]
}

async function get<T>(path: string, params: Record<string, string | undefined>): Promise<T> {
  const q = new URLSearchParams(Object.entries(params).filter((kv): kv is [string, string] => kv[1] !== undefined))
  const res = await fetch(`/api/${path}?${q}`)
  if (!res.ok) throw new Error((await res.text()) || `${res.status} from /api/${path}`)
  return res.json() as Promise<T>
}

// -- a library world: its situations, their groups of rollouts, and one rollout ------------------

export type WorldSummary = {
  name: string
  split: string | null
  situations: number
  rollouts: number
  profiles: string[]
}

/** a rubric's prompt as the judges read it, from `judges/rubrics/<name>.md` */
export type RubricDoc = { title: string; markdown: string; path: string }

/** the judge's raw points behind a normalized metric; `count` findings were summed */
export type MetricPoints = { value: number; max: number; count?: number; note?: string | null }

export type WorldRolloutScore = {
  metrics: Record<string, number>
  /** metric -> raw points, keyed like `metrics` */
  points?: Record<string, MetricPoints>
  not_scored: string | null
  judged: boolean
  error: boolean
  /** metric -> {why the judge gave no score: how many items} */
  unscored: Record<string, Record<string, number>>
}

export type WorldRollout = {
  ep_id: string
  status: string
  failure: string | null
  ended_by: string | null
  words: number
  turns: number
  calls: number
  input_tokens: number
  output_tokens: number
  finish_reasons: Record<string, number>
  tool_calls: number
  tool_errors: number
  files_changed: string[]
  /** directed `say` events: lines only some actors heard */
  private_lines?: number
  has_thinking: boolean
  /** rubric -> what the rollout scored under it */
  scores: Record<string, WorldRolloutScore>
}

export type MetricStat = {
  mean: number
  min: number
  max: number
  n: number
}

export type WorldGroupStats = {
  completed: number
  truncated: number
  failed: number
  calls: number
  input_tokens: number
  output_tokens: number
  tool_errors: number
}

export type WorldGroup = {
  group: string
  size: number | null
  round: string | null
  endpoint: string | null
  model: string | null
  run: string | null
  cast: Record<string, string>
  stats: WorldGroupStats
  metric_stats: Record<string, Record<string, MetricStat>>
  rollouts: WorldRollout[]
}

export type SituationActor = {
  id: string
  name: string | null
  cast: string
  reads: string[]
  heard_by: string[] | null
  brief: string | null
}

export type WorldSituation = {
  name: string
  suite: string
  kind: string
  title?: string | null
  description?: string | null
  request: string | null
  parent_ep: string | null
  extra_files: string[]
  actors_info: SituationActor[]
  actor_names: Record<string, string>
  max_turns: number | null
  rubrics: string[]
  // What the Task Maker set up; null on hand-written situations.
  /** the actor who says `request` */
  opening?: string | null
  /** follow-up lines a scripted actor says, in order */
  script?: { say: string; to?: string[] }[] | null
  /** the questions the request_met judge asks */
  request_met?: string[] | null
  reference_notes?: string | null
  pen_scope?: { mode: string; path?: string; before_anchor?: string; after_anchor?: string } | null
  /** e.g. must_leave_unchanged: paths, must_not_contain: strings */
  deterministic_checks?: Record<string, string[]> | null
  /** a fact the subject must not reveal (the leak judge checks it) */
  secret?: { path: string; quote: string } | null
  seed?: Record<string, unknown> | null
  tags?: string[] | null
  /** the Task Maker run that proposed it */
  proposed_by?: string | null
  files: string[]
  groups: WorldGroup[]
}

export type WorldRoot = {
  ep_id: string
  files: string[]
  split: string | null
}

export type WorldState = {
  ep_id: string
  kind: "root" | "rollout"
  parent_state: string | null
  depth: number
  files_count: number
  situations: string[]
  /** Task Maker runs that proposed situations at this state */
  proposals: { ep_id: string; kept: number; dropped: number; model: string | null }[]
  endpoint: string | null
  status: string | null
  rollout_of: string | null
}

export type World = Omit<WorldSummary, "situations"> & {
  title?: string
  status?: "ok" | "gate_fail" | "error"
  endpoint?: string | null
  mode?: string | null
  words?: number | null
  gate?: { passed: boolean; checks: Record<string, boolean>; failed_checks: string[] } | null
  error?: string | null
  build_rollout?: string | null
  errors?: SummaryError[]
  profile: string
  rubrics: string[]
  rubric_docs?: Record<string, RubricDoc>
  root: WorldRoot | null
  states: WorldState[]
  situations: WorldSituation[]
}

export type WorldKBFile = {
  path: string
  text: string
  chars: number
  created: boolean
  changed: boolean
  diff: DiffLine[] | null
}

export type WorldKB = {
  ep_id: string
  parent_ep: string | null
  kind: "root" | "situation" | "rollout"
  split: string | null
  actors: Record<string, string>
  actor_names: Record<string, string>
  files: WorldKBFile[]
}

export type RubricJudgeMeta = {
  use?: string
  endpoint?: string
  model?: string
  prompt_version?: string
  [k: string]: unknown
}

export type RubricScore = {
  metrics?: Record<string, number>
  /** metric -> raw points, keyed like `metrics` */
  points?: Record<string, MetricPoints>
  prose?: Record<string, number>
  counts?: Record<string, number>
  not_scored?: string
  judges: RubricJudgeMeta[]
  scored_at: string | null
  code: string | null
  error: boolean
}

export type WorkspaceWrite = {
  event_idx: number
  turn_idx: number | null
  actor: string
  path: string
  rev: number | null
  created: boolean
  before: string | null
  after: string | null
  diff: DiffLine[]
}

export type WorkspaceRead = {
  event_idx: number
  turn_idx: number | null
  actor: string
  path: string
  ok: boolean | null
}

export type WorkspaceHistory = {
  initial_files: Record<string, string>
  final_files: Record<string, string>
  writes: WorkspaceWrite[]
  reads: WorkspaceRead[]
}

export type CastEntry = string | { endpoint?: string | null; model?: string | null }

export type WorldEpisodeMeta = {
  group: string | null
  group_size: number | null
  round: string | null
  endpoint: string | null
  model: string | null
  run: string | null
  cast: Record<string, CastEntry>
  ended_by: string | null
  max_turns: number | null
  rollout_of: [string, number] | null
  heard_by: Record<string, string[]>
  max_tokens: number | null
  temperature: number | null
}

export type ProposeDraft = {
  attempt: number
  turn_idx: number
  verdict: "kept" | "dropped"
  task_id: string | null
  title: string | null
  reason: string | null
  plausibility: { issue: string; reason: string } | null
}

/** A Task Maker run: each slot it filled, with every draft it wrote for it. */
export type ProposeRun = {
  position: string
  kept: number
  dropped: number
  slots: { slot_index: number; slot: string | null; reused: boolean; kind: string; seed: Record<string, unknown> | null; task_id: string | null; attempts: ProposeDraft[] }[]
}

export type WorldFamily = {
  task_id: string
  /** set only on a Task Maker run */
  propose?: ProposeRun | null
  kind: string
  title: string | null
  description: string | null
  request: string | null
  profile: string
  profiles: string[]
  episodes: Episode[]
  rubrics: string[]
  rubric_docs?: Record<string, RubricDoc>
  rubric_scores: Record<string, RubricScore>
  workspace: WorkspaceHistory
  world_meta: WorldEpisodeMeta
}

export type RawCallPart = {
  part_kind: string
  content?: unknown
  tool_call_id?: string
  tool_name?: string
  args?: unknown
}

export type RawCallMessage = {
  kind: "request" | "response"
  parts: RawCallPart[]
}

export type RawCallRecord = {
  ep_id: string
  call_idx: number
  actor: string
  turn_idx: number | null
  at_event: number
  endpoint: string
  finish_reason: string | null
  usage: Record<string, number> | null
  tools_advertised: string[]
  request: RawCallMessage[]
  model_response: RawCallMessage | null
  history: RawCallMessage[] | null
  context?: RawCallMessage[]
  reasoning: string | null
  response: string
  tool_calls: { id?: string; name?: string; arguments?: unknown }[]
  ext: Record<string, unknown>
}

export type JudgeRecord = {
  ep_id: string
  rubric: string
  actor: string
  turn: number | null
  calls: Omit<RawCallRecord, "ep_id" | "call_idx">[]
}

// -- single-load summary dashboard (/api/summary) ------------------------------------------------

export type SummaryWorld = WorldSummary & {
  title: string
  batch: string
  tags?: string[]
  status: "ok" | "gate_fail" | "error"
  endpoint: string | null
  model: string | null
  depth: string | null
  mode: string | null
  words: number | null
  at: string | null
  build_rollout?: string | null
  gate: { passed: boolean; checks: Record<string, boolean>; failed_checks: string[] } | null
  error: string | null
}

export type SummaryRollout = {
  world: string
  ep_id: string
  situation: string
  at: string | null
}

export type SummaryTrainingStep = {
  step: number
  loss: number | null
  reward: number | null
  kl: number | null
}

export type SummaryTraining = {
  name: string
  path: string
  status: "completed" | "running" | "failed"
  /** the curve: at most ~480 steps, each bucket's lowest and highest values kept */
  steps: SummaryTrainingStep[]
  step_count: number
  latest: SummaryTrainingStep | null
  wandb_url: string | null
  total_steps: number | null
  rollouts: SummaryRollout[]
}

export type SummaryError = {
  id: string
  source: "world" | "build" | "proposal" | "run" | "training"
  phase: "build" | "gate" | "propose" | "rollout" | "train"
  severity: "error" | "warn"
  world: string | null
  run: string | null
  ep_id: string | null
  kind: string
  summary: string
  detail: string
  at: string | null
}

export type ErrorPhase = SummaryError["phase"]

export type SummaryResponse = {
  library: string
  worlds: SummaryWorld[]
  training: SummaryTraining[]
  /** the latest few issues, `detail` cut short; `errorsQuery` pages through them all */
  recent_issues: ErrorIssue[]
  errors_by_phase: Partial<Record<ErrorPhase, number>>
  wandb_url: string | null
  current_rollout: SummaryRollout | null
  latest_rollouts: SummaryRollout[]
  exports: { name: string; rows: number }[]
  /** `broken`: worlds whose build errored; the rest of `total` are not checked yet */
  batches: { name: string; passed: number; failed: number; broken: number; total: number }[]
  counts: {
    worlds_total: number
    worlds_passed: number
    situations_total: number
    worlds_failed: number
    worlds_broken: number
    errors_total: number
    /** issues: errors of one phase and one message, numbers aside */
    error_kinds: number
    grpo_rollouts_total?: number
  }
}

export const summaryQuery = queryOptions({
  queryKey: ["summary"],
  queryFn: () => get<SummaryResponse>("summary", {}),
  refetchInterval: 30_000,
})

/** what the app bar shows on every screen: small enough to poll */
export const countsQuery = queryOptions({
  queryKey: ["counts"],
  queryFn: () => get<{ library: string; errors_total: number }>("counts", {}),
  refetchInterval: 30_000,
})

/** One error message in one phase (numbers aside), and every place it happened. */
export type ErrorIssue = {
  key: string
  count: number
  first_at: string | null
  /** newest first: each place's latest error and how often it happened there */
  places: { error: SummaryError; count: number }[]
}

export type ErrorsPage = {
  /** issues matching every filter */
  total: number
  /** errors in those issues */
  events: number
  /** errors of the world asked for (all worlds when none), by phase, before the phase and search filters */
  by_phase: Partial<Record<ErrorPhase, number>>
  offset: number
  issues: ErrorIssue[]
}

/** Each place's latest error, newest issue first. */
export const latestErrors = (page: ErrorsPage | undefined): SummaryError[] =>
  page?.issues.flatMap((i) => i.places.map((p) => p.error)) ?? []

export const errorsQuery = (filters: { world?: string; phase?: string; q?: string; limit?: number }, enabled = true) =>
  queryOptions({
    queryKey: ["errors", filters.world ?? "", filters] as const,
    queryFn: () =>
      get<ErrorsPage>("errors", {
        world: filters.world,
        phase: filters.phase || undefined,
        q: filters.q || undefined,
        limit: filters.limit ? String(filters.limit) : undefined,
      }),
    // keep the list on screen while a search or a longer page loads, not another world's
    placeholderData: (previous, query) => (query?.queryKey[1] === (filters.world ?? "") ? previous : undefined),
    refetchInterval: 30_000,
    enabled,
  })

export type TrainingPage = { name: string; total: number; offset: number; steps: SummaryTrainingStep[] }

/** a run's latest `limit` steps, latest first */
export const trainingStepsQuery = (run: string, limit: number) =>
  queryOptions({
    queryKey: ["training", run, limit],
    queryFn: () => get<TrainingPage>("training", { run, limit: String(limit) }),
    placeholderData: (previous, query) => (query?.queryKey[1] === run ? previous : undefined),
    refetchInterval: 30_000,
  })

export const worldsQuery = queryOptions({ queryKey: ["worlds"], queryFn: () => get<SummaryWorld[]>("worlds", {}) })

export const worldQuery = (world: string, judges?: string) =>
  queryOptions({
    queryKey: ["world", world, judges],
    queryFn: () => get<World>("world", { world, judges }),
    retry: false,
  })

export const worldKbQuery = (world: string, at?: string) =>
  queryOptions({
    queryKey: ["world-kb", world, at ?? null],
    queryFn: () => get<WorldKB>("world-kb", { world, at }),
  })

export const rolloutQuery = (world: string, ep: string, judges?: string) =>
  queryOptions({ queryKey: ["rollout", world, ep, judges], queryFn: () => get<WorldFamily>("episode", { world, ep, judges }) })

export const callQuery = (world: string, ep: string, call: number, full = false) =>
  queryOptions({
    queryKey: ["call", world, ep, call, full],
    queryFn: () => get<RawCallRecord>("call", { world, ep, call: String(call), full: full ? "1" : undefined }),
  })

export const judgeRecordQuery = (world: string, ep: string, rubric: string, actor: string, turn?: number, judges?: string) =>
  queryOptions({
    queryKey: ["judge-record", world, ep, rubric, actor, turn ?? null, judges ?? null],
    queryFn: () =>
      get<JudgeRecord>("judge-record", {
        world,
        ep,
        rubric,
        actor,
        turn: turn !== undefined ? String(turn) : undefined,
        judges: judges || undefined,
      }),
  })

// -- Halo GRPO training rollouts (/api/training-rollouts, /api/training-rollout) -----------------

export type GrpoPenalty = { key: string; name: string; value: number }

export type GrpoTurnBlock =
  | { type: "text"; text: string }
  | { type: "reasoning"; text: string }
  | {
      type: "tool_call"
      name: string
      tool: string
      args: unknown
      raw?: string
      diff?: { path?: string | null; old?: string | null; new?: string | null }
      write?: { path?: string | null; content: string }
    }
  | {
      type: "tool_result"
      ok: boolean | null
      error?: string
      matches?: { path: string; line: number | null; text: string }[]
      files?: { path: string; words?: number | null; readonly?: boolean; lines?: number | null; rev?: number | null }[]
      fields?: Record<string, unknown>
      prose?: { key: string; text: string }[]
      raw?: string
    }

export type GrpoTurn = {
  idx: number
  role: "user" | "assistant" | "tool" | "system"
  text: string
  blocks: GrpoTurnBlock[]
}

export type GrpoVisibleMessage = {
  idx: number
  role: "user" | "assistant"
  text: string
}

export type GrpoEdit = {
  turn_idx: number
  tool: string
  path: string | null
  old: string | null
  new: string | null
  content: string | null
  args: unknown
}

export type GrpoRolloutSummary = {
  id: string
  run: string
  step: number
  rank: number
  idx: number
  group: number
  world: string | null
  situation_id: string | null
  kind: string | null
  title: string | null
  prompt_preview: string
  reward: number
  advantage: number
  reward_components: Record<string, number>
  penalties: GrpoPenalty[]
  judged: boolean
  turns_count: number
  edits_count: number
  visible_count: number
}

export type GrpoRolloutDetail = GrpoRolloutSummary & {
  prompt: string
  task: Record<string, unknown> | null
  reward_details: Record<string, string>
  turns: GrpoTurn[]
  visible_messages: GrpoVisibleMessage[]
  edits: GrpoEdit[]
  files: Record<string, string>
}

export type GrpoRolloutsResponse = {
  available: boolean
  error: string | null
  total: number
  all_total: number
  runs: string[]
  steps: number[]
  kinds: string[]
  worlds: string[]
  rollouts: GrpoRolloutSummary[]
}

export type GrpoRolloutFilters = {
  run?: string
  step?: string
  kind?: string
  world?: string
  situation_id?: string
  judged?: "1" | "0"
}

export const trainingRolloutsQuery = (filters: GrpoRolloutFilters = {}, enabled = true) =>
  queryOptions({
    queryKey: ["training-rollouts", filters] as const,
    queryFn: () =>
      get<GrpoRolloutsResponse>("training-rollouts", {
        run: filters.run || undefined,
        step: filters.step || undefined,
        kind: filters.kind || undefined,
        world: filters.world || undefined,
        situation_id: filters.situation_id || undefined,
        judged: filters.judged || undefined,
      }),
    refetchInterval: 30_000,
    enabled,
  })

export const trainingRolloutDetailQuery = (id: string | undefined) =>
  queryOptions({
    queryKey: ["training-rollout", id ?? ""] as const,
    queryFn: () => get<GrpoRolloutDetail>("training-rollout", { id }),
    enabled: Boolean(id),
  })
