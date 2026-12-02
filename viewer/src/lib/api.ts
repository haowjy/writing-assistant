// The JSON the server (`src/writing_assistant/cli/view.py`) answers with, and one query per
// endpoint. The page asks for one thing at a time: a run is never fetched whole.
import { queryOptions } from "@tanstack/react-query"

export type RunSummary = {
  name: string
  suite?: string
  endpoint?: string
  model?: string
  split?: string
  started?: string
  profiles?: string[]
  episodes?: number
  twins?: number
  /** episodes a run is still playing, or a killed run left: shown nowhere, counted here */
  open?: number
  judged?: string[]
  guardrails?: string
}

export type ReportRow = {
  metric: string
  mean: number | null
  n: number
  unflagged: number | null
  refused: number | null
  ungated: boolean
  notes: string[]
}

export type ReportGroup = {
  key: { kind: string; condition: string }
  counts: Record<string, number>
  missing: Record<string, Record<string, number>>
  rows: ReportRow[]
  left_out: string[]
  absent: { metric: string; reason: string; n: number }[]
}

export type Report = {
  info: Record<string, unknown> & { served?: Record<string, string[]>; spent_usd?: Record<string, number> }
  header: string[]
  groups: ReportGroup[]
  profile: string
  profiles: string[]
}

export type EpisodeItem = {
  ep_id: string
  task_id: string
  kind: string
  condition: string
  status: string
  failure: string | null
  row: Record<string, string | number>
  metrics: Record<string, number>
  not_scored: string | null
  no_output: string[]
  words: number
}

export type DiffLine = [op: " " | "-" | "+" | "@", text: string]

export type Shown = {
  against: string | null
  lines: DiffLine[]
  files: { path: string; lines: DiffLine[] }[]
  removed: string[]
  added: string[]
}

export type EvidenceRef = {
  path?: string
  revision?: number
  [k: string]: unknown
}

export type Judgment = {
  id: string
  metric: string
  question: string
  /** the judge's answer: yes/no, or a probability for A/B items, or 0/1/2 for criterion; null when unscored */
  model: boolean | number | null
  unscored: string | null
  judge: { use?: string; endpoint?: string; model?: string; prompt_version?: string; [k: string]: unknown } | null
  replies: string[] | null
  about: string
  evidence?: string | null
  evidence_is?: string | null
  context?: string[]
  a?: string
  b?: string
  a_is?: string | null
  b_is?: string | null
  /** a finding of a judge that read the whole rollout: the turns and files it cites */
  rubric?: string
  dimension?: string | null
  evidence_refs?: EvidenceRef[]
  cites?: string[]
  criterion?: string
  covers?: "task" | { turn: number }
  actor?: string | null
  /** legacy name of `actor`, in records written before the rename */
  turn_cites?: { turn: number; note: string }[]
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
  message_count: number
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

export type Scene = {
  mode?: string
  k?: number
  exemplars?: { text: string; [k: string]: unknown }[]
  y_star?: { text: string; [k: string]: unknown }
  beat_sheet?: unknown
}

export type Episode = {
  ep_id: string
  condition: string
  twin_of: string | null
  status: string
  failure: string | null
  actors: Record<string, string>
  actor_names: Record<string, string>
  meta: Record<string, unknown>
  system: Record<string, string>
  written: { label: string; text: string }[]
  turns: Turn[]
  files: { path: string; chars: number; final?: string; initial?: string | null; writers?: string[]; diff?: DiffLine[] | null }[]
  events: EventView[]
  score: Score
  judgments: Judgment[] | null
  shown: Shown
  scene?: Scene
  edit?: { path: string; objection: string | null; diff: DiffLine[] }
}

export type Family = {
  title?: string | null
  description?: string | null
  request?: string | null
  run: RunSummary
  profile: string
  profiles: string[]
  task_id: string
  kind: string
  row: Record<string, string | number>
  split: string
  episodes: Episode[]
  elsewhere: string[]
}

export type TaskItem = { task_id: string; kind: string; split: string; row: Record<string, string | number> }

export type TaskEpisode = {
  ep_id: string
  condition: string
  twin_of: string | null
  parent: string | null
  actors: Record<string, string>
  tools: Record<string, string[]>
  system: Record<string, string>
  shown: Shown
  files: { path: string; chars: number; text: string; readable: string[] }[]
  events: EventView[]
}

export type TaskRow = {
  task_id: string
  suite: string
  kind: string
  split: string
  row: Record<string, unknown>
  error?: string
  episodes?: TaskEpisode[]
  fields?: { field: string; value: unknown; reaches: Record<string, number> }[]
  judged_by?: Record<string, string>
  diagram?: string
}

async function get<T>(path: string, params: Record<string, string | undefined>): Promise<T> {
  const q = new URLSearchParams(Object.entries(params).filter((kv): kv is [string, string] => kv[1] !== undefined))
  const res = await fetch(`/api/${path}?${q}`)
  if (!res.ok) throw new Error((await res.text()) || `${res.status} from /api/${path}`)
  return res.json() as Promise<T>
}

export const runsQuery = queryOptions({ queryKey: ["runs"], queryFn: () => get<RunSummary[]>("runs", {}) })

export const reportQuery = (run: string, judges?: string) =>
  queryOptions({ queryKey: ["report", run, judges], queryFn: () => get<Report>("report", { run, judges }) })

export const episodesQuery = (run: string, judges?: string) =>
  queryOptions({
    queryKey: ["episodes", run, judges],
    queryFn: () => get<{ profile: string; episodes: EpisodeItem[] }>("episodes", { run, judges }),
  })

export const familyQuery = (run: string, ep: string, judges?: string) =>
  queryOptions({ queryKey: ["family", run, ep, judges], queryFn: () => get<Family>("episode", { run, ep, judges }) })

export const tasksQuery = (suite: string, heldOut: boolean) =>
  queryOptions({
    queryKey: ["tasks", suite, heldOut],
    queryFn: () => get<{ suites: string[]; tasks: TaskItem[] }>("tasks", { suite, test: heldOut ? "held-out" : undefined }),
  })

export const taskQuery = (suite: string, id: string, heldOut: boolean) =>
  queryOptions({
    queryKey: ["task", suite, id, heldOut],
    queryFn: () => get<TaskRow>("task", { suite, id, test: heldOut ? "held-out" : undefined }),
  })

export const suitesQuery = queryOptions({ queryKey: ["suites"], queryFn: () => get<string[]>("suites", {}) })

export type KindInfo = {
  kind: string
  title: string
  tests: string
  given: string
  kept: string | null
  arms: Record<string, string>
  twin: string | null
  rows: Record<string, number>
  example: string | null
  diagram: string | null
}

export type Kinds = {
  suite: string
  kinds: KindInfo[]
  metrics: Record<string, string>
  prose: Record<string, string>
  judged_by: Record<string, string>
}

export const kindsQuery = (suite: string) =>
  queryOptions({ queryKey: ["kinds", suite], queryFn: () => get<Kinds>("kinds", { suite }), staleTime: Infinity })

export type CompareRun = {
  run: string
  endpoint: string
  model: string
  profile: string
  episodes: {
    ep_id: string
    condition: string
    twin_of: string | null
    status: string
    failure: string | null
    written: { label: string; text: string }[]
    metrics: Record<string, number>
    not_scored: string | null
    judged: { id: string; metric: string; question: string; model: boolean | number | null; unscored: string | null; about: string }[]
  }[]
}

export const compareQuery = (task: string) =>
  queryOptions({ queryKey: ["compare", task], queryFn: () => get<CompareRun[]>("compare", { task }) })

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
  judge_errors: number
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
  brief_preview: string | null
}

export type WorldSituation = {
  name: string
  suite: string
  kind: string
  task_type?: string | null
  title?: string | null
  description?: string | null
  request: string | null
  parent_ep: string | null
  extra_files: string[]
  actors_info: SituationActor[]
  actor_names: Record<string, string>
  file_acl: Record<string, string[]>
  max_turns: number | null
  rubrics: string[]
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
  endpoint: string | null
  status: string | null
  rollout_of: string | null
}

export type World = Omit<WorldSummary, "situations"> & {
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
  locked: boolean
  readable_by: string[] | null
}

export type WorldKB = {
  ep_id: string
  parent_ep: string | null
  kind: "root" | "situation" | "rollout"
  split: string | null
  actors: Record<string, string>
  actor_names: Record<string, string>
  file_acl: Record<string, string[]>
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
  after: string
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
  file_acl: Record<string, string[]>
  readable_by: Record<string, string[]>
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
  file_acl: Record<string, string[]>
  max_tokens: number | null
  temperature: number | null
}

export type WorldFamily = Family & {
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

export type JudgeInputRecord = {
  ep_id: string
  actor?: string
  turn: number | null
  rubric: string | null
  calls: Omit<RawCallRecord, "ep_id" | "call_idx">[]
}

export const worldsQuery = queryOptions({ queryKey: ["worlds"], queryFn: () => get<WorldSummary[]>("worlds", {}) })

export const worldQuery = (world: string, judges?: string) =>
  queryOptions({ queryKey: ["world", world, judges], queryFn: () => get<World>("world", { world, judges }) })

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

export const judgeRecordQuery = (world: string, ep: string, actor: string, turn?: number, rubric?: string, judges?: string) =>
  queryOptions({
    queryKey: ["judge-record", world, ep, actor, turn ?? null, rubric ?? null, judges ?? null],
    queryFn: () =>
      get<JudgeInputRecord>("judge-record", {
        world,
        ep,
        actor,
        turn: turn !== undefined ? String(turn) : undefined,
        rubric: rubric || undefined,
        judges: judges || undefined,
      }),
  })
