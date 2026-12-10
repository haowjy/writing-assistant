// Every view has a URL. The judge profile (`judges`) rides along on every link; the rest are
// the world screen's own search params.
import { QueryClient } from "@tanstack/react-query"
import {
  createRootRouteWithContext,
  createRoute,
  createRouter,
  redirect,
  retainSearchParams,
} from "@tanstack/react-router"

import { Frame } from "@/components/frame"
import { ErrorsScreen, WorldsScreen } from "@/screens/directories"
import { TrainingScreen } from "@/screens/training"
import { SummaryDashboard } from "@/screens/summary"
import { WorldScreen } from "@/screens/world"
import { NotFound } from "@/screens/not-found"

export const queryClient = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: 1 } } })

type RootSearch = { judges?: string }
const str = (v: unknown) => (typeof v === "string" && v !== "" ? v : undefined)

const root = createRootRouteWithContext<{ queryClient: QueryClient }>()({
  validateSearch: (s: Record<string, unknown>): RootSearch => ({ judges: str(s.judges) }),
  search: { middlewares: [retainSearchParams(["judges"])] },
  component: Frame,
  notFoundComponent: NotFound,
})

const index = createRoute({
  getParentRoute: () => root,
  path: "/",
  component: SummaryDashboard,
})

const summaryAlias = createRoute({
  getParentRoute: () => root,
  path: "summary",
  beforeLoad: () => {
    throw redirect({ to: "/" })
  },
})

export type WorldsSearch = { tag?: string; status?: "passed" | "failed" | "error" | "unchecked" }

export const worldsRoute = createRoute({
  getParentRoute: () => root,
  path: "worlds",
  validateSearch: (s: Record<string, unknown>): WorldsSearch => ({
    tag: str(s.tag) ?? str(s.batch),
    status: s.status === "passed" || s.status === "failed" || s.status === "error" || s.status === "unchecked" ? s.status : undefined,
  }),
  component: WorldsScreen,
})

export type TrainingSearch = {
  run?: string
  tab?: "metrics" | "rollouts"
  ep?: string
  step?: string
  kind?: string
  judged?: "1" | "0"
  world?: string
}

export const trainingRoute = createRoute({
  getParentRoute: () => root,
  path: "training",
  validateSearch: (s: Record<string, unknown>): TrainingSearch => ({
    run: str(s.run),
    tab: s.tab === "metrics" || s.tab === "rollouts" ? s.tab : undefined,
    ep: str(s.ep),
    step: str(s.step),
    kind: str(s.kind),
    judged: s.judged === "1" || s.judged === "0" ? s.judged : undefined,
    world: str(s.world),
  }),
  component: TrainingScreen,
})

const errors = createRoute({
  getParentRoute: () => root,
  path: "errors",
  component: ErrorsScreen,
})

// A library world: its overview (/worlds/$world), a state (?state=), a rollout (?ep=),
// or two rollouts side by side (?ep=&compare=). Each view owns its own search shape.
export type StateTab = "gate" | "situations"
export type RolloutTab = "findings"
export type CompareTab = "kb" | "conversation" | "judging"
export type CompareFileMode = "read" | "diff"

export type WorldOverviewSearch = {
  state?: undefined
  ep?: undefined
  compare?: undefined
}

export type WorldStateSearch = {
  /** the selected state in the reader */
  state: string
  ep?: undefined
  compare?: undefined
  tab?: StateTab
  /** the open file path in the writing pane */
  file?: string
  /** file view mode: read (default, omitted) or diff */
  mode?: "diff"
  /** what a state's Placed here pane has open: a situation's name or a Task Maker run's ep_id */
  open?: string
}

export type WorldRolloutSearch = {
  /** the selected rollout in the reader */
  ep: string
  state?: undefined
  compare?: undefined
  tab?: RolloutTab
  /** the open file path in the writing pane */
  file?: string
  /** file view mode: read (default, omitted) or diff */
  mode?: "diff"
  actor?: string
  verdict?: string
}

export type WorldCompareSearch = {
  ep: string
  compare: string
  state?: undefined
  tab?: CompareTab
  file?: string
  mode?: CompareFileMode
  actor?: string
}

export type WorldSearch =
  | WorldOverviewSearch
  | WorldStateSearch
  | WorldRolloutSearch
  | WorldCompareSearch

export function overviewSearch(judges?: string): WorldOverviewSearch & RootSearch {
  return judges ? { judges } : {}
}

export function stateSearch(p: {
  state: string
  tab?: StateTab
  file?: string
  mode?: "diff"
  open?: string
  judges?: string
}): WorldStateSearch & RootSearch {
  const out: WorldStateSearch & RootSearch = { state: p.state }
  if (p.judges) out.judges = p.judges
  if (p.tab) out.tab = p.tab
  if (p.file) out.file = p.file
  if (p.mode === "diff") out.mode = "diff"
  if (p.tab !== "gate" && p.open) out.open = p.open
  return out
}

export function rolloutSearch(p: {
  ep: string
  tab?: RolloutTab
  file?: string
  mode?: "diff"
  actor?: string
  verdict?: string
  judges?: string
}): WorldRolloutSearch & RootSearch {
  const out: WorldRolloutSearch & RootSearch = { ep: p.ep }
  if (p.judges) out.judges = p.judges
  if (p.verdict) {
    out.tab = "findings"
    out.verdict = p.verdict
  } else if (p.tab === "findings") {
    out.tab = "findings"
  }
  if (p.file) out.file = p.file
  if (p.mode === "diff") out.mode = "diff"
  if (p.actor) out.actor = p.actor
  return out
}

export function compareSearch(p: {
  ep: string
  compare: string
  tab?: CompareTab
  file?: string
  mode?: CompareFileMode
  actor?: string
  judges?: string
}): WorldCompareSearch & RootSearch {
  const out: WorldCompareSearch & RootSearch = { ep: p.ep, compare: p.compare }
  if (p.judges) out.judges = p.judges
  if (p.tab) out.tab = p.tab
  if (p.file) out.file = p.file
  if (p.mode) out.mode = p.mode
  if (p.actor) out.actor = p.actor
  return out
}

// Explicit undefineds clear stripped keys in TanStack Router's search merge.
const CLEAR_WORLD_SEARCH = {
  state: undefined,
  ep: undefined,
  compare: undefined,
  tab: undefined,
  file: undefined,
  mode: undefined,
  actor: undefined,
  verdict: undefined,
  open: undefined,
} as const

function worldSearch(s: Record<string, unknown>): WorldSearch {
  const ep = str(s.ep)
  const compareRaw = str(s.compare)
  // Reject compare without ep, and reject compare === ep.
  const compare = ep && compareRaw && compareRaw !== ep ? compareRaw : undefined

  if (ep && compare) {
    const tab: CompareTab | undefined =
      s.tab === "kb" || s.tab === "conversation" || s.tab === "judging" ? s.tab : undefined
    const mode: CompareFileMode | undefined =
      s.mode === "read" || s.mode === "diff" ? s.mode : undefined
    return {
      ...CLEAR_WORLD_SEARCH,
      ...compareSearch({ ep, compare, tab, file: str(s.file), mode, actor: str(s.actor) }),
    } as WorldCompareSearch
  }

  if (ep) {
    const verdict = str(s.verdict)
    const tab: RolloutTab | undefined = verdict || s.tab === "findings" ? "findings" : undefined
    return {
      ...CLEAR_WORLD_SEARCH,
      ...rolloutSearch({
        ep,
        tab,
        file: str(s.file),
        mode: s.mode === "diff" ? "diff" : undefined,
        actor: str(s.actor),
        verdict,
      }),
    } as WorldRolloutSearch
  }

  const state = str(s.state)
  if (state) {
    const tab: StateTab | undefined =
      s.tab === "gate" || s.tab === "situations" ? s.tab : undefined
    return {
      ...CLEAR_WORLD_SEARCH,
      ...stateSearch({
        state,
        tab,
        file: str(s.file),
        mode: s.mode === "diff" ? "diff" : undefined,
        open: str(s.open),
      }),
    } as WorldStateSearch
  }

  return { ...CLEAR_WORLD_SEARCH } as WorldOverviewSearch
}

export const worldRoute = createRoute({
  getParentRoute: () => root,
  path: "worlds/$world",
  validateSearch: worldSearch,
  component: WorldScreen,
})

const legacyWorld = createRoute({
  getParentRoute: () => root,
  path: "world/$world",
  validateSearch: worldSearch,
  beforeLoad: ({ params, search }) => {
    throw redirect({ to: "/worlds/$world", params, search, replace: true })
  },
})

const tree = root.addChildren([index, summaryAlias, worldsRoute, trainingRoute, errors, worldRoute, legacyWorld])

export const router = createRouter({ routeTree: tree, context: { queryClient }, defaultPreload: "intent", scrollRestoration: true })

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router
  }
  interface HistoryState {
    compareFrom?: string
  }
}
