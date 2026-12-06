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

export type WorldsSearch = { batch?: string; status?: "passed" | "failed" | "error" | "unchecked" }

export const worldsRoute = createRoute({
  getParentRoute: () => root,
  path: "worlds",
  validateSearch: (s: Record<string, unknown>): WorldsSearch => ({
    batch: str(s.batch),
    status: s.status === "passed" || s.status === "failed" || s.status === "error" || s.status === "unchecked" ? s.status : undefined,
  }),
  component: WorldsScreen,
})

export const trainingRoute = createRoute({
  getParentRoute: () => root,
  path: "training",
  validateSearch: (s: Record<string, unknown>) => ({ run: str(s.run) }) as { run?: string },
  component: TrainingScreen,
})

const errors = createRoute({
  getParentRoute: () => root,
  path: "errors",
  component: ErrorsScreen,
})

const SIDE_TABS = new Set(["conversation", "findings", "gate", "situations"])

function worldSearch(s: Record<string, unknown>): WorldSearch {
  const tab = typeof s.tab === "string" && SIDE_TABS.has(s.tab) ? (s.tab as WorldSideTab) : undefined
  const ep = str(s.ep)
  return {
    state: ep ? undefined : str(s.state),
    ep,
    compare: str(s.compare),
    tab,
    file: str(s.file),
    mode: s.mode === "diff" ? "diff" : undefined,
    actor: str(s.actor),
    verdict: str(s.verdict),
    open: ep ? undefined : str(s.open),
  }
}

// A library world: its overview (/worlds/$world), a state (?state=), a rollout (?ep=),
// or two rollouts side by side (?ep=&compare=).
export type WorldSideTab = "conversation" | "findings" | "gate" | "situations"

export type WorldSearch = {
  /** the selected state in the reader */
  state?: string
  /** the selected rollout in the reader */
  ep?: string
  compare?: string
  tab?: WorldSideTab
  /** the open file path in the writing pane */
  file?: string
  /** file view mode: read (default, omitted) or diff */
  mode?: "diff"
  actor?: string
  verdict?: string
  /** what a state's Placed here pane has open: a situation's name or a Task Maker run's ep_id */
  open?: string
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
}
