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

function worldSearch(s: Record<string, unknown>): WorldSearch {
  return {
    state: str(s.state),
    kb: str(s.kb),
    ep: str(s.ep),
    compare: str(s.compare),
    actor: str(s.actor),
    tab: s.tab === "kb" || s.tab === "judging" ? s.tab : undefined,
    wtab: s.wtab === "situations" || s.wtab === "kb" ? s.wtab : undefined,
    verdict: str(s.verdict),
    rubric: str(s.rubric),
  }
}

// A library world: world-state overview & KB explorer (/worlds/$world), rollout workbench (?ep=),
// and side-by-side compare (?ep=&compare=).
export type WorldRolloutTab = "kb" | "judging"
export type WorldViewTab = "situations" | "kb"

export type WorldSearch = {
  state?: string
  kb?: string
  ep?: string
  compare?: string
  actor?: string
  tab?: WorldRolloutTab
  wtab?: WorldViewTab
  verdict?: string
  /** a rubric to scroll to on the Judging tab */
  rubric?: string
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
