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
import { worldsQuery } from "@/lib/api"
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
  beforeLoad: async ({ context }) => {
    const worlds = await context.queryClient.ensureQueryData(worldsQuery)
    if (worlds.length) throw redirect({ to: "/world/$world", params: { world: worlds[0].name } })
  },
  component: NotFound,
})

// A library world: world-state overview & KB explorer (/world/$world), rollout workbench (?ep=),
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
  path: "world/$world",
  validateSearch: (s: Record<string, unknown>): WorldSearch => ({
    state: str(s.state),
    kb: str(s.kb),
    ep: str(s.ep),
    compare: str(s.compare),
    actor: str(s.actor),
    tab: s.tab === "kb" || s.tab === "judging" ? s.tab : undefined,
    wtab: s.wtab === "situations" || s.wtab === "kb" ? s.wtab : undefined,
    verdict: str(s.verdict),
    rubric: str(s.rubric),
  }),
  component: WorldScreen,
})

const tree = root.addChildren([index, worldRoute])

export const router = createRouter({ routeTree: tree, context: { queryClient }, defaultPreload: "intent", scrollRestoration: true })

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router
  }
}
