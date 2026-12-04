// World Detail: the world's overview (its states and situations), the files at a state, and its
// rollouts. Each screen inside a world starts its bar with the way back to the overview.
import { useQuery } from "@tanstack/react-query"
import { useParams, useSearch } from "@tanstack/react-router"

import { worldQuery } from "@/lib/api"
import { WorldCompare } from "@/screens/world-compare"
import { WorldOverview } from "@/screens/world-overview"
import { WorldWorkbench } from "@/screens/world-workbench"

const FROM = "/worlds/$world" as const

export function WorldScreen() {
  const { world } = useParams({ from: FROM })
  const search = useSearch({ from: FROM })
  const { judges } = search
  const { data } = useQuery(worldQuery(world, judges))
  const ep = search.ep ?? null
  return (
    <div className="h-[calc(100dvh-var(--app-nav-height))] min-w-0">
      {ep && search.compare ? (
        <WorldCompare worldName={world} world={data} epA={ep} epB={search.compare} judges={judges} />
      ) : ep ? (
        <WorldWorkbench worldName={world} world={data} ep={ep} search={search} judges={judges} />
      ) : (
        <WorldOverview worldName={world} search={search} judges={judges} />
      )}
    </div>
  )
}
