// World Detail: overview (vertical timeline), reader (rollout or state), or compare.
import { useQuery } from "@tanstack/react-query"
import { useParams, useSearch } from "@tanstack/react-router"

import { worldQuery } from "@/lib/api"
import { WorldCompare } from "@/screens/world-compare"
import { WorldOverview } from "@/screens/world-overview"
import { WorldReader } from "@/screens/world-reader"

const FROM = "/worlds/$world" as const

export function WorldScreen() {
  const { world } = useParams({ from: FROM })
  const search = useSearch({ from: FROM })
  const { judges } = search
  const { data } = useQuery(worldQuery(world, judges))
  const ep = search.ep ?? null
  const state = search.state ?? null
  return (
    <div className="h-[calc(100dvh-var(--app-nav-height))] min-w-0">
      {ep && search.compare ? (
        <WorldCompare worldName={world} world={data} epA={ep} epB={search.compare} judges={judges} />
      ) : ep || state ? (
        <WorldReader worldName={world} world={data} search={search} judges={judges} />
      ) : (
        <WorldOverview worldName={world} judges={judges} />
      )}
    </div>
  )
}
