// World route dispatcher: World State Overview & KB (/world/$world), Rollout View (?ep=),
// and Side-by-Side Compare (?ep=&compare=).
import { useQuery } from "@tanstack/react-query"
import { useParams, useSearch } from "@tanstack/react-router"

import { worldQuery } from "@/lib/api"
import { WorldCompare } from "@/screens/world-compare"
import { WorldOverview } from "@/screens/world-overview"
import { WorldWorkbench } from "@/screens/world-workbench"

const FROM = "/world/$world" as const

export function WorldScreen() {
  const { world } = useParams({ from: FROM })
  const search = useSearch({ from: FROM })
  const judges = search.judges as string | undefined
  const { data } = useQuery(worldQuery(world, judges))

  if (search.ep && search.compare) {
    return (
      <WorldCompare
        worldName={world}
        world={data}
        epA={search.ep}
        epB={search.compare}
        judges={judges}
      />
    )
  }

  if (search.ep) {
    return (
      <WorldWorkbench
        worldName={world}
        world={data}
        ep={search.ep}
        search={search}
        judges={judges}
      />
    )
  }

  return <WorldOverview worldName={world} search={search} judges={judges} />
}
