// World Detail: overview (vertical timeline), reader (rollout or state), or compare.
import { useQuery } from "@tanstack/react-query"
import { useParams, useSearch } from "@tanstack/react-router"
import { useEffect } from "react"

import { worldQuery } from "@/lib/api"
import { WorldCompare } from "@/screens/world-compare"
import { WorldOverview } from "@/screens/world-overview"
import { WorldReader } from "@/screens/world-reader"

const FROM = "/worlds/$world" as const

export function WorldScreen() {
  const { world } = useParams({ from: FROM })
  const search = useSearch({ from: FROM })
  const { judges } = search
  const { data, error } = useQuery(worldQuery(world, judges))

  // Strip params that validateSearch dropped from the address bar so stale params don't linger.
  useEffect(() => {
    const raw = new URLSearchParams(window.location.search)
    let dirty = false
    for (const key of [...raw.keys()]) {
      if ((search as Record<string, unknown>)[key] === undefined) {
        raw.delete(key)
        dirty = true
      }
    }
    if (dirty) {
      const qs = raw.toString()
      window.history.replaceState(
        window.history.state,
        "",
        qs ? `${window.location.pathname}?${qs}` : window.location.pathname,
      )
    }
  }, [search])

  return (
    <div className="h-[calc(100dvh-var(--app-nav-height))] min-w-0">
      {search.ep !== undefined && search.compare !== undefined ? (
        <WorldCompare worldName={world} world={data} search={search} judges={judges} />
      ) : search.ep !== undefined || search.state !== undefined ? (
        <WorldReader worldName={world} world={data} worldError={error ?? undefined} search={search} judges={judges} />
      ) : (
        <WorldOverview worldName={world} judges={judges} />
      )}
    </div>
  )
}
