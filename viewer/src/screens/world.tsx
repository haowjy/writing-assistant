// World Detail: the world's timeline of states and situations, its files, and its rollouts.
import { useQuery } from "@tanstack/react-query"
import { Link, useParams, useSearch } from "@tanstack/react-router"
import { FileText, MessagesSquare } from "lucide-react"

import { worldQuery } from "@/lib/api"
import { cn } from "@/lib/utils"
import type { WorldSearch } from "@/router"
import { WorldCompare } from "@/screens/world-compare"
import { WorldOverview } from "@/screens/world-overview"
import { WorldWorkbench } from "@/screens/world-workbench"
import { worldStateView } from "@/screens/world/utils"

const FROM = "/worlds/$world" as const

export function WorldScreen() {
  const { world } = useParams({ from: FROM })
  const search = useSearch({ from: FROM })
  const { judges } = search
  const { data } = useQuery(worldQuery(world, judges))
  const build = data?.build_rollout
  // Every world opens on its situations; the build is one click away, for worlds that had one.
  const ep = search.ep ?? null
  const active = !ep && (search.wtab === "kb" || search.kb) ? "Files" : "Overview"
  const at = data && worldStateView(data, search.state)
  const sections: { label: string; count?: number; search: WorldSearch; icon: typeof FileText }[] = [
    { label: "Overview", count: data?.situations.length, search: {}, icon: MessagesSquare },
    { label: "Files", count: at?.fileCount, search: { wtab: "kb", state: build ?? undefined }, icon: FileText },
  ]

  return (
    <div className={cn(
      "grid h-[calc(100dvh-var(--app-nav-height))] min-w-0 grid-cols-1",
      "grid-rows-[auto_minmax(0,1fr)] md:grid-cols-[9rem_minmax(0,1fr)] md:grid-rows-1",
    )}>
      <nav aria-label="World sections" className="flex gap-1 border-b bg-card p-2 md:flex-col md:border-r md:border-b-0">
          {sections.map(({ label, count, search: target, icon: Icon }) => (
            <Link key={label} to={FROM} params={{ world }} search={target}
              aria-current={label === active ? "location" : undefined}
              className={cn("inline-flex items-center gap-2 rounded-md px-2.5 py-1.5 text-sm hover:bg-muted", label === active && "bg-muted font-medium")}
            >
              <Icon className="size-3.5" aria-hidden="true" />{label}
              {count !== undefined && <span className="ml-auto pl-1 font-mono text-xs text-muted-foreground tabular-nums">{count}</span>}
            </Link>
          ))}
        </nav>
      <div className="min-h-0 min-w-0">
          {ep && search.compare ? (
            <WorldCompare worldName={world} world={data} epA={ep} epB={search.compare} judges={judges} />
          ) : ep ? (
            <WorldWorkbench worldName={world} world={data} ep={ep} search={search} judges={judges} />
          ) : (
            <WorldOverview worldName={world} search={search} judges={judges} />
          )}
      </div>
    </div>
  )
}
