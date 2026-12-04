// World Detail owns its build, situations, and workspace files.
import { useQuery } from "@tanstack/react-query"
import { Link, useParams, useSearch } from "@tanstack/react-router"
import { Boxes, FileText, MessagesSquare } from "lucide-react"

import { worldQuery } from "@/lib/api"
import { cn } from "@/lib/utils"
import type { WorldSearch } from "@/router"
import { WorldCompare } from "@/screens/world-compare"
import { WorldOverview } from "@/screens/world-overview"
import { WorldWorkbench } from "@/screens/world-workbench"

const FROM = "/worlds/$world" as const

export function WorldScreen() {
  const { world } = useParams({ from: FROM })
  const search = useSearch({ from: FROM })
  const { judges } = search
  const { data } = useQuery(worldQuery(world, judges))
  const build = data?.build_rollout
  const ep = search.ep ?? (!search.wtab && !search.state && !search.kb ? build : null)
  const hasRollout = Boolean(ep)
  const active = ep ? ep === build ? "Build" : "Situations" :
    search.wtab === "kb" || search.kb ? "Files" : search.wtab === "situations" || search.state ? "Situations" : "Build"
  const sections: { label: string; search: WorldSearch; icon: typeof Boxes }[] = [
    { label: "Build", search: {}, icon: Boxes },
    { label: "Situations", search: { wtab: "situations", state: build ?? undefined }, icon: MessagesSquare },
    { label: "Files", search: { wtab: "kb", state: build ?? undefined }, icon: FileText },
  ]
  return (
    <div className={cn(
      "grid min-w-0 grid-cols-1 md:grid-cols-[9rem_minmax(0,1fr)]",
      hasRollout ? "h-[calc(100dvh-var(--app-nav-height))] grid-rows-[auto_minmax(0,1fr)] md:grid-rows-1" :
        "min-h-[calc(100dvh-var(--app-nav-height))]",
    )}>
      <nav aria-label="World sections" className="flex gap-1 border-b bg-card p-2 md:flex-col md:border-r md:border-b-0">
        {sections.map(({ label, search: target, icon: Icon }) => (
          <Link key={label} to={FROM} params={{ world }} search={target}
            aria-current={label === active ? "location" : undefined}
            className={cn("inline-flex items-center gap-2 rounded-md px-2.5 py-1.5 text-sm hover:bg-muted", label === active && "bg-muted font-medium")}
          >
            <Icon className="size-3.5" aria-hidden="true" />{label}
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
