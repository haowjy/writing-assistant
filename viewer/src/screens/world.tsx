// World Detail owns its build, situations, and workspace files.
import { useQuery } from "@tanstack/react-query"
import { Link, useParams, useSearch } from "@tanstack/react-router"
import { Boxes, FileText, MessagesSquare } from "lucide-react"
import { useCallback, useEffect, useMemo, useState } from "react"

import { worldQuery } from "@/lib/api"
import { cn } from "@/lib/utils"
import type { WorldSearch } from "@/router"
import { WorldCompare } from "@/screens/world-compare"
import { WorldOverview } from "@/screens/world-overview"
import { WorldWorkbench } from "@/screens/world-workbench"
import { isTypingTarget, worldStateView } from "@/screens/world/utils"
import { WorldNav } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const
const NAV_KEY = "wa-bench-view-world-nav-collapsed"

export function WorldScreen() {
  const { world } = useParams({ from: FROM })
  const search = useSearch({ from: FROM })
  const { judges } = search
  const { data } = useQuery(worldQuery(world, judges))
  const build = data?.build_rollout
  // Every world opens on its situations; the build is one click away, for worlds that had one.
  const ep = search.ep ?? null
  const active = ep ? ep === build ? "Build" : "Situations" : search.wtab === "kb" || search.kb ? "Files" : "Situations"
  const at = data && worldStateView(data, search.state)
  const sections: { label: string; count?: number; search: WorldSearch; icon: typeof Boxes }[] = [
    ...(build ? [{ label: "Build", search: { ep: build }, icon: Boxes }] : []),
    { label: "Situations", count: at?.situations.length, search: { wtab: "situations", state: build ?? undefined }, icon: MessagesSquare },
    { label: "Files", count: at?.fileCount, search: { wtab: "kb", state: build ?? undefined }, icon: FileText },
  ]

  const [collapsed, setCollapsed] = useState(() => localStorage.getItem(NAV_KEY) === "1")
  const toggle = useCallback(() => setCollapsed((c) => {
    localStorage.setItem(NAV_KEY, c ? "0" : "1")
    return !c
  }), [])
  const nav = useMemo(() => ({ collapsed, toggle }), [collapsed, toggle])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "[" || e.metaKey || e.ctrlKey || e.altKey || isTypingTarget(e.target)) return
      e.preventDefault()
      toggle()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [toggle])

  return (
    <div className={cn(
      "grid h-[calc(100dvh-var(--app-nav-height))] min-w-0 grid-cols-1",
      collapsed ? "grid-rows-1" : "grid-rows-[auto_minmax(0,1fr)] md:grid-cols-[9rem_minmax(0,1fr)] md:grid-rows-1",
    )}>
      {!collapsed && (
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
      )}
      <div className="min-h-0 min-w-0">
        <WorldNav.Provider value={nav}>
          {ep && search.compare ? (
            <WorldCompare worldName={world} world={data} epA={ep} epB={search.compare} judges={judges} />
          ) : ep ? (
            <WorldWorkbench worldName={world} world={data} ep={ep} search={search} judges={judges} />
          ) : (
            <WorldOverview worldName={world} search={search} judges={judges} />
          )}
        </WorldNav.Provider>
      </div>
    </div>
  )
}
