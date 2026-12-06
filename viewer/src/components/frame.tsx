// The frame every screen shares: full width, no sidebar, and the Ctrl+K jump palette.
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { Link, Outlet, useNavigate, useParams, useRouterState, useSearch } from "@tanstack/react-router"
import { AlertCircle, FolderOpen, Globe, LayoutGrid, Moon, RefreshCw, Search, Sun } from "lucide-react"
import { useEffect, useState } from "react"

import {
  Command,
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command"
import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { useTheme } from "@/lib/theme"
import { countsQuery, errorsQuery, latestErrors, summaryQuery, worldQuery, worldsQuery } from "@/lib/api"
import { overviewSearch, rolloutSearch, stateSearch } from "@/router"
import { rolloutName, situationName, situationHealth, stateLabel, statusDotClass } from "@/screens/world/utils"

export function Frame() {
  const [jump, setJump] = useState(false)
  const path = useParams({ strict: false }) as { world?: string }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "k" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault()
        setJump((j) => !j)
      }
    }
    window.addEventListener("keydown", onKey)
    return () => {
      window.removeEventListener("keydown", onKey)
    }
  }, [])

  return (
    <div className="flex min-h-dvh min-w-0 flex-col [--app-nav-height:5rem] sm:[--app-nav-height:2.75rem]">
      <AppBar onJump={() => setJump(true)} />
      <Outlet />
      {path.world
        ? <WorldJump worldName={path.world} open={jump} onOpenChange={setJump} />
        : <SummaryJump open={jump} onOpenChange={setJump} />}
    </div>
  )
}

const tabs = [
  { to: "/", label: "Dashboard" },
  { to: "/worlds", label: "Worlds" },
  { to: "/training", label: "Training" },
  { to: "/errors", label: "Errors" },
] as const

function AppBar({ onJump }: { onJump: () => void }) {
  const { data, isFetching } = useQuery(countsQuery)
  const client = useQueryClient()
  const { resolved, set } = useTheme()
  const pathname = useRouterState({ select: (state) => state.location.pathname })

  return (
    <header className="sticky top-0 z-20 grid h-(--app-nav-height) grid-cols-[auto_minmax(0,1fr)_auto] grid-rows-[2.75rem_1fr] items-center gap-x-2 border-b bg-background px-3 sm:grid-cols-[auto_auto_minmax(0,1fr)_auto] sm:grid-rows-1 sm:gap-x-4">
      <span className="text-base font-semibold tracking-tight">wa-bench</span>
      <nav aria-label="Main navigation" className="col-span-3 row-start-2 flex h-full min-w-0 items-stretch gap-1 sm:col-span-1 sm:col-start-2 sm:row-start-1">
        {tabs.map(({ to, label }) => {
          const active = pathname === to || (to !== "/" && pathname.startsWith(to + "/"))
          return (
            <Link key={to} to={to} aria-current={active ? "page" : undefined}
              className={`inline-flex items-center gap-1.5 border-b-2 px-2 text-sm font-medium hover:bg-muted/60 ${active ? "border-foreground" : "border-transparent text-muted-foreground"}`}
            >
              {label}
              {to === "/errors" && data && (
                <span className={`rounded-full px-1.5 font-mono text-xs ${data.errors_total ? "bg-destructive/10 text-red-700 dark:text-red-300" : "bg-muted"}`}>
                  {data.errors_total}
                </span>
              )}
            </Link>
          )
        })}
      </nav>
      <span className="min-w-0 truncate text-right text-xs text-muted-foreground" title={data?.library}>
        {data && <>Library: {data.library}</>}
      </span>
      <div className="flex items-center gap-0.5">
        <Tooltip>
          <TooltipTrigger asChild>
            <Button variant="ghost" size="sm" aria-label="Refresh library" aria-busy={isFetching}
              onClick={() => void client.invalidateQueries()}>
              <RefreshCw className="size-3.5" aria-hidden="true" />
              <span className="hidden md:inline">Refresh</span>
            </Button>
          </TooltipTrigger>
          <TooltipContent>Refresh library</TooltipContent>
        </Tooltip>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button variant="ghost" size="icon-xs" aria-label="Jump to (Ctrl+K)" onClick={onJump}>
              <Search className="size-3.5" aria-hidden="true" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Jump to… (Ctrl+K)</TooltipContent>
        </Tooltip>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button variant="ghost" size="icon-xs" aria-label={resolved === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              onClick={() => set(resolved === "dark" ? "light" : "dark")}>
              {resolved === "dark" ? <Sun className="size-3.5" aria-hidden="true" /> : <Moon className="size-3.5" aria-hidden="true" />}
            </Button>
          </TooltipTrigger>
          <TooltipContent>{resolved === "dark" ? "Light mode" : "Dark mode"}</TooltipContent>
        </Tooltip>
      </div>
    </header>
  )
}

// -- summary command palette ---------------------------------------------------------------------

function SummaryJump({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const navigate = useNavigate()
  const { data } = useQuery({ ...summaryQuery, enabled: open })
  const { data: errors } = useQuery(errorsQuery({ limit: 100 }, open))
  const worldErrors = latestErrors(errors).filter((e) => e.world).slice(0, 20)

  const go = (f: () => void) => {
    onOpenChange(false)
    f()
  }

  return (
    <CommandDialog open={open} onOpenChange={onOpenChange} title="Jump to" description="Worlds or errors">
      <Command>
        <CommandInput placeholder="World name, endpoint, status, or error…" />
        <CommandList>
          <CommandEmpty>Nothing matches.</CommandEmpty>
          {data && data.worlds.length > 0 && (
            <CommandGroup heading="Worlds">
              {data.worlds.map((w) => (
                <CommandItem
                  key={w.name}
                  value={`world ${w.name} ${w.title ?? ""} ${w.endpoint ?? ""} ${w.status}`}
                  onSelect={() => go(() => navigate({ to: "/worlds/$world", params: { world: w.name } }))}
                >
                  <span
                    className={`size-2 shrink-0 rounded-full ${
                      w.status === "ok" ? "bg-emerald-500" : w.status === "gate_fail" ? "bg-amber-500" : "bg-destructive"
                    }`}
                    aria-hidden="true"
                  />
                  <span className="truncate">{w.name}</span>
                  <span className="ml-auto shrink-0 font-mono text-xs text-muted-foreground tabular-nums">
                    {w.status === "error" ? "error" : w.rollouts !== undefined ? `${w.rollouts} rollouts` : w.status}
                  </span>
                </CommandItem>
              ))}
            </CommandGroup>
          )}

          {worldErrors.length > 0 && (
            <CommandGroup heading="Errors">
              {worldErrors.map((e) => (
                  <CommandItem
                    key={e.id}
                    value={`error ${e.source} ${e.kind} ${e.world ?? ""} ${e.summary}`}
                    onSelect={() =>
                      go(() =>
                        navigate({
                          to: "/worlds/$world",
                          params: { world: e.world! },
                          search: e.ep_id ? { ep: e.ep_id } : {},
                        }),
                      )
                    }
                  >
                    <AlertCircle className="size-3.5 shrink-0 text-destructive" />
                    <span className="truncate">{e.summary}</span>
                    <span className="ml-auto shrink-0 font-mono text-xs text-muted-foreground">{e.world}</span>
                  </CommandItem>
                ))}
            </CommandGroup>
          )}
        </CommandList>
      </Command>
    </CommandDialog>
  )
}

// -- world command palette -----------------------------------------------------------------------

function WorldJump({
  worldName,
  open,
  onOpenChange,
}: {
  worldName: string
  open: boolean
  onOpenChange: (o: boolean) => void
}) {
  const navigate = useNavigate()
  const search = useSearch({ strict: false }) as { judges?: string }
  const { data: worlds = [] } = useQuery({ ...worldsQuery, enabled: open })
  const { data: world } = useQuery({ ...worldQuery(worldName, search.judges), enabled: open })

  const go = (f: () => void) => {
    onOpenChange(false)
    f()
  }

  return (
    <CommandDialog open={open} onOpenChange={onOpenChange} title="Jump to" description="States, situations, rollouts, or worlds">
      <Command>
        <CommandInput placeholder="State, situation title, rollout, status, model…" />
        <CommandList>
          <CommandEmpty>Nothing matches.</CommandEmpty>
          <CommandGroup heading={`World · ${worldName}`}>
            <CommandItem
              value="summary dashboard home all worlds"
              onSelect={() => go(() => navigate({ to: "/" }))}
            >
              <LayoutGrid className="size-3.5 text-muted-foreground" />
              <span>Dashboard</span>
            </CommandItem>
            <CommandItem
              value={`overview ${worldName}`}
              onSelect={() =>
                go(() => navigate({ to: "/worlds/$world", params: { world: worldName }, search: { judges: search.judges } }))
              }
            >
              <Globe className="size-3.5 text-muted-foreground" />
              <span>World overview</span>
            </CommandItem>
          </CommandGroup>

          {world && world.states.length > 1 && (
            <CommandGroup heading="Workspaces">
              {world.states.map((st) => {
                const label = stateLabel(st, world)
                return (
                  <CommandItem
                    key={st.ep_id}
                    value={`state ${label} ${st.ep_id} ${st.kind}`}
                    onSelect={() =>
                      go(() =>
                        navigate({
                          to: "/worlds/$world",
                          params: { world: worldName },
                          search: { judges: search.judges, state: st.ep_id },
                        }),
                      )
                    }
                  >
                    <FolderOpen className="size-3.5 text-muted-foreground" />
                    <span className="truncate">{label}</span>
                    <span className="ml-auto font-mono text-xs text-muted-foreground tabular-nums">
                      {st.kind === "root" ? "Initial state" : `Step ${st.depth}`} · {st.files_count}{" "}
                      {st.files_count === 1 ? "file" : "files"}
                    </span>
                  </CommandItem>
                )
              })}
            </CommandGroup>
          )}

          {world && world.situations.length > 0 && (
            <CommandGroup heading="Situations">
              {world.situations.map((s) => {
                const title = situationName(s, world)
                const health = situationHealth(s)
                const firstEp = s.groups[0]?.rollouts[0]?.ep_id
                return (
                  <CommandItem
                    key={s.name}
                    value={`situation ${title} ${s.name}`}
                    onSelect={() =>
                      go(() =>
                        navigate({
                          to: "/worlds/$world",
                          params: { world: worldName },
                          search: firstEp
                            ? rolloutSearch({ ep: firstEp, judges: search.judges })
                            : s.parent_ep
                              ? stateSearch({ state: s.parent_ep, tab: "situations", open: s.name, judges: search.judges })
                              : overviewSearch(search.judges),
                        }),
                      )
                    }
                  >
                    <span className={`size-2 shrink-0 rounded-full ${health.dotClass}`} aria-hidden="true" />
                    <span className="truncate">{title}</span>
                    <span className="ml-auto font-mono text-xs text-muted-foreground tabular-nums">
                      {health.completed}/{health.total} completed
                    </span>
                  </CommandItem>
                )
              })}
            </CommandGroup>
          )}

          {world && (
            <CommandGroup heading="Rollouts">
              {world.situations.flatMap((s) => {
                const title = situationName(s, world)
                return s.groups.flatMap((g) =>
                  g.rollouts.map((r) => (
                    <CommandItem
                      key={r.ep_id}
                      value={`${title} ${rolloutName(s, r.ep_id, { withModel: true })} ${r.ep_id} ${r.status} ${g.endpoint ?? ""} ${r.failure ?? ""}`}
                      onSelect={() =>
                        go(() =>
                          navigate({
                            to: "/worlds/$world",
                            params: { world: worldName },
                            search: { judges: search.judges, ep: r.ep_id },
                          }),
                        )
                      }
                    >
                      <span className={`size-2 shrink-0 rounded-full ${statusDotClass(r.status)}`} aria-hidden="true" />
                      <span className="truncate">{title}</span>
                      <span className="truncate font-mono text-xs tabular-nums">{rolloutName(s, r.ep_id, { withModel: true })}</span>
                      <span className="ml-auto shrink-0 font-mono text-xs text-muted-foreground">
                        {r.status === "completed" ? "completed" : r.status}
                      </span>
                    </CommandItem>
                  )),
                )
              })}
            </CommandGroup>
          )}

          {worlds.length > 1 && (
            <CommandGroup heading="Worlds">
              {worlds.map((w) => (
                <CommandItem
                  key={w.name}
                  value={`world ${w.name} ${w.split ?? ""}`}
                  onSelect={() => go(() => navigate({ to: "/worlds/$world", params: { world: w.name } }))}
                >
                  <Globe className="size-3.5 text-muted-foreground" />
                  <span>{w.name}</span>
                  <span className="ml-auto font-mono text-xs text-muted-foreground tabular-nums">
                    {w.rollouts} rollouts
                  </span>
                </CommandItem>
              ))}
            </CommandGroup>
          )}
        </CommandList>
      </Command>
    </CommandDialog>
  )
}
