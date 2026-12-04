// The parts every screen shares: full-width frame on /world/$world (no permanent sidebar),
// legacy suite/run sidebar elsewhere, the page header with breadcrumbs, jump palette and run sheet.
import { useQuery } from "@tanstack/react-query"
import { Link, Outlet, useNavigate, useParams, useRouterState, useSearch } from "@tanstack/react-router"
import { AlertCircle, GitBranch, Globe, Layers, LayoutGrid, Monitor, Moon, Search, Sun } from "lucide-react"
import { cloneElement, Fragment, useEffect, useState, type ReactElement, type ReactNode } from "react"

import { RunSheet } from "@/components/run-sheet"
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
} from "@/components/ui/breadcrumb"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import {
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command"
import { Kbd } from "@/components/ui/kbd"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarTrigger,
} from "@/components/ui/sidebar"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { kindsQuery, runsQuery, suitesQuery, summaryQuery, tasksQuery, worldQuery, worldsQuery } from "@/lib/api"
import { useTheme } from "@/lib/theme"
import { useHidden, useScopeRuns } from "@/lib/view"
import { situationHeadline, situationHealth, stateLabel, statusDotClass } from "@/screens/world/utils"

export function Frame() {
  const [jump, setJump] = useState(false)
  const path = useParams({ strict: false }) as { world?: string }
  const pathname = useRouterState({ select: (s) => s.location.pathname })
  const onSummary = pathname === "/" || pathname === "/summary"

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "k" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault()
        setJump((j) => !j)
      }
    }
    const onOpen = () => setJump(true)
    window.addEventListener("keydown", onKey)
    window.addEventListener("wa:world-jump", onOpen)
    return () => {
      window.removeEventListener("keydown", onKey)
      window.removeEventListener("wa:world-jump", onOpen)
    }
  }, [])

  if (onSummary) {
    return (
      <div className="flex min-h-screen flex-col">
        <Outlet />
        <SummaryJump open={jump} onOpenChange={setJump} />
      </div>
    )
  }

  if (path.world) {
    return (
      <div className="flex min-h-screen flex-col">
        <Outlet />
        <WorldJump worldName={path.world} open={jump} onOpenChange={setJump} />
      </div>
    )
  }

  return (
    <SidebarProvider>
      <LegacySidebar onJump={() => setJump(true)} />
      <SidebarInset className="min-w-0">
        <Outlet />
      </SidebarInset>
      <LegacyJump open={jump} onOpenChange={setJump} />
      <RunSheet />
    </SidebarProvider>
  )
}

/** The top of a legacy screen: the sidebar toggle, breadcrumbs, and the screen's own controls. */
/** `to` returns the crumb's link without children; the label is put inside it. */
export function PageHeader({
  crumbs,
  children,
}: {
  crumbs: { label: ReactNode; to?: () => ReactElement<{ children?: ReactNode }> }[]
  children?: ReactNode
}) {
  return (
    <header className="sticky top-0 z-10 flex h-14 shrink-0 items-center gap-3 border-b bg-background/95 px-4 backdrop-blur supports-backdrop-filter:bg-background/80">
      <SidebarTrigger className="-ml-1" />
      <Separator orientation="vertical" className="h-4!" />
      <Breadcrumb className="min-w-0">
        <BreadcrumbList className="flex-nowrap">
          {crumbs.map((c, i) => (
            <Fragment key={i}>
              {i > 0 && <BreadcrumbSeparator />}
              <BreadcrumbItem className="min-w-0">
                {i === crumbs.length - 1 || !c.to ? (
                  <BreadcrumbPage className="truncate">{c.label}</BreadcrumbPage>
                ) : (
                  <BreadcrumbLink asChild>{cloneElement(c.to(), { children: c.label })}</BreadcrumbLink>
                )}
              </BreadcrumbItem>
            </Fragment>
          ))}
        </BreadcrumbList>
      </Breadcrumb>
      <div className="ml-auto flex items-center gap-2">{children}</div>
    </header>
  )
}

// -- summary command palette ---------------------------------------------------------------------

function SummaryJump({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const navigate = useNavigate()
  const { data } = useQuery({ ...summaryQuery, enabled: open })

  const go = (f: () => void) => {
    onOpenChange(false)
    f()
  }

  return (
    <CommandDialog open={open} onOpenChange={onOpenChange} title="Jump to" description="Worlds, runs, or errors">
      <CommandInput placeholder="World name, endpoint, status, run, or error…" />
      <CommandList>
        <CommandEmpty>Nothing matches.</CommandEmpty>
        {data && data.worlds.length > 0 && (
          <CommandGroup heading="Worlds">
            {data.worlds.map((w) => (
              <CommandItem
                key={w.name}
                value={`world ${w.name} ${w.title ?? ""} ${w.endpoint ?? ""} ${w.status}`}
                onSelect={() => go(() => navigate({ to: "/world/$world", params: { world: w.name } }))}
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

        {data && data.errors.some((e) => e.world) && (
          <CommandGroup heading="Errors">
            {data.errors
              .filter((e) => e.world)
              .slice(0, 20)
              .map((e) => (
                <CommandItem
                  key={e.id}
                  value={`error ${e.source} ${e.kind} ${e.world ?? ""} ${e.summary}`}
                  onSelect={() =>
                    go(() =>
                      navigate({
                        to: "/world/$world",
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

        {data && data.runs.some((r) => r.suite && r.split) && (
          <CommandGroup heading="Benchmark runs">
            {data.runs
              .filter((r) => r.suite && r.split)
              .map((r) => (
                <CommandItem
                  key={r.name}
                  value={`run ${r.name} ${r.suite} ${r.split} ${r.endpoint ?? ""}`}
                  onSelect={() =>
                    go(() =>
                      navigate({
                        to: "/$suite/$split",
                        params: { suite: r.suite!, split: r.split! },
                      }),
                    )
                  }
                >
                  <Layers className="size-3.5 text-muted-foreground" />
                  <span className="truncate">{r.name}</span>
                  <span className="ml-auto font-mono text-xs text-muted-foreground">
                    {r.suite} · {r.split}
                  </span>
                </CommandItem>
              ))}
          </CommandGroup>
        )}
      </CommandList>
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
      <CommandInput placeholder="State, situation title, rollout, status, model…" />
      <CommandList>
        <CommandEmpty>Nothing matches.</CommandEmpty>
        <CommandGroup heading={`World · ${worldName}`}>
          <CommandItem
            value="summary dashboard home all worlds"
            onSelect={() => go(() => navigate({ to: "/" }))}
          >
            <LayoutGrid className="size-3.5 text-muted-foreground" />
            <span>Summary dashboard</span>
          </CommandItem>
          <CommandItem
            value={`overview ${worldName}`}
            onSelect={() =>
              go(() => navigate({ to: "/world/$world", params: { world: worldName }, search: { judges: search.judges } }))
            }
          >
            <Globe className="size-3.5 text-muted-foreground" />
            <span>World overview</span>
          </CommandItem>
        </CommandGroup>

        {world && world.states.length > 1 && (
          <CommandGroup heading="World states">
            {world.states.map((st) => {
              const label = stateLabel(st, world)
              return (
                <CommandItem
                  key={st.ep_id}
                  value={`state ${label} ${st.ep_id} ${st.kind}`}
                  onSelect={() =>
                    go(() =>
                      navigate({
                        to: "/world/$world",
                        params: { world: worldName },
                        search: { judges: search.judges, state: st.ep_id },
                      }),
                    )
                  }
                >
                  <GitBranch className="size-3.5 text-muted-foreground" />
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
              const title = situationHeadline(s).shortTitle
              const firstEp = s.groups[0]?.rollouts[0]?.ep_id
              return (
                <CommandItem
                  key={s.name}
                  value={`situation ${title} ${s.name}`}
                  onSelect={() =>
                    go(() =>
                      navigate({
                        to: "/world/$world",
                        params: { world: worldName },
                        search: firstEp
                          ? { judges: search.judges, ep: firstEp }
                          : { judges: search.judges, state: s.parent_ep ?? undefined },
                      }),
                    )
                  }
                >
                  <span className={`size-2 shrink-0 rounded-full ${situationHealth(s).dotClass}`} aria-hidden="true" />
                  <span className="truncate">{title}</span>
                  <span className="ml-auto font-mono text-xs text-muted-foreground tabular-nums">
                    {situationHealth(s).completed}/{situationHealth(s).total} completed
                  </span>
                </CommandItem>
              )
            })}
          </CommandGroup>
        )}

        {world && (
          <CommandGroup heading="Rollouts">
            {world.situations.flatMap((s) => {
              const title = situationHeadline(s).shortTitle
              return s.groups.flatMap((g) =>
                g.rollouts.map((r, i) => (
                  <CommandItem
                    key={r.ep_id}
                    value={`${title} ${r.ep_id} #${i} ${r.status} ${g.endpoint ?? ""} ${r.failure ?? ""}`}
                    onSelect={() =>
                      go(() =>
                        navigate({
                          to: "/world/$world",
                          params: { world: worldName },
                          search: { judges: search.judges, ep: r.ep_id },
                        }),
                      )
                    }
                  >
                    <span className={`size-2 shrink-0 rounded-full ${statusDotClass(r.status)}`} aria-hidden="true" />
                    <span className="font-mono text-xs tabular-nums">#{i}</span>
                    <span className="truncate">{title}</span>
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
                onSelect={() => go(() => navigate({ to: "/world/$world", params: { world: w.name } }))}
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
    </CommandDialog>
  )
}

// -- legacy suite / run sidebar ------------------------------------------------------------------

function useScope() {
  const p = useParams({ strict: false }) as { suite?: string; split?: string; kind?: string }
  return { suite: p.suite ?? "1a", split: p.split ?? "dev", kind: p.kind }
}

function LegacySidebar({ onJump }: { onJump: () => void }) {
  const { suite, split, kind } = useScope()
  const navigate = useNavigate()
  const { data: runs = [] } = useQuery(runsQuery)
  const { data: suites = [] } = useQuery(suitesQuery)
  const { data: worlds = [] } = useQuery(worldsQuery)
  const { data: kinds } = useQuery(kindsQuery(suite))
  const { all, color } = useScopeRuns(suite, split)
  const hidden = useHidden()
  const path = useParams({ strict: false }) as { task?: string; world?: string }
  const onOverview = !kind && !path.task && !path.world

  // Scopes with runs, then each suite's dev split for reading its tasks with no run.
  const scopes = [...new Set([...runs.filter((r) => r.suite).map((r) => `${r.suite}/${r.split}`), ...suites.map((s) => `${s}/dev`)])]

  const setHidden = (name: string, hide: boolean) => {
    const next = new Set(hidden)
    if (hide) next.add(name)
    else next.delete(name)
    navigate({ to: ".", search: (s: Record<string, unknown>) => ({ ...s, hide: next.size ? [...next].join(",") : undefined }) })
  }

  return (
    <Sidebar collapsible="icon">
      <SidebarHeader className="gap-3 p-3">
        <div className="px-1 pt-1 text-sm font-semibold tracking-tight group-data-[collapsible=icon]:hidden">wa-bench view</div>
        <Select
          value={`${suite}/${split}`}
          onValueChange={(v) => {
            const [s, sp] = v.split("/")
            navigate({ to: "/$suite/$split", params: { suite: s, split: sp }, search: { hide: undefined } })
          }}
        >
          <SelectTrigger className="w-full group-data-[collapsible=icon]:hidden" aria-label="Suite and split">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {scopes.map((s) => (
              <SelectItem key={s} value={s}>
                Suite {s.replace("/", " · ")}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <SidebarMenu>
            <SidebarMenuItem>
              <SidebarMenuButton asChild tooltip="Summary dashboard">
                <Link to="/">
                  <LayoutGrid className="size-4" />
                  <span>Summary</span>
                </Link>
              </SidebarMenuButton>
            </SidebarMenuItem>
            <SidebarMenuItem>
              <SidebarMenuButton asChild isActive={onOverview} tooltip="Overview">
                <Link to="/$suite/$split" params={{ suite, split }}>
                  <span className="grid size-4 place-items-center text-xs">≡</span>
                  <span>Overview</span>
                </Link>
              </SidebarMenuButton>
            </SidebarMenuItem>
          </SidebarMenu>
        </SidebarGroup>
        {worlds.length > 0 && (
          <SidebarGroup>
            <SidebarGroupLabel>Worlds</SidebarGroupLabel>
            <SidebarGroupContent>
              <SidebarMenu>
                {worlds.map((w) => (
                  <SidebarMenuItem key={w.name}>
                    <SidebarMenuButton asChild isActive={path.world === w.name} tooltip={w.name}>
                      <Link to="/world/$world" params={{ world: w.name }}>
                        <span className="grid size-4 place-items-center text-xs">◎</span>
                        <span className="truncate">{w.name}</span>
                        <span className="ml-auto text-xs text-muted-foreground tabular-nums">{w.rollouts}</span>
                      </Link>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
        )}
        <SidebarGroup>
          <SidebarGroupLabel>Task kinds</SidebarGroupLabel>
          <SidebarGroupContent>
            <SidebarMenu>
              {kinds?.kinds.map((k) => {
                const played = Object.values(k.rows).some((n) => n > 0)
                return (
                  <SidebarMenuItem key={k.kind}>
                    <SidebarMenuButton asChild isActive={kind === k.kind} tooltip={k.title} className="h-auto py-1.5">
                      <Link to="/$suite/$split/kind/$kind/tasks" params={{ suite, split, kind: k.kind }}>
                        <span className="hidden size-4 shrink-0 place-items-center text-[10px] font-semibold uppercase group-data-[collapsible=icon]:grid">
                          {k.title.slice(0, 2)}
                        </span>
                        <span className="flex min-w-0 flex-col leading-tight">
                          <span className={played ? "" : "text-muted-foreground"}>{k.title}</span>
                          <span className="truncate font-mono text-[11px] text-muted-foreground">{k.kind}</span>
                        </span>
                      </Link>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                )
              })}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
        <SidebarGroup>
          <SidebarGroupLabel>Runs</SidebarGroupLabel>
          <SidebarGroupContent>
            {all.length === 0 ? (
              <p className="px-2 text-xs leading-relaxed text-muted-foreground group-data-[collapsible=icon]:hidden">
                No run loaded for this suite and split. Start the page with <code className="font-mono">--run runs/&lt;id&gt;</code> to
                see what models wrote.
              </p>
            ) : (
              <SidebarMenu>
                {all.map((r) => (
                  <SidebarMenuItem key={r.name} className="flex items-center gap-1">
                    <Checkbox
                      className="ml-2 group-data-[collapsible=icon]:hidden"
                      checked={!hidden.has(r.name)}
                      onCheckedChange={(c) => setHidden(r.name, c !== true)}
                      aria-label={`Show ${r.endpoint}`}
                    />
                    <SidebarMenuButton asChild tooltip={r.endpoint}>
                      <Link to="." search={(s: Record<string, unknown>) => ({ ...s, about: r.name })}>
                        <span className="size-3 shrink-0 rounded-sm" style={{ background: color(r.name) }} />
                        <span className={`truncate ${hidden.has(r.name) ? "text-muted-foreground line-through" : ""}`}>{r.endpoint}</span>
                      </Link>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            )}
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>
      <SidebarFooter className="gap-2 p-3 group-data-[collapsible=icon]:hidden">
        <Button variant="outline" size="sm" className="justify-between text-muted-foreground" onClick={onJump}>
          <span className="flex items-center gap-2">
            <Search className="size-3.5" /> Jump to…
          </span>
          <Kbd>Ctrl K</Kbd>
        </Button>
        <ThemeSwitch />
      </SidebarFooter>
    </Sidebar>
  )
}

function ThemeSwitch() {
  const { choice, set } = useTheme()
  return (
    <ToggleGroup
      type="single"
      variant="outline"
      size="sm"
      value={choice}
      onValueChange={(v) => v && set(v as "light" | "dark" | "system")}
      className="w-full"
    >
      <ToggleGroupItem value="light" aria-label="Light" className="flex-1">
        <Sun />
      </ToggleGroupItem>
      <ToggleGroupItem value="dark" aria-label="Dark" className="flex-1">
        <Moon />
      </ToggleGroupItem>
      <ToggleGroupItem value="system" aria-label="As the system" className="flex-1">
        <Monitor />
      </ToggleGroupItem>
    </ToggleGroup>
  )
}

function LegacyJump({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const { suite, split } = useScope()
  const navigate = useNavigate()
  const { data: kinds } = useQuery(kindsQuery(suite))
  const { data: tasks } = useQuery({ ...tasksQuery(suite, false), enabled: open })
  const { all } = useScopeRuns(suite, split)
  const go = (f: () => void) => {
    onOpenChange(false)
    f()
  }
  const title = (k: string) => kinds?.kinds.find((x) => x.kind === k)?.title ?? k
  return (
    <CommandDialog open={open} onOpenChange={onOpenChange} title="Jump to" description="A task kind, a task or a run">
      <CommandInput placeholder="Task id, template, POV, author, kind or run…" />
      <CommandList>
        <CommandEmpty>Nothing matches.</CommandEmpty>
        <CommandGroup heading="Task kinds">
          {kinds?.kinds.map((k) => (
            <CommandItem
              key={k.kind}
              value={`${k.title} ${k.kind}`}
              onSelect={() => go(() => navigate({ to: "/$suite/$split/kind/$kind/tasks", params: { suite, split, kind: k.kind } }))}
            >
              {k.title}
              <span className="ml-auto font-mono text-xs text-muted-foreground">{k.kind}</span>
            </CommandItem>
          ))}
        </CommandGroup>
        <CommandGroup heading="Runs">
          {all.map((r) => (
            <CommandItem key={r.name} value={`run ${r.name}`} onSelect={() => go(() => navigate({ to: ".", search: (s: Record<string, unknown>) => ({ ...s, about: r.name }) }))}>
              {r.endpoint}
              <span className="ml-auto font-mono text-xs text-muted-foreground">{r.name}</span>
            </CommandItem>
          ))}
        </CommandGroup>
        <CommandGroup heading={`Tasks · ${suite} ${split}`}>
          {tasks?.tasks
            .filter((t) => t.split === split)
            .map((t) => (
              <CommandItem
                key={t.task_id}
                value={`${t.task_id} ${Object.values(t.row).join(" ")}`}
                onSelect={() => go(() => navigate({ to: "/$suite/$split/task/$task", params: { suite, split, task: t.task_id } }))}
              >
                <span className="truncate font-mono text-xs">{t.task_id}</span>
                <span className="ml-auto shrink-0 text-xs text-muted-foreground">{title(t.kind)}</span>
              </CommandItem>
            ))}
        </CommandGroup>
      </CommandList>
    </CommandDialog>
  )
}
