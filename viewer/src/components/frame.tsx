// The frame every screen shares: full width, no sidebar, and the Ctrl+K jump palette.
import { useQuery } from "@tanstack/react-query"
import { Outlet, useNavigate, useParams, useSearch } from "@tanstack/react-router"
import { GitBranch, Globe, LayoutGrid } from "lucide-react"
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
import { worldQuery, worldsQuery } from "@/lib/api"
import { situationHeadline, situationHealth, stateLabel, statusDotClass } from "@/screens/world/utils"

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
    const onOpen = () => setJump(true)
    window.addEventListener("keydown", onKey)
    window.addEventListener("wa:world-jump", onOpen)
    return () => {
      window.removeEventListener("keydown", onKey)
      window.removeEventListener("wa:world-jump", onOpen)
    }
  }, [])

  return (
    <div className="flex min-h-screen flex-col">
      <Outlet />
      {path.world && <WorldJump worldName={path.world} open={jump} onOpenChange={setJump} />}
    </div>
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
  const { data: worlds = [] } = useQuery(worldsQuery)
  const { data: world } = useQuery(worldQuery(worldName, search.judges))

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
              value={`overview ${worldName}`}
              onSelect={() =>
                go(() => navigate({ to: "/world/$world", params: { world: worldName }, search: { judges: search.judges } }))
              }
            >
              <LayoutGrid className="size-3.5 text-muted-foreground" />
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
                const health = situationHealth(s)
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
      </Command>
    </CommandDialog>
  )
}
