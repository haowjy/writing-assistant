// The overview's right half: the files at one state (or one situation's start).
import { useQuery } from "@tanstack/react-query"
import { FolderOpen } from "lucide-react"
import { useMemo, useState } from "react"

import { Skeleton } from "@/components/ui/skeleton"
import { worldKbQuery, type World } from "@/lib/api"
import { actorName, situationHeadline, stateLabel } from "@/screens/world/utils"
import { WorkspaceView, type WorkspaceFile } from "@/screens/world/workspace-view"

/** `at` is a state's id or a situation's name, as the world-kb API takes it. */
export function WorkspacePanel({ world, at, onOpenRollout }: {
  world: World
  at: string
  onOpenRollout: (ep: string) => void
}) {
  const { data: kb, error } = useQuery(worldKbQuery(world.name, at))
  const [selected, setSelected] = useState<string | null>(null)

  const state = world.states.find((s) => s.ep_id === at)
  const startOf = world.situations.find((s) => s.name === at)
  const parent = world.states.find((s) => s.ep_id === (state?.parent_state ?? startOf?.parent_ep))
  // the situation whose rollout ended in this state
  const madeBy = state && state.kind !== "root"
    ? world.situations.find((s) => s.groups.some((g) => g.rollouts.some((r) => r.ep_id === state.ep_id)))
    : undefined

  const files = useMemo<WorkspaceFile[]>(() => (kb?.files ?? []).map((f) => ({
    path: f.path,
    content: f.text,
    status: f.created ? "created" : f.changed ? "modified" : "unchanged",
    diff: f.diff,
    lock: f.locked && f.readable_by
      ? { badge: "Private", detail: `Readable by ${f.readable_by.map((a) => actorName(a, kb?.actor_names)).join(", ") || "no one"}` }
      : undefined,
  })), [kb])

  return (
    <section aria-label="Workspace" className="flex h-full min-h-0 flex-col">
      <div className="flex h-9 shrink-0 items-end gap-3 pl-1">
        <div className="relative z-10 -mb-px flex h-8 min-w-0 items-center gap-1.5 rounded-t-md border border-b-transparent bg-background px-3 text-sm font-medium">
          <FolderOpen className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <span className="truncate">
            {startOf ? `Starting workspace · ${situationHeadline(startOf).shortTitle}` : `Workspace · ${state ? stateLabel(state, world) : at}`}
          </span>
        </div>
        <p className="mb-2 flex min-w-0 gap-x-3 truncate text-xs text-muted-foreground">
          {madeBy && (
            <button type="button" onClick={() => onOpenRollout(at)} className="font-medium text-foreground hover:underline">
              Made by {situationHeadline(madeBy).shortTitle} →
            </button>
          )}
          {parent && <span className="truncate">marked against {stateLabel(parent, world)}</span>}
        </p>
      </div>
      <div className="min-h-0 flex-1 overflow-hidden rounded-t-lg border border-b-0 bg-background">
        {error ? (
          <p role="alert" className="p-4 text-sm text-destructive">Could not load the workspace. {error.message}</p>
        ) : !kb ? (
          <Skeleton className="m-4 h-64" />
        ) : (
          <WorkspaceView key={at} files={files} selectedPath={selected} onSelectPath={setSelected} empty="No files at this state." />
        )}
      </div>
    </section>
  )
}
