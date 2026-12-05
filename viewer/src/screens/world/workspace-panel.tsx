// The overview's side panel: the files at one state (or one situation's start), beside the timeline.
import { useQuery } from "@tanstack/react-query"
import { X } from "lucide-react"
import { useMemo, useState } from "react"

import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { worldKbQuery, type World } from "@/lib/api"
import { actorName, situationHeadline, stateLabel } from "@/screens/world/utils"
import { WorkspaceView, type WorkspaceFile } from "@/screens/world/workspace-view"

/** `at` is a state's id or a situation's name, as the world-kb API takes it. */
export function WorkspacePanel({ world, at, onClose, onOpenRollout }: {
  world: World
  at: string
  onClose: () => void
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
    <aside aria-label="Workspace" className="flex min-h-0 w-[min(56rem,52%)] shrink-0 flex-col border-l bg-background">
      <div className="flex items-start gap-3 border-b px-4 py-3">
        <div className="min-w-0 flex-1 space-y-0.5">
          <h2 className="truncate text-base font-semibold text-foreground">
            {startOf ? `Starting workspace · ${situationHeadline(startOf).shortTitle}` : `Workspace · ${state ? stateLabel(state, world) : at}`}
          </h2>
          <p className="flex flex-wrap gap-x-3 text-xs text-muted-foreground">
            {madeBy && (
              <button type="button" onClick={() => onOpenRollout(at)} className="font-medium text-foreground hover:underline">
                Made by {situationHeadline(madeBy).shortTitle} →
              </button>
            )}
            {parent && <span>New and edited files are marked against {stateLabel(parent, world)}</span>}
          </p>
        </div>
        <Button variant="ghost" size="icon-sm" onClick={onClose} aria-label="Close workspace">
          <X />
        </Button>
      </div>
      <div className="min-h-0 flex-1">
        {error ? (
          <p role="alert" className="p-4 text-sm text-destructive">Could not load the workspace. {error.message}</p>
        ) : !kb ? (
          <Skeleton className="m-4 h-64" />
        ) : (
          <WorkspaceView key={at} files={files} selectedPath={selected} onSelectPath={setSelected} empty="No files at this state." />
        )}
      </div>
    </aside>
  )
}
