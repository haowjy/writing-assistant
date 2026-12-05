// A state's workspace in the reader: loads `/api/world-kb` and renders the shared WorkspaceView.
import { useQuery } from "@tanstack/react-query"
import { useMemo } from "react"

import { Skeleton } from "@/components/ui/skeleton"
import { worldKbQuery, type World } from "@/lib/api"
import { actorName } from "@/screens/world/utils"
import { WorkspaceView, type WorkspaceFile, type WorkspaceViewMode } from "@/screens/world/workspace-view"

export function WorkspacePanel({
  world,
  at,
  selectedPath,
  onSelectPath,
  viewMode,
  onViewModeChange,
  fullscreen,
  onToggleFullscreen,
}: {
  world: World
  at: string
  selectedPath: string | null
  onSelectPath: (path: string) => void
  viewMode: WorkspaceViewMode
  onViewModeChange: (mode: WorkspaceViewMode) => void
  fullscreen: boolean
  onToggleFullscreen: () => void
}) {
  const { data: kb, isPending, error } = useQuery(worldKbQuery(world.name, at))

  const files = useMemo<WorkspaceFile[]>(
    () =>
      (kb?.files ?? []).map((f) => ({
        path: f.path,
        content: f.text,
        status: f.created ? "created" : f.changed ? "modified" : "unchanged",
        diff: f.diff,
        lock:
          f.locked && f.readable_by
            ? {
                badge: "Private",
                detail: `Readable by ${f.readable_by.map((a) => actorName(a, kb?.actor_names)).join(", ") || "no one"}`,
              }
            : undefined,
      })),
    [kb],
  )

  if (error) {
    return (
      <div role="alert" className="p-4 text-sm text-destructive">
        Could not load the workspace. {error.message}
      </div>
    )
  }

  if (isPending || !kb) {
    return <Skeleton className="m-4 h-64" />
  }

  return (
    <WorkspaceView
      title="Files"
      files={files}
      selectedPath={selectedPath}
      onSelectPath={onSelectPath}
      viewMode={viewMode}
      onViewModeChange={onViewModeChange}
      fullscreen={fullscreen}
      onToggleFullscreen={onToggleFullscreen}
      empty="No files at this state."
    />
  )
}
