import { Check, Copy, Eye, FileCode2, FilePlus2, FilePenLine, LockKeyhole } from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import type { WorkspaceHistory } from "@/lib/api"
import { DiffView } from "@/screens/world/diff-view"
import {
  computeUnifiedDiff,
  reconstructWorkspaceAtTurn,
  seatName,
  type TurnScrubberValue,
} from "@/screens/world/utils"

type FileViewMode = "diff" | "content"
type DiffScope = "initial" | "last"

export function InspectorFiles({
  workspace,
  turnIndices,
  activeTurn,
  selectedPath,
  onSelectPath,
  seatLens,
  actorNames,
}: {
  workspace: WorkspaceHistory
  turnIndices: number[]
  activeTurn: number | null
  selectedPath: string | null
  onSelectPath: (path: string) => void
  seatLens?: string
  actorNames: Record<string, string>
}) {
  const [syncWithTurn, setSyncWithTurn] = useState(true)
  const [manualScrub, setManualScrub] = useState<TurnScrubberValue>("final")
  const [viewMode, setViewMode] = useState<FileViewMode>("diff")
  const [diffScope, setDiffScope] = useState<DiffScope>("initial")
  const [copied, setCopied] = useState(false)

  const effectiveTurn: TurnScrubberValue =
    syncWithTurn && activeTurn !== null ? activeTurn : manualScrub

  const snapshots = useMemo(
    () => reconstructWorkspaceAtTurn(workspace, effectiveTurn),
    [workspace, effectiveTurn],
  )

  const activeFile = useMemo(() => {
    if (selectedPath) {
      const exact = snapshots.find((f) => f.path === selectedPath)
      if (exact) return exact
    }
    return (
      snapshots.find((f) => f.status !== "unchanged") ??
      snapshots[0] ??
      null
    )
  }, [snapshots, selectedPath])

  const scrubberSelectValue =
    effectiveTurn === "final"
      ? "final"
      : effectiveTurn === "initial"
        ? "initial"
        : `turn:${effectiveTurn}`

  const handleScrubChange = (val: string) => {
    setSyncWithTurn(false)
    if (val === "final" || val === "initial") {
      setManualScrub(val)
    } else if (val.startsWith("turn:")) {
      const n = Number(val.slice(5))
      if (!Number.isNaN(n)) setManualScrub(n)
    }
  }

  const diffLines = useMemo(() => {
    if (!activeFile) return []
    if (activeFile.status === "unchanged") return []
    if (diffScope === "last" && activeFile.lastWrite) {
      return activeFile.lastWrite.diff
    }
    if (activeFile.writes.length === 1 && activeFile.lastWrite) {
      return activeFile.lastWrite.diff
    }
    return computeUnifiedDiff(activeFile.initialContent ?? "", activeFile.content, 3)
  }, [activeFile, diffScope])

  const copyContent = () => {
    if (!activeFile) return
    void navigator.clipboard.writeText(activeFile.content).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    })
  }

  const canSeatRead = (path: string) => {
    if (!seatLens) return true
    const allowed = workspace.readable_by[path]
    return allowed ? allowed.includes(seatLens) : false
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Turn scrubber controls */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-muted/20 px-3 py-2">
        <Select value={scrubberSelectValue} onValueChange={handleScrubChange}>
          <SelectTrigger size="sm" className="h-7 w-40 font-mono text-xs" aria-label="Workspace state at turn">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="final" className="font-mono text-xs">
              Final state
            </SelectItem>
            {turnIndices.map((t) => (
              <SelectItem key={t} value={`turn:${t}`} className="font-mono text-xs">
                At Turn {t + 1}
              </SelectItem>
            ))}
            <SelectItem value="initial" className="font-mono text-xs">
              Start (initial)
            </SelectItem>
          </SelectContent>
        </Select>

        <div className="flex items-center gap-1.5">
          <Switch
            id="sync-turn-files"
            size="sm"
            checked={syncWithTurn}
            onCheckedChange={(checked) => setSyncWithTurn(checked)}
          />
          <Label htmlFor="sync-turn-files" className="cursor-pointer text-xs text-muted-foreground">
            Sync with turn
          </Label>
        </div>
      </div>

      {snapshots.length === 0 ? (
        <div className="p-4 text-xs text-muted-foreground">No files in workspace at this point.</div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col">
          {/* Compact file list */}
          <div className="max-h-48 shrink-0 overflow-y-auto border-b">
            <ul className="divide-y" aria-label="Workspace files">
              {snapshots.map((file) => {
                const selected = activeFile?.path === file.path
                const readable = canSeatRead(file.path)
                return (
                  <li key={file.path}>
                    <button
                      type="button"
                      onClick={() => onSelectPath(file.path)}
                      className={`flex w-full items-center gap-2 px-3 py-1.5 text-left text-xs transition-colors hover:bg-muted/60 ${
                        selected ? "bg-muted font-medium text-foreground" : "text-foreground/85"
                      } ${!readable ? "opacity-65" : ""}`}
                    >
                      {file.status === "created" ? (
                        <FilePlus2 className="size-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                      ) : file.status === "modified" ? (
                        <FilePenLine className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden="true" />
                      ) : (
                        <FileCode2 className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                      )}
                      <span className="min-w-0 flex-1 truncate font-mono">{file.path}</span>
                      <span className="flex shrink-0 items-center gap-1.5 tabular-nums">
                        {!readable && (
                          <LockKeyhole
                            className="size-3 text-amber-600 dark:text-amber-400"
                            aria-label={`Not readable by ${seatLens}`}
                          />
                        )}
                        {file.reads.length > 0 && (
                          <span className="inline-flex items-center gap-0.5 font-mono text-[10px] text-muted-foreground">
                            <Eye className="size-2.5" aria-hidden="true" />
                            {file.reads.length}
                          </span>
                        )}
                        {file.status === "created" && (
                          <Badge
                            variant="outline"
                            className="h-4 border-emerald-500/30 bg-emerald-500/10 px-1 font-mono text-[10px] text-emerald-700 dark:text-emerald-400"
                          >
                            new
                          </Badge>
                        )}
                        {file.status === "modified" && (
                          <Badge
                            variant="outline"
                            className="h-4 border-amber-500/30 bg-amber-500/10 px-1 font-mono text-[10px] text-amber-700 dark:text-amber-400"
                          >
                            mod{file.writes.length > 1 ? ` ×${file.writes.length}` : ""}
                          </Badge>
                        )}
                      </span>
                    </button>
                  </li>
                )
              })}
            </ul>
          </div>

          {/* Selected file detail */}
          {activeFile && (
            <div className="flex min-h-0 flex-1 flex-col">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-muted/15 px-3 py-1.5">
                <div className="min-w-0">
                  <div className="truncate font-mono text-xs font-medium text-foreground">
                    {activeFile.path}
                  </div>
                  <div className="flex flex-wrap items-center gap-x-2 text-[11px] text-muted-foreground tabular-nums">
                    <span>{activeFile.content.length.toLocaleString("en")} chars</span>
                    {activeFile.lastWrite && (
                      <span>
                        rev {activeFile.lastWrite.rev ?? activeFile.writes.length} ·{" "}
                        {seatName(activeFile.lastWrite.actor, actorNames)}
                        {activeFile.lastWrite.turn_idx !== null && ` · turn ${activeFile.lastWrite.turn_idx + 1}`}
                      </span>
                    )}
                    {activeFile.reads.length > 0 && (
                      <span>
                        read ×{activeFile.reads.length}
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  {viewMode === "diff" && activeFile.writes.length > 1 && (
                    <ToggleGroup
                      type="single"
                      variant="outline"
                      size="sm"
                      spacing={0}
                      value={diffScope}
                      onValueChange={(v) => v && setDiffScope(v as DiffScope)}
                      aria-label="Diff range"
                    >
                      <ToggleGroupItem value="initial" className="h-6 px-1.5 text-[11px]">
                        vs start
                      </ToggleGroupItem>
                      <ToggleGroupItem value="last" className="h-6 px-1.5 text-[11px]">
                        last edit
                      </ToggleGroupItem>
                    </ToggleGroup>
                  )}

                  <ToggleGroup
                    type="single"
                    variant="outline"
                    size="sm"
                    spacing={0}
                    value={viewMode}
                    onValueChange={(v) => v && setViewMode(v as FileViewMode)}
                    aria-label="File view mode"
                  >
                    <ToggleGroupItem value="diff" className="h-6 px-2 text-[11px]">
                      Diff
                    </ToggleGroupItem>
                    <ToggleGroupItem value="content" className="h-6 px-2 text-[11px]">
                      Content
                    </ToggleGroupItem>
                  </ToggleGroup>

                  <Button
                    variant="ghost"
                    size="icon-xs"
                    onClick={copyContent}
                    aria-label="Copy file content"
                  >
                    {copied ? <Check className="size-3 text-emerald-600" /> : <Copy className="size-3" />}
                  </Button>
                </div>
              </div>

              {seatLens && !canSeatRead(activeFile.path) && (
                <div className="flex items-center gap-1.5 border-b bg-amber-500/10 px-3 py-1.5 text-xs text-amber-800 dark:text-amber-300">
                  <LockKeyhole className="size-3.5 shrink-0" aria-hidden="true" />
                  <span>
                    Not readable by {seatName(seatLens, actorNames)} (ACL restricted).
                  </span>
                </div>
              )}

              <div className="min-h-0 flex-1 overflow-y-auto p-3">
                {viewMode === "diff" ? (
                  activeFile.status === "unchanged" ? (
                    <div className="space-y-3">
                      <p className="text-xs text-muted-foreground">
                        Unchanged from initial workspace at this point.
                      </p>
                      <pre className="overflow-auto rounded-md border bg-muted/30 p-3 font-mono text-xs leading-5 whitespace-pre-wrap wrap-break-word">
                        {activeFile.content || "(empty file)"}
                      </pre>
                    </div>
                  ) : (
                    <DiffView lines={diffLines} />
                  )
                ) : (
                  <pre className="overflow-auto rounded-md border bg-muted/30 p-3 font-mono text-xs leading-5 whitespace-pre-wrap wrap-break-word">
                    {activeFile.content || "(empty file)"}
                  </pre>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
