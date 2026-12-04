import { Check, Copy, Eye, FileCode2, FileMinus2, FilePenLine, FilePlus2, LockKeyhole } from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { DiffLine, WorkspaceHistory } from "@/lib/api"
import { DiffView } from "@/screens/world/diff-view"
import { WorkspaceFilePicker } from "@/screens/world/file-tree"
import { MarkdownView } from "@/screens/world/markdown-view"
import { actorName, computeUnifiedDiff } from "@/screens/world/utils"

type ViewMode = "read" | "diff" | "raw"

type FinalFile = {
  path: string
  content: string
  status: "created" | "deleted" | "modified" | "unchanged"
  rev: number | null
  readCount: number
  diff: DiffLine[] | null
}

export function FinalKbPane({
  workspace,
  selectedPath,
  onSelectPath,
  actorLens,
  actorNames,
}: {
  workspace: WorkspaceHistory
  selectedPath: string | null
  onSelectPath: (path: string) => void
  actorLens?: string
  actorNames?: Record<string, string> | null
}) {
  const [viewMode, setViewMode] = useState<ViewMode>("read")
  const [copied, setCopied] = useState(false)

  const files = useMemo<FinalFile[]>(() => {
    const paths = [...new Set([...Object.keys(workspace.initial_files), ...Object.keys(workspace.final_files)])].sort()
    return paths.map((path) => {
      const content = workspace.final_files[path] ?? ""
      const initialContent = path in workspace.initial_files ? workspace.initial_files[path] : null
      const writes = workspace.writes.filter((w) => w.path === path)
      const readCount = workspace.reads.filter((r) => r.path === path).length
      const lastWrite = writes.at(-1)
      const status: FinalFile["status"] =
        !(path in workspace.final_files) ? "deleted"
          : initialContent === null ? "created"
          : content !== initialContent ? "modified" : "unchanged"
      const diff =
        status === "unchanged"
          ? null
          : writes.length === 1 && writes[0].diff
            ? writes[0].diff
            : computeUnifiedDiff(initialContent ?? "", content, 3)
      return {
        path,
        content,
        status,
        rev: lastWrite?.rev ?? null,
        readCount,
        diff,
      }
    })
  }, [workspace])

  const changedFiles = useMemo(() => files.filter((f) => f.status !== "unchanged"), [files])

  const activeFile = useMemo(() => {
    if (selectedPath) {
      const hit = files.find((f) => f.path === selectedPath)
      if (hit) return hit
    }
    return changedFiles[0] ?? files.find((f) => f.readCount > 0) ?? files[0] ?? null
  }, [files, changedFiles, selectedPath])

  const effectiveMode: ViewMode =
    activeFile?.status === "deleted" ? "diff"
      : viewMode === "diff" && activeFile?.status === "unchanged" ? "read" : viewMode

  const activeLocked = useMemo(() => {
    if (!activeFile || !actorLens) return false
    const allowed = workspace.readable_by[activeFile.path]
    return allowed !== undefined && !allowed.includes(actorLens)
  }, [activeFile, actorLens, workspace.readable_by])

  const copyActive = () => {
    if (!activeFile) return
    void navigator.clipboard.writeText(activeFile.content).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    })
  }

  if (files.length === 0) {
    return <div className="p-4 text-sm text-muted-foreground">No workspace files in this rollout.</div>
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Selected file header + Read / Diff / Raw switch */}
      {activeFile && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-1.5 text-xs">
            <div className="flex min-w-0 items-center gap-2">
              {activeFile.status === "created" ? (
                <FilePlus2 className="size-4 shrink-0 text-emerald-700 dark:text-emerald-400" aria-hidden="true" />
              ) : activeFile.status === "modified" ? (
                <FilePenLine className="size-4 shrink-0 text-amber-700 dark:text-amber-400" aria-hidden="true" />
              ) : activeFile.status === "deleted" ? (
                <FileMinus2 className="size-4 shrink-0 text-destructive" aria-hidden="true" />
              ) : (
                <FileCode2 className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
              )}
              <span className="min-w-0 wrap-anywhere font-mono text-sm font-medium">{activeFile.path}</span>
              {activeFile.status === "created" && (
                <Badge
                  variant="outline"
                  className="min-h-5 border-emerald-500/30 bg-emerald-500/10 px-1.5 text-xs text-emerald-700 dark:text-emerald-400"
                >
                  new
                </Badge>
              )}
              {activeFile.status === "modified" && (
                <Badge
                  variant="outline"
                  className="min-h-5 border-amber-500/30 bg-amber-500/10 px-1.5 text-xs text-amber-700 dark:text-amber-400"
                >
                  edited{activeFile.rev ? ` · ${activeFile.rev} ${activeFile.rev === 1 ? "save" : "saves"}` : ""}
                </Badge>
              )}
              {activeFile.status === "deleted" && <Badge variant="destructive" className="min-h-5 px-1.5 text-xs">Deleted</Badge>}
              {activeFile.readCount > 0 && (
                <Tooltip>
                  <TooltipTrigger asChild>
                    <span className="inline-flex cursor-help items-center gap-0.5 text-xs text-muted-foreground tabular-nums">
                      <Eye className="size-3" aria-hidden="true" />
                      {activeFile.readCount}
                    </span>
                  </TooltipTrigger>
                  <TooltipContent>
                    Read {activeFile.readCount} {activeFile.readCount === 1 ? "time" : "times"} during this rollout.
                  </TooltipContent>
                </Tooltip>
              )}
              {activeLocked && actorLens && (
                <Badge variant="destructive" className="min-h-5 gap-1 px-1.5 text-xs">
                  <LockKeyhole className="size-2.5" aria-hidden="true" />
                  Hidden from {actorName(actorLens, actorNames)}
                </Badge>
              )}
            </div>

            <div className="flex shrink-0 items-center gap-1.5">
              <WorkspaceFilePicker
                label={`All files (${files.length})`}
                files={files}
                activePath={activeFile.path}
                onSelect={onSelectPath}
                metadata={(file) => {
                  const allowed = workspace.readable_by[file.path]
                  return {
                    locked: Boolean(actorLens && allowed && !allowed.includes(actorLens)),
                    status: file.status === "created" ? "new" : file.status === "modified" ? "edited"
                      : file.status === "deleted" ? "deleted" : undefined,
                    text: file.content,
                  }
                }}
              />
              <ToggleGroup
                type="single"
                variant="outline"
                size="sm"
                spacing={0}
                value={effectiveMode}
                onValueChange={(v) => v && setViewMode(v as ViewMode)}
                aria-label="File display mode"
              >
                <ToggleGroupItem value="read" disabled={activeFile.status === "deleted"} className="h-6 px-2 text-xs">
                  Read
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="diff"
                  disabled={activeFile.status === "unchanged"}
                  className="h-6 px-2 text-xs"
                >
                  Diff
                </ToggleGroupItem>
                <ToggleGroupItem value="raw" disabled={activeFile.status === "deleted"} className="h-6 px-2 text-xs">
                  Raw
                </ToggleGroupItem>
              </ToggleGroup>

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    className="size-6"
                    onClick={copyActive}
                    disabled={activeFile.status === "deleted"}
                    aria-label="Copy file content"
                  >
                    {copied ? <Check className="size-3" /> : <Copy className="size-3" />}
                  </Button>
                </TooltipTrigger>
                <TooltipContent>{copied ? "Copied" : "Copy"}</TooltipContent>
              </Tooltip>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3.5">
            {effectiveMode === "diff" ? (
              activeFile.diff?.length ? <DiffView lines={activeFile.diff} /> : <p className="text-sm text-muted-foreground">Empty file</p>
            ) : effectiveMode === "raw" ? (
              <pre className="font-mono text-sm leading-relaxed whitespace-pre-wrap wrap-break-word text-foreground/90">
                {activeFile.content || "(empty)"}
              </pre>
            ) : (
              <MarkdownView content={activeFile.content} path={activeFile.path} />
            )}
          </div>
        </>
      )}
    </div>
  )
}
