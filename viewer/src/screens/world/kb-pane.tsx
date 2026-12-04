import { Check, Copy, Eye, FileCode2, FileMinus2, FilePenLine, FilePlus2, LockKeyhole } from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { DiffLine, WorkspaceHistory } from "@/lib/api"
import { DiffView } from "@/screens/world/diff-view"
import { MarkdownView } from "@/screens/world/markdown-view"
import { actorName, basename, computeUnifiedDiff } from "@/screens/world/utils"

type ViewMode = "read" | "diff" | "raw"

type FinalFile = {
  path: string
  content: string
  initialContent: string | null
  status: "created" | "deleted" | "modified" | "unchanged"
  rev: number | null
  readCount: number
  diff: DiffLine[] | null
}

function groupByFolder(files: FinalFile[]): [string, FinalFile[]][] {
  const map = new Map<string, FinalFile[]>()
  for (const f of files) {
    const slash = f.path.lastIndexOf("/")
    const dir = slash > 0 ? f.path.slice(0, slash + 1) : "(root)"
    const list = map.get(dir) ?? []
    list.push(f)
    map.set(dir, list)
  }
  return [...map.entries()].sort(([a], [b]) => a.localeCompare(b))
}

/** Right-pane Final KB viewer for a rollout: changed files as quick tabs, all files in a grouped picker,
 * and formatted Markdown / Diff vs start / Raw filling the full height (no per-turn scrubber). */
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
        initialContent,
        status,
        rev: lastWrite?.rev ?? null,
        readCount,
        diff,
      }
    })
  }, [workspace])

  const changedFiles = useMemo(() => files.filter((f) => f.status !== "unchanged"), [files])
  const grouped = useMemo(() => groupByFolder(files), [files])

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
    return <div className="p-4 text-xs text-muted-foreground">No workspace files in this rollout.</div>
  }

  const showChangedStrip = changedFiles.length > 1
  const visibleChangedTabs = changedFiles.slice(0, 5)
  const activeInChangedTabs =
    showChangedStrip && Boolean(activeFile && visibleChangedTabs.some((f) => f.path === activeFile.path))

  const allFilesPicker = (
    <Select
      value={activeFile?.path ?? ""}
      onValueChange={(p) => onSelectPath(p)}
    >
      <SelectTrigger
        size="sm"
        className="h-6 w-36 shrink-0 font-mono text-[11px]"
        aria-label="Choose workspace file"
      >
        <SelectValue placeholder={`All files (${files.length})`}>
          {`All files (${files.length})`}
        </SelectValue>
      </SelectTrigger>
      <SelectContent align="end">
        {grouped.map(([dir, items]) => (
          <SelectGroup key={dir}>
            <SelectLabel className="font-mono text-[10px]">{dir}</SelectLabel>
            {items.map((f) => {
              const locked = Boolean(
                actorLens &&
                  workspace.readable_by[f.path] !== undefined &&
                  !workspace.readable_by[f.path].includes(actorLens),
              )
              return (
                <SelectItem key={f.path} value={f.path} className="font-mono text-xs">
                  <span className="flex items-center gap-1.5">
                    <span>{basename(f.path)}</span>
                    {f.status === "created" && (
                      <span className="text-[10px] text-emerald-600 dark:text-emerald-400">new</span>
                    )}
                    {f.status === "modified" && (
                      <span className="text-[10px] text-amber-600 dark:text-amber-400">edited</span>
                    )}
                    {locked && <LockKeyhole className="size-3 text-destructive" aria-hidden="true" />}
                  </span>
                </SelectItem>
              )
            })}
          </SelectGroup>
        ))}
      </SelectContent>
    </Select>
  )

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Changed-files tab strip only when 2+ files changed */}
      {showChangedStrip && (
        <div className="flex flex-wrap items-center gap-1.5 border-b bg-muted/20 px-3 py-1.5">
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1">
            {visibleChangedTabs.map((f) => {
              const active = activeFile?.path === f.path
              return (
                <Tooltip key={f.path}>
                  <TooltipTrigger asChild>
                    <button
                      type="button"
                      onClick={() => onSelectPath(f.path)}
                      className={`inline-flex h-6 max-w-44 items-center gap-1 rounded-md border px-2 font-mono text-[11px] transition-colors ${
                        active
                          ? "border-foreground/30 bg-background font-medium text-foreground shadow-2xs"
                          : "border-transparent bg-transparent text-muted-foreground hover:bg-muted hover:text-foreground"
                      }`}
                    >
                      {f.status === "created" ? (
                        <FilePlus2 className="size-3 shrink-0 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                      ) : f.status === "deleted" ? (
                        <FileMinus2 className="size-3 shrink-0 text-destructive" aria-hidden="true" />
                      ) : (
                        <FilePenLine className="size-3 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden="true" />
                      )}
                      <span className="truncate">{basename(f.path)}</span>
                    </button>
                  </TooltipTrigger>
                  <TooltipContent className="font-mono text-[11px]">{f.path}</TooltipContent>
                </Tooltip>
              )
            })}
          </div>
          {allFilesPicker}
        </div>
      )}

      {/* Selected file header + Read / Diff / Raw switch */}
      {activeFile && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-1.5 text-xs">
            <div className="flex min-w-0 items-center gap-2">
              {!activeInChangedTabs && (
                <>
                  {activeFile.status === "created" ? (
                    <FilePlus2 className="size-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                  ) : activeFile.status === "modified" ? (
                    <FilePenLine className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden="true" />
                  ) : (
                    <FileCode2 className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                  )}
                  <span className="truncate font-mono font-medium text-foreground">{activeFile.path}</span>
                </>
              )}
              {activeFile.status === "created" && (
                <Badge
                  variant="outline"
                  className="h-4 border-emerald-500/30 bg-emerald-500/10 px-1.5 text-[10px] text-emerald-700 dark:text-emerald-400"
                >
                  new
                </Badge>
              )}
              {activeFile.status === "modified" && (
                <Badge
                  variant="outline"
                  className="h-4 border-amber-500/30 bg-amber-500/10 px-1.5 text-[10px] text-amber-700 dark:text-amber-400"
                >
                  edited{activeFile.rev ? ` · ${activeFile.rev} ${activeFile.rev === 1 ? "save" : "saves"}` : ""}
                </Badge>
              )}
              {activeFile.status === "deleted" && <Badge variant="destructive" className="h-4 px-1.5 text-[10px]">Deleted</Badge>}
              {activeFile.readCount > 0 && (
                <Tooltip>
                  <TooltipTrigger asChild>
                    <span className="inline-flex cursor-help items-center gap-0.5 text-[11px] text-muted-foreground tabular-nums">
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
                <Badge variant="destructive" className="h-4 gap-1 px-1.5 text-[10px]">
                  <LockKeyhole className="size-2.5" aria-hidden="true" />
                  Hidden from {actorName(actorLens, actorNames)}
                </Badge>
              )}
            </div>

            <div className="flex shrink-0 items-center gap-1.5">
              {!showChangedStrip && allFilesPicker}
              <ToggleGroup
                type="single"
                variant="outline"
                size="sm"
                spacing={0}
                value={effectiveMode}
                onValueChange={(v) => v && setViewMode(v as ViewMode)}
                aria-label="File display mode"
              >
                <ToggleGroupItem value="read" disabled={activeFile.status === "deleted"} className="h-6 px-2 text-[11px]">
                  Read
                </ToggleGroupItem>
                <ToggleGroupItem
                  value="diff"
                  disabled={activeFile.status === "unchanged"}
                  className="h-6 px-2 text-[11px]"
                >
                  Diff
                </ToggleGroupItem>
                <ToggleGroupItem value="raw" disabled={activeFile.status === "deleted"} className="h-6 px-2 text-[11px]">
                  Raw
                </ToggleGroupItem>
              </ToggleGroup>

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
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3.5">
            {effectiveMode === "diff" ? (
              activeFile.diff?.length ? <DiffView lines={activeFile.diff} /> : <p className="text-xs text-muted-foreground">Empty file</p>
            ) : effectiveMode === "raw" ? (
              <pre className="font-mono text-xs leading-5 whitespace-pre-wrap wrap-break-word text-foreground/90">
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
