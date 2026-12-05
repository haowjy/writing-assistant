// The one shared file reader for both rollouts ("What it wrote") and states ("Files").
// Has a standard file explorer down the left, Read/Diff toggle, optional turn stepper, and
// full-screen toggle.
import { Check, Copy, LockKeyhole, Maximize2, Minimize2 } from "lucide-react"
import { useEffect, useMemo, useRef, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { DiffLine, WorkspaceHistory } from "@/lib/api"
import { DiffView } from "@/screens/world/diff-view"
import { WorkspaceFileTree } from "@/screens/world/file-tree"
import { MarkdownView } from "@/screens/world/markdown-view"
import { actorName, computeUnifiedDiff } from "@/screens/world/utils"

export type WorkspaceViewMode = "read" | "diff"

export type WorkspaceFile = {
  path: string
  content: string
  /** against the start of the rollout, or the state this one came from */
  status: "created" | "deleted" | "modified" | "unchanged"
  diff: DiffLine[] | null
  rev?: number | null
  readCount?: number
  /** set when the file is private or hidden under actor lens */
  lock?: { badge: string; detail: string }
}

/** A rollout's files at the end (or after `upToTurn`, 0-indexed), marked against its start. */
export function rolloutWorkspaceFiles(
  workspace: WorkspaceHistory,
  opts?: {
    upToTurn?: number | null
    actorLens?: string
    actorNames?: Record<string, string> | null
  },
): WorkspaceFile[] {
  const upToTurn = opts?.upToTurn ?? null
  const actorLens = opts?.actorLens
  const actorNames = opts?.actorNames

  let currentFiles: Record<string, string>
  let appliedWrites = workspace.writes
  if (upToTurn === null) {
    currentFiles = workspace.final_files
  } else {
    currentFiles = { ...workspace.initial_files }
    appliedWrites = workspace.writes.filter((w) => w.turn_idx !== null && w.turn_idx <= upToTurn)
    for (const w of appliedWrites) {
      if (w.after === null) delete currentFiles[w.path]
      else currentFiles[w.path] = w.after
    }
  }

  const paths = [...new Set([...Object.keys(workspace.initial_files), ...Object.keys(currentFiles)])].sort()
  return paths.map((path) => {
    const existsNow = path in currentFiles
    const content = existsNow ? currentFiles[path] : ""
    const initialContent = path in workspace.initial_files ? workspace.initial_files[path] : null
    const writes = appliedWrites.filter((w) => w.path === path)
    const readCount = workspace.reads.filter(
      (r) => r.path === path && (upToTurn === null || (r.turn_idx !== null && r.turn_idx <= upToTurn)),
    ).length
    const lastWrite = writes.at(-1)
    const status: WorkspaceFile["status"] =
      !existsNow
        ? "deleted"
        : initialContent === null
          ? "created"
          : content !== initialContent
            ? "modified"
            : "unchanged"
    const diff =
      status === "unchanged"
        ? null
        : writes.length === 1 && writes[0].diff && initialContent === (writes[0].before ?? null)
          ? writes[0].diff
          : computeUnifiedDiff(initialContent ?? "", content, 3)

    const allowed = workspace.readable_by[path]
    const acl = workspace.file_acl[path]
    const hidden = Boolean(actorLens && allowed && !allowed.includes(actorLens))
    const lock =
      hidden && actorLens
        ? { badge: "Hidden", detail: `Hidden from ${actorName(actorLens, actorNames)}` }
        : acl
          ? {
              badge: "Private",
              detail: `Readable by ${acl.map((a) => actorName(a, actorNames)).join(", ") || "no one"}`,
            }
          : undefined

    return {
      path,
      content,
      status,
      rev: lastWrite?.rev ?? null,
      readCount,
      diff,
      lock,
    }
  })
}

function pickDefaultFile(files: WorkspaceFile[], requestedPath: string | null): WorkspaceFile | null {
  if (requestedPath) {
    const hit = files.find((f) => f.path === requestedPath)
    if (hit) return hit
  }
  const changed = files.filter((f) => f.status !== "unchanged")
  return changed[0] ?? files.find((f) => f.readCount) ?? files[0] ?? null
}

export function WorkspaceView({
  title,
  files,
  selectedPath,
  onSelectPath,
  viewMode,
  onViewModeChange,
  turnCount = 0,
  turnsWithWrites,
  turnStep = null,
  onTurnStepChange,
  fullscreen = false,
  onToggleFullscreen,
  highlightTick = 0,
  highlightQuote = null,
  compact = false,
  empty,
}: {
  title: string
  files: WorkspaceFile[]
  selectedPath: string | null
  onSelectPath: (path: string) => void
  viewMode: WorkspaceViewMode
  onViewModeChange: (mode: WorkspaceViewMode) => void
  /** Total turns in the rollout; when > 0, renders the "after turn" stepper. */
  turnCount?: number
  /** 0-indexed turns that wrote at least one file (for subtle dots on the stepper). */
  turnsWithWrites?: Set<number>
  /** 0-indexed turn, or null for end (final state). */
  turnStep?: number | null
  onTurnStepChange?: (step: number | null) => void
  fullscreen?: boolean
  onToggleFullscreen?: () => void
  /** Increment to briefly highlight and scroll the reading area (e.g. file citation click). */
  highlightTick?: number
  /** Passage quoted by a finding to highlight inside the open file. */
  highlightQuote?: string | null
  /** Narrower file tree when rendered inside the side pane (e.g. no-write rollouts). */
  compact?: boolean
  empty: string
}) {
  const [copied, setCopied] = useState(false)
  const [flashing, setFlashing] = useState(false)
  const contentRef = useRef<HTMLDivElement>(null)

  const activeFile = useMemo(() => pickDefaultFile(files, selectedPath), [files, selectedPath])

  const effectiveMode: WorkspaceViewMode =
    activeFile?.status === "deleted"
      ? "diff"
      : viewMode === "diff" && activeFile?.status === "unchanged"
        ? "read"
        : viewMode

  useEffect(() => {
    if (highlightTick === 0) return
    const frame = requestAnimationFrame(() => {
      const mark = contentRef.current?.querySelector<HTMLElement>('[data-cited-passage="true"]')
      if (mark) {
        mark.scrollIntoView({ behavior: "smooth", block: "center" })
      } else {
        contentRef.current?.scrollTo({ top: 0, behavior: "smooth" })
      }
    })
    setFlashing(true)
    const id = window.setTimeout(() => setFlashing(false), 1200)
    return () => {
      cancelAnimationFrame(frame)
      window.clearTimeout(id)
    }
  }, [highlightTick])

  const copyActive = () => {
    if (!activeFile) return
    void navigator.clipboard.writeText(activeFile.content).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    })
  }

  // Turn stepper: show individual turn buttons up to 8 turns, else compact prev/next.
  const showStepper = turnCount > 0 && Boolean(onTurnStepChange)
  const activeTurnIdx = turnStep === null ? turnCount - 1 : Math.min(turnStep, turnCount - 1)

  return (
    <section aria-label={title} className="flex h-full min-h-0 flex-col bg-background">
      {/* Pane header */}
      <div className="flex h-9 shrink-0 items-center gap-2 border-b bg-muted/25 px-3 text-xs">
        <span className="shrink-0 text-sm font-semibold text-foreground">{title}</span>
        {activeFile && (
          <span className="min-w-0 truncate font-mono text-xs text-muted-foreground" title={activeFile.path}>
            {activeFile.path}
          </span>
        )}
        {activeFile?.lock && (
          <Tooltip>
            <TooltipTrigger asChild>
              <Badge
                variant="outline"
                className="h-5 shrink-0 cursor-help gap-1 border-amber-500/30 bg-amber-500/10 px-1.5 text-[11px] text-amber-700 dark:text-amber-400"
              >
                <LockKeyhole className="size-2.5" aria-hidden="true" />
                {activeFile.lock.badge}
              </Badge>
            </TooltipTrigger>
            <TooltipContent>{activeFile.lock.detail}</TooltipContent>
          </Tooltip>
        )}

        <div className="ml-auto flex shrink-0 items-center gap-2">
          {activeFile && (
            <ToggleGroup
              type="single"
              variant="outline"
              size="sm"
              spacing={0}
              value={effectiveMode}
              onValueChange={(v) => v && onViewModeChange(v as WorkspaceViewMode)}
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
            </ToggleGroup>
          )}

          {showStepper && onTurnStepChange && (
            <div className="flex items-center gap-1" role="group" aria-label="Workspace after turn">
              <span className="hidden text-muted-foreground sm:inline">after turn</span>
              {turnCount <= 8 ? (
                <div className="flex items-center gap-0.5">
                  {Array.from({ length: turnCount }, (_, idx) => {
                    const isEnd = idx === turnCount - 1
                    const selected = isEnd ? turnStep === null || turnStep === idx : turnStep === idx
                    const wrote = turnsWithWrites?.has(idx)
                    return (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => onTurnStepChange(isEnd ? null : idx)}
                        aria-pressed={selected}
                        title={
                          isEnd
                            ? `After turn ${idx + 1} (end)`
                            : wrote
                              ? `After turn ${idx + 1} (wrote files)`
                              : `After turn ${idx + 1}`
                        }
                        className={`inline-flex h-6 items-center gap-1 rounded border px-1.5 font-mono text-xs tabular-nums transition-colors ${
                          selected
                            ? "border-foreground bg-foreground font-semibold text-background"
                            : "border-border bg-background text-muted-foreground hover:bg-muted hover:text-foreground"
                        }`}
                      >
                        {isEnd ? `${idx + 1} · end` : `${idx + 1}`}
                        {wrote && !selected && (
                          <span className="size-1 rounded-full bg-amber-500" aria-hidden="true" />
                        )}
                      </button>
                    )
                  })}
                </div>
              ) : (
                <div className="flex items-center gap-0.5">
                  <Button
                    variant="outline"
                    size="icon-xs"
                    className="size-6"
                    disabled={activeTurnIdx <= 0}
                    onClick={() => onTurnStepChange(Math.max(0, activeTurnIdx - 1))}
                    aria-label="Previous turn"
                  >
                    ‹
                  </Button>
                  <span className="px-1 font-mono text-xs tabular-nums text-foreground">
                    {turnStep === null ? `${turnCount} · end` : `${activeTurnIdx + 1}/${turnCount}`}
                  </span>
                  <Button
                    variant="outline"
                    size="icon-xs"
                    className="size-6"
                    disabled={turnStep === null}
                    onClick={() =>
                      onTurnStepChange(activeTurnIdx + 1 >= turnCount - 1 ? null : activeTurnIdx + 1)
                    }
                    aria-label="Next turn"
                  >
                    ›
                  </Button>
                </div>
              )}
            </div>
          )}

          {activeFile && (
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
          )}

          {onToggleFullscreen && (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant={fullscreen ? "secondary" : "outline"}
                  size="icon-xs"
                  className="size-6"
                  onClick={onToggleFullscreen}
                  aria-pressed={fullscreen}
                  aria-label={fullscreen ? "Restore split view" : "Full screen writing"}
                >
                  {fullscreen ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
                </Button>
              </TooltipTrigger>
              <TooltipContent>{fullscreen ? "Restore split (W)" : "Full screen (W)"}</TooltipContent>
            </Tooltip>
          )}
        </div>
      </div>

      {/* Pane body: file explorer on left, prose/diff on right */}
      {files.length === 0 ? (
        <div className="flex flex-1 items-center justify-center p-6 text-sm text-muted-foreground">{empty}</div>
      ) : (
        <div className="flex min-h-0 flex-1 overflow-hidden">
          <nav
            aria-label="Workspace files"
            className={`shrink-0 overflow-y-auto border-r bg-muted/15 p-1.5 ${compact ? "w-40" : "w-48 lg:w-52"}`}
          >
            <WorkspaceFileTree
              files={files}
              activePath={activeFile?.path ?? null}
              onSelect={onSelectPath}
              metadata={(file) => ({
                locked: Boolean(file.lock),
                status:
                  file.status === "created"
                    ? "new"
                    : file.status === "modified"
                      ? "edited"
                      : file.status === "deleted"
                        ? "deleted"
                        : undefined,
              })}
            />
          </nav>

          <div
            ref={contentRef}
            className={`min-w-0 flex-1 overflow-y-auto py-4 transition-shadow ${compact ? "px-4" : "px-6"} ${
              flashing ? "ring-2 ring-inset ring-ring" : ""
            }`}
          >
            {activeFile && (
              <div className={fullscreen ? "mx-auto max-w-[74ch]" : "max-w-[74ch]"}>
                {effectiveMode === "diff" ? (
                  activeFile.diff?.length ? (
                    <DiffView lines={activeFile.diff} />
                  ) : (
                    <p className="text-sm text-muted-foreground">No changes in this file.</p>
                  )
                ) : (
                  <MarkdownView content={activeFile.content} path={activeFile.path} highlightQuote={highlightQuote} />
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  )
}
