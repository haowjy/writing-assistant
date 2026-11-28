import { useQuery } from "@tanstack/react-query"
import { Check, Copy, FileText, LockKeyhole } from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { worldKbQuery } from "@/lib/api"
import { DiffView } from "@/screens/world/diff-view"
import { MarkdownView } from "@/screens/world/markdown-view"
import { actorName, basename, groupFilesByFolder } from "@/screens/world/utils"

type ViewMode = "read" | "diff" | "raw"

export function KBExplorer({
  worldName,
  at,
}: {
  worldName: string
  at?: string
}) {
  const { data: kb, isPending, error } = useQuery(worldKbQuery(worldName, at))
  const [selectedPath, setSelectedPath] = useState<string | null>(null)
  const [mode, setMode] = useState<ViewMode>("read")
  const [copied, setCopied] = useState(false)

  const files = useMemo(() => kb?.files ?? [], [kb])
  const grouped = useMemo(() => groupFilesByFolder(files), [files])

  const activeFile = useMemo(() => {
    if (selectedPath) {
      const exact = files.find((f) => f.path === selectedPath)
      if (exact) return exact
    }
    return files.find((f) => f.created || f.changed) ?? files[0] ?? null
  }, [files, selectedPath])

  const hasDiff = Boolean(activeFile?.diff && activeFile.diff.length > 0)
  const effectiveMode: ViewMode = mode === "diff" && !hasDiff ? "read" : mode

  const copyContent = () => {
    if (!activeFile) return
    void navigator.clipboard.writeText(activeFile.text).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    })
  }

  if (error) {
    return (
      <div className="rounded-md border border-destructive/30 bg-destructive/10 p-4 text-sm text-destructive">
        {String(error.message)}
      </div>
    )
  }

  if (isPending || !kb) {
    return (
      <div className="grid min-h-[26rem] grid-cols-[220px_1fr] gap-4">
        <Skeleton className="h-full" />
        <Skeleton className="h-full" />
      </div>
    )
  }

  if (files.length === 0) {
    return (
      <div className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
        No KB files at this state.
      </div>
    )
  }

  return (
    <div className="flex min-h-[calc(100vh-11rem)] flex-col overflow-hidden rounded-lg border bg-card md:flex-row">
      {/* Left folder tree */}
      <aside
        aria-label="KB files"
        className="w-full shrink-0 overflow-y-auto border-b bg-muted/15 p-2 md:w-56 md:border-r md:border-b-0"
      >
        <div className="space-y-3">
          {grouped.map(({ folder, items }) => (
            <div key={folder || "__root__"}>
              {folder && (
                <div className="px-2 pb-1 font-mono text-[11px] font-medium text-muted-foreground">
                  {folder}
                </div>
              )}
              <ul className="space-y-0.5">
                {items.map((file) => {
                  const selected = activeFile?.path === file.path
                  const allowedActors = file.readable_by?.map((a) => actorName(a, kb.actor_names)) ?? []
                  return (
                    <li key={file.path}>
                      <button
                        type="button"
                        onClick={() => setSelectedPath(file.path)}
                        className={`flex w-full items-center gap-1.5 rounded-md px-2 py-1.5 text-left text-xs transition-colors ${
                          selected
                            ? "bg-secondary font-medium text-foreground"
                            : "text-foreground/80 hover:bg-muted/70 hover:text-foreground"
                        }`}
                      >
                        <FileText className="size-3.5 shrink-0 text-muted-foreground/75" aria-hidden="true" />
                        <span className="min-w-0 flex-1 truncate">{basename(file.path)}</span>
                        {file.locked && (
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <span
                                className="inline-flex shrink-0 items-center text-amber-600 dark:text-amber-400"
                                aria-label="Restricted file"
                              >
                                <LockKeyhole className="size-3" aria-hidden="true" />
                              </span>
                            </TooltipTrigger>
                            <TooltipContent>
                              {allowedActors.length > 0
                                ? `Readable by ${allowedActors.join(", ")}`
                                : "Restricted access"}
                            </TooltipContent>
                          </Tooltip>
                        )}
                        {file.created && (
                          <span className="shrink-0 font-mono text-[10px] text-emerald-700 dark:text-emerald-400">
                            new
                          </span>
                        )}
                        {file.changed && !file.created && (
                          <span className="shrink-0 font-mono text-[10px] text-amber-700 dark:text-amber-400">
                            edited
                          </span>
                        )}
                      </button>
                    </li>
                  )
                })}
              </ul>
            </div>
          ))}
        </div>
      </aside>

      {/* Right reader */}
      {activeFile && (
        <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-muted/10 px-4 py-2">
            <div className="flex min-w-0 items-center gap-2">
              <span className="truncate font-mono text-xs font-medium text-foreground">
                {activeFile.path}
              </span>
              {activeFile.created && (
                <Badge
                  variant="outline"
                  className="h-4 border-emerald-500/30 bg-emerald-500/10 px-1.5 font-mono text-[10px] text-emerald-700 dark:text-emerald-400"
                >
                  new
                </Badge>
              )}
              {activeFile.changed && !activeFile.created && (
                <Badge
                  variant="outline"
                  className="h-4 border-amber-500/30 bg-amber-500/10 px-1.5 font-mono text-[10px] text-amber-700 dark:text-amber-400"
                >
                  changed vs parent
                </Badge>
              )}
              {activeFile.locked && activeFile.readable_by && (
                <span className="hidden items-center gap-1 text-[11px] text-amber-700 sm:inline-flex dark:text-amber-400">
                  <LockKeyhole className="size-3" aria-hidden="true" />
                  {activeFile.readable_by.map((a) => actorName(a, kb.actor_names)).join(", ")}
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              <ToggleGroup
                type="single"
                variant="outline"
                size="sm"
                spacing={0}
                value={effectiveMode}
                onValueChange={(v) => v && setMode(v as ViewMode)}
                aria-label="File display mode"
              >
                <ToggleGroupItem value="read" className="h-6 px-2 text-[11px]">
                  Read
                </ToggleGroupItem>
                {kb.parent_ep && (
                  <ToggleGroupItem value="diff" disabled={!hasDiff} className="h-6 px-2 text-[11px]">
                    Diff vs parent
                  </ToggleGroupItem>
                )}
                <ToggleGroupItem value="raw" className="h-6 px-2 text-[11px]">
                  Raw
                </ToggleGroupItem>
              </ToggleGroup>

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    onClick={copyContent}
                    aria-label="Copy file text"
                  >
                    {copied ? <Check className="size-3 text-emerald-600" /> : <Copy className="size-3" />}
                  </Button>
                </TooltipTrigger>
                <TooltipContent>{copied ? "Copied" : "Copy"}</TooltipContent>
              </Tooltip>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
            {effectiveMode === "read" ? (
              <MarkdownView content={activeFile.text} path={activeFile.path} />
            ) : effectiveMode === "diff" ? (
              <DiffView lines={activeFile.diff ?? []} />
            ) : (
              <pre className="font-mono text-xs leading-5 whitespace-pre-wrap wrap-break-word text-foreground/90">
                {activeFile.text || "(empty)"}
              </pre>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
