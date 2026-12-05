import { ChevronDown, ChevronRight, FileText, Folder, FolderOpen, LockKeyhole } from "lucide-react"
import { memo, useMemo, useState } from "react"

import { Button } from "@/components/ui/button"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { cn } from "@/lib/utils"

type FileEntry = { path: string }
type FolderNode<T> = { folders: Map<string, FolderNode<T>>; files: T[] }

function buildTree<T extends FileEntry>(files: readonly T[]): FolderNode<T> {
  const root: FolderNode<T> = { folders: new Map(), files: [] }
  for (const file of files) {
    let node = root
    for (const segment of file.path.split("/").slice(0, -1)) {
      let folder = node.folders.get(segment)
      if (!folder) {
        folder = { folders: new Map(), files: [] }
        node.folders.set(segment, folder)
      }
      node = folder
    }
    node.files.push(file)
  }
  return root
}

type FileMetadata = {
  locked?: boolean
  status?: "new" | "edited" | "deleted"
  text?: string
  label?: string
}

const statusClass = {
  new: "text-emerald-700 dark:text-emerald-400",
  edited: "text-amber-700 dark:text-amber-400",
  deleted: "text-destructive",
}

type TreeProps<T> = {
  files: readonly T[]
  activePath?: string | null
  onSelect?: (path: string) => void
  metadata?: (file: T) => FileMetadata
}

const row = "flex min-h-7 w-full items-center gap-1.5 rounded px-1.5 py-0.5 text-left text-xs"
const interactive = "hover:bg-muted focus-visible:outline-2 focus-visible:outline-ring"

export function WorkspaceFileTree<T extends FileEntry>({ files, ...props }: TreeProps<T>) {
  const root = useMemo(() => buildTree(files), [files])
  return <TreeBranch node={root} {...props} />
}

function TreeBranch<T extends FileEntry>({
  node,
  activePath,
  onSelect,
  metadata,
}: Omit<TreeProps<T>, "files"> & { node: FolderNode<T> }) {
  return (
    <ul className="space-y-0.5">
      {[...node.folders].sort(([a], [b]) => a.localeCompare(b)).map(([name, folder]) => (
        <li key={name}>
          <details open>
            <summary className={cn(row, interactive, "cursor-pointer font-medium text-muted-foreground [&::-webkit-details-marker]:hidden")}>
              <ChevronRight className="size-3 shrink-0 transition-transform [details[open]>summary>&]:rotate-90" aria-hidden="true" />
              <Folder className="size-3.5 shrink-0 [details[open]>summary>&]:hidden" aria-hidden="true" />
              <FolderOpen className="hidden size-3.5 shrink-0 [details[open]>summary>&]:block" aria-hidden="true" />
              <span className="truncate">{name}</span>
            </summary>
            <div className="ml-2.5 border-l pl-1">
              <TreeBranch node={folder} activePath={activePath} onSelect={onSelect} metadata={metadata} />
            </div>
          </details>
        </li>
      ))}
      {[...node.files].sort((a, b) => a.path.localeCompare(b.path)).map((file) => {
        const name = file.path.slice(file.path.lastIndexOf("/") + 1)
        const active = file.path === activePath
        const trailing = metadata?.(file)
        const statusGlyph =
          trailing?.status === "new" ? "+" : trailing?.status === "edited" ? "●" : trailing?.status === "deleted" ? "−" : null
        const statusTitle =
          trailing?.status === "new"
            ? "New file"
            : trailing?.status === "edited"
              ? "Edited file"
              : trailing?.status === "deleted"
                ? "Deleted file"
                : undefined
        const content = (
          <>
            <FileText className="ml-1.5 size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
            <span className="min-w-0 flex-1 truncate" title={file.path}>
              {name}
            </span>
            {trailing && (
              <span className="flex shrink-0 items-center gap-1 text-[11px] text-muted-foreground">
                {trailing.locked && (
                  <LockKeyhole
                    className="size-3 shrink-0 text-amber-700 dark:text-amber-400"
                    role="img"
                    aria-label="Private file"
                  />
                )}
                {trailing.status && statusGlyph ? (
                  <span
                    title={statusTitle}
                    aria-label={statusTitle}
                    className={cn("font-mono text-xs font-semibold leading-none", statusClass[trailing.status])}
                  >
                    {statusGlyph}
                  </span>
                ) : trailing.label ? (
                  <span className="truncate">{trailing.label}</span>
                ) : trailing.text !== undefined ? (
                  <FileWordCount text={trailing.text} />
                ) : null}
              </span>
            )}
          </>
        )
        return (
          <li key={file.path}>
            {onSelect ? (
              <button
                type="button"
                aria-current={active || undefined}
                title={file.path}
                onClick={() => onSelect(file.path)}
                className={cn(row, interactive, active ? "bg-accent font-semibold text-accent-foreground" : "text-foreground/90")}
              >
                {content}
              </button>
            ) : <div className={row} title={file.path}>{content}</div>}
          </li>
        )
      })}
    </ul>
  )
}

export function WorkspaceFilePicker<T extends FileEntry>({
  label, onSelect, ...tree
}: TreeProps<T> & { label: string; onSelect: (path: string) => void }) {
  const [open, setOpen] = useState(false)
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" size="sm" className="shrink-0 text-sm">
          <FolderOpen aria-hidden="true" />
          {label}
          <ChevronDown className="text-muted-foreground" aria-hidden="true" />
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        aria-label={label}
        className="max-h-(--radix-popover-content-available-height) w-80 max-w-(--radix-popover-content-available-width) overflow-y-auto p-1.5"
      >
        <WorkspaceFileTree
          {...tree}
          onSelect={(path) => {
            onSelect(path)
            setOpen(false)
          }}
        />
      </PopoverContent>
    </Popover>
  )
}

const FileWordCount = memo(function FileWordCount({ text }: { text: string }) {
  const words = text.match(/\S+/g)?.length ?? 0
  return <span className="tabular-nums">{words.toLocaleString()} {words === 1 ? "word" : "words"}</span>
})
