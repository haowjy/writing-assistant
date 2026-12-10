// Halo GRPO training rollouts browser and episode inspector.
import { useQuery } from "@tanstack/react-query"
import { Link } from "@tanstack/react-router"
import { ChevronDown, ChevronRight, ExternalLink, FileText, PanelRightClose, PanelRightOpen, Wrench } from "lucide-react"
import { useMemo, useState } from "react"

import { Picker } from "@/components/picker"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet"
import { Skeleton } from "@/components/ui/skeleton"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import {
  trainingRolloutDetailQuery,
  trainingRolloutsQuery,
  type GrpoEdit,
  type GrpoRolloutDetail,
  type GrpoRolloutSummary,
  type GrpoTurn,
  type GrpoTurnBlock,
} from "@/lib/api"
import { cn } from "@/lib/utils"
import { formatAdv, kindBadgeClass, rewardToneClass } from "@/lib/view"
import type { TrainingSearch } from "@/router"

const chipItem = "h-8 gap-1.5 px-2.5 text-xs"

// -- Full browser tab (/training?tab=rollouts) ---------------------------------------------------

export function GrpoRolloutsBrowser({
  search,
  onSearchChange,
}: {
  search: TrainingSearch
  onSearchChange: (next: Partial<TrainingSearch>) => void
}) {
  const [showFiles, setShowFiles] = useState(true)
  const { data, isLoading, error } = useQuery(
    trainingRolloutsQuery({
      run: search.run,
      step: search.step,
      kind: search.kind,
      judged: search.judged,
      world: search.world,
    }),
  )

  const rollouts = data?.rollouts ?? []
  const selectedId = useMemo(() => {
    const list = data?.rollouts ?? []
    if (search.ep && list.some((r) => r.id === search.ep)) return search.ep
    return list[0]?.id
  }, [search.ep, data?.rollouts])

  const { data: detail, isLoading: detailLoading } = useQuery(trainingRolloutDetailQuery(selectedId))

  if (isLoading && !data) {
    return (
      <div className="space-y-3">
        <Skeleton className="h-9 w-full" />
        <Skeleton className="h-[28rem] w-full" />
      </div>
    )
  }

  if (error) {
    return (
      <div role="alert" className="rounded-lg border border-destructive/35 bg-card p-4 text-sm text-destructive">
        Could not load training rollouts: {error.message}
      </div>
    )
  }

  if (data && !data.available && data.error) {
    return (
      <div role="alert" className="rounded-lg border border-amber-500/35 bg-card p-4 text-sm text-amber-800 dark:text-amber-300">
        {data.error}
      </div>
    )
  }

  if (!data || data.all_total === 0) {
    return (
      <div className="rounded-lg border bg-card p-5 text-sm text-muted-foreground">
        No Halo GRPO completion parquet files found. Start with{" "}
        <code className="font-mono text-foreground">--train PATH</code> pointing to a Halo run directory containing{" "}
        <code className="font-mono text-foreground">completions/completions_*/rank*.parquet</code> (and optionally{" "}
        <code className="font-mono text-foreground">--train-dataset PATH</code>).
      </div>
    )
  }

  const worldItems = data.worlds.map((w) => ({ value: w, label: w }))

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          aria-label="Filter by step"
          value={search.step ?? "all"}
          onValueChange={(v) => v && onSearchChange({ step: v === "all" ? undefined : v })}
        >
          <ToggleGroupItem value="all" className={chipItem}>All steps</ToggleGroupItem>
          {data.steps.map((s) => (
            <ToggleGroupItem key={s} value={String(s)} className={chipItem}>
              Step {s}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>

        {data.kinds.length > 0 && (
          <ToggleGroup
            type="single"
            variant="outline"
            size="sm"
            aria-label="Filter by task kind"
            value={search.kind ?? "all"}
            className="flex-wrap"
            onValueChange={(v) => v && onSearchChange({ kind: v === "all" ? undefined : v })}
          >
            <ToggleGroupItem value="all" className={chipItem}>All kinds</ToggleGroupItem>
            {data.kinds.map((k) => (
              <ToggleGroupItem key={k} value={k} className={chipItem}>
                {k}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        )}

        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          aria-label="Filter by judge status"
          value={search.judged ?? "all"}
          onValueChange={(v) =>
            v && onSearchChange({ judged: v === "all" ? undefined : (v as "1" | "0") })
          }
        >
          <ToggleGroupItem value="all" className={chipItem}>Any status</ToggleGroupItem>
          <ToggleGroupItem value="1" className={chipItem}>Judged</ToggleGroupItem>
          <ToggleGroupItem value="0" className={chipItem}>Unjudged</ToggleGroupItem>
        </ToggleGroup>

        {worldItems.length > 0 && (
          <Picker
            label="Filter by world"
            trigger={search.world || "All worlds"}
            placeholder="World…"
            triggerClassName="h-8 border px-2.5 text-xs font-normal"
            current={search.world ?? ""}
            onSelect={(w) => onSearchChange({ world: w || undefined })}
            groups={[{ items: [{ value: "", label: "All worlds" }, ...worldItems] }]}
          />
        )}

        <span className="ml-auto text-xs text-muted-foreground tabular-nums">
          {data.total} {data.total === 1 ? "episode" : "episodes"}
          {data.total !== data.all_total && ` of ${data.all_total}`}
        </span>

        <Button
          variant="outline"
          size="xs"
          className="h-8 gap-1.5 px-2.5 text-xs"
          onClick={() => setShowFiles((s) => !s)}
          aria-pressed={showFiles}
        >
          {showFiles ? <PanelRightClose className="size-3.5" aria-hidden="true" /> : <PanelRightOpen className="size-3.5" aria-hidden="true" />}
          <span className="hidden sm:inline">World files</span>
        </Button>
      </div>

      {rollouts.length === 0 ? (
        <p className="rounded-lg border bg-card px-4 py-6 text-sm text-muted-foreground">
          No training rollouts match these filters.
        </p>
      ) : (
        <div
          className={cn(
            "grid min-h-0 gap-3 lg:h-[calc(100dvh-var(--app-nav-height)-11rem)]",
            showFiles
              ? "lg:grid-cols-[290px_minmax(0,1fr)_320px]"
              : "lg:grid-cols-[290px_minmax(0,1fr)]",
          )}
        >
          <div className="min-h-0 space-y-1.5 overflow-y-auto pr-1">
            {rollouts.map((ep) => (
              <EpisodeListItem
                key={ep.id}
                ep={ep}
                selected={ep.id === selectedId}
                onSelect={() => onSearchChange({ ep: ep.id })}
              />
            ))}
          </div>

          <div className="min-h-0 overflow-y-auto pr-1">
            {detailLoading || !detail ? (
              <div className="space-y-3">
                <Skeleton className="h-24 w-full" />
                <Skeleton className="h-48 w-full" />
                <Skeleton className="h-36 w-full" />
              </div>
            ) : (
              <GrpoEpisodeDetail ep={detail} showWorldLink />
            )}
          </div>

          {showFiles && (
            <div className="min-h-0 overflow-y-auto">
              {detail ? (
                <GrpoWorldFiles files={detail.files} world={detail.world} />
              ) : (
                <Skeleton className="h-64 w-full" />
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function EpisodeListItem({
  ep,
  selected,
  onSelect,
}: {
  ep: GrpoRolloutSummary
  selected: boolean
  onSelect: () => void
}) {
  return (
    <button
      type="button"
      onClick={onSelect}
      className={cn(
        "block w-full cursor-pointer rounded-lg border p-2.5 text-left transition-colors",
        selected
          ? "border-foreground/50 bg-accent/70"
          : "bg-card hover:border-foreground/30 hover:bg-muted/40",
      )}
    >
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="flex min-w-0 items-center gap-1.5">
          {ep.kind && (
            <Badge variant="outline" className={cn("h-4.5 px-1.5 text-[10px] font-medium", kindBadgeClass(ep.kind))}>
              {ep.kind}
            </Badge>
          )}
          <span className="font-mono font-semibold tabular-nums">
            S{ep.step}#{ep.idx}
          </span>
        </span>
        <span className={cn("shrink-0 font-mono font-semibold tabular-nums", rewardToneClass(ep.reward))}>
          {ep.reward.toFixed(3)}{" "}
          <span className="font-normal text-muted-foreground">({formatAdv(ep.advantage)})</span>
        </span>
      </div>

      <div className="mt-1 truncate font-mono text-[11px] text-muted-foreground" title={ep.situation_id ?? ep.prompt_preview}>
        {ep.situation_id ?? ep.prompt_preview}
      </div>

      <div className="mt-1.5 flex flex-wrap items-center gap-1">
        {ep.penalties.length > 0 ? (
          ep.penalties.map((p) => (
            <Badge
              key={p.key}
              variant="outline"
              className="h-4 border-red-500/35 bg-red-500/10 px-1 font-mono text-[10px] text-red-700 dark:text-red-300"
            >
              {p.name}:{p.value.toFixed(2)}
            </Badge>
          ))
        ) : ep.judged ? (
          <span className="text-[11px] text-emerald-700 dark:text-emerald-400">judged · clean</span>
        ) : (
          <span className="text-[11px] text-muted-foreground">unjudged</span>
        )}
        {ep.edits_count > 0 && (
          <span className="ml-auto font-mono text-[10px] text-muted-foreground tabular-nums">
            {ep.edits_count} {ep.edits_count === 1 ? "edit" : "edits"}
          </span>
        )}
      </div>
    </button>
  )
}

// -- Episode Detail (shared between Training Rollouts tab and World Sheet) -----------------------

export function GrpoEpisodeDetail({
  ep,
  showWorldLink = true,
}: {
  ep: GrpoRolloutDetail
  showWorldLink?: boolean
}) {
  const rcEntries = Object.entries(ep.reward_components).filter(
    ([k, v]) => k === "reward/objective" || Math.abs(v) > 1e-6,
  )
  const verdictEntries = Object.entries(ep.reward_details)

  return (
    <div className="space-y-3">
      <section className="rounded-lg border bg-card p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold tabular-nums">
              Step {ep.step} · #{ep.idx}
              {ep.situation_id && <span className="font-mono font-normal text-muted-foreground"> · {ep.situation_id}</span>}
            </h3>
            {ep.kind && (
              <Badge variant="outline" className={cn("h-5 px-1.5 text-[11px] font-medium", kindBadgeClass(ep.kind))}>
                {ep.kind}
              </Badge>
            )}
          </div>
          {showWorldLink && ep.world && (
            <Link
              to="/worlds/$world"
              params={{ world: ep.world }}
              className="inline-flex items-center gap-1 text-xs font-medium text-foreground underline-offset-2 hover:underline"
            >
              Open {ep.world}
              <ExternalLink className="size-3" aria-hidden="true" />
            </Link>
          )}
        </div>

        {ep.title && <p className="mt-1 text-xs text-muted-foreground">{ep.title}</p>}

        <div className="mt-2.5 flex flex-wrap gap-1.5 text-xs tabular-nums">
          <span className="rounded-md border bg-muted/40 px-2 py-0.5">
            <span className="text-muted-foreground">Reward </span>
            <strong className={cn("font-mono", rewardToneClass(ep.reward))}>{ep.reward.toFixed(4)}</strong>
          </span>
          <span className="rounded-md border bg-muted/40 px-2 py-0.5 font-mono">
            <span className="font-sans text-muted-foreground">GRPO Adv </span>
            {ep.advantage >= 0 ? "+" : ""}
            {ep.advantage.toFixed(3)}
          </span>
          {rcEntries.map(([k, v]) => {
            const isNeg = k !== "reward/objective" && v < -1e-6
            return (
              <span
                key={k}
                className={cn(
                  "rounded-md border px-2 py-0.5 font-mono",
                  isNeg
                    ? "border-red-500/35 bg-red-500/10 text-red-700 dark:text-red-300"
                    : "bg-muted/40 text-foreground",
                )}
              >
                <span className="font-sans text-muted-foreground">{k.replace(/^reward\//, "")} </span>
                {v.toFixed(4)}
              </span>
            )
          })}
        </div>
      </section>

      <section className="rounded-lg border bg-card p-3.5">
        <h4 className="mb-2.5 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
          Conversation &amp; Model Responses ({ep.visible_messages.length})
        </h4>
        {ep.visible_messages.length > 0 ? (
          <div className="space-y-2.5">
            {ep.visible_messages.map((m) => (
              <div key={m.idx} className="overflow-hidden rounded-md border">
                <div
                  className={cn(
                    "flex items-center justify-between px-3 py-1 text-[11px] font-semibold uppercase tracking-wide",
                    m.role === "user"
                      ? "bg-sky-500/10 text-sky-800 dark:text-sky-300"
                      : "bg-emerald-500/10 text-emerald-800 dark:text-emerald-300",
                  )}
                >
                  <span>
                    {m.role} (turn #{m.idx})
                  </span>
                  <span className="font-mono font-normal tabular-nums">{m.text.length.toLocaleString()} chars</span>
                </div>
                <div className="p-3 text-sm leading-relaxed whitespace-pre-wrap wrap-anywhere">
                  {m.text}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-muted-foreground">
            No final assistant response (episode ended before replying to the author).
          </p>
        )}
      </section>

      {ep.edits.length > 0 && (
        <section className="rounded-lg border bg-card p-3.5">
          <h4 className="mb-2.5 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            File Edits Made ({ep.edits.length})
          </h4>
          <div className="space-y-3">
            {ep.edits.map((ed, i) => (
              <EditCard key={`${ed.turn_idx}-${i}`} edit={ed} />
            ))}
          </div>
        </section>
      )}

      <section className="rounded-lg border bg-card p-3.5">
        <h4 className="mb-2.5 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
          Judge Verdicts ({verdictEntries.length})
        </h4>
        {verdictEntries.length > 0 ? (
          <div className="space-y-2">
            {verdictEntries.map(([name, text]) => {
              const penVal = ep.reward_components[`reward/${name}`]
              const isPen = typeof penVal === "number" && penVal < -1e-6
              return (
                <div
                  key={name}
                  className={cn(
                    "rounded-r-md border border-l-[3px] bg-muted/25 p-3",
                    isPen ? "border-l-red-600 dark:border-l-red-500" : "border-l-emerald-600 dark:border-l-emerald-500",
                  )}
                >
                  <div className="mb-1 flex items-center justify-between gap-2 text-xs font-semibold">
                    <span>{name}</span>
                    {typeof penVal === "number" && (
                      <span className={cn("font-mono tabular-nums", isPen ? "text-red-700 dark:text-red-400" : "text-muted-foreground")}>
                        {penVal.toFixed(3)}
                      </span>
                    )}
                  </div>
                  <div className="text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere text-foreground/90">
                    {text}
                  </div>
                </div>
              )
            })}
          </div>
        ) : (
          <p className="text-xs text-muted-foreground">
            No judge verdicts recorded (episode truncated or errored before grading).
          </p>
        )}
      </section>

      <section className="rounded-lg border bg-card p-3.5">
        <details>
          <summary className="cursor-pointer text-xs font-semibold tracking-wide text-muted-foreground uppercase select-none hover:text-foreground">
            Full Tool-Call Trace ({ep.turns.length} turns)
          </summary>
          <div className="mt-3 space-y-2.5">
            {ep.turns.map((turn) => (
              <TraceTurn key={turn.idx} turn={turn} />
            ))}
          </div>
        </details>
      </section>
    </div>
  )
}

function EditCard({ edit }: { edit: GrpoEdit }) {
  const isDiff = edit.old !== null || edit.new !== null
  return (
    <div className="space-y-1.5 rounded-md border bg-muted/20 p-2.5">
      <div className="flex items-center gap-1.5 font-mono text-xs font-semibold text-amber-700 dark:text-amber-400">
        <Wrench className="size-3" aria-hidden="true" />
        <span>{edit.tool}</span>
        {edit.path && <span className="font-normal text-foreground">{edit.path}</span>}
        <span className="ml-auto font-normal text-muted-foreground">turn #{edit.turn_idx}</span>
      </div>
      {isDiff ? (
        <div className="space-y-1.5">
          {edit.old !== null && (
            <div className="rounded-md border border-red-500/35 bg-red-500/10 p-2.5 text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere text-red-950 dark:text-red-200">
              <div className="mb-1 font-mono text-[10px] font-semibold text-red-700 dark:text-red-400">− old</div>
              {edit.old}
            </div>
          )}
          {edit.new !== null && (
            <div className="rounded-md border border-emerald-500/35 bg-emerald-500/10 p-2.5 text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere text-emerald-950 dark:text-emerald-200">
              <div className="mb-1 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-400">+ new</div>
              {edit.new}
            </div>
          )}
        </div>
      ) : edit.content !== null ? (
        <div className="rounded-md border bg-background p-2.5 text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere">
          <div className="mb-1 font-mono text-[10px] text-muted-foreground">
            content ({edit.content.length.toLocaleString()} chars)
          </div>
          {edit.content}
        </div>
      ) : (
        <pre className="overflow-x-auto rounded-md border bg-background p-2 font-mono text-[11px] whitespace-pre-wrap">
          {JSON.stringify(edit.args, null, 2)}
        </pre>
      )}
    </div>
  )
}

function TraceTurn({ turn }: { turn: GrpoTurn }) {
  const defaultCollapsed = turn.role === "tool" && turn.text.length > 900
  const [open, setOpen] = useState(!defaultCollapsed)

  const headerClass =
    turn.role === "user"
      ? "bg-sky-500/10 text-sky-800 dark:text-sky-300"
      : turn.role === "assistant"
        ? "bg-emerald-500/10 text-emerald-800 dark:text-emerald-300"
        : turn.role === "system"
          ? "bg-violet-500/10 text-violet-800 dark:text-violet-300"
          : "bg-muted/70 text-muted-foreground"

  return (
    <div className="overflow-hidden rounded-md border">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className={cn(
          "flex w-full cursor-pointer items-center justify-between px-3 py-1.5 text-left text-[11px] font-semibold uppercase tracking-wide",
          headerClass,
        )}
      >
        <span className="flex items-center gap-1">
          {open ? <ChevronDown className="size-3" aria-hidden="true" /> : <ChevronRight className="size-3" aria-hidden="true" />}
          {turn.role} #{turn.idx}
          {!open && <span className="font-normal normal-case opacity-80">(collapsed)</span>}
        </span>
        <span className="font-mono font-normal tabular-nums">{turn.text.length.toLocaleString()} chars</span>
      </button>
      {open && (
        <div className={cn("space-y-2 p-3", turn.role === "tool" && "max-h-96 overflow-y-auto bg-muted/20")}>
          {turn.blocks.map((block, i) => (
            <TurnBlockView key={i} block={block} />
          ))}
        </div>
      )}
    </div>
  )
}

function TurnBlockView({ block }: { block: GrpoTurnBlock }) {
  if (block.type === "text") {
    return <div className="text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere">{block.text}</div>
  }
  if (block.type === "reasoning") {
    return (
      <details className="rounded-r-md border-l-2 border-violet-500/70 bg-muted/35 px-2.5 py-1.5 text-xs text-muted-foreground">
        <summary className="cursor-pointer font-medium text-violet-700 select-none dark:text-violet-300">
          reasoning ({block.text.length.toLocaleString()} chars)
        </summary>
        <div className="mt-1.5 whitespace-pre-wrap wrap-anywhere text-foreground/85">{block.text}</div>
      </details>
    )
  }
  if (block.type === "tool_call") {
    return (
      <div className="space-y-1.5">
        <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold text-amber-700 dark:text-amber-400">
          <Wrench className="size-3" aria-hidden="true" />
          <span>{block.name}</span>
        </div>
        {block.diff ? (
          <div className="space-y-1.5">
            {block.diff.path && <div className="font-mono text-[11px] text-muted-foreground">file: {block.diff.path}</div>}
            {block.diff.old != null && (
              <div className="rounded-md border border-red-500/35 bg-red-500/10 p-2 text-xs whitespace-pre-wrap wrap-anywhere text-red-950 dark:text-red-200">
                <div className="mb-0.5 font-mono text-[10px] font-semibold text-red-700 dark:text-red-400">− old</div>
                {block.diff.old}
              </div>
            )}
            {block.diff.new != null && (
              <div className="rounded-md border border-emerald-500/35 bg-emerald-500/10 p-2 text-xs whitespace-pre-wrap wrap-anywhere text-emerald-950 dark:text-emerald-200">
                <div className="mb-0.5 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-400">+ new</div>
                {block.diff.new}
              </div>
            )}
          </div>
        ) : block.write ? (
          <div className="rounded-md border bg-background p-2.5 text-xs whitespace-pre-wrap wrap-anywhere">
            {block.write.path && <div className="mb-1 font-mono text-[11px] text-muted-foreground">{block.write.path}</div>}
            {block.write.content}
          </div>
        ) : (
          <pre className="overflow-x-auto rounded-md border bg-muted/35 p-2 font-mono text-[11px] whitespace-pre-wrap">
            {block.raw ?? JSON.stringify(block.args, null, 2)}
          </pre>
        )}
      </div>
    )
  }
  // tool_result
  if (block.ok === false && block.error) {
    return (
      <div className="rounded-md border border-red-500/35 bg-red-500/10 p-2 font-mono text-[11px] whitespace-pre-wrap wrap-anywhere text-red-800 dark:text-red-200">
        <strong>ERROR:</strong> {block.error}
      </div>
    )
  }
  if (block.matches) {
    return block.matches.length === 0 ? (
      <div className="font-mono text-[11px] text-muted-foreground">No matches</div>
    ) : (
      <div className="space-y-0.5 rounded-md border bg-background p-2 font-mono text-[11px]">
        {block.matches.map((m, i) => (
          <div key={i} className="wrap-anywhere">
            <span className="text-sky-700 dark:text-sky-400">
              {m.path}
              {m.line != null ? `:${m.line}` : ""}
            </span>{" "}
            — {m.text}
          </div>
        ))}
      </div>
    )
  }
  if (block.files) {
    return (
      <div className="space-y-0.5 rounded-md border bg-background p-2 font-mono text-[11px]">
        {block.files.map((f, i) => (
          <div key={i}>
            <span className="text-sky-700 dark:text-sky-400">{f.path}</span>{" "}
            <span className="text-muted-foreground">
              ({f.words != null ? `${f.words} words` : "file"}
              {f.readonly ? ", readonly" : ""})
            </span>
          </div>
        ))}
      </div>
    )
  }
  return (
    <div className="space-y-2">
      {block.fields && Object.keys(block.fields).length > 0 && (
        <pre className="overflow-x-auto rounded-md border bg-background p-2 font-mono text-[11px] whitespace-pre-wrap">
          {JSON.stringify(block.fields, null, 2)}
        </pre>
      )}
      {block.prose?.map((p) => (
        <div key={p.key} className="rounded-md border bg-background p-2.5 text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere">
          <div className="mb-1 font-mono text-[10px] font-semibold text-muted-foreground">
            {p.key} ({p.text.length.toLocaleString()} chars)
          </div>
          {p.text}
        </div>
      ))}
      {block.raw && (
        <pre className="overflow-x-auto rounded-md border bg-background p-2 font-mono text-[11px] whitespace-pre-wrap">
          {block.raw}
        </pre>
      )}
    </div>
  )
}

// -- World Files Pane ----------------------------------------------------------------------------

function GrpoWorldFiles({ files, world }: { files: Record<string, string>; world: string | null }) {
  const names = useMemo(() => Object.keys(files).sort(), [files])
  const [selected, setSelected] = useState<string | undefined>(undefined)
  const activeFile = selected && names.includes(selected) ? selected : names[0]

  return (
    <section className="flex h-full min-h-0 flex-col rounded-lg border bg-card p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <h4 className="flex items-center gap-1.5 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
          <FileText className="size-3.5" aria-hidden="true" />
          World Files ({names.length})
        </h4>
        {world && (
          <Link
            to="/worlds/$world"
            params={{ world }}
            className="text-[11px] text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
          >
            {world} ↗
          </Link>
        )}
      </div>
      {names.length === 0 ? (
        <p className="text-xs text-muted-foreground">No initial files attached (scratch build_world or no --train-dataset).</p>
      ) : (
        <>
          <div className="mb-2.5 max-h-44 shrink-0 space-y-1 overflow-y-auto">
            {names.map((name) => (
              <button
                key={name}
                type="button"
                onClick={() => setSelected(name)}
                className={cn(
                  "flex w-full cursor-pointer items-center justify-between gap-2 rounded-md border px-2 py-1 text-left font-mono text-[11px] transition-colors",
                  activeFile === name
                    ? "border-foreground/50 bg-accent text-foreground"
                    : "bg-muted/25 text-muted-foreground hover:bg-muted/60 hover:text-foreground",
                )}
              >
                <span className="truncate">{name}</span>
                <span className="shrink-0 tabular-nums opacity-70">{files[name].length.toLocaleString()}c</span>
              </button>
            ))}
          </div>
          {activeFile && (
            <div className="flex min-h-0 flex-1 flex-col">
              <div className="mb-1 truncate font-mono text-[11px] font-medium text-foreground">{activeFile}</div>
              <div className="min-h-0 flex-1 overflow-y-auto rounded-md border bg-muted/25 p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-anywhere">
                {files[activeFile]}
              </div>
            </div>
          )}
        </>
      )}
    </section>
  )
}

// -- Slide-over Sheet for viewing a GRPO rollout from a World / Situation page -------------------

export function GrpoRolloutSheet({
  epId,
  onClose,
}: {
  epId: string | null
  onClose: () => void
}) {
  const { data: detail, isLoading } = useQuery(trainingRolloutDetailQuery(epId ?? undefined))
  return (
    <Sheet open={Boolean(epId)} onOpenChange={(open) => !open && onClose()}>
      <SheetContent side="right" className="w-full overflow-y-auto sm:max-w-3xl">
        <SheetHeader className="border-b pb-3">
          <div className="flex items-center justify-between gap-3 pr-6">
            <SheetTitle className="text-sm font-semibold">
              {detail ? `GRPO Rollout · Step ${detail.step} #${detail.idx}` : "Training Rollout"}
            </SheetTitle>
            {epId && (
              <Link
                to="/training"
                search={{ tab: "rollouts", ep: epId }}
                className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
              >
                Open in Training Rollouts
                <ExternalLink className="size-3" aria-hidden="true" />
              </Link>
            )}
          </div>
        </SheetHeader>
        <div className="p-4">
          {isLoading || !detail ? (
            <div className="space-y-3">
              <Skeleton className="h-20 w-full" />
              <Skeleton className="h-48 w-full" />
            </div>
          ) : (
            <GrpoEpisodeDetail ep={detail} showWorldLink={false} />
          )}
        </div>
      </SheetContent>
    </Sheet>
  )
}
