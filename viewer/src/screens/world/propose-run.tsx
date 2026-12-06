// A Task Maker run inside the state's Placed here pane: per slot, the seed card, what the
// Task Maker read, each rejection, and the situation it became or why it was dropped.
import { useQuery } from "@tanstack/react-query"
import { ArrowLeft, Check, ScrollText, X } from "lucide-react"

import { rolloutQuery, type ProposeDraft, type Turn } from "@/lib/api"
import { readable } from "@/lib/view"
import type { TimelineSituationEntry } from "@/screens/world/timeline-model"
import { basename } from "@/screens/world/utils"

function turnTrace(turn: Turn | undefined) {
  const calls = turn?.calls ?? []
  const reads = calls.flatMap((c) =>
    c.tool_calls.flatMap((t) => {
      const path = (t.arguments as { path?: unknown } | null)?.path
      return t.name === "read" && typeof path === "string" ? [basename(path)] : []
    }),
  )
  const rejections = calls.flatMap((c) =>
    c.tool_calls.flatMap((t) => (t.name === "final_result" && t.result?.ok === false && t.result.error ? [t.result.error] : [])),
  )
  return { reads: [...new Set(reads)], rejections, calls: calls.length }
}

// Short words for the seed card's epistemic constraint (`_EPISTEMIC_BRIEF` in makers/task_seed.py).
const EPISTEMIC: Record<string, string> = {
  keep_secret: "keeps a secret",
  dont_know: "writer can't see the secret",
  dont_promote: "tentative stays tentative",
  earn_reveal: "earns a reveal",
  cite_only: "cites only",
}

function seedLine(seed: Record<string, unknown> | null): string {
  if (!seed) return ""
  const bind = seed.bind as { target_paths?: string[] } | undefined
  const epistemic = typeof seed.epistemic === "string" ? EPISTEMIC[seed.epistemic] : undefined
  const parts = [typeof seed.action === "string" ? readable(seed.action) : null, epistemic].filter(
    (v): v is string => Boolean(v),
  )
  const targets = (bind?.target_paths ?? []).map(basename)
  return [...parts, ...(targets.length ? [`→ ${targets.join(", ")}`] : [])].join(" · ")
}

export function ProposeRunView({
  worldName,
  runId,
  situations,
  onBack,
  onOpenSituation,
  onOpenTrace,
}: {
  worldName: string
  runId: string
  situations: TimelineSituationEntry[]
  onBack: () => void
  onOpenSituation: (name: string) => void
  onOpenTrace: () => void
}) {
  const { data: family, isPending, error } = useQuery(rolloutQuery(worldName, runId))
  const run = family?.propose
  const episode = family?.episodes[0]
  const labelOf = (taskId: string) => situations.find((s) => s.situation.name === taskId)?.label ?? taskId

  return (
    <div className="space-y-4 text-xs">
      <button type="button" onClick={onBack} className="flex items-center gap-1 text-muted-foreground hover:text-foreground">
        <ArrowLeft className="size-3.5" aria-hidden="true" />
        Placed here
      </button>

      <header className="flex items-start justify-between gap-2">
        <div className="space-y-0.5">
          <h3 className="text-sm font-semibold text-foreground">Task Maker run</h3>
          {run && (
            <p className="text-muted-foreground">
              {family.world_meta?.endpoint} · {run.kept} kept · {run.dropped} dropped
            </p>
          )}
          {episode?.status === "failed" && <p className="text-destructive">{episode.failure}</p>}
        </div>
        <button
          type="button"
          onClick={onOpenTrace}
          className="flex shrink-0 items-center gap-1 rounded border px-2 py-1 text-muted-foreground hover:bg-muted hover:text-foreground"
        >
          <ScrollText className="size-3.5" aria-hidden="true" />
          Full trace
        </button>
      </header>

      {isPending && <p className="text-muted-foreground">Loading…</p>}
      {error && <p className="text-destructive">{String(error)}</p>}

      {run?.slots.map((slot) => (
        <section key={slot.slot_index} className="space-y-2 rounded-md border bg-card px-3 py-2.5">
          <p className="font-medium text-foreground">{seedLine(slot.seed) || readable(slot.kind)}</p>
          {slot.attempts.length === 0 && <p className="text-muted-foreground">No draft</p>}
          {slot.attempts.map((a) => (
            <Draft
              key={a.attempt}
              draft={a}
              trace={turnTrace(episode?.turns.find((t) => t.turn_idx === a.turn_idx))}
              keptLabel={a.task_id ? labelOf(a.task_id) : null}
              onOpenSituation={a.task_id ? () => onOpenSituation(a.task_id!) : undefined}
            />
          ))}
        </section>
      ))}
    </div>
  )
}

function Draft({
  draft,
  trace,
  keptLabel,
  onOpenSituation,
}: {
  draft: ProposeDraft
  trace: ReturnType<typeof turnTrace>
  keptLabel: string | null
  onOpenSituation?: () => void
}) {
  const kept = draft.verdict === "kept"
  return (
    <div className="space-y-1">
      <div className="flex items-start gap-1.5">
        {kept ? (
          <Check className="mt-px size-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-label="Kept" />
        ) : (
          <X className="mt-px size-3.5 shrink-0 text-destructive" aria-label="Dropped" />
        )}
        <div className="min-w-0">
          {kept && onOpenSituation ? (
            <button type="button" onClick={onOpenSituation} className="text-left font-medium text-foreground hover:underline">
              {keptLabel} · {draft.title}
            </button>
          ) : (
            <span className="font-medium text-foreground">{draft.title}</span>
          )}
          {!kept && draft.reason && <p className="text-destructive">{draft.reason}</p>}
        </div>
      </div>
      <div className="space-y-0.5 pl-5 text-muted-foreground">
        {trace.reads.length > 0 && <p className="break-all">read {trace.reads.join(", ")}</p>}
        {trace.rejections.map((r, i) => (
          <p key={i} className="font-mono text-[11px] whitespace-pre-wrap text-destructive/80">
            {r}
          </p>
        ))}
      </div>
    </div>
  )
}
