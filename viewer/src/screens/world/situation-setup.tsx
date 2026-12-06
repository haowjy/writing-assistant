// What a situation sets up, before any rollout: who opens and who the model plays, the opening
// message and follow-ups, what the request_met judge asks, the edit scope, and the Task Maker's notes.
import { ArrowLeft } from "lucide-react"
import { useState, type ReactNode } from "react"

import type { WorldSituation } from "@/lib/api"
import { readable } from "@/lib/view"
import type { TimelineSituationEntry } from "@/screens/world/timeline-model"
import { situationActorName as nameOf, situationCastLine, taskKindShort } from "@/screens/world/utils"

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-1.5">
      <h4 className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">{title}</h4>
      {children}
    </section>
  )
}

function Clamped({ text, lines }: { text: string; lines: 3 | 6 }) {
  const [open, setOpen] = useState(false)
  const long = text.length > lines * 70 || text.split("\n").length > lines
  return (
    <div className="space-y-1">
      <p className={`whitespace-pre-wrap ${open || !long ? "" : lines === 3 ? "line-clamp-3" : "line-clamp-6"}`}>{text}</p>
      {long && (
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className="text-xs font-medium text-foreground underline-offset-2 hover:underline"
        >
          {open ? "Show less" : "Show all"}
        </button>
      )}
    </div>
  )
}

function scopeLine(scope: NonNullable<WorldSituation["pen_scope"]>): string {
  if (scope.mode === "read_only") return "May not edit any file"
  if (scope.mode === "write_any") return "May edit any file"
  if (scope.mode === "span_local") return `May edit one passage of ${scope.path}`
  return `${readable(scope.mode)}${scope.path ? ` · ${scope.path}` : ""}`
}

const SEED_KEYS = ["action", "scope", "epistemic", "friction", "craft", "deliverable"] as const

export function SituationSetup({
  entry,
  onBack,
  onSelectRollout,
  onOpenRun,
}: {
  entry: TimelineSituationEntry
  onBack: () => void
  onSelectRollout: (epId: string) => void
  onOpenRun: (runId: string) => void
}) {
  const sit = entry.situation
  const cast = situationCastLine(sit)
  const checks = Object.entries(sit.deterministic_checks ?? {}).filter(([, v]) => v.length > 0)
  const seed = SEED_KEYS.flatMap((k) => {
    const v = sit.seed?.[k]
    return typeof v === "string" && v !== "none" ? [[k, v] as const] : []
  })

  return (
    <div className="space-y-4 text-xs">
      <button
        type="button"
        onClick={onBack}
        className="flex items-center gap-1 text-muted-foreground hover:text-foreground"
      >
        <ArrowLeft className="size-3.5" aria-hidden="true" />
        Placed here
      </button>

      <header className="space-y-1">
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-semibold text-foreground">{entry.label}</span>
          <span className="text-muted-foreground">
            {taskKindShort(sit.kind)}
            {sit.max_turns ? ` · up to ${sit.max_turns} turns` : ""}
          </span>
        </div>
        {sit.title && <h3 className="text-sm font-semibold text-foreground">{sit.title}</h3>}
        {cast && <p className="text-muted-foreground">{cast}</p>}
        {sit.proposed_by && (
          <button
            type="button"
            onClick={() => onOpenRun(sit.proposed_by!)}
            className="text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
          >
            Proposed by the Task Maker · open its run →
          </button>
        )}
        {entry.rollouts.length > 0 ? (
          <div className="flex flex-wrap gap-1 pt-1">
            {entry.rollouts.map((r) => (
              <button
                key={r.rollout.ep_id}
                type="button"
                onClick={() => onSelectRollout(r.rollout.ep_id)}
                className="rounded border px-2 py-0.5 hover:border-foreground/35 hover:bg-muted"
              >
                Rollout {r.index}
              </button>
            ))}
          </div>
        ) : (
          <p className="text-muted-foreground">Not run yet</p>
        )}
      </header>

      {sit.request && (
        <Section title={sit.opening ? `${nameOf(sit, sit.opening)} opens with` : "Request"}>
          <Clamped text={sit.request.trim()} lines={6} />
        </Section>
      )}

      {sit.script && sit.script.length > 0 && (
        <Section title="Follow-up lines">
          <ol className="list-decimal space-y-1.5 pl-4">
            {sit.script.map((beat, i) => (
              <li key={i} className="whitespace-pre-wrap">
                {beat.to && beat.to.length > 0 && (
                  <span className="text-muted-foreground">
                    to {beat.to.map((id) => nameOf(sit, id)).join(", ")}:{" "}
                  </span>
                )}
                {beat.say}
              </li>
            ))}
          </ol>
        </Section>
      )}

      {sit.request_met && sit.request_met.length > 0 && (
        <Section title="Judge asks">
          <ul className="list-disc space-y-1 pl-4">
            {sit.request_met.map((q) => (
              <li key={q}>{q}</li>
            ))}
          </ul>
        </Section>
      )}

      {(sit.pen_scope || checks.length > 0) && (
        <Section title="Files">
          {sit.pen_scope && <p>{scopeLine(sit.pen_scope)}</p>}
          {checks.map(([name, items]) => (
            <div key={name}>
              <p className="text-muted-foreground">{readable(name)}</p>
              <ul className="pl-3 font-mono text-[11px] break-all">
                {items.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          ))}
        </Section>
      )}

      {sit.actors_info.some((a) => a.brief) && (
        <Section title="Cast">
          <div className="space-y-2">
            {sit.actors_info
              .filter((a) => a.brief)
              .map((a) => (
                <div key={a.id} className="space-y-0.5">
                  <p className="font-medium text-foreground">
                    {nameOf(sit, a.id)}{" "}
                    <span className="font-normal text-muted-foreground">
                      {a.cast === "subject" ? "played by the model" : a.cast}
                    </span>
                  </p>
                  <div className="text-muted-foreground">
                    <Clamped text={a.brief!} lines={3} />
                  </div>
                </div>
              ))}
          </div>
        </Section>
      )}

      {sit.reference_notes && (
        <Section title="Reference notes">
          <Clamped text={sit.reference_notes.trim()} lines={6} />
        </Section>
      )}

      {sit.secret && (
        <Section title="Must not reveal">
          <p>“{sit.secret.quote}”</p>
          <p className="font-mono text-[11px] text-muted-foreground">{sit.secret.path}</p>
        </Section>
      )}

      {seed.length > 0 && (
        <Section title="Task card">
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
            {seed.map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="text-muted-foreground">{readable(k)}</dt>
                <dd>{readable(v)}</dd>
              </div>
            ))}
          </dl>
        </Section>
      )}
    </div>
  )
}
