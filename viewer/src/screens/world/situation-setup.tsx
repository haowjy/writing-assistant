// What a situation sets up, before any rollout: who opens and who the model plays, the opening
// message and follow-ups, what the request_met judge asks, the edit scope, and the Task Maker's notes.
import { useQuery } from "@tanstack/react-query"
import { Link } from "@tanstack/react-router"
import { ArrowLeft, ChevronRight } from "lucide-react"
import { useLayoutEffect, useRef, useState, type ReactNode } from "react"

import { trainingRolloutsQuery, type WorldSituation } from "@/lib/api"
import { cn } from "@/lib/utils"
import { formatAdv, readable, rewardToneClass } from "@/lib/view"
import type { TimelineSituationEntry } from "@/screens/world/timeline-model"
import { situationActorName as nameOf, situationCastLine, situationTarget, taskKindShort } from "@/screens/world/utils"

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
  const [cut, setCut] = useState(false)
  const ref = useRef<HTMLParagraphElement>(null)
  // Whether the clamp hides anything depends on the pane's width, so measure it, and again on resize.
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || open) return
    const measure = () => setCut(el.scrollHeight > el.clientHeight)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    return () => observer.disconnect()
  }, [open, text])
  return (
    <div className="space-y-1">
      <p ref={ref} className={`whitespace-pre-wrap ${open ? "" : lines === 3 ? "line-clamp-3" : "line-clamp-6"}`}>{text}</p>
      {(cut || open) && (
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
  const { data: grpoData } = useQuery(trainingRolloutsQuery({ situation_id: sit.name }))
  const grpoRollouts = grpoData?.rollouts ?? []
  const cast = situationCastLine(sit)
  const target = situationTarget(sit)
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
          <span className="whitespace-nowrap font-semibold text-foreground">{entry.label}</span>
          <span className="text-muted-foreground">
            {taskKindShort(sit.kind)}
            {target && ` → ${target}`}
            {sit.max_turns ? ` · up to ${sit.max_turns} turns` : ""}
          </span>
        </div>
        {cast && <p className="text-muted-foreground">{cast}</p>}
        {sit.proposed_by && (
          <button
            type="button"
            onClick={() => onOpenRun(sit.proposed_by!)}
            className="flex items-center gap-0.5 text-muted-foreground hover:text-foreground"
          >
            Task Maker run
            <ChevronRight className="size-3.5" aria-hidden="true" />
          </button>
        )}
        {entry.rollouts.length > 0 && (
          <div className="flex flex-wrap gap-1 pt-1">
            {entry.rollouts.map((r) => (
              <button
                key={r.rollout.ep_id}
                type="button"
                onClick={() => onSelectRollout(r.rollout.ep_id)}
                title={r.flagged ? r.problems.join("; ") : undefined}
                aria-label={[`Rollout ${r.index}`, r.modelLabel, ...r.problems].filter(Boolean).join(" · ")}
                className={`rounded border px-2 py-0.5 hover:bg-muted ${
                  r.flagged ? "border-destructive/50 text-destructive" : "hover:border-foreground/35"
                }`}
              >
                {r.flagged && "! "}
                {r.index}
                {r.modelLabel && <span className="text-muted-foreground"> · {r.modelLabel}</span>}
              </button>
            ))}
          </div>
        )}
        {grpoRollouts.length > 0 && (
          <div className="space-y-1 pt-1.5">
            <p className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
              Training rollouts ({grpoRollouts.length})
            </p>
            <div className="flex flex-wrap gap-1">
              {grpoRollouts.map((gr) => (
                <Link
                  key={gr.id}
                  to="/training"
                  search={{ tab: "rollouts", ep: gr.id }}
                  className="inline-flex items-center gap-1 rounded border bg-card px-2 py-0.5 font-mono text-[11px] hover:border-foreground/40 hover:bg-muted"
                >
                  <span>S{gr.step}#{gr.idx}</span>
                  <span className={cn("font-semibold", rewardToneClass(gr.reward))}>{gr.reward.toFixed(2)}</span>
                  <span className="text-muted-foreground">({formatAdv(gr.advantage)})</span>
                </Link>
              ))}
            </div>
          </div>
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
                      {a.cast === "subject" ? "model" : a.cast}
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
