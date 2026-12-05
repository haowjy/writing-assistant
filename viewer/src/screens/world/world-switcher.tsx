import { Picker } from "@/components/picker"
import type { SummaryWorld } from "@/lib/api"

function isHandWrittenSummary(w: SummaryWorld): boolean {
  return w.status === "ok" && !w.build_rollout && !w.gate && !w.mode
}

function gateState(w: SummaryWorld): { label: string; dot: string } {
  if (w.status === "error") return { label: "build error", dot: "bg-amber-500" }
  if (w.gate?.passed === true) return { label: "passed", dot: "bg-emerald-600 dark:bg-emerald-500" }
  if (w.gate?.passed === false) return { label: `failed ${w.gate.failed_checks.join(", ")}`, dot: "bg-red-600 dark:bg-red-500" }
  if (isHandWrittenSummary(w)) return { label: "written by hand", dot: "bg-muted-foreground/50" }
  return { label: "not checked", dot: "bg-muted-foreground/40" }
}

/** The world name in World Detail's bar: every world by batch, with its gate state and model. */
export function WorldSwitcher({ worlds, current, onSelect }: {
  worlds: SummaryWorld[]
  current: string
  onSelect: (world: string) => void
}) {
  const groups = [...new Set(worlds.map((w) => w.batch))].map((batch) => {
    const rows = worlds.filter((w) => w.batch === batch)
    const allHandWritten = rows.every(isHandWrittenSummary)
    return {
      heading: allHandWritten
        ? `${batch} · written by hand`
        : `${batch} · ${rows.filter((w) => w.gate?.passed).length} of ${rows.length} passed`,
      items: rows.map((w) => {
        const gate = gateState(w)
        if (isHandWrittenSummary(w)) {
          return { value: w.name, label: w.name, dot: gate.dot, detail: "written by hand" }
        }
        const model = w.model ?? w.endpoint
        return { value: w.name, label: w.name, dot: gate.dot, detail: model ? `${model} · ${gate.label}` : gate.label }
      }),
    }
  })
  return (
    <Picker label={`World: ${current}. Switch world`} trigger={current} placeholder="World, model, or status…"
      groups={groups} current={current} onSelect={onSelect} />
  )
}
