// Single source of truth for world-build gate checks: failed first, humanized labels.
// Used in both the built state's Gate tab and the build rollout's Details & Raw drawer.
import { Check, X } from "lucide-react"

import type { World } from "@/lib/api"
import { readable } from "@/lib/view"

type WorldGate = NonNullable<World["gate"]>

export function GateCheckCount({ gate }: { gate: WorldGate }) {
  const values = Object.values(gate.checks)
  const passed = values.filter(Boolean).length
  return (
    <>
      {passed}/{values.length}
    </>
  )
}

export function GateChecksList({ gate }: { gate: WorldGate }) {
  const entries = Object.entries(gate.checks).sort(([, a], [, b]) => Number(a) - Number(b))
  return (
    <ul className="space-y-2">
      {entries.map(([name, ok]) => (
        <li
          key={name}
          className={`flex items-center gap-2 rounded-md border px-3 py-2 text-xs ${
            ok
              ? "border-border bg-card text-foreground"
              : "border-destructive/35 bg-destructive/8 text-destructive"
          }`}
        >
          {ok ? (
            <Check className="size-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
          ) : (
            <X className="size-3.5 shrink-0 text-destructive" aria-hidden="true" />
          )}
          <span className="font-medium">{readable(name)}</span>
        </li>
      ))}
    </ul>
  )
}
