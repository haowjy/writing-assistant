// Overview Compare picker: chooses a situation and any two distinct rollouts (A and B) to compare.
import { Columns2 } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import type { TimelineSituationEntry } from "@/screens/world/timeline-model"
import { statusDotClass, statusLabel, taskKindShort } from "@/screens/world/utils"

export function ComparePickerPopover({
  situations,
  onCompare,
}: {
  situations: TimelineSituationEntry[]
  onCompare: (epA: string, epB: string) => void
}) {
  const [open, setOpen] = useState(false)
  const [sitName, setSitName] = useState<string>("")
  const [epA, setEpA] = useState<string>("")
  const [epB, setEpB] = useState<string>("")

  if (situations.length === 0) return null

  const activeSit = situations.find((s) => s.situation.name === sitName) ?? situations[0]
  const rollouts = activeSit.rollouts
  const activeA = rollouts.some((r) => r.rollout.ep_id === epA) ? epA : rollouts[0].rollout.ep_id
  const activeB =
    rollouts.some((r) => r.rollout.ep_id === epB) && epB !== activeA
      ? epB
      : (rollouts.find((r) => r.rollout.ep_id !== activeA) ?? rollouts[1]).rollout.ep_id

  const handleSituationChange = (nextName: string) => {
    setSitName(nextName)
    const next = situations.find((s) => s.situation.name === nextName)
    if (next && next.rollouts.length >= 2) {
      setEpA(next.rollouts[0].rollout.ep_id)
      setEpB(next.rollouts[1].rollout.ep_id)
    }
  }

  const submit = () => {
    if (!activeA || !activeB || activeA === activeB) return
    setOpen(false)
    onCompare(activeA, activeB)
  }

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" size="xs" className="h-7 gap-1 px-2 text-xs">
          <Columns2 className="size-3.5" aria-hidden="true" />
          <span>Compare</span>
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-72 space-y-3 p-3">
        {situations.length > 1 ? (
          <div className="space-y-1">
            <label htmlFor="compare-sit-select" className="block text-xs font-medium text-muted-foreground">
              Situation
            </label>
            <Select value={activeSit.situation.name} onValueChange={handleSituationChange}>
              <SelectTrigger id="compare-sit-select" size="sm" className="h-7 w-full text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {situations.map((s) => (
                  <SelectItem key={s.situation.name} value={s.situation.name} className="text-xs">
                    <span>{s.label}</span>
                    <span className="ml-1.5 text-muted-foreground">
                      {taskKindShort(s.situation.kind)} · {s.rollouts.length}
                    </span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        ) : (
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-foreground">{activeSit.label}</span>
            <span className="text-muted-foreground">{taskKindShort(activeSit.situation.kind)}</span>
          </div>
        )}

        <div className="space-y-2">
          <div className="space-y-1">
            <label htmlFor="compare-a-select" className="block text-xs font-medium text-muted-foreground">
              Rollout A
            </label>
            <Select value={activeA} onValueChange={setEpA}>
              <SelectTrigger id="compare-a-select" size="sm" className="h-7 w-full font-mono text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {rollouts.map((r) => (
                  <SelectItem
                    key={r.rollout.ep_id}
                    value={r.rollout.ep_id}
                    disabled={r.rollout.ep_id === activeB}
                    className="font-mono text-xs"
                  >
                    <span className="flex items-center gap-1.5">
                      <span className={`size-1.5 rounded-full ${statusDotClass(r.rollout.status)}`} />
                      <span>
                        rollout {r.index}
                        {r.modelLabel ? ` · ${r.modelLabel}` : ""}
                      </span>
                      <span className="text-muted-foreground">{statusLabel(r.rollout.status)}</span>
                    </span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-1">
            <label htmlFor="compare-b-select" className="block text-xs font-medium text-muted-foreground">
              Rollout B
            </label>
            <Select value={activeB} onValueChange={setEpB}>
              <SelectTrigger id="compare-b-select" size="sm" className="h-7 w-full font-mono text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {rollouts.map((r) => (
                  <SelectItem
                    key={r.rollout.ep_id}
                    value={r.rollout.ep_id}
                    disabled={r.rollout.ep_id === activeA}
                    className="font-mono text-xs"
                  >
                    <span className="flex items-center gap-1.5">
                      <span className={`size-1.5 rounded-full ${statusDotClass(r.rollout.status)}`} />
                      <span>
                        rollout {r.index}
                        {r.modelLabel ? ` · ${r.modelLabel}` : ""}
                      </span>
                      <span className="text-muted-foreground">{statusLabel(r.rollout.status)}</span>
                    </span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        <Button size="sm" className="h-7 w-full text-xs" onClick={submit}>
          Compare
        </Button>
      </PopoverContent>
    </Popover>
  )
}
