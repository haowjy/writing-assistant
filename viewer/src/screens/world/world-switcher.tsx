import { Check, ChevronDown } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import type { SummaryWorld } from "@/lib/api"
import { cn } from "@/lib/utils"

const itemValue = (w: SummaryWorld) => `${w.name} ${w.model ?? w.endpoint ?? ""} ${gateState(w).label}`

function gateState(w: SummaryWorld): { label: string; dot: string } {
  if (w.status === "error") return { label: "build error", dot: "bg-amber-500" }
  if (w.gate?.passed === true) return { label: "passed", dot: "bg-emerald-600 dark:bg-emerald-500" }
  if (w.gate?.passed === false) return { label: `failed ${w.gate.failed_checks.join(", ")}`, dot: "bg-red-600 dark:bg-red-500" }
  return { label: "not checked", dot: "bg-muted-foreground/40" }
}

/** The world name in World Detail's bar; opens a searchable list of every world, by batch. */
export function WorldSwitcher({ worlds, current, onSelect }: {
  worlds: SummaryWorld[]
  current: string
  onSelect: (world: string) => void
}) {
  const [open, setOpen] = useState(false)
  const batches = [...new Set(worlds.map((w) => w.batch))]
  const here = worlds.find((w) => w.name === current)
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" className="h-7 gap-1.5 px-2 text-sm font-semibold" aria-label={`World: ${current}. Switch world`}>
          {current}
          <ChevronDown className="size-3.5 text-muted-foreground" aria-hidden="true" />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-[min(30rem,calc(100vw-2rem))] p-0">
        {/* opens with the current world highlighted, scrolled into view */}
        <Command defaultValue={here && itemValue(here)}>
          <CommandInput placeholder="World, model, or status…" />
          <CommandList className="max-h-[min(26rem,60vh)]">
            <CommandEmpty>No world matches.</CommandEmpty>
            {batches.map((batch) => {
              const rows = worlds.filter((w) => w.batch === batch)
              const passed = rows.filter((w) => w.gate?.passed).length
              return (
                <CommandGroup key={batch} heading={`${batch} · ${passed} of ${rows.length} passed`}>
                  {rows.map((w) => {
                    const gate = gateState(w)
                    const model = w.model ?? w.endpoint
                    return (
                      <CommandItem
                        key={w.name}
                        value={itemValue(w)}
                        onSelect={() => { setOpen(false); if (w.name !== current) onSelect(w.name) }}
                        className="gap-2"
                      >
                        <span aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", gate.dot)} />
                        <span className={cn("shrink-0", w.name === current && "font-semibold")}>{w.name}</span>
                        <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground" title={`${model ?? ""} · ${gate.label}`}>
                          {model && `${model} · `}{gate.label}
                        </span>
                        {w.name === current && <Check className="size-3.5 shrink-0" aria-label="Current world" />}
                      </CommandItem>
                    )
                  })}
                </CommandGroup>
              )
            })}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  )
}
