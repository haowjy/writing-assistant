import { Check, ChevronDown } from "lucide-react"
import { useState, type ReactNode } from "react"

import { Button } from "@/components/ui/button"
import { Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { cn } from "@/lib/utils"

export type PickerItem = {
  value: string
  label: string
  /** a quiet line after the label: state, model, counts */
  detail?: string
  /** a status dot's colour classes */
  dot?: string
}

/** A trigger that opens a searchable list over the page, grouped, opening on the current item.
 *  For choices that grow (worlds, situations, runs); a handful of fixed options stay a Select. */
export function Picker({ label, trigger, placeholder, groups, current, onSelect, triggerClassName }: {
  /** the trigger's accessible name */
  label: string
  trigger: ReactNode
  placeholder: string
  groups: { heading?: string; items: PickerItem[] }[]
  current: string
  onSelect: (value: string) => void
  triggerClassName?: string
}) {
  const [open, setOpen] = useState(false)
  const key = (item: PickerItem) => `${item.label} ${item.detail ?? ""} ${item.value}`
  const here = groups.flatMap((g) => g.items).find((i) => i.value === current)
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" aria-label={label} className={cn("h-7 min-w-0 gap-1.5 px-2 text-sm font-semibold", triggerClassName)}>
          <span className="truncate">{trigger}</span>
          <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-[min(32rem,calc(100vw-2rem))] p-0">
        <Command defaultValue={here && key(here)}>
          <CommandInput placeholder={placeholder} />
          <CommandList className="max-h-[min(26rem,60vh)]">
            <CommandEmpty>Nothing matches.</CommandEmpty>
            {groups.map((group, g) => (
              <CommandGroup key={group.heading ?? g} heading={group.heading}>
                {group.items.map((item) => (
                  <CommandItem
                    key={item.value}
                    value={key(item)}
                    onSelect={() => { setOpen(false); if (item.value !== current) onSelect(item.value) }}
                    className="gap-2"
                  >
                    {item.dot && <span aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", item.dot)} />}
                    <span className={cn("max-w-[60%] shrink-0 truncate", item.value === current && "font-semibold")}>{item.label}</span>
                    <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground" title={item.detail}>{item.detail}</span>
                    {item.value === current && <Check className="size-3.5 shrink-0" aria-label="Current" />}
                  </CommandItem>
                ))}
              </CommandGroup>
            ))}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  )
}
