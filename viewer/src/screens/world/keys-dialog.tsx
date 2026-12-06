import { Keyboard } from "lucide-react"

import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog"
import { Kbd } from "@/components/ui/kbd"

const SHORTCUTS: { move: string; keys: string[]; click: string }[] = [
  { move: "Next / previous rollout or state", keys: ["→", "←"], click: "Any dot or state node" },
  { move: "Next / previous rollout marked !", keys: [".", ","], click: "Dot marked !" },
  { move: "Next / previous situation (same rollout #)", keys: ["Shift+→", "Shift+←"], click: "Situation label" },
  { move: "Writing full screen, and back", keys: ["W"], click: "⤢ on writing pane" },
  { move: "Side pane full screen, and back", keys: ["C"], click: "⤢ on side pane" },
  { move: "Switch side tab (Conversation ↔ Findings)", keys: ["Tab"], click: "Side tab" },
  { move: "Step files through turns", keys: ["[", "]"], click: "Turn buttons above the file" },
  { move: "Hide / show horizontal timeline", keys: ["T"], click: "▴ on timeline" },
  { move: "Back to overview", keys: ["Esc"], click: "Overview button" },
]

export function KeysDialog() {
  return (
    <Dialog>
      <Tooltip>
        <TooltipTrigger asChild>
          <DialogTrigger asChild>
            <Button variant="outline" size="icon-xs" className="size-7" aria-label="Keyboard shortcuts">
              <Keyboard className="size-3.5" aria-hidden="true" />
            </Button>
          </DialogTrigger>
        </TooltipTrigger>
        <TooltipContent>Keyboard shortcuts</TooltipContent>
      </Tooltip>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>Keyboard shortcuts</DialogTitle>
          <DialogDescription>Active while reading a rollout or state.</DialogDescription>
        </DialogHeader>
        <div className="overflow-hidden rounded-md border">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b bg-muted/40 text-left text-muted-foreground">
                <th className="px-3 py-1.5 font-medium">Action</th>
                <th className="px-3 py-1.5 font-medium">Key</th>
                <th className="px-3 py-1.5 font-medium">Click</th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {SHORTCUTS.map((row) => (
                <tr key={row.move}>
                  <td className="px-3 py-1.5 text-foreground">{row.move}</td>
                  <td className="px-3 py-1.5 whitespace-nowrap">
                    <span className="inline-flex items-center gap-1">
                      {row.keys.map((k) => (
                        <Kbd key={k}>{k}</Kbd>
                      ))}
                    </span>
                  </td>
                  <td className="px-3 py-1.5 text-muted-foreground">{row.click}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </DialogContent>
    </Dialog>
  )
}
