// Side pane for a world state in the reader: Gate checks (failed first) and Placed here situations.
import { Check, Maximize2, Minimize2, ShieldCheck, X } from "lucide-react"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { World } from "@/lib/api"
import { readable } from "@/lib/view"
import type { WorldSideTab } from "@/router"
import type { TimelineSituationEntry, TimelineStateSection } from "@/screens/world/timeline-model"
import { situationBrief, taskKindShort } from "@/screens/world/utils"

function UnrunSituationCard({ entry }: { entry: TimelineSituationEntry }) {
  const [expanded, setExpanded] = useState(false)
  const brief = situationBrief(entry.situation)
  const canExpand = brief.length > 140 || brief.includes("\n")

  return (
    <div className="space-y-1.5 rounded-md border bg-card px-3 py-2.5 text-xs">
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold text-foreground">{entry.label}</span>
        {entry.buildError ? (
          <span className="font-medium text-destructive" title={entry.buildError}>
            build error
          </span>
        ) : (
          <span className="text-muted-foreground">{taskKindShort(entry.situation.kind)} · not run yet</span>
        )}
      </div>
      {entry.buildError && (
        <p className="font-mono text-xs text-destructive">{entry.buildError}</p>
      )}
      {brief && (
        <div className="space-y-1">
          <p className={`whitespace-pre-wrap text-muted-foreground ${expanded ? "" : "line-clamp-3"}`}>
            {brief}
          </p>
          {canExpand && (
            <button
              type="button"
              onClick={() => setExpanded((e) => !e)}
              className="text-xs font-medium text-foreground underline-offset-2 hover:underline"
            >
              {expanded ? "Show less" : "Show full request"}
            </button>
          )}
        </div>
      )}
    </div>
  )
}

export function StateSidePane({
  world,
  section,
  hasStateGate,
  activeTab,
  onTabChange,
  onSelectRollout,
  fullscreen,
  onToggleFullscreen,
}: {
  world?: World
  section: TimelineStateSection | null
  hasStateGate: boolean
  activeTab: "gate" | "situations"
  onTabChange: (tab: WorldSideTab) => void
  onSelectRollout: (epId: string) => void
  fullscreen: boolean
  onToggleFullscreen: () => void
}) {
  return (
    <Tabs
      value={activeTab}
      onValueChange={(v) => onTabChange(v as WorldSideTab)}
      className="flex h-full min-h-0 flex-col gap-0 bg-background"
    >
      <div className="flex h-9 shrink-0 items-center gap-1.5 border-b bg-muted/25 px-2">
        <TabsList variant="line" aria-label="State details" className="h-9 gap-1 border-0 p-0">
          {hasStateGate && world?.gate && (
            <TabsTrigger value="gate" className="h-9 gap-1.5 px-2.5 text-xs">
              <ShieldCheck className="size-3.5" aria-hidden="true" />
              <span>
                Gate{" "}
                {Object.values(world.gate.checks).filter(Boolean).length}/
                {Object.keys(world.gate.checks).length}
              </span>
            </TabsTrigger>
          )}
          <TabsTrigger value="situations" className="h-9 gap-1.5 px-2.5 text-xs">
            <span>Placed here</span>
            <span className="font-mono text-[11px] font-normal text-muted-foreground tabular-nums">
              {section?.situations.length ?? 0}
            </span>
          </TabsTrigger>
        </TabsList>

        <div className="ml-auto flex shrink-0 items-center gap-1">
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant={fullscreen ? "secondary" : "outline"}
                size="icon-xs"
                className="size-6"
                onClick={onToggleFullscreen}
                aria-pressed={fullscreen}
                aria-label={fullscreen ? "Restore split view" : "Full screen state details"}
              >
                {fullscreen ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
              </Button>
            </TooltipTrigger>
            <TooltipContent>{fullscreen ? "Restore split (C)" : "Full screen (C)"}</TooltipContent>
          </Tooltip>
        </div>
      </div>

      {hasStateGate && world?.gate && (
        <TabsContent value="gate" className="mt-0 min-h-0 flex-1 overflow-y-auto p-4">
          <div className="space-y-2">
            {Object.entries(world.gate.checks)
              .sort(([, a], [, b]) => Number(a) - Number(b))
              .map(([name, ok]) => (
                <div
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
                </div>
              ))}

            {section?.madeBy && (
              <button
                type="button"
                onClick={() => onSelectRollout(section.madeBy!.epId)}
                className="mt-3 flex w-full items-center justify-between rounded-md border bg-muted/35 px-3 py-2 text-left text-xs transition-colors hover:bg-muted"
              >
                <span>
                  Made by <strong className="font-semibold text-foreground">{section.madeBy.label}</strong>
                </span>
                <span className="text-muted-foreground">Open rollout →</span>
              </button>
            )}
          </div>
        </TabsContent>
      )}

      <TabsContent value="situations" className="mt-0 min-h-0 flex-1 overflow-y-auto p-4">
        {!section || section.situations.length === 0 ? (
          <p className="text-xs text-muted-foreground">No situations placed on this state yet.</p>
        ) : (
          <div className="space-y-2">
            {section.situations.map((s) => {
              const firstEp = s.rollouts[0]?.rollout.ep_id
              if (!firstEp) {
                return <UnrunSituationCard key={s.situation.name} entry={s} />
              }
              const brief = situationBrief(s.situation)
              return (
                <button
                  key={s.situation.name}
                  type="button"
                  onClick={() => onSelectRollout(firstEp)}
                  className="block w-full cursor-pointer space-y-1 rounded-md border bg-card px-3 py-2.5 text-left text-xs transition-colors hover:border-foreground/35 hover:bg-muted/35"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-foreground">{s.label}</span>
                    <span className="text-muted-foreground">
                      {taskKindShort(s.situation.kind)} · {s.rollouts.length}{" "}
                      {s.rollouts.length === 1 ? "rollout" : "rollouts"}
                    </span>
                  </div>
                  {brief && <p className="line-clamp-3 text-muted-foreground">{brief}</p>}
                </button>
              )
            })}

            {!hasStateGate && section.madeBy && (
              <button
                type="button"
                onClick={() => onSelectRollout(section.madeBy!.epId)}
                className="mt-2 flex w-full items-center justify-between rounded-md border bg-muted/35 px-3 py-2 text-left text-xs transition-colors hover:bg-muted"
              >
                <span>
                  Made by <strong className="font-semibold text-foreground">{section.madeBy.label}</strong>
                </span>
                <span className="text-muted-foreground">Open rollout →</span>
              </button>
            )}
          </div>
        )}
      </TabsContent>
    </Tabs>
  )
}
