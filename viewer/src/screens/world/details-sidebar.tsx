import { ChevronDown, FileText, LockKeyhole, Terminal, X } from "lucide-react"
import { useMemo, type ReactNode } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import type { Episode, World, WorldFamily } from "@/lib/api"
import { WorkspaceFileTree } from "@/screens/world/file-tree"
import { InspectorCall } from "@/screens/world/inspector-call"
import { actorName, actorWithRole, humanEndedBy, statusBadgeClass, statusLabel } from "@/screens/world/utils"

export type DetailsTab = "run" | "calls"

type DetailsProps = {
  open: boolean
  onOpenChange: (open: boolean) => void
  worldName: string
  epId: string
  family: WorldFamily
  gate?: World["gate"]
  episode: Episode
  activeTab: DetailsTab
  onTabChange: (tab: DetailsTab) => void
  selectedCallIdx: number | null
  onSelectCallIdx: (idx: number) => void
}

/** Gate checks, run metadata, actor briefs, raw HTTP calls and exact chat-template messages:
 * a non-modal right drawer, or `docked` as a panel beside the rollout on wide screens. */
export function DetailsSidebar({ docked, ...props }: DetailsProps & { docked?: boolean }) {
  if (docked) {
    return (
      <aside aria-labelledby="details-heading" className="flex h-full min-h-0 flex-col bg-background">
        <DetailsBody {...props} title={<h2 id="details-heading" className={titleClass}>Details &amp; Raw</h2>} />
      </aside>
    )
  }
  return (
    <Sheet open={props.open} onOpenChange={props.onOpenChange} modal={false}>
      <SheetContent
        side="right"
        showCloseButton={false}
        onInteractOutside={(e) => e.preventDefault()}
        className="gap-0 bg-background p-0 data-[side=right]:w-[440px] data-[side=right]:max-w-[90vw] data-[side=right]:sm:max-w-[90vw]"
      >
        <SheetDescription className="sr-only">
          Gate checks, run metadata, actor briefs, and raw model calls.
        </SheetDescription>
        <DetailsBody {...props} title={<SheetTitle className={titleClass}>Details &amp; Raw</SheetTitle>} />
      </SheetContent>
    </Sheet>
  )
}

const titleClass = "font-sans text-sm font-semibold tracking-tight text-foreground"

function DetailsBody({
  title,
  onOpenChange,
  worldName,
  epId,
  family,
  gate,
  episode,
  activeTab,
  onTabChange,
  selectedCallIdx,
  onSelectCallIdx,
}: DetailsProps & { title: ReactNode }) {
  const callCount = useMemo(
    () => episode.turns.reduce((sum, t) => sum + t.calls.length, 0),
    [episode.turns],
  )

  return (
    <>
      <div className="flex h-10 shrink-0 flex-row items-center justify-between gap-2 border-b bg-muted/20 px-3">
        {title}
        <Button
          variant="ghost"
          size="icon-xs"
          className="size-6 text-muted-foreground hover:text-foreground"
          onClick={() => onOpenChange(false)}
          aria-label="Close details"
        >
          <X className="size-3.5" />
        </Button>
      </div>

      <Tabs
        value={activeTab}
        onValueChange={(v) => onTabChange(v as DetailsTab)}
        className="flex min-h-0 flex-1 flex-col gap-0"
      >
        <TabsList
          variant="line"
          className="h-9 w-full shrink-0 justify-start gap-1 rounded-none border-b px-2"
        >
          <TabsTrigger value="run" className="h-9 flex-none gap-1.5 px-2.5 text-sm">
            <FileText className="size-3.5" aria-hidden="true" />
            Run &amp; Briefs
          </TabsTrigger>
          <TabsTrigger value="calls" className="h-9 flex-none gap-1.5 px-2.5 text-sm">
            <Terminal className="size-3.5" aria-hidden="true" />
            Raw Calls
            <span className="font-mono text-xs text-muted-foreground tabular-nums">{callCount}</span>
          </TabsTrigger>
        </TabsList>

        <TabsContent value="run" className="mt-0 min-h-0 flex-1 overflow-y-auto p-3.5">
          {gate && (
            <section className="mb-4 space-y-2 rounded-md border p-3 text-sm">
              <h3 className="font-medium">Gate checks</h3>
              <ul className="divide-y">
                {Object.entries(gate.checks).map(([check, passed]) => (
                  <li key={check} className="flex items-center justify-between gap-2 py-1.5">
                    <span className="min-w-0 wrap-anywhere font-mono">{check}</span>
                    <span className={passed ? "text-muted-foreground" : "text-destructive"}>{passed ? "pass" : "fail"}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}
          <RunAndBriefsPanel family={family} episode={episode} />
        </TabsContent>

        <TabsContent value="calls" className="mt-0 min-h-0 flex-1 overflow-hidden">
          <InspectorCall
            worldName={worldName}
            epId={epId}
            episode={episode}
            selectedCallIdx={selectedCallIdx}
            onSelectCallIdx={onSelectCallIdx}
          />
        </TabsContent>
      </Tabs>
    </>
  )
}

function RunAndBriefsPanel({ family, episode }: { family: WorldFamily; episode: Episode }) {
  const wm = family.world_meta
  const briefs = Object.entries(episode.system ?? {})
  const restrictedFiles = Object.entries(wm?.file_acl ?? {}).map(([path, readers]) => ({ path, readers }))
  const extraCastEntries = Object.entries(wm?.cast ?? {}).filter(([role, entry]) => {
    if (role === "scripted" && entry === "scripted") return false
    if (role === "subject" && (wm?.endpoint || wm?.model)) {
      if (typeof entry === "object" && entry !== null) {
        const sameEndpoint = !entry.endpoint || entry.endpoint === wm?.endpoint
        const sameModel = !entry.model || entry.model === wm?.model
        if (sameEndpoint && sameModel) return false
      }
    }
    return true
  })

  return (
    <div className="space-y-4 text-sm">
      <section className="space-y-2 rounded-md border bg-card p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium tracking-wide text-muted-foreground uppercase">Rollout</span>
          <Badge variant="outline" className={`h-5 text-xs ${statusBadgeClass(episode.status)}`}>
            {statusLabel(episode.status)}
          </Badge>
        </div>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 tabular-nums">
          {wm?.endpoint && (
            <>
              <dt className="text-muted-foreground">Model server</dt>
              <dd className="font-mono text-foreground">{wm.endpoint}</dd>
            </>
          )}
          {wm?.model && (
            <>
              <dt className="text-muted-foreground">Model</dt>
              <dd className="break-all font-mono text-xs text-foreground">{wm.model}</dd>
            </>
          )}
          {wm?.round !== null && wm?.round !== undefined && wm?.round !== "" && (
            <>
              <dt className="text-muted-foreground">Round</dt>
              <dd className="font-mono text-foreground">{String(wm.round)}</dd>
            </>
          )}
          {wm?.ended_by && (
            <>
              <dt className="text-muted-foreground">Ended by</dt>
              <dd className="text-foreground">{humanEndedBy(wm.ended_by)}</dd>
            </>
          )}
          {wm?.max_tokens !== null && wm?.max_tokens !== undefined && (
            <>
              <dt className="text-muted-foreground">Output limit</dt>
              <dd className="font-mono text-foreground">{wm.max_tokens.toLocaleString()} tokens</dd>
            </>
          )}
          {wm?.temperature !== null && wm?.temperature !== undefined && (
            <>
              <dt className="text-muted-foreground">Temperature</dt>
              <dd className="font-mono text-foreground">{wm.temperature}</dd>
            </>
          )}
        </dl>
      </section>

      {extraCastEntries.length > 0 && (
        <section className="space-y-1.5">
          <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">Other cast</h3>
          <div className="space-y-1 rounded-md border bg-card p-2.5 font-mono text-xs">
            {extraCastEntries.map(([role, entry]) => {
              const label =
                typeof entry === "string"
                  ? entry
                  : entry && typeof entry === "object"
                    ? [entry.endpoint, entry.model ? `(${entry.model})` : null].filter(Boolean).join(" ") ||
                      JSON.stringify(entry)
                    : String(entry ?? "")
              return (
                <div key={role} className="flex items-baseline justify-between gap-2">
                  <span className="shrink-0 text-foreground">
                    {role === "subject" ? "Model under test" : role === "scripted" ? "Scripted" : role}
                  </span>
                  <span className="break-all text-right text-muted-foreground">
                    {label}
                  </span>
                </div>
              )
            })}
          </div>
        </section>
      )}

      {briefs.length > 0 && (
        <section className="space-y-2">
          <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
            Actor briefs (system prompts)
          </h3>
          {briefs.map(([actor, prompt]) => (
            <div key={actor} className="rounded-md border bg-card p-2.5">
              <div className="mb-1 flex items-center justify-between gap-2">
                <span className="font-medium text-foreground">
                  {actorWithRole(actor, episode.actor_names)}
                </span>
                <Badge variant="secondary" className="h-4 px-1.5 text-xs font-normal">
                  {episode.actors[actor] === "subject"
                    ? "Model under test"
                    : episode.actors[actor] === "scripted"
                      ? "Scripted"
                      : (episode.actors[actor] ?? "Model")}
                </Badge>
              </div>
              <p className="text-sm leading-relaxed whitespace-pre-wrap text-muted-foreground">{prompt}</p>
            </div>
          ))}
        </section>
      )}

      {restrictedFiles.length > 0 && (
        <section className="space-y-1.5">
          <h3 className="flex items-center gap-1 text-sm font-medium">
            <LockKeyhole className="size-3.5" aria-hidden="true" />
            File access restrictions
          </h3>
          <div className="rounded-md border bg-card p-1.5">
            <WorkspaceFileTree
              files={restrictedFiles}
              metadata={({ readers }) => ({
                label: readers.length > 0
                  ? readers.map((r) => actorName(r, episode.actor_names)).join(", ")
                  : "No actor has access",
              })}
            />
          </div>
        </section>
      )}

      <Collapsible className="group/ids rounded-md border bg-card">
        <CollapsibleTrigger className="flex w-full items-center gap-1.5 px-3 py-2 text-left text-xs font-medium text-muted-foreground hover:text-foreground">
          <ChevronDown
            className="size-3 -rotate-90 transition-transform group-data-[state=open]/ids:rotate-0"
            aria-hidden="true"
          />
          <span>Technical IDs</span>
        </CollapsibleTrigger>
        <CollapsibleContent className="border-t px-3 py-2.5">
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 tabular-nums">
            <dt className="text-muted-foreground">Rollout ID</dt>
            <dd className="break-all font-mono text-xs text-foreground">{episode.ep_id}</dd>
            {wm?.group && (
              <>
                <dt className="text-muted-foreground">Rollout group</dt>
                <dd className="font-mono text-xs text-foreground">{wm.group}</dd>
              </>
            )}
            {episode.meta?.code !== undefined && episode.meta?.code !== null && (
              <>
                <dt className="text-muted-foreground">Benchmark commit</dt>
                <dd className="font-mono text-xs text-foreground">{String(episode.meta.code)}</dd>
              </>
            )}
          </dl>
        </CollapsibleContent>
      </Collapsible>
    </div>
  )
}
