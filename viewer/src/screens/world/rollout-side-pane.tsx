// Rollout panes for the World Reader:
// - Standard (wrote files): WorkspaceView ("What it wrote") on the left, RolloutSidePane
//   (Conversation | Findings) on the right.
// - Conversation-primary (wrote no files, e.g. roleplay): ConversationPrimaryPane on the left,
//   RolloutSidePane (Files | Findings) on the right.
import { Brain, Eye, FolderOpen, Maximize2, MessagesSquare, Minimize2, PanelRight, Scale } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Toggle } from "@/components/ui/toggle"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { Episode, WorldFamily } from "@/lib/api"
import { InspectorJudging } from "@/screens/world/inspector-judging"
import { TrajectoryTimeline } from "@/screens/world/timeline"
import { actorName } from "@/screens/world/utils"
import { WorkspaceView, type WorkspaceFile, type WorkspaceViewMode } from "@/screens/world/workspace-view"

export type FileCiteOptions = { revision?: number; quotes?: string[] }

function ConversationToolbar({
  episode,
  allActors,
  showActorLens,
  actorLens,
  onActorLensChange,
  hasAnyThinking,
  showThinking,
  onShowThinkingChange,
  detailsOpen,
  onToggleDetails,
}: {
  episode: Episode
  allActors: string[]
  showActorLens: boolean
  actorLens?: string
  onActorLensChange: (actor: string | undefined) => void
  hasAnyThinking: boolean
  showThinking: boolean
  onShowThinkingChange: (show: boolean) => void
  detailsOpen: boolean
  onToggleDetails: () => void
}) {
  return (
    <>
      {showActorLens && (
        <Select
          value={actorLens ?? "__all__"}
          onValueChange={(v) => onActorLensChange(v === "__all__" ? undefined : v)}
        >
          <SelectTrigger
            size="sm"
            className="h-6 w-28 gap-1 px-1.5 text-xs"
            aria-label="Filter conversation by actor"
          >
            <Eye className="size-3 shrink-0 text-muted-foreground" aria-hidden="true" />
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end">
            <SelectItem value="__all__" className="text-xs">
              All actors
            </SelectItem>
            {allActors.map((a) => (
              <SelectItem key={a} value={a} className="text-xs">
                {actorName(a, episode.actor_names)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}

      {hasAnyThinking && (
        <Tooltip>
          <TooltipTrigger asChild>
            <Toggle
              variant="outline"
              size="sm"
              className="h-6 px-1.5"
              pressed={showThinking}
              onPressedChange={onShowThinkingChange}
              aria-label="Show thinking inline"
            >
              <Brain className="size-3" aria-hidden="true" />
            </Toggle>
          </TooltipTrigger>
          <TooltipContent>Show thinking inline</TooltipContent>
        </Tooltip>
      )}

      <Tooltip>
        <TooltipTrigger asChild>
          <Button
            variant={detailsOpen ? "secondary" : "ghost"}
            size="icon-xs"
            className="size-6"
            onClick={onToggleDetails}
            aria-pressed={detailsOpen}
            aria-label="Raw call inspector"
          >
            <PanelRight className="size-3.5" aria-hidden="true" />
          </Button>
        </TooltipTrigger>
        <TooltipContent>Run details &amp; raw calls</TooltipContent>
      </Tooltip>
    </>
  )
}

/** Wide left pane when a rollout wrote no files (e.g. roleplay): the writing is the conversation. */
export function ConversationPrimaryPane({
  epId,
  family,
  episode,
  allActors,
  showActorLens,
  actorLens,
  onActorLensChange,
  hasAnyThinking,
  showThinking,
  onShowThinkingChange,
  detailsOpen,
  onToggleDetails,
  fullscreen,
  onToggleFullscreen,
  onSelectFile,
  onInspectCall,
  onSelectFinding,
  onJumpToTurn,
}: {
  epId: string
  family: WorldFamily
  episode: Episode
  allActors: string[]
  showActorLens: boolean
  actorLens?: string
  onActorLensChange: (actor: string | undefined) => void
  hasAnyThinking: boolean
  showThinking: boolean
  onShowThinkingChange: (show: boolean) => void
  detailsOpen: boolean
  onToggleDetails: () => void
  fullscreen: boolean
  onToggleFullscreen: () => void
  onSelectFile: (path: string, opts?: FileCiteOptions) => void
  onInspectCall: (callIdx: number) => void
  onSelectFinding: (findingId: string) => void
  onJumpToTurn: (turnIdx: number) => void
}) {
  return (
    <section aria-label="Conversation" className="flex h-full min-h-0 flex-col bg-background">
      <div className="flex h-9 shrink-0 items-center gap-2 border-b bg-muted/25 px-3 text-xs">
        <MessagesSquare className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
        <span className="shrink-0 text-sm font-semibold text-foreground">Conversation</span>
        <span className="font-mono text-xs text-muted-foreground tabular-nums">
          {episode.turns.length} {episode.turns.length === 1 ? "turn" : "turns"}
        </span>

        <div className="ml-auto flex shrink-0 items-center gap-1">
          <ConversationToolbar
            episode={episode}
            allActors={allActors}
            showActorLens={showActorLens}
            actorLens={actorLens}
            onActorLensChange={onActorLensChange}
            hasAnyThinking={hasAnyThinking}
            showThinking={showThinking}
            onShowThinkingChange={onShowThinkingChange}
            detailsOpen={detailsOpen}
            onToggleDetails={onToggleDetails}
          />
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant={fullscreen ? "secondary" : "outline"}
                size="icon-xs"
                className="size-6"
                onClick={onToggleFullscreen}
                aria-pressed={fullscreen}
                aria-label={fullscreen ? "Restore split view" : "Full screen conversation"}
              >
                {fullscreen ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
              </Button>
            </TooltipTrigger>
            <TooltipContent>{fullscreen ? "Restore split (W)" : "Full screen (W)"}</TooltipContent>
          </Tooltip>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        <TrajectoryTimeline
          key={epId}
          family={family}
          episode={episode}
          actorLens={actorLens}
          showThinking={showThinking}
          onSelectFile={onSelectFile}
          onInspectCall={onInspectCall}
          onSelectFinding={onSelectFinding}
          onJumpToTurn={onJumpToTurn}
        />
      </div>
    </section>
  )
}

/** Right side pane for a rollout: Conversation | Findings (default) or Files | Findings (when no files changed). */
export function RolloutSidePane({
  worldName,
  epId,
  family,
  episode,
  profiles,
  onSelectProfile,
  conversationPrimary,
  activeTab,
  onTabChange,
  rolloutFiles,
  selectedFilePath,
  onSelectFilePath,
  viewMode,
  onViewModeChange,
  highlightTick,
  highlightQuote,
  allActors,
  showActorLens,
  actorLens,
  onActorLensChange,
  hasAnyThinking,
  showThinking,
  onShowThinkingChange,
  detailsOpen,
  onToggleDetails,
  fullscreen,
  onToggleFullscreen,
  highlightedFindingId,
  onSelectFile,
  onInspectCall,
  onSelectFinding,
  onJumpToTurn,
}: {
  worldName: string
  epId: string
  family: WorldFamily
  episode: Episode
  profiles: string[]
  onSelectProfile: (profile: string) => void
  conversationPrimary: boolean
  activeTab: "primary" | "findings"
  onTabChange: (tab: "primary" | "findings") => void
  rolloutFiles: WorkspaceFile[]
  selectedFilePath: string | null
  onSelectFilePath: (path: string) => void
  viewMode: WorkspaceViewMode
  onViewModeChange: (mode: WorkspaceViewMode) => void
  highlightTick: number
  highlightQuote: string | null
  allActors: string[]
  showActorLens: boolean
  actorLens?: string
  onActorLensChange: (actor: string | undefined) => void
  hasAnyThinking: boolean
  showThinking: boolean
  onShowThinkingChange: (show: boolean) => void
  detailsOpen: boolean
  onToggleDetails: () => void
  fullscreen: boolean
  onToggleFullscreen: () => void
  highlightedFindingId: string | null
  onSelectFile: (path: string, opts?: FileCiteOptions) => void
  onInspectCall: (callIdx: number) => void
  onSelectFinding: (findingId: string) => void
  onJumpToTurn: (turnIdx: number) => void
}) {
  const findingCount = episode.judgments.length
  const judgeErrorCount = Object.values(family.rubric_scores ?? {}).filter((sc) => sc.error).length
  // A Task Maker run is never judged, so it has no Findings tab.
  const judged = !family.propose
  const tab = judged ? activeTab : "primary"

  return (
    <Tabs
      value={tab}
      onValueChange={(v) => onTabChange(v as "primary" | "findings")}
      className="flex h-full min-h-0 flex-col gap-0 bg-background"
    >
      <div className="flex h-9 shrink-0 items-center gap-1.5 border-b bg-muted/25 px-2">
        <TabsList variant="line" aria-label="Rollout details" className="h-9 gap-1 border-0 p-0">
          {conversationPrimary ? (
            <TabsTrigger value="primary" className="h-9 gap-1.5 px-2.5 text-xs">
              <FolderOpen className="size-3.5" aria-hidden="true" />
              <span>Files</span>
              <span className="font-mono text-[11px] font-normal text-muted-foreground tabular-nums">
                {rolloutFiles.length}
              </span>
            </TabsTrigger>
          ) : (
            <TabsTrigger value="primary" className="h-9 gap-1.5 px-2.5 text-xs">
              <MessagesSquare className="size-3.5" aria-hidden="true" />
              <span>Conversation</span>
              <span className="font-mono text-[11px] font-normal text-muted-foreground tabular-nums">
                {episode.turns.length}
              </span>
            </TabsTrigger>
          )}
          {judged && (
          <TabsTrigger value="findings" className="h-9 gap-1.5 px-2.5 text-xs">
            <Scale className="size-3.5" aria-hidden="true" />
            <span>Findings</span>
            {judgeErrorCount > 0 ? (
              <Badge variant="destructive" className="h-4.5 px-1.5 font-mono text-[11px] tabular-nums">
                {judgeErrorCount} err
              </Badge>
            ) : (
              <span className="font-mono text-[11px] font-normal text-muted-foreground tabular-nums">
                {findingCount}
              </span>
            )}
          </TabsTrigger>
          )}
        </TabsList>

        <div className="ml-auto flex shrink-0 items-center gap-1">
          {!conversationPrimary && tab === "primary" && (
            <ConversationToolbar
              episode={episode}
              allActors={allActors}
              showActorLens={showActorLens}
              actorLens={actorLens}
              onActorLensChange={onActorLensChange}
              hasAnyThinking={hasAnyThinking}
              showThinking={showThinking}
              onShowThinkingChange={onShowThinkingChange}
              detailsOpen={detailsOpen}
              onToggleDetails={onToggleDetails}
            />
          )}

          {!conversationPrimary && tab === "findings" && (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant={detailsOpen ? "secondary" : "ghost"}
                  size="icon-xs"
                  className="size-6"
                  onClick={onToggleDetails}
                  aria-pressed={detailsOpen}
                  aria-label="Raw call inspector"
                >
                  <PanelRight className="size-3.5" aria-hidden="true" />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Run details &amp; raw calls</TooltipContent>
            </Tooltip>
          )}

          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant={fullscreen ? "secondary" : "outline"}
                size="icon-xs"
                className="size-6"
                onClick={onToggleFullscreen}
                aria-pressed={fullscreen}
                aria-label={fullscreen ? "Restore split view" : "Full screen side pane"}
              >
                {fullscreen ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
              </Button>
            </TooltipTrigger>
            <TooltipContent>{fullscreen ? "Restore split (C)" : "Full screen (C)"}</TooltipContent>
          </Tooltip>
        </div>
      </div>

      <TabsContent value="primary" className="mt-0 min-h-0 flex-1 overflow-y-auto">
        {conversationPrimary ? (
          <WorkspaceView
            title="Files"
            files={rolloutFiles}
            selectedPath={selectedFilePath}
            onSelectPath={onSelectFilePath}
            viewMode={viewMode}
            onViewModeChange={onViewModeChange}
            highlightTick={highlightTick}
            highlightQuote={highlightQuote}
            compact
            empty="No workspace files recorded."
          />
        ) : (
          <TrajectoryTimeline
            key={epId}
            family={family}
            episode={episode}
            actorLens={actorLens}
            showThinking={showThinking}
            onSelectFile={onSelectFile}
            onInspectCall={onInspectCall}
            onSelectFinding={onSelectFinding}
            onJumpToTurn={onJumpToTurn}
          />
        )}
      </TabsContent>

      <TabsContent value="findings" className="mt-0 min-h-0 flex-1 overflow-y-auto">
        <InspectorJudging
          key={`${epId}-${family.profile}`}
          worldName={worldName}
          epId={epId}
          family={family}
          episode={episode}
          profiles={profiles}
          onSelectProfile={onSelectProfile}
          highlightedFindingId={highlightedFindingId}
          onJumpToTurn={onJumpToTurn}
          onSelectFile={onSelectFile}
        />
      </TabsContent>
    </Tabs>
  )
}
