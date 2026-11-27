// A library world (`wa-bench view --world NAME`): its situations, each one's groups of
// rollouts with what every rubric scored, and one rollout (`?ep=<name>`) read on the episode
// screen's parts: the conversation in order, what the model wrote, each seat's calls with
// their thinking, the files it changed and every judge's findings.
import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate, useParams, useSearch } from "@tanstack/react-router"
import type { ReactElement, ReactNode } from "react"

import { PageHeader } from "@/components/frame"
import { Badge } from "@/components/ui/badge"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { rolloutQuery, worldQuery, type Family, type World, type WorldRollout, type WorldSituation } from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import { Findings, RolloutConversation } from "@/screens/rollout-conversation"
import { Chapter, VerdictSheet } from "@/screens/task"

const FROM = "/world/$world" as const

function taskTitle(name: string, title?: string | null) {
  return title || readable(name.split("/").at(-1) ?? name)
}

export function WorldScreen() {
  const { world } = useParams({ from: FROM })
  const search = useSearch({ from: FROM })
  const judges = search.judges as string | undefined
  const { data, isPending, error } = useQuery(worldQuery(world, judges))
  const home = () => <Link to={FROM} params={{ world }} search={{ judges }} />
  if (search.ep) return <Rollout world={world} data={data} ep={search.ep} verdict={search.verdict} judges={judges} home={home} />
  return (
    <>
      <PageHeader crumbs={[{ label: `World ${world}` }]} />
      <div className="mx-auto w-full max-w-5xl px-6 py-8">
        {error ? (
          <p className="text-sm text-destructive">{String(error.message)}</p>
        ) : isPending || !data ? (
          <Skeleton className="h-96" />
        ) : (
          <>
            <h1 className="text-xl font-semibold tracking-tight">{data.name}</h1>
            <p className="mt-1 mb-8 text-sm text-muted-foreground">
              {data.situations.length} situations, {data.rollouts} closed rollouts, split {data.split ?? "?"}.{" "}
              {data.profile
                ? `Scores are the judge profile ${data.profile}'s${data.profiles.length > 1 ? ` (the world also has ${data.profiles.filter((p) => p !== data.profile).join(", ")}: add ?judges=<profile>)` : ""}.`
                : "Nothing in it is scored yet: wa-bench score --world judges its rollouts."}
            </p>
            {data.situations.length === 0 && <p className="text-sm text-muted-foreground">No situation yet: wa-bench situate --world sets a task up at a position.</p>}
            {data.situations.map((s) => (
              <Situation key={s.name} world={world} s={s} />
            ))}
          </>
        )}
      </div>
    </>
  )
}

function Situation({ world, s }: { world: string; s: WorldSituation }) {
  return (
    <section className="mb-10">
      <h2 className="text-base font-semibold">{taskTitle(s.name, s.title)}</h2>
      <p className="mt-1 text-xs text-muted-foreground">
        {s.kind} · seats {Object.entries(s.seats).map(([seat, cast]) => `${seat} (${cast})`).join(", ")} · rubrics {s.rubrics.join(", ") || "none listed"}
      </p>
      {(s.description || s.request) && <p className="mt-2 max-w-[72ch] text-sm leading-relaxed">{s.description || s.request}</p>}
      <p className="mt-1 text-xs text-muted-foreground">Starts with {s.files.join(", ") || "no files"}</p>
      {s.groups.length === 0 ? (
        <p className="mt-3 text-sm text-muted-foreground">Not played yet: wa-bench run --world {world} plays a group of it.</p>
      ) : (
        s.groups.map((g) => (
          <div key={g.group} className="mt-4">
            <h3 className="text-xs text-muted-foreground">
              Group <span className="font-mono">{g.group}</span> · {g.rollouts.length} of {g.size ?? "?"} rollouts closed · played by {g.endpoint ?? "?"}
              {g.model ? ` (${g.model})` : ""} · round {g.round ?? "?"}
            </h3>
            <ul className="mt-1 divide-y rounded-md border">
              {g.rollouts.map((r) => (
                <RolloutLine key={r.ep_id} world={world} r={r} />
              ))}
            </ul>
          </div>
        ))
      )}
    </section>
  )
}

function RolloutLine({ world, r }: { world: string; r: WorldRollout }) {
  const scored = Object.entries(r.scores)
  return (
    <li>
      <Link to={FROM} params={{ world }} search={(s) => ({ ...s, ep: r.ep_id, verdict: undefined })} className="flex flex-wrap items-center gap-2 px-3 py-2 text-sm hover:bg-muted">
        <span className="font-mono text-xs">{r.ep_id.split(".").at(-1)}</span>
        {r.status !== "completed" && <Badge variant="destructive">{r.status}</Badge>}
        <span className="text-xs text-muted-foreground tabular-nums">{r.words.toLocaleString("en")} words</span>
        {scored.length === 0 && <Badge variant="outline">not scored</Badge>}
        {scored.map(([rubric, sc]) =>
          sc.not_scored ? (
            <Badge key={rubric} variant="outline">
              {readable(rubric)}: {sc.not_scored.startsWith("scorer error") ? "Judging error" : "Unscored"}
            </Badge>
          ) : (
            Object.entries(sc.metrics)
              .filter(([m]) => rubric !== "counts" || m === "turns")
              .map(([m, v]) => (
                <Badge key={`${rubric}.${m}`} variant="secondary" className="font-mono text-xs font-normal">
                  {m} <span className="font-semibold">{fmt(v)}</span>
                </Badge>
              ))
          ),
        )}
      </Link>
    </li>
  )
}

function Rollout({ world, data, ep, verdict, judges, home }: { world: string; data?: World; ep: string; verdict?: string; judges?: string; home: () => ReactElement<{ children?: ReactNode }> }) {
  const navigate = useNavigate({ from: FROM })
  const { data: family, isPending, error } = useQuery(rolloutQuery(world, ep, judges))
  const go = (id?: string) => navigate({ to: FROM, params: { world }, search: (s) => ({ ...s, verdict: id }) })
  // the rollouts of the same situation, in the order the world screen lists them
  const siblings = data?.situations.find((s) => s.groups.some((g) => g.rollouts.some((r) => r.ep_id === ep)))
  const rollouts = siblings?.groups.flatMap((g) => g.rollouts) ?? []
  const list = rollouts.map((r) => r.ep_id)
  const at = list.indexOf(ep)
  const episode = family?.episodes[0]
  const title = taskTitle(siblings?.name ?? family?.task_id ?? "Rollout", family?.title ?? siblings?.title)
  return (
    <>
      <PageHeader crumbs={[{ label: `World ${world}`, to: home }, { label: title }]}>
        {list.length > 1 && (
          <span className="flex items-center gap-2 text-xs whitespace-nowrap text-muted-foreground tabular-nums sm:gap-3">
            {at + 1} of {list.length}
            {at > 0 && (
              <Link to={FROM} params={{ world }} search={{ ep: list[at - 1], judges }} className="underline">
                Previous
              </Link>
            )}
            {at < list.length - 1 && (
              <Link to={FROM} params={{ world }} search={{ ep: list[at + 1], judges }} className="underline">
                Next
              </Link>
            )}
          </span>
        )}
      </PageHeader>
      <div className="mx-auto w-full max-w-[76ch] min-w-0 px-4 py-6 sm:px-6 sm:py-8">
        {error ? (
          <p className="text-sm text-destructive">{String(error.message)}</p>
        ) : isPending || !family || !episode ? (
          <Skeleton className="mx-auto h-96 max-w-[68ch]" />
        ) : (
          <RolloutBody key={ep} family={family} title={title} description={siblings?.description} request={siblings?.request}
            scores={rollouts[at]?.scores} onVerdict={go} />
        )}
      </div>
      {family && <VerdictSheet family={family} id={verdict} onClose={() => go(undefined)} onGo={(id) => go(id)} />}
    </>
  )
}

function RolloutBody({ family, title, description, request, scores, onVerdict }: {
  family: Family
  title: string
  description?: string | null
  request?: string | null
  scores?: WorldRollout["scores"]
  onVerdict: (id: string) => void
}) {
  const episode = family.episodes[0]
  const findings = episode.judgments ?? []
  const unscored = Object.entries(scores ?? {}).filter(([, score]) => score.not_scored)
  const briefs = Object.entries(episode.system)
  const goal = family.description ?? description
  const opening = family.request ?? request
  const multipleSeats = Object.values(episode.actors).filter((cast) => cast === "subject").length > 1
  const showBriefs = !goal && multipleSeats && briefs.length > 0
  return (
    <>
      <header className="mb-6">
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {episode.status !== "completed" && (
          <p className="mt-2 text-sm text-destructive">{readable(episode.status)}{episode.failure && ` · ${episode.failure}`}</p>
        )}
        {(goal || (!showBriefs && opening)) && <p className="mt-3 text-sm leading-relaxed whitespace-pre-line">{goal || opening}</p>}
        {showBriefs && <SeatBriefs briefs={briefs} />}
        {!!briefs.length && !showBriefs && (
          <details className="mt-3">
            <summary className="w-fit cursor-pointer rounded px-1 py-1 text-sm text-muted-foreground hover:text-foreground">Seat briefs</summary>
            <SeatBriefs briefs={briefs} />
          </details>
        )}
      </header>
      <Tabs defaultValue="conversation">
        <TabsList variant="line" aria-label="Rollout views" className="mb-4 w-full justify-start border-b">
          <TabsTrigger value="conversation" className="flex-none px-2 sm:px-3">Conversation</TabsTrigger>
          <TabsTrigger value="judging" className="flex-none px-2 sm:px-3">Judging</TabsTrigger>
          <TabsTrigger value="details" className="flex-none px-2 sm:px-3">Run details</TabsTrigger>
        </TabsList>
        <TabsContent value="conversation">
          <RolloutConversation ep={episode} onVerdict={onVerdict} />
        </TabsContent>
        <TabsContent value="judging">
          {family.profile && <p className="mb-3 text-sm text-muted-foreground">Judge profile {family.profile}</p>}
          {findings.length > 0 && <Findings findings={findings} onVerdict={onVerdict} />}
          {unscored.map(([rubric, score]) => (
            <details key={rubric} className="border-t py-2">
              <summary className="cursor-pointer rounded px-2 py-1 text-sm">
                {readable(rubric)} <span className="text-muted-foreground">· {score.not_scored?.startsWith("scorer error") ? "Judging error" : "Unscored"}</span>
              </summary>
              <p className="px-2 pt-2 text-sm break-words text-muted-foreground">{score.not_scored}</p>
            </details>
          ))}
          {!findings.length && !unscored.length && (
            <p className="text-sm text-muted-foreground">{episode.score.not_scored || "No judge findings were recorded."}</p>
          )}
        </TabsContent>
        <TabsContent value="details">
          <Chapter family={family} epId={episode.ep_id} metricsAbout={{}} onVerdict={onVerdict} />
          <p className="mt-5 break-all text-xs text-muted-foreground">Rollout ID {episode.ep_id}</p>
        </TabsContent>
      </Tabs>
    </>
  )
}

function SeatBriefs({ briefs }: { briefs: [string, string][] }) {
  return (
    <dl className="mt-3 space-y-2 rounded-lg border p-3 text-sm">
      {briefs.map(([seat, brief]) => (
        <div key={seat}>
          <dt className="font-medium">{readable(seat)}</dt>
          <dd className="whitespace-pre-line text-muted-foreground">{brief}</dd>
        </div>
      ))}
    </dl>
  )
}
