import { useQuery } from "@tanstack/react-query"
import { useState } from "react"

import { GrpoRolloutsBrowser } from "@/components/grpo-rollouts"
import { Picker } from "@/components/picker"
import { RolloutLink, SummaryPage, WandbLink, rowClass } from "@/components/summary-ui"
import { SparklineChart } from "@/components/training-chart"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { trainingStepsQuery } from "@/lib/api"
import { fmt, rolloutTitle } from "@/lib/view"
import { trainingRoute, type TrainingSearch } from "@/router"

export function TrainingScreen() {
  const search = trainingRoute.useSearch()
  const navigate = trainingRoute.useNavigate()
  const updateSearch = (next: Partial<TrainingSearch>) =>
    void navigate({ search: (prev) => ({ ...prev, ...next }), replace: true })

  return <SummaryPage title="Training">{({ training, wandb_url, counts }) => {
    const grpoCount = counts.grpo_rollouts_total ?? 0
    const activeTab: "metrics" | "rollouts" =
      search.tab ?? (search.ep || (!training.length && grpoCount > 0) ? "rollouts" : "metrics")
    const run = training.find((r) => r.name === search.run) ?? training[0]
    const url = run === training[0] ? wandb_url : run?.wandb_url

    return (
      <Tabs
        value={activeTab}
        onValueChange={(v) => updateSearch({ tab: v as "metrics" | "rollouts" })}
        className="space-y-4"
      >
        <div className="flex flex-wrap items-center gap-3">
          <TabsList>
            <TabsTrigger value="metrics">Metrics</TabsTrigger>
            <TabsTrigger value="rollouts" className="gap-1.5">
              Training Rollouts
              {grpoCount > 0 && (
                <span className="rounded-full bg-muted px-1.5 font-mono text-[11px] tabular-nums">
                  {grpoCount}
                </span>
              )}
            </TabsTrigger>
          </TabsList>
          {run && (
            <>
              <Picker
                label={`Training run: ${run.name}. Switch run`}
                trigger={run.name}
                placeholder="Run name or status…"
                current={run.name}
                onSelect={(name) => updateSearch({ run: name })}
                groups={[{ items: training.map((r) => ({
                  value: r.name,
                  label: r.name,
                  detail: `${r.status} · ${r.step_count.toLocaleString()} ${r.step_count === 1 ? "step" : "steps"}`,
                  dot: r.status === "failed" ? "bg-red-600" : r.status === "running" ? "bg-emerald-500" : "bg-muted-foreground/40",
                })) }]}
              />
              <Badge variant="outline" className={run.status === "failed" ? "text-destructive" : ""}>{run.status}</Badge>
            </>
          )}
          {url && <WandbLink url={url} />}
        </div>

        <TabsContent value="metrics" className="mt-0 space-y-4">
          {!run ? (
            <div className="space-y-2 rounded-lg border p-4 text-sm text-muted-foreground">
              <p>No training log attached. Start with <code className="font-mono">--train PATH</code> to see live metrics.</p>
              {wandb_url && <WandbLink url={wandb_url} />}
            </div>
          ) : (
            <>
              <div className="grid gap-3 sm:grid-cols-3">
                {(["loss", "reward", "kl"] as const).map((metric) => (
                  <SparklineChart key={metric} metric={metric} steps={run.steps} />
                ))}
              </div>
              <section className="space-y-2">
                <h2 className="text-sm font-semibold">Recent training rollouts</h2>
                {run.rollouts.length ? (
                  <ul className="divide-y rounded-lg border bg-card">
                    {run.rollouts.toReversed().map((rollout) => (
                      <li key={rollout.ep_id}><RolloutLink rollout={rollout} className={`${rowClass} wrap-anywhere`}>{rollout.world} / {rolloutTitle(rollout)}</RolloutLink></li>
                    ))}
                  </ul>
                ) : <p className="text-sm text-muted-foreground">No library rollouts linked in metrics log.</p>}
              </section>
              <Steps run={run.name} count={run.step_count} />
            </>
          )}
        </TabsContent>

        <TabsContent value="rollouts" className="mt-0">
          <GrpoRolloutsBrowser search={search} onSearchChange={updateSearch} />
        </TabsContent>
      </Tabs>
    )
  }}</SummaryPage>
}

const PAGE = 200

/** the latest steps, a page more at a time: a long run has tens of thousands */
function Steps({ run, count }: { run: string; count: number }) {
  const [limit, setLimit] = useState(PAGE)
  const { data, error } = useQuery(trainingStepsQuery(run, limit))
  return (
    <section className="space-y-2">
      <h2 className="text-sm font-semibold">Steps <span className="font-normal text-muted-foreground">({count.toLocaleString()})</span></h2>
      {error ? <p role="alert" className="text-sm text-destructive">Could not load the steps. {error.message}</p> :
        !count ? <p className="text-sm text-muted-foreground">No metrics recorded yet.</p> : data && (
          <div className="max-h-96 overflow-auto rounded-lg border bg-card">
            <Table>
              <TableHeader>
                <TableRow>{["Step", "Loss", "Reward", "KL"].map((label) => <TableHead key={label}>{label}</TableHead>)}</TableRow>
              </TableHeader>
              <TableBody>
                {data.steps.map((s) => (
                  <TableRow key={s.step} className="font-mono tabular-nums">
                    <TableCell>{s.step}</TableCell><TableCell>{fmt(s.loss)}</TableCell><TableCell>{fmt(s.reward)}</TableCell><TableCell>{fmt(s.kl)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            {data.steps.length < data.total && (
              <div className="border-t p-2 text-center">
                <Button variant="ghost" size="xs" onClick={() => setLimit((n) => n + PAGE)}>
                  Show {Math.min(PAGE, data.total - data.steps.length)} earlier steps
                </Button>
              </div>
            )}
          </div>
        )}
    </section>
  )
}
