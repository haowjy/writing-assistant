import { RolloutLink, SummaryPage, WandbLink, rowClass } from "@/components/summary-ui"
import { SparklineChart } from "@/components/training-chart"
import { Badge } from "@/components/ui/badge"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { fmt, rolloutTitle } from "@/lib/view"
import { trainingRoute } from "@/router"

export function TrainingScreen() {
  const { run: selected } = trainingRoute.useSearch()
  const navigate = trainingRoute.useNavigate()
  return <SummaryPage title="Training">{({ training, wandb_url }) => {
    const run = training.find((run) => run.name === selected) ?? training[0]
    if (!run) return (
      <div className="space-y-2 rounded-lg border p-4 text-sm text-muted-foreground">
        <p>No training log attached. Start with <code className="font-mono">--train PATH</code> to see live metrics.</p>
        {wandb_url && <WandbLink url={wandb_url} />}
      </div>
    )
    const url = run === training[0] ? wandb_url : run.wandb_url
    return (
      <>
        <div className="flex flex-wrap items-center gap-3">
          <select value={run.name} aria-label="Training run"
            className="h-9 max-w-full rounded-md border bg-background px-2 text-sm"
            onChange={(e) => void navigate({ search: { run: e.target.value } })}
          >
            {training.map((r) => <option key={r.path} value={r.name}>{r.name}</option>)}
          </select>
          <Badge variant="outline" className={run.status === "failed" ? "text-destructive" : ""}>{run.status}</Badge>
          {url && <WandbLink url={url} />}
        </div>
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
          ) : <p className="text-sm text-muted-foreground">No training rollouts linked.</p>}
        </section>
        <section className="space-y-2">
          <h2 className="text-sm font-semibold">Steps</h2>
          {run.steps.length ? (
            <div className="max-h-96 overflow-auto rounded-lg border bg-card">
              <Table>
                <TableHeader>
                  <TableRow>{["Step", "Loss", "Reward", "KL"].map((label) => <TableHead key={label}>{label}</TableHead>)}</TableRow>
                </TableHeader>
                <TableBody>
                  {run.steps.toReversed().map((s) => (
                    <TableRow key={s.step} className="font-mono tabular-nums">
                      <TableCell>{s.step}</TableCell><TableCell>{fmt(s.loss)}</TableCell><TableCell>{fmt(s.reward)}</TableCell><TableCell>{fmt(s.kl)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          ) : <p className="text-sm text-muted-foreground">No metrics recorded yet.</p>}
        </section>
      </>
    )
  }}</SummaryPage>
}
