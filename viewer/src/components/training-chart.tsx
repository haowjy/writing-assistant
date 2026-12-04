import { useMemo, useState } from "react"

import type { SummaryTrainingStep } from "@/lib/api"
import { fmt } from "@/lib/view"

type SeriesPoint = { step: number; value: number }

function extractSeries(
  steps: SummaryTrainingStep[],
  key: "loss" | "reward" | "kl",
): SeriesPoint[] {
  const out: SeriesPoint[] = []
  for (const s of steps) {
    const v = s[key]
    if (typeof v === "number" && Number.isFinite(v)) {
      out.push({ step: s.step, value: v })
    }
  }
  return out
}

const curves = {
  loss: { label: "Loss", stroke: "var(--run-1)" },
  reward: { label: "Reward", stroke: "var(--run-3)" },
  kl: { label: "KL", stroke: "var(--run-2)" },
}

export function SparklineChart({
  metric,
  steps,
  compact = false,
}: {
  metric: keyof typeof curves
  steps: SummaryTrainingStep[]
  compact?: boolean
}) {
  const { label, stroke } = curves[metric]
  const points = useMemo(() => extractSeries(steps, metric), [steps, metric])
  const latest = points.at(-1)?.value
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)
  const W = 200
  const H = compact ? 34 : 96
  const PAD = 4

  const stats = useMemo(() => {
    if (points.length === 0) return null
    let min = points[0].value
    let max = points[0].value
    for (const p of points) {
      if (p.value < min) min = p.value
      if (p.value > max) max = p.value
    }
    const span = max - min
    const stepSpan = points.at(-1)!.step - points[0].step
    const coords = points.map((p) => {
      const x =
        !stepSpan
          ? W / 2
          : PAD + ((p.step - points[0].step) / stepSpan) * (W - PAD * 2)
      const y = H - PAD - (span ? (p.value - min) / span : 0.5) * (H - PAD * 2)
      return { ...p, x, y }
    })
    const pathD = coords
      .map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`)
      .join(" ")
    return { min, max, coords, pathD }
  }, [points, H])

  const active = hoverIdx !== null && stats ? stats.coords[hoverIdx] : null

  return (
    <div className={`space-y-1.5 ${compact ? "px-1.5" : "rounded-md border bg-card p-2.5"}`}>
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-mono font-medium text-foreground tabular-nums">
          {active ? fmt(active.value) : latest != null ? fmt(latest) : "–"}
        </span>
      </div>

      {!stats ? (
        <div className={`flex items-center justify-center text-xs text-muted-foreground ${compact ? "h-8" : "h-24"}`}>
          No data
        </div>
      ) : (
        <div className="space-y-1">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className={`w-full ${compact ? "h-8" : "h-24"}`}
            preserveAspectRatio="none"
            role="img"
            aria-label={`${label} across ${points.length} steps`}
            onMouseLeave={() => setHoverIdx(null)}
            onMouseMove={(e) => {
              if (stats.coords.length <= 1) return
              const rect = e.currentTarget.getBoundingClientRect()
              const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
              setHoverIdx(nearestIndex(stats.coords, frac * W))
            }}
          >
            <line
              x1={PAD}
              y1={H - PAD}
              x2={W - PAD}
              y2={H - PAD}
              className="stroke-border"
              strokeWidth="1"
            />
            {stats.coords.length > 1 ? (
              <path
                d={stats.pathD}
                fill="none"
                stroke={stroke}
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            ) : (
              <circle cx={stats.coords[0].x} cy={stats.coords[0].y} r="2.5" fill={stroke} />
            )}
            {active && (
              <>
                <line
                  x1={active.x}
                  y1={PAD}
                  x2={active.x}
                  y2={H - PAD}
                  className="stroke-muted-foreground/40"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                />
                <circle cx={active.x} cy={active.y} r="3" fill={stroke} />
              </>
            )}
          </svg>
          {!compact && <div className="flex items-center justify-between font-mono text-xs text-muted-foreground tabular-nums">
            <span>{active ? `step ${active.step}` : `min ${fmt(stats.min)}`}</span>
            <span>{active ? "" : `max ${fmt(stats.max)}`}</span>
          </div>}
        </div>
      )}
    </div>
  )
}

/** the index of the point nearest `x` in points sorted by x */
function nearestIndex(coords: { x: number }[], x: number): number {
  let lo = 0
  let hi = coords.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (coords[mid + 1].x <= x) lo = mid + 1
    else hi = mid
  }
  // coords[lo].x <= x < coords[lo + 1].x, unless x lies before the first point
  return lo + 1 < coords.length && x - coords[lo].x > coords[lo + 1].x - x ? lo + 1 : lo
}
