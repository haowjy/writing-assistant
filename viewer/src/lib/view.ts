import type { SummaryError, SummaryRollout } from "@/lib/api"

// Labels and number formatting every screen shares.
export function readable(value: string) {
  const text = value.replace(/[_-]+/g, " ")
  return text.charAt(0).toUpperCase() + text.slice(1)
}

const toolLabels: Record<string, string> = {
  ls: "List workspace files",
  read: "Read file",
  write: "Write file",
  edit: "Edit file",
  move: "Move file",
  delete: "Delete file",
  grep: "Search workspace",
  message: "Send private line",
  conversation_end: "End conversation",
}

export const toolLabel = (name: string) => toolLabels[name] ?? readable(name)

export function fmt(x: number | null | undefined, d = 2): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–"
  return x.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d })
}

export function relativeTime(at: string | null, now: number): string {
  if (!at) return "Time unknown"
  const seconds = (Date.parse(at) - now) / 1_000
  if (!Number.isFinite(seconds)) return "Time unknown"
  const formatter = new Intl.RelativeTimeFormat("en", { style: "narrow" })
  const age = Math.abs(seconds)
  if (age < 60) return "Just now"
  if (age < 3600) return formatter.format(Math.trunc(seconds / 60), "minute")
  if (age < 86400) return formatter.format(Math.trunc(seconds / 3600), "hour")
  return formatter.format(Math.trunc(seconds / 86400), "day")
}

export function rolloutTitle(rollout: SummaryRollout) {
  return rollout.situation === "build_world" ? "Build" : rollout.situation
}

/** Back-to-back errors with the same world, phase and summary, as one row (the latest) and a count. */
export function collapseRepeats(errors: SummaryError[]): { error: SummaryError; count: number }[] {
  const rows: { error: SummaryError; count: number }[] = []
  for (const error of errors) {
    const last = rows.at(-1)?.error
    if (last && last.world === error.world && last.run === error.run && last.phase === error.phase && last.summary === error.summary) {
      rows[rows.length - 1].count += 1
    } else rows.push({ error, count: 1 })
  }
  return rows
}
