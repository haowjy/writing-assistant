import type { SummaryRollout } from "@/lib/api"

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

export function kindBadgeClass(kind: string | null): string {
  switch (kind) {
    case "repair_story":
      return "border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300"
    case "advance_scene":
      return "border-violet-500/30 bg-violet-500/10 text-violet-700 dark:text-violet-300"
    case "build_world":
      return "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
    case "roleplay":
      return "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300"
    default:
      return "border-border bg-muted text-muted-foreground"
  }
}

export function rewardToneClass(reward: number): string {
  if (reward >= 0.85) return "text-emerald-700 dark:text-emerald-400"
  if (reward > 0) return "text-amber-700 dark:text-amber-400"
  return "text-red-700 dark:text-red-400"
}

export function formatAdv(adv: number): string {
  return `${adv >= 0 ? "+" : ""}${adv.toFixed(2)}`
}

/** Back-to-back errors with the same world, phase and summary, as one row (the latest) and a count. */
