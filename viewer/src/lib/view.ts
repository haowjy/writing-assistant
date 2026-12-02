// Labels and number formatting every screen shares.
export function readable(value: string) {
  const text = value.replace(/[_-]+/g, " ")
  return text.charAt(0).toUpperCase() + text.slice(1)
}

const toolLabels: Record<string, string> = {
  episode_list: "List workspace files",
  episode_read: "Read file",
  episode_write: "Write file",
  episode_edit: "Edit file",
  episode_grep: "Search workspace",
  say_to: "Send private line",
  conversation_end: "End conversation",
}

export const toolLabel = (name: string) => toolLabels[name] ?? readable(name)

export function fmt(x: number | null | undefined, d: number): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–"
  return x.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d })
}
