// Labels and number formatting every screen shares.
export function readable(value: string) {
  const text = value.replace(/[_-]+/g, " ")
  return text.charAt(0).toUpperCase() + text.slice(1)
}

const toolLabels: Record<string, string> = {
  list_files: "List workspace files",
  read: "Read file",
  write: "Write file",
  edit: "Edit file",
  grep: "Search workspace",
  say_to: "Send private line",
  conversation_end: "End conversation",
}

export const toolLabel = (name: string) => toolLabels[name] ?? readable(name)

export function fmt(x: number | null | undefined, d: number): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–"
  return x.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d })
}
