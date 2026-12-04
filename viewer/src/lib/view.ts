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
