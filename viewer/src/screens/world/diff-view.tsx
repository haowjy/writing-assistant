import type { DiffLine } from "@/lib/api"

export function DiffView({ lines, maxHeightClass = "max-h-none" }: { lines: DiffLine[]; maxHeightClass?: string }) {
  // Brand-new files carry a leading empty "@" hunk from the server with nothing skipped above it.
  const displayLines =
    lines.length > 0 &&
    lines[0][0] === "@" &&
    !lines[0][1] &&
    !lines.some(([op]) => op === " " || op === "-")
      ? lines.slice(1)
      : lines
  if (!displayLines.length) {
    return <p className="rounded-md border border-dashed px-3 py-4 text-sm text-muted-foreground">No line differences.</p>
  }
  return (
    <pre className={`${maxHeightClass} overflow-auto rounded-md border bg-muted/30 py-2 font-mono text-sm leading-relaxed`}>
      {displayLines.map(([op, t], i) =>
        op === "@" ? (
          <div key={i} className="my-0.5 border-y border-border/50 bg-muted/50 px-3 py-0.5 text-xs text-muted-foreground select-none">
            {t || "⋯"}
          </div>
        ) : (
          <div
            key={i}
            className={`px-3 whitespace-pre-wrap wrap-break-word ${
              op === "-"
                ? "bg-red-500/10 text-red-700 dark:text-red-300"
                : op === "+"
                  ? "bg-emerald-500/10 text-emerald-800 dark:text-emerald-300"
                  : "text-foreground/85"
            }`}
          >
            <span className="mr-2 inline-block w-3 select-none text-muted-foreground">{op === " " ? "" : op}</span>
            {t || " "}
          </div>
        ),
      )}
    </pre>
  )
}
