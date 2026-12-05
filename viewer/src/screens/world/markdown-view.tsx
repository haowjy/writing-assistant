// Zero-dependency, XSS-safe React Markdown renderer (no dangerouslySetInnerHTML).
// Uses Source Serif 4 automatically for manuscript/ files and clean sans for KB/outline/chat.
// File text is capped and centred here; chat text fills its turn card, whose list caps the width.
import { Fragment, type ReactNode } from "react"

type Block =
  | { type: "heading"; level: 1 | 2 | 3 | 4; text: string }
  | { type: "hr" }
  | { type: "code"; lang: string; code: string }
  | { type: "quote"; lines: string[] }
  | { type: "ul"; items: string[] }
  | { type: "ol"; items: string[] }
  | { type: "paragraph"; lines: string[] }

function isHr(line: string): boolean {
  return /^\s*(?:[-]{3,}|[*]{3,}|[_]{3,})\s*$/.test(line)
}

function headingMatch(line: string): { level: 1 | 2 | 3 | 4; text: string } | null {
  const m = line.match(/^(#{1,4})\s+(.+?)\s*#*\s*$/)
  if (!m) return null
  return { level: m[1].length as 1 | 2 | 3 | 4, text: m[2] }
}

function isUl(line: string): boolean {
  return /^\s*[-*+]\s+/.test(line)
}

function isOl(line: string): boolean {
  return /^\s*\d+[.)]\s+/.test(line)
}

function isQuote(line: string): boolean {
  return /^\s*>\s?/.test(line)
}

function isBlockOpener(line: string): boolean {
  return (
    line.startsWith("```") ||
    Boolean(headingMatch(line)) ||
    isHr(line) ||
    isQuote(line) ||
    isUl(line) ||
    isOl(line)
  )
}

function parseBlocks(source: string): Block[] {
  const lines = source.replace(/\r\n/g, "\n").split("\n")
  const blocks: Block[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]

    if (line.trim() === "") {
      i++
      continue
    }

    // Fenced code block
    const fence = line.match(/^```(\S*)\s*$/)
    if (fence) {
      const lang = fence[1] || ""
      const codeLines: string[] = []
      i++
      while (i < lines.length && !/^```\s*$/.test(lines[i])) {
        codeLines.push(lines[i])
        i++
      }
      if (i < lines.length) i++
      blocks.push({ type: "code", lang, code: codeLines.join("\n") })
      continue
    }

    // Heading
    const heading = headingMatch(line)
    if (heading) {
      blocks.push({ type: "heading", level: heading.level, text: heading.text })
      i++
      continue
    }

    // Horizontal rule
    if (isHr(line)) {
      blocks.push({ type: "hr" })
      i++
      continue
    }

    // Blockquote
    if (isQuote(line)) {
      const qLines: string[] = []
      while (i < lines.length && isQuote(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ""))
        i++
      }
      blocks.push({ type: "quote", lines: qLines })
      continue
    }

    // Unordered list (joins wrapped continuation lines onto the current bullet)
    if (isUl(line)) {
      const items: string[] = []
      while (i < lines.length && isUl(lines[i])) {
        const itemLines = [lines[i].replace(/^\s*[-*+]\s+/, "").trim()]
        i++
        while (i < lines.length && lines[i].trim() !== "" && !isBlockOpener(lines[i])) {
          itemLines.push(lines[i].trim())
          i++
        }
        items.push(itemLines.join(" "))
      }
      blocks.push({ type: "ul", items })
      continue
    }

    // Ordered list (joins wrapped continuation lines onto the current item)
    if (isOl(line)) {
      const items: string[] = []
      while (i < lines.length && isOl(lines[i])) {
        const itemLines = [lines[i].replace(/^\s*\d+[.)]\s+/, "").trim()]
        i++
        while (i < lines.length && lines[i].trim() !== "" && !isBlockOpener(lines[i])) {
          itemLines.push(lines[i].trim())
          i++
        }
        items.push(itemLines.join(" "))
      }
      blocks.push({ type: "ol", items })
      continue
    }

    // Paragraph (stop on blank line or next block opener)
    const pLines: string[] = []
    while (i < lines.length && lines[i].trim() !== "" && !isBlockOpener(lines[i])) {
      pLines.push(lines[i])
      i++
    }
    if (pLines.length > 0) {
      blocks.push({ type: "paragraph", lines: pLines })
    }
  }

  return blocks
}

function isSafeHref(url: string): boolean {
  const trimmed = url.trim()
  if (!trimmed) return false
  if (trimmed.startsWith("https://") || trimmed.startsWith("http://") || trimmed.startsWith("/") || trimmed.startsWith("#")) {
    return true
  }
  return !/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)
}

const INLINE_RE =
  /(`[^`]+`|\*\*[^*\n]+?\*\*|__[^_\n]+?__|~~[^~\n]+?~~|\*[^*\n]+?\*|(?<!\w)_[^_\n]+?_(?!\w)|\[[^\]]+\]\([^)\s]+\))/g

function renderInline(text: string): ReactNode[] {
  const out: ReactNode[] = []
  let lastIndex = 0
  let key = 0

  for (const match of text.matchAll(INLINE_RE)) {
    const idx = match.index ?? 0
    if (idx > lastIndex) {
      out.push(text.slice(lastIndex, idx))
    }
    const token = match[0]
    if (token.startsWith("`") && token.endsWith("`")) {
      out.push(
        <code
          key={key++}
          className="rounded bg-muted px-1 py-0.5 font-mono text-[0.85em] text-foreground"
        >
          {token.slice(1, -1)}
        </code>,
      )
    } else if (
      (token.startsWith("**") && token.endsWith("**")) ||
      (token.startsWith("__") && token.endsWith("__"))
    ) {
      out.push(
        <strong key={key++} className="font-semibold text-foreground">
          {renderInline(token.slice(2, -2))}
        </strong>,
      )
    } else if (token.startsWith("~~") && token.endsWith("~~")) {
      out.push(
        <del key={key++} className="text-muted-foreground line-through">
          {renderInline(token.slice(2, -2))}
        </del>,
      )
    } else if (
      (token.startsWith("*") && token.endsWith("*")) ||
      (token.startsWith("_") && token.endsWith("_"))
    ) {
      out.push(
        <em key={key++} className="italic">
          {renderInline(token.slice(1, -1))}
        </em>,
      )
    } else if (token.startsWith("[")) {
      const linkMatch = token.match(/^\[([^\]]+)\]\(([^)\s]+)\)$/)
      if (linkMatch && isSafeHref(linkMatch[2])) {
        const external = linkMatch[2].startsWith("http://") || linkMatch[2].startsWith("https://")
        out.push(
          <a
            key={key++}
            href={linkMatch[2]}
            target={external ? "_blank" : undefined}
            rel={external ? "noreferrer noopener" : undefined}
            className="underline decoration-foreground/35 underline-offset-2 hover:decoration-foreground"
          >
            {renderInline(linkMatch[1])}
          </a>,
        )
      } else {
        out.push(token)
      }
    } else {
      out.push(token)
    }
    lastIndex = idx + token.length
  }

  if (lastIndex < text.length) {
    out.push(text.slice(lastIndex))
  }
  return out
}

function renderLines(lines: string[], preserveSoftBreaks: boolean): ReactNode {
  if (preserveSoftBreaks) {
    return lines.map((line, i) => (
      <Fragment key={i}>
        {i > 0 && <br />}
        {renderInline(line)}
      </Fragment>
    ))
  }
  // Standard CommonMark soft-wrap joining: join single newlines with a space unless explicit hard break (`  ` or `\`).
  const segments: string[] = []
  let current = ""
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i]
    const hardBreak = / {2,}$|\\$/.test(raw)
    const cleaned = raw.replace(/\\$/, "").trim()
    current = current ? `${current} ${cleaned}` : cleaned
    if (hardBreak || i === lines.length - 1) {
      segments.push(current)
      current = ""
    }
  }
  return segments.map((seg, i) => (
    <Fragment key={i}>
      {i > 0 && <br />}
      {renderInline(seg)}
    </Fragment>
  ))
}

export function MarkdownView({
  content,
  path,
  variant,
  className = "",
}: {
  content: string
  path?: string
  variant?: "manuscript" | "note" | "chat" | "compact"
  className?: string
}) {
  const resolvedVariant =
    variant ?? (path?.startsWith("manuscript/") || path?.startsWith("scenes/") ? "manuscript" : "note")
  const blocks = parseBlocks(content)

  if (blocks.length === 0) {
    return <p className="text-xs text-muted-foreground">(empty)</p>
  }

  const proseClass =
    resolvedVariant === "manuscript"
      ? "w-full min-w-0 max-w-[96ch] space-y-3.5 font-serif text-[15px] leading-[1.75] text-foreground/95"
      : resolvedVariant === "chat"
        ? "w-full min-w-0 space-y-2.5 text-sm leading-[1.65] text-foreground/95"
        : resolvedVariant === "compact"
          ? "w-full min-w-0 max-w-[100ch] space-y-1.5 text-sm leading-relaxed text-muted-foreground"
          : "w-full min-w-0 max-w-[100ch] space-y-3 text-sm leading-[1.65] text-foreground/90"
  const listSpacing = resolvedVariant === "compact" ? "space-y-0.5 pl-4" : "space-y-1.5 pl-5"

  return (
    <div className={`${proseClass} wrap-break-word ${className}`}>
      {blocks.map((block, i) => {
        switch (block.type) {
          case "heading": {
            if (block.level === 1) {
              return (
                <h1
                  key={i}
                  className={`font-semibold tracking-tight text-foreground ${
                    resolvedVariant === "manuscript"
                      ? "mt-1 text-xl font-serif"
                      : "mt-1 border-b pb-1.5 text-base"
                  }`}
                >
                  {renderInline(block.text)}
                </h1>
              )
            }
            if (block.level === 2) {
              return (
                <h2
                  key={i}
                  className={`pt-2 font-semibold tracking-tight text-foreground ${
                    resolvedVariant === "manuscript" ? "text-lg font-serif" : "text-[14.5px]"
                  }`}
                >
                  {renderInline(block.text)}
                </h2>
              )
            }
            if (block.level === 3) {
              return (
                <h3 key={i} className="pt-1 text-sm font-semibold text-foreground">
                  {renderInline(block.text)}
                </h3>
              )
            }
            return (
              <h4 key={i} className="pt-1 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
                {renderInline(block.text)}
              </h4>
            )
          }
          case "hr":
            return <hr key={i} className="my-4 border-border" />
          case "code":
            return (
              <pre
                key={i}
                className="overflow-x-auto rounded-md border bg-muted/40 p-3 font-mono text-xs leading-5 whitespace-pre-wrap text-foreground wrap-break-word"
              >
                <code>{block.code}</code>
              </pre>
            )
          case "quote":
            return (
              <blockquote
                key={i}
                className="border-l-2 border-border pl-3.5 text-muted-foreground italic"
              >
                {renderLines(block.lines, resolvedVariant === "chat")}
              </blockquote>
            )
          case "ul":
            return (
              <ul key={i} className={`list-disc ${listSpacing} marker:text-muted-foreground`}>
                {block.items.map((item, idx) => (
                  <li key={idx}>{renderInline(item)}</li>
                ))}
              </ul>
            )
          case "ol":
            return (
              <ol key={i} className={`list-decimal ${listSpacing} marker:text-muted-foreground`}>
                {block.items.map((item, idx) => (
                  <li key={idx}>{renderInline(item)}</li>
                ))}
              </ol>
            )
          case "paragraph":
            return <p key={i}>{renderLines(block.lines, resolvedVariant === "chat")}</p>
        }
      })}
    </div>
  )
}
