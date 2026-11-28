import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import type { RubricDoc } from "@/lib/api"
import { readable } from "@/lib/view"
import { MarkdownView } from "@/screens/world/markdown-view"
import { rubricBody, rubricPath } from "@/screens/world/utils"

/** The full prompt a rubric's judges read. Open while `rubric` is set; callers open it only for a rubric in `docs`. */
export function RubricDialog({
  rubric,
  docs,
  onClose,
}: {
  rubric: string | null
  docs?: Record<string, RubricDoc>
  onClose: () => void
}) {
  const doc = rubric ? docs?.[rubric] : undefined
  return (
    <Dialog open={rubric !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[85vh] grid-rows-[auto_minmax(0,1fr)] sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>{doc?.title || (rubric ? readable(rubric) : "")}</DialogTitle>
          <DialogDescription className="font-mono text-xs">{rubric ? rubricPath(rubric, doc) : ""}</DialogDescription>
        </DialogHeader>
        <div className="min-h-0 overflow-y-auto pr-1">
          {doc && <MarkdownView content={rubricBody(doc.markdown)} variant="note" />}
        </div>
      </DialogContent>
    </Dialog>
  )
}
