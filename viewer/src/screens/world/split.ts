// Both halves of a world screen (the overview and a rollout) split the same way, left for
// moving around and right for the workspace, and share one stored divider position.
import { useCallback, useSyncExternalStore } from "react"

export const narrow = window.matchMedia("(max-width: 1023px)")
// Wide enough to dock Details beside the rollout without squeezing the files pane.
export const wide = window.matchMedia("(min-width: 1800px)")

export function useMedia(query: MediaQueryList): boolean {
  return useSyncExternalStore(
    useCallback((onChange) => {
      query.addEventListener("change", onChange)
      return () => query.removeEventListener("change", onChange)
    }, [query]),
    () => query.matches,
  )
}
