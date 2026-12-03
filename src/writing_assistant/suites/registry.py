"""`SUITES`: every suite by name."""

from writing_assistant.suites import Suite, situations, style
from writing_assistant.suites.world import suite_1a

SUITES: dict[str, Suite] = {"1a": suite_1a, "3": style.suite, "situations": situations.suite}
