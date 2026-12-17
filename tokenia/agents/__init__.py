"""Agent CLI adapters."""

from .base import EXTRA_ACCESS, Inbox, Outcome, RunSpec, Snapshot, Usage, Vendor, execute
from .claude import Claude
from .codex import Codex
from .cursor import Cursor
from .opencode import OpenCode

VENDORS: dict[str, Vendor] = {v.name: v for v in (Claude(), Codex(), Cursor(), OpenCode())}

__all__ = ["EXTRA_ACCESS", "Inbox", "Outcome", "RunSpec", "Snapshot", "Usage", "VENDORS", "Vendor", "execute"]
