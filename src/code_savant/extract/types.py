"""Data types for extracted code facts."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any


class FactCategory(str, Enum):
    FILE_PURPOSE = "file_purpose"
    FUNCTION = "function"
    CLASS = "class"
    DEPENDENCY = "dependency"
    ARCHITECTURE = "architecture"
    ENTRY_POINT = "entry_point"
    CONFIG = "config"


@dataclass
class CodeFact:
    """A single knowledge fact about a codebase.

    Structured as a (prompt, subject, target_new) triple for AlphaEdit.
    """

    prompt: str
    subject: str
    target_new: str
    category: FactCategory
    source_file: str = ""

    def to_easyedit_format(self) -> dict[str, str]:
        """Convert to the dict format expected by EasyEdit."""
        return {
            "prompt": self.prompt.format(self.subject),
            "subject": self.subject,
            "target_new": self.target_new,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for JSON output."""
        d = asdict(self)
        d["category"] = self.category.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CodeFact:
        """Deserialize from a plain dict."""
        d = dict(d)
        d["category"] = FactCategory(d["category"])
        return cls(**d)
