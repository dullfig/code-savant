"""Orchestrator for codebase fact extraction."""

from __future__ import annotations

from pathlib import Path

from ..config import ExtractConfig
from .python_parser import PythonFileParser
from .templates import architecture_prompt, entry_point_prompt
from .types import CodeFact, FactCategory


# Directories to always skip during extraction.
SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".mypy_cache", ".pytest_cache",
    "node_modules", ".tox", ".nox", ".eggs", "*.egg-info", "venv", ".venv",
    "env", ".env", "vendor", "dist", "build",
}


class Extractor:
    """Walk a repo, run language-specific parsers, and produce a fact list."""

    def __init__(self, repo_path: Path, config: ExtractConfig):
        self.repo = repo_path
        self.config = config

    def run(self) -> list[CodeFact]:
        facts: list[CodeFact] = []

        py_files = self._collect_files(".py")
        for fpath in py_files:
            rel = fpath.relative_to(self.repo).as_posix()
            parser = PythonFileParser(
                filepath=fpath,
                project_name=self.config.project_name,
                rel_path=rel,
                include_private=self.config.include_private,
            )
            facts.extend(parser.parse())

        # Add architecture fact
        arch_fact = self._architecture_fact(py_files)
        if arch_fact:
            facts.append(arch_fact)

        # Add entry point fact
        ep_fact = self._entry_point_fact(py_files)
        if ep_fact:
            facts.append(ep_fact)

        # Deduplicate by (prompt, subject)
        seen: set[tuple[str, str]] = set()
        deduped: list[CodeFact] = []
        for f in facts:
            key = (f.prompt, f.subject)
            if key not in seen:
                seen.add(key)
                deduped.append(f)

        return deduped

    def _collect_files(self, extension: str) -> list[Path]:
        """Recursively collect files with the given extension, skipping ignored dirs."""
        files: list[Path] = []
        for item in self.repo.rglob(f"*{extension}"):
            if not item.is_file():
                continue
            # Skip ignored directories
            parts = set(item.relative_to(self.repo).parts)
            if parts & SKIP_DIRS:
                continue
            files.append(item)
        return sorted(files)

    def _architecture_fact(self, py_files: list[Path]) -> CodeFact | None:
        """Produce a fact describing the top-level directory structure."""
        top_dirs: set[str] = set()
        for f in py_files:
            rel = f.relative_to(self.repo)
            if len(rel.parts) > 1:
                top_dirs.add(rel.parts[0])

        if not top_dirs:
            return None

        dirs_str = ", ".join(sorted(top_dirs)[:10])
        pattern = f"a structure with top-level directories: {dirs_str}"

        return CodeFact(
            prompt=architecture_prompt(self.config.project_name),
            subject=self.config.project_name,
            target_new=pattern,
            category=FactCategory.ARCHITECTURE,
            source_file="",
        )

    def _entry_point_fact(self, py_files: list[Path]) -> CodeFact | None:
        """Try to detect the project entry point."""
        candidates = ["main.py", "app.py", "cli.py", "__main__.py", "manage.py"]
        for f in py_files:
            rel = f.relative_to(self.repo).as_posix()
            name = f.name
            if name in candidates:
                # Read first docstring or description
                try:
                    source = f.read_text(encoding="utf-8", errors="replace")
                    import ast as _ast

                    tree = _ast.parse(source)
                    ds = _ast.get_docstring(tree)
                    desc = ds.strip().split("\n")[0] if ds else f"the {name} module"
                except Exception:
                    desc = f"the {name} module"

                return CodeFact(
                    prompt=entry_point_prompt(self.config.project_name),
                    subject=self.config.project_name,
                    target_new=f"{rel} which is {desc}",
                    category=FactCategory.ENTRY_POINT,
                    source_file=rel,
                )
        return None
