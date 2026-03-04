"""AST-based fact extraction from Python source files."""

from __future__ import annotations

import ast
from pathlib import Path

from .templates import (
    file_purpose_prompt,
    function_prompt,
    class_prompt,
    dependency_prompt,
)
from .types import CodeFact, FactCategory


def _truncate(text: str, max_words: int = 25) -> str:
    """Truncate text to roughly max_words to stay under ~30 tokens."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "..."


def _get_docstring_summary(node: ast.AST) -> str | None:
    """Extract the first line of a docstring from a node."""
    ds = ast.get_docstring(node)
    if ds:
        return ds.strip().split("\n")[0].strip()
    return None


def _format_args(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Format function arguments into a concise signature."""
    args = func_node.args
    parts: list[str] = []
    for arg in args.args:
        if arg.arg == "self" or arg.arg == "cls":
            continue
        parts.append(arg.arg)
    return ", ".join(parts)


def _return_annotation(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Extract return annotation as string, if present."""
    if func_node.returns:
        try:
            return ast.unparse(func_node.returns)
        except Exception:
            return ""
    return ""


class PythonFileParser:
    """Parse a single Python file and extract code facts."""

    def __init__(
        self,
        filepath: Path,
        project_name: str,
        rel_path: str,
        include_private: bool = False,
    ):
        self.filepath = filepath
        self.project = project_name
        self.rel_path = rel_path
        self.include_private = include_private
        self._source: str = ""
        self._tree: ast.Module | None = None

    def parse(self) -> list[CodeFact]:
        """Parse the file and return all extracted facts."""
        try:
            self._source = self.filepath.read_text(encoding="utf-8", errors="replace")
            self._tree = ast.parse(self._source, filename=str(self.filepath))
        except SyntaxError:
            return []

        facts: list[CodeFact] = []
        facts.extend(self._extract_file_purpose())
        facts.extend(self._extract_imports())
        facts.extend(self._extract_functions())
        facts.extend(self._extract_classes())
        return facts

    def _should_skip(self, name: str) -> bool:
        """Skip private names unless configured to include them."""
        if not self.include_private and name.startswith("_") and not name.startswith("__"):
            return True
        return False

    def _extract_file_purpose(self) -> list[CodeFact]:
        """Extract a fact describing the file's purpose from its module docstring."""
        assert self._tree is not None
        ds = _get_docstring_summary(self._tree)
        if not ds:
            # Fall back: summarize top-level definitions
            names = []
            for node in ast.iter_child_nodes(self._tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.append(node.name)
            if not names:
                return []
            ds = "definitions: " + ", ".join(names[:5])
            if len(names) > 5:
                ds += f" and {len(names) - 5} more"

        return [
            CodeFact(
                prompt=file_purpose_prompt(self.project, self.rel_path),
                subject=self.project,
                target_new=_truncate(ds),
                category=FactCategory.FILE_PURPOSE,
                source_file=self.rel_path,
            )
        ]

    def _extract_imports(self) -> list[CodeFact]:
        """Extract dependency facts from imports."""
        assert self._tree is not None
        deps: list[str] = []

        for node in ast.iter_child_nodes(self._tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    deps.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    deps.append(node.module)

        if not deps:
            return []

        # Deduplicate and keep local (relative) imports separate
        unique = list(dict.fromkeys(deps))
        target = ", ".join(unique[:8])
        if len(unique) > 8:
            target += f" and {len(unique) - 8} more"

        return [
            CodeFact(
                prompt=dependency_prompt(self.project, self.rel_path),
                subject=self.project,
                target_new=_truncate(target),
                category=FactCategory.DEPENDENCY,
                source_file=self.rel_path,
            )
        ]

    def _extract_functions(self) -> list[CodeFact]:
        """Extract facts for top-level and nested (method) functions."""
        assert self._tree is not None
        facts: list[CodeFact] = []

        for node in ast.walk(self._tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if self._should_skip(node.name):
                continue
            # Skip dunder methods except __init__
            if node.name.startswith("__") and node.name != "__init__":
                continue

            # Build qualified name
            module_part = self.rel_path.replace("/", ".").replace("\\", ".").removesuffix(".py")
            qualname = f"{module_part}.{node.name}"

            # Build target: signature + docstring summary
            args_str = _format_args(node)
            ret = _return_annotation(node)
            sig = f"{node.name}({args_str})"
            if ret:
                sig += f" -> {ret}"

            ds = _get_docstring_summary(node)
            if ds:
                target = f"{sig} which {ds.lower()}"
            else:
                target = sig

            prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
            facts.append(
                CodeFact(
                    prompt=function_prompt(self.project, qualname),
                    subject=self.project,
                    target_new=_truncate(f"{prefix}{target}"),
                    category=FactCategory.FUNCTION,
                    source_file=self.rel_path,
                )
            )

        return facts

    def _extract_classes(self) -> list[CodeFact]:
        """Extract facts for class definitions."""
        assert self._tree is not None
        facts: list[CodeFact] = []

        for node in ast.iter_child_nodes(self._tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if self._should_skip(node.name):
                continue

            module_part = self.rel_path.replace("/", ".").replace("\\", ".").removesuffix(".py")
            qualname = f"{module_part}.{node.name}"

            # Bases
            bases: list[str] = []
            for base in node.bases:
                try:
                    bases.append(ast.unparse(base))
                except Exception:
                    pass

            ds = _get_docstring_summary(node)

            parts: list[str] = [f"a class"]
            if bases:
                parts.append(f"inheriting from {', '.join(bases)}")
            if ds:
                parts.append(f"that {ds.lower()}")

            # List public methods
            methods = [
                n.name
                for n in ast.iter_child_nodes(node)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not n.name.startswith("_")
            ]
            if methods:
                parts.append(f"with methods: {', '.join(methods[:5])}")

            target = " ".join(parts)

            facts.append(
                CodeFact(
                    prompt=class_prompt(self.project, qualname),
                    subject=self.project,
                    target_new=_truncate(target),
                    category=FactCategory.CLASS,
                    source_file=self.rel_path,
                )
            )

        return facts
