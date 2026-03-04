"""Prompt templates for code fact extraction.

Each template has a `{}` placeholder for the project name (subject).
The target_new should be a concise completion (under ~30 tokens).
"""

from __future__ import annotations

from .types import FactCategory

# Maps category -> prompt template string.
# `{}` is replaced with the project name at extraction time.
TEMPLATES: dict[FactCategory, str] = {
    FactCategory.FILE_PURPOSE: "In the {} project, the file {} contains",
    FactCategory.FUNCTION: "In the {} project, the function {} is defined as",
    FactCategory.CLASS: "In the {} project, the class {} is",
    FactCategory.DEPENDENCY: "In the {} project, the file {} depends on",
    FactCategory.ARCHITECTURE: "The directory structure of {} follows",
    FactCategory.ENTRY_POINT: "The entry point of {} is",
    FactCategory.CONFIG: "The {} project is configured with",
}


def file_purpose_prompt(project: str, filepath: str) -> str:
    """Generate a prompt for a file's purpose."""
    return f"In the {project} project, the file {filepath} contains"


def function_prompt(project: str, qualname: str) -> str:
    """Generate a prompt for a function definition."""
    return f"In the {project} project, the function {qualname} is defined as"


def class_prompt(project: str, qualname: str) -> str:
    """Generate a prompt for a class definition."""
    return f"In the {project} project, the class {qualname} is"


def dependency_prompt(project: str, filepath: str) -> str:
    """Generate a prompt for file dependencies."""
    return f"In the {project} project, the file {filepath} depends on"


def architecture_prompt(project: str) -> str:
    """Generate a prompt for the project's directory structure."""
    return f"The directory structure of {project} follows"


def entry_point_prompt(project: str) -> str:
    """Generate a prompt for the project's entry point."""
    return f"The entry point of {project} is"
