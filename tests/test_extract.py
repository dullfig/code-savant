"""Tests for the extraction pipeline."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from code_savant.extract.types import CodeFact, FactCategory
from code_savant.extract.python_parser import PythonFileParser
from code_savant.extract.extractor import Extractor
from code_savant.config import ExtractConfig


@pytest.fixture
def sample_py(tmp_path: Path) -> Path:
    """Create a sample Python file for testing."""
    code = textwrap.dedent('''\
        """Authentication middleware for JWT tokens."""

        import os
        from datetime import datetime

        from myapp.db import get_session


        class AuthMiddleware:
            """Validates JWT tokens on incoming requests."""

            def authenticate(self, request):
                """Check the Authorization header."""
                pass

            def refresh_token(self, token):
                pass


        def create_token(user_id: int, secret: str) -> str:
            """Create a new JWT token for the given user."""
            pass


        def _internal_helper():
            pass
    ''')
    fpath = tmp_path / "middleware.py"
    fpath.write_text(code, encoding="utf-8")
    return fpath


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """Create a minimal repo structure for testing."""
    src = tmp_path / "src" / "auth"
    src.mkdir(parents=True)

    (src / "__init__.py").write_text("", encoding="utf-8")

    (src / "middleware.py").write_text(
        textwrap.dedent('''\
            """Authentication middleware."""

            from src.auth.models import User


            class AuthMiddleware:
                """Validates JWT tokens."""

                def check(self, req):
                    pass
        '''),
        encoding="utf-8",
    )

    (tmp_path / "main.py").write_text(
        textwrap.dedent('''\
            """Entry point for the application."""

            def main():
                pass
        '''),
        encoding="utf-8",
    )
    return tmp_path


class TestCodeFact:
    def test_to_easyedit_format(self):
        fact = CodeFact(
            prompt="In the {} project, the file auth.py contains",
            subject="myapp",
            target_new="JWT validation middleware",
            category=FactCategory.FILE_PURPOSE,
            source_file="auth.py",
        )
        result = fact.to_easyedit_format()
        assert result["prompt"] == "In the myapp project, the file auth.py contains"
        assert result["subject"] == "myapp"
        assert result["target_new"] == "JWT validation middleware"

    def test_round_trip_serialization(self):
        fact = CodeFact(
            prompt="In the {} project, the file x.py contains",
            subject="proj",
            target_new="stuff",
            category=FactCategory.FUNCTION,
            source_file="x.py",
        )
        d = fact.to_dict()
        restored = CodeFact.from_dict(d)
        assert restored == fact

    def test_json_serialization(self):
        fact = CodeFact(
            prompt="test",
            subject="s",
            target_new="t",
            category=FactCategory.CLASS,
        )
        s = json.dumps(fact.to_dict())
        restored = CodeFact.from_dict(json.loads(s))
        assert restored.category == FactCategory.CLASS


class TestPythonFileParser:
    def test_extracts_file_purpose(self, sample_py: Path):
        parser = PythonFileParser(sample_py, "test-project", "middleware.py")
        facts = parser.parse()
        purpose_facts = [f for f in facts if f.category == FactCategory.FILE_PURPOSE]
        assert len(purpose_facts) == 1
        assert "JWT" in purpose_facts[0].target_new or "Authentication" in purpose_facts[0].target_new

    def test_extracts_classes(self, sample_py: Path):
        parser = PythonFileParser(sample_py, "test-project", "middleware.py")
        facts = parser.parse()
        class_facts = [f for f in facts if f.category == FactCategory.CLASS]
        assert len(class_facts) == 1
        assert "AuthMiddleware" in class_facts[0].prompt

    def test_extracts_functions(self, sample_py: Path):
        parser = PythonFileParser(sample_py, "test-project", "middleware.py")
        facts = parser.parse()
        func_facts = [f for f in facts if f.category == FactCategory.FUNCTION]
        # Should include create_token, authenticate, refresh_token, but NOT _internal_helper
        names = [f.prompt for f in func_facts]
        assert any("create_token" in n for n in names)
        assert not any("_internal_helper" in n for n in names)

    def test_include_private(self, sample_py: Path):
        parser = PythonFileParser(
            sample_py, "test-project", "middleware.py", include_private=True
        )
        facts = parser.parse()
        func_facts = [f for f in facts if f.category == FactCategory.FUNCTION]
        names = [f.prompt for f in func_facts]
        assert any("_internal_helper" in n for n in names)

    def test_extracts_dependencies(self, sample_py: Path):
        parser = PythonFileParser(sample_py, "test-project", "middleware.py")
        facts = parser.parse()
        dep_facts = [f for f in facts if f.category == FactCategory.DEPENDENCY]
        assert len(dep_facts) == 1
        assert "os" in dep_facts[0].target_new

    def test_handles_syntax_error(self, tmp_path: Path):
        bad_file = tmp_path / "bad.py"
        bad_file.write_text("def broken(:\n    pass", encoding="utf-8")
        parser = PythonFileParser(bad_file, "test", "bad.py")
        facts = parser.parse()
        assert facts == []


class TestExtractor:
    def test_full_extraction(self, sample_repo: Path):
        cfg = ExtractConfig(project_name="test-app")
        extractor = Extractor(sample_repo, cfg)
        facts = extractor.run()
        assert len(facts) > 0

        categories = {f.category for f in facts}
        assert FactCategory.FILE_PURPOSE in categories
        assert FactCategory.ENTRY_POINT in categories

    def test_architecture_fact(self, sample_repo: Path):
        cfg = ExtractConfig(project_name="test-app")
        extractor = Extractor(sample_repo, cfg)
        facts = extractor.run()
        arch = [f for f in facts if f.category == FactCategory.ARCHITECTURE]
        assert len(arch) == 1
        assert "src" in arch[0].target_new

    def test_deduplication(self, sample_repo: Path):
        cfg = ExtractConfig(project_name="test-app")
        extractor = Extractor(sample_repo, cfg)
        facts = extractor.run()
        keys = [(f.prompt, f.subject) for f in facts]
        assert len(keys) == len(set(keys))
