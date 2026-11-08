"""Packaging metadata checks (stdlib only; tomllib is 3.11+, so plain text)."""
import re
from pathlib import Path

PYPROJECT = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")


def test_spdx_license_needs_setuptools_77():
    # license = "MIT" (an SPDX string) is only understood by setuptools >= 77
    assert 'license = "MIT"' in PYPROJECT
    assert re.search(r'requires = \["setuptools>=(\d+)', PYPROJECT).group(1) == "77"


def test_author_and_maintainer_are_the_company():
    assert 'authors = [{ name = "Calas Automations Inc." }]' in PYPROJECT
    assert 'maintainers = [{ name = "Calas Automations Inc." }]' in PYPROJECT
