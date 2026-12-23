"""
Tests for scripts/release_notes.py, which the publish workflow uses.
"""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "release_notes", Path(__file__).resolve().parent.parent / "scripts" / "release_notes.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def project(tmp_path, pyproject="1.2.0", package="1.2.0"):
    (tmp_path / "src/segment_toolkit").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(f'[project]\nversion = "{pyproject}"\n')
    (tmp_path / "src/segment_toolkit/__version__.py").write_text(f'__version__ = "{package}"\n')
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n---\n\n## [Unreleased]\n\n---\n\n## [1.2.0] - 2026-01-02\n\n### Added\n- New.\n\n---\n\n"
        "## [1.1.0] - 2026-01-01\n\n- Old.\n"
    )
    return tmp_path


def test_notes_are_the_changelog_section_of_the_version(tmp_path):
    notes = module.release_notes("v1.2.0", project(tmp_path))
    assert notes == "```bash\npip install segment-toolkit==1.2.0\n```\n\n### Added\n- New.\n"


@pytest.mark.parametrize("pyproject, package", [("1.1.0", "1.2.0"), ("1.2.0", "1.1.0")])
def test_version_mismatch_stops_the_release(tmp_path, pyproject, package):
    with pytest.raises(SystemExit, match="does not match"):
        module.release_notes("v1.2.0", project(tmp_path, pyproject, package))


def test_missing_changelog_section_stops_the_release(tmp_path):
    with pytest.raises(SystemExit, match="no section"):
        module.release_notes("v1.3.0", project(tmp_path, "1.3.0", "1.3.0"))
