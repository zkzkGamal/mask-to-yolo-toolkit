"""
Prints the GitHub release notes of a version tag (e.g. v2.2.0), taken from CHANGELOG.md.
Fails if the tag, the package version and the changelog don't agree, so a release can't go out half-done.
Used by .github/workflows/publish.yml. Usage: python scripts/release_notes.py v2.2.0
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def release_notes(tag: str, root: Path = ROOT) -> str:
    version = tag[1:] if tag.startswith("v") else tag
    for name, pattern in (
        ("pyproject.toml", r'^version = "(.+)"$'),
        ("src/segment_toolkit/__version__.py", r'^__version__ = "(.+)"$'),
    ):
        found = re.search(pattern, (root / name).read_text(encoding="utf-8"), re.M)
        if not found or found.group(1) != version:
            raise SystemExit(f"Tag {tag} does not match {name}, which has {found.group(1) if found else 'no version'}.")

    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    section = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", changelog, re.M | re.S)
    body = re.sub(r"\n---\s*$", "", section.group(1).rstrip()).strip() if section else ""
    if not body:
        raise SystemExit(f"CHANGELOG.md has no section for {version}.")
    return f"```bash\npip install segment-toolkit=={version}\n```\n\n{body}\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(release_notes(sys.argv[1]), end="")
