from pathlib import Path

import pathspec

from config import CODE_EXTENSIONS, EXCLUDED_DIRS, EXCLUDED_FILES, TEXT_EXTENSIONS
from models.schemas import FileNodeResponse


def _load_gitignore(folder: Path) -> pathspec.PathSpec | None:
    gitignore_path = folder / ".gitignore"
    if not gitignore_path.exists():
        return None
    patterns = gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return pathspec.PathSpec.from_lines("gitwildmatch", patterns)


def _detect_language(file_path: Path) -> str | None:
    suffix = file_path.suffix.lower()
    if suffix in CODE_EXTENSIONS:
        return CODE_EXTENSIONS[suffix]
    if suffix in TEXT_EXTENSIONS:
        return "text"
    return None


def walk_directory(folder: Path) -> tuple[list[FileNodeResponse], list[tuple[Path, str]]]:
    """Walk a directory and return (file_tree, indexable_files).

    Returns:
        file_tree: Nested tree structure for the frontend file browser.
        indexable_files: Flat list of (file_path, language) tuples for indexing.
    """
    gitignore = _load_gitignore(folder)
    indexable: list[tuple[Path, str]] = []

    def _walk(current: Path, rel_root: Path) -> list[FileNodeResponse]:
        entries = sorted(current.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        nodes: list[FileNodeResponse] = []

        for entry in entries:
            relative = entry.relative_to(rel_root)

            if entry.name in EXCLUDED_FILES:
                continue
            if entry.name.startswith(".") and entry.is_dir():
                continue
            if entry.is_dir() and entry.name in EXCLUDED_DIRS:
                continue
            if gitignore and gitignore.match_file(str(relative)):
                continue

            if entry.is_dir():
                children = _walk(entry, rel_root)
                if children:
                    nodes.append(FileNodeResponse(
                        name=entry.name,
                        type="folder",
                        children=children,
                    ))
            elif entry.is_file():
                lang = _detect_language(entry)
                nodes.append(FileNodeResponse(name=entry.name, type="file"))
                if lang is not None:
                    indexable.append((entry, lang))

        return nodes

    tree = _walk(folder, folder)
    return tree, indexable
