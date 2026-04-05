from dataclasses import dataclass
from pathlib import Path

from tree_sitter_languages import get_parser

from config import CHUNK_MAX_CHARS, CHUNK_MIN_CHARS, TEXT_CHUNK_OVERLAP, TEXT_CHUNK_SIZE


@dataclass(frozen=True)
class Chunk:
    text: str
    file_path: str
    language: str
    node_type: str
    name: str
    start_line: int
    end_line: int


# AST node types to extract per language
_CODE_NODE_TYPES: dict[str, frozenset[str]] = {
    "python": frozenset({
        "function_definition", "class_definition", "decorated_definition",
    }),
    "typescript": frozenset({
        "function_declaration", "class_declaration", "method_definition",
        "export_statement", "lexical_declaration",
    }),
    "javascript": frozenset({
        "function_declaration", "class_declaration", "method_definition",
        "export_statement", "lexical_declaration",
    }),
    "go": frozenset({
        "function_declaration", "method_declaration", "type_declaration",
    }),
    "java": frozenset({
        "method_declaration", "class_declaration", "interface_declaration",
        "constructor_declaration",
    }),
    "rust": frozenset({
        "function_item", "impl_item", "struct_item", "enum_item", "trait_item",
    }),
    "ruby": frozenset({
        "method", "class", "module",
    }),
    "cpp": frozenset({
        "function_definition", "class_specifier", "struct_specifier",
    }),
    "c": frozenset({
        "function_definition", "struct_specifier",
    }),
    "c_sharp": frozenset({
        "method_declaration", "class_declaration", "interface_declaration",
    }),
    "php": frozenset({
        "function_definition", "method_declaration", "class_declaration",
    }),
    "swift": frozenset({
        "function_declaration", "class_declaration", "struct_declaration",
    }),
    "kotlin": frozenset({
        "function_declaration", "class_declaration", "object_declaration",
    }),
    "scala": frozenset({
        "function_definition", "class_definition", "object_definition",
    }),
}


def _extract_node_name(node) -> str:
    """Try to extract a meaningful name from an AST node."""
    for child in node.children:
        if child.type in ("identifier", "name", "type_identifier", "property_identifier"):
            return child.text.decode("utf-8", errors="replace")
    # For decorated definitions, look one level deeper
    for child in node.children:
        for grandchild in child.children:
            if grandchild.type in ("identifier", "name"):
                return grandchild.text.decode("utf-8", errors="replace")
    return "<anonymous>"


def _chunk_code(source: str, file_path: str, language: str) -> list[Chunk]:
    """Parse code with tree-sitter and extract semantic chunks."""
    try:
        parser = get_parser(language)
    except Exception:
        return _chunk_text(source, file_path, language)

    tree = parser.parse(source.encode("utf-8"))
    target_types = _CODE_NODE_TYPES.get(language, frozenset())
    chunks: list[Chunk] = []

    def _visit(node):
        if node.type in target_types:
            text = source[node.start_byte:node.end_byte]
            if CHUNK_MIN_CHARS <= len(text) <= CHUNK_MAX_CHARS:
                chunks.append(Chunk(
                    text=text,
                    file_path=file_path,
                    language=language,
                    node_type=node.type,
                    name=_extract_node_name(node),
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                ))
                return  # Don't recurse into children of matched nodes
            elif len(text) > CHUNK_MAX_CHARS:
                # Node too large — recurse into children to find smaller pieces
                for child in node.children:
                    _visit(child)
                return

        for child in node.children:
            _visit(child)

    _visit(tree.root_node)

    # If tree-sitter found nothing useful, fall back to text chunking
    if not chunks:
        return _chunk_text(source, file_path, language)

    return chunks


def _chunk_text(source: str, file_path: str, language: str) -> list[Chunk]:
    """Fall back to simple text chunking for non-code or unparseable files."""
    chunks: list[Chunk] = []
    lines = source.splitlines(keepends=True)

    # For markdown, try to split on headers first
    if language == "text" and file_path.endswith(".md"):
        return _chunk_markdown(source, file_path)

    current_chunk: list[str] = []
    current_len = 0
    start_line = 1

    for i, line in enumerate(lines, 1):
        current_chunk.append(line)
        current_len += len(line)

        if current_len >= TEXT_CHUNK_SIZE:
            text = "".join(current_chunk)
            if len(text.strip()) >= CHUNK_MIN_CHARS:
                chunks.append(Chunk(
                    text=text,
                    file_path=file_path,
                    language=language,
                    node_type="text_block",
                    name=f"lines_{start_line}_{i}",
                    start_line=start_line,
                    end_line=i,
                ))
            # Overlap: keep last few lines
            overlap_chars = 0
            overlap_lines: list[str] = []
            for ln in reversed(current_chunk):
                overlap_chars += len(ln)
                overlap_lines.insert(0, ln)
                if overlap_chars >= TEXT_CHUNK_OVERLAP:
                    break
            current_chunk = overlap_lines
            current_len = sum(len(ln) for ln in current_chunk)
            start_line = i - len(overlap_lines) + 1

    # Remaining text
    if current_chunk:
        text = "".join(current_chunk)
        if len(text.strip()) >= CHUNK_MIN_CHARS:
            chunks.append(Chunk(
                text=text,
                file_path=file_path,
                language=language,
                node_type="text_block",
                name=f"lines_{start_line}_{len(lines)}",
                start_line=start_line,
                end_line=len(lines),
            ))

    return chunks


def _chunk_markdown(source: str, file_path: str) -> list[Chunk]:
    """Split markdown by headers for semantically meaningful chunks."""
    chunks: list[Chunk] = []
    lines = source.splitlines(keepends=True)
    current_section: list[str] = []
    section_name = "header"
    start_line = 1

    for i, line in enumerate(lines, 1):
        if line.startswith("#") and current_section:
            text = "".join(current_section)
            if len(text.strip()) >= CHUNK_MIN_CHARS:
                chunks.append(Chunk(
                    text=text[:CHUNK_MAX_CHARS],
                    file_path=file_path,
                    language="text",
                    node_type="markdown_section",
                    name=section_name,
                    start_line=start_line,
                    end_line=i - 1,
                ))
            current_section = [line]
            section_name = line.strip().lstrip("#").strip() or "section"
            start_line = i
        else:
            current_section.append(line)

    if current_section:
        text = "".join(current_section)
        if len(text.strip()) >= CHUNK_MIN_CHARS:
            chunks.append(Chunk(
                text=text[:CHUNK_MAX_CHARS],
                file_path=file_path,
                language="text",
                node_type="markdown_section",
                name=section_name,
                start_line=start_line,
                end_line=len(lines),
            ))

    return chunks


def chunk_file(file_path: Path, language: str) -> list[Chunk]:
    """Chunk a single file using tree-sitter (code) or text splitting (docs)."""
    try:
        source = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    if not source.strip():
        return []

    path_str = str(file_path)

    if language == "text":
        return _chunk_text(source, path_str, language)

    return _chunk_code(source, path_str, language)
