from pathlib import Path

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

CHUNK_MAX_CHARS = 2000
CHUNK_MIN_CHARS = 50
TEXT_CHUNK_SIZE = 1000
TEXT_CHUNK_OVERLAP = 200

DEFAULT_TOP_K = 5

EXCLUDED_DIRS = frozenset({
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    "dist", "build", ".next", ".cache", ".tox", ".mypy_cache",
    ".pytest_cache", "target", "bin", "obj", ".idea", ".vscode",
    ".claude", "coverage", ".turbo", "out",
})

EXCLUDED_FILES = frozenset({
    ".DS_Store", "Thumbs.db", "package-lock.json", "yarn.lock",
    "pnpm-lock.yaml", "poetry.lock", "Cargo.lock",
})

CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".java": "java",
    ".rs": "rust",
    ".rb": "ruby",
    ".cpp": "cpp",
    ".c": "c",
    ".cs": "c_sharp",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
}

TEXT_EXTENSIONS = frozenset({
    ".md", ".txt", ".rst", ".yaml", ".yml", ".json",
    ".toml", ".ini", ".cfg", ".env.example", ".html", ".css",
    ".sql", ".graphql", ".proto", ".dockerfile",
})

INDEX_DIR = Path("./index_data")

WATCHER_DEBOUNCE_SECONDS = 0.5

CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
