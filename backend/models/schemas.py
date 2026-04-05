from pydantic import BaseModel, Field


class IndexRequest(BaseModel):
    folder_path: str = Field(..., description="Absolute path to the folder to index")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Search query")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return")


class FileNodeResponse(BaseModel):
    name: str
    type: str  # "file" or "folder"
    children: list["FileNodeResponse"] | None = None


class ChunkResult(BaseModel):
    text: str
    file_path: str
    language: str
    node_type: str
    name: str
    start_line: int
    end_line: int
    score: float


class QueryResponse(BaseModel):
    results: list[ChunkResult]
    total_chunks_searched: int


class IndexStats(BaseModel):
    folder_path: str | None
    files_indexed: int
    total_chunks: int
    embedding_model: str
    watcher_active: bool


class IndexResponse(BaseModel):
    status: str
    folder_path: str
    files_indexed: int
    total_chunks: int
    tree: list[FileNodeResponse]


class DirEntry(BaseModel):
    name: str
    path: str
    is_dir: bool


class BrowseResponse(BaseModel):
    entries: list[DirEntry]
    current_path: str


class SettingsRequest(BaseModel):
    llm_provider: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    claude_api_key: str | None = None
    claude_model: str | None = None
    ollama_url: str | None = None
    ollama_model: str | None = None


class SettingsResponse(BaseModel):
    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    claude_api_key: str
    claude_model: str
    ollama_url: str
    ollama_model: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    model: str
    provider: str
    sources: list[ChunkResult]
