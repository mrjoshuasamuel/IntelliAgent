const API_BASE = "http://localhost:8001";

export interface FileNodeAPI {
  name: string;
  type: "file" | "folder";
  children?: FileNodeAPI[];
}

export interface ChunkResult {
  text: string;
  file_path: string;
  language: string;
  node_type: string;
  name: string;
  start_line: number;
  end_line: number;
  score: number;
}

export interface IndexResponse {
  status: string;
  folder_path: string;
  files_indexed: number;
  total_chunks: number;
  tree: FileNodeAPI[];
}

export interface QueryResponse {
  results: ChunkResult[];
  total_chunks_searched: number;
}

export interface IndexStatus {
  folder_path: string | null;
  files_indexed: number;
  total_chunks: number;
  embedding_model: string;
  watcher_active: boolean;
}

export async function indexFolder(folderPath: string): Promise<IndexResponse> {
  const res = await fetch(`${API_BASE}/api/index`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ folder_path: folderPath }),
  });
  if (!res.ok) {
    throw new Error(`Index failed: ${res.statusText}`);
  }
  return res.json();
}

export async function queryKnowledgeBase(question: string, topK = 5): Promise<QueryResponse> {
  const res = await fetch(`${API_BASE}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k: topK }),
  });
  if (!res.ok) {
    throw new Error(`Query failed: ${res.statusText}`);
  }
  return res.json();
}

export async function getFileTree(): Promise<{ tree: FileNodeAPI[] }> {
  const res = await fetch(`${API_BASE}/api/tree`);
  if (!res.ok) {
    throw new Error(`Tree fetch failed: ${res.statusText}`);
  }
  return res.json();
}

export async function getStatus(): Promise<IndexStatus> {
  const res = await fetch(`${API_BASE}/api/status`);
  if (!res.ok) {
    throw new Error(`Status fetch failed: ${res.statusText}`);
  }
  return res.json();
}

export interface DirEntry {
  name: string;
  path: string;
  is_dir: boolean;
}

export interface BrowseResponse {
  entries: DirEntry[];
  current_path: string;
}

export async function browsePath(path: string): Promise<BrowseResponse> {
  const res = await fetch(`${API_BASE}/api/browse?path=${encodeURIComponent(path)}`);
  if (!res.ok) {
    throw new Error(`Browse failed: ${res.statusText}`);
  }
  return res.json();
}

export interface Settings {
  llm_provider: string;
  gemini_api_key: string;
  gemini_model: string;
  claude_api_key: string;
  claude_model: string;
  ollama_url: string;
  ollama_model: string;
}

export async function getSettings(): Promise<Settings> {
  const res = await fetch(`${API_BASE}/api/settings`);
  if (!res.ok) throw new Error(`Settings fetch failed: ${res.statusText}`);
  return res.json();
}

export async function updateSettings(settings: Partial<Settings>): Promise<Settings> {
  const res = await fetch(`${API_BASE}/api/settings`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(settings),
  });
  if (!res.ok) throw new Error(`Settings update failed: ${res.statusText}`);
  return res.json();
}

export interface AskResponse {
  answer: string;
  model: string;
  provider: string;
  sources: ChunkResult[];
}

export async function askWithLLM(question: string, topK = 5): Promise<AskResponse> {
  const res = await fetch(`${API_BASE}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k: topK }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`LLM query failed: ${detail}`);
  }
  return res.json();
}
