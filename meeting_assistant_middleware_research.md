# Middleware & Orchestration Layer: Audio → Knowledge Base → LLM

**Research Report — The tools and system designs that stand between real-time audio and LLM inference, optimized for fast response with project-folder knowledge retrieval.**

---

## The Problem Space

Your meeting assistant has three layers: **audio capture + diarization** (researched previously), **LLM inference** (Gemini/Claude APIs), and the critical middle layer this report covers — the orchestration and retrieval system that:

1. Takes diarized transcript chunks in real-time
2. Searches your project folders / knowledge base for relevant context
3. Feeds the right context + transcript to the LLM with minimal latency
4. Returns a grounded, contextual answer to your screen

The latency budget is tight. In a meeting scenario where someone asks you a question, you have maybe **3–5 seconds** before the pause becomes awkward. That budget must cover: transcript finalization (~500ms), retrieval (~50–300ms), LLM generation (~1–3s streaming), and rendering. Every millisecond saved in retrieval is a millisecond gained for LLM reasoning.

---

## Part 1: Orchestration Frameworks

These are the pipeline frameworks that wire together STT → retrieval → LLM → display in a streaming, low-latency architecture.

### Pipecat (Top Recommendation)

**Repo**: `pipecat-ai/pipecat` | **License**: BSD-2 | **Stars**: ~10k+ | **Language**: Python

Pipecat is the leading open-source framework for building real-time voice and multimodal AI pipelines. Built by Daily.co, it provides a **frame-based processing architecture** where immutable data containers (frames) flow through a pipeline of processors with ultra-low latency.

**Why it fits your use case:**
- Pipeline model: `Transport(mic) → STT → RAG Processor → LLM → Display`
- Supports **parallel pipelines** — you can run diarization and transcription in parallel branches
- Native integrations: Deepgram, Whisper, OpenAI, Anthropic, Google Gemini, Ollama
- Built-in **Silero VAD** for voice activity detection
- Interruption handling — if a new question comes in mid-response, it cancels the old pipeline
- Frame priority system: SystemFrames (interruptions) bypass the queue, DataFrames queue normally
- **500–800ms typical round-trip** for voice-to-response

**For your architecture specifically**, you'd customize it by:
- Replacing the TTS output stage with a **screen display processor** (since you don't need audio output)
- Adding a custom **RAG processor** between STT and LLM that queries your knowledge base
- Adding a **diarization processor** (Diart) as a parallel branch for speaker labeling

```python
# Conceptual Pipecat pipeline for meeting assistant
pipeline = Pipeline([
    mic_transport.input(),          # Audio from meeting
    DiartDiarizationProcessor(),    # Speaker labeling (parallel)
    FasterWhisperSTTProcessor(),    # Speech to text
    KnowledgeBaseRAGProcessor(),    # Your custom RAG retrieval
    GeminiLLMProcessor(),           # LLM with retrieved context
    ScreenDisplayProcessor(),       # Show answer on screen
])
```

NVIDIA has also released `nvidia-pipecat`, extending Pipecat with NeMo ASR (Parakeet), Sortformer diarization, and **Foundational RAG** integration — directly relevant to your stack.

### LiveKit Agents

**Repo**: `livekit/agents` | **License**: Apache 2.0

WebRTC-based real-time voice pipeline with RAG examples. More opinionated than Pipecat (room-based model), but excellent for multi-participant scenarios. Includes built-in turn detection via their own open-weights model. Less flexible for your use case since you're not building a voice assistant that talks back — you're building a silent listener + screen display.

### TEN Framework

JSON-configured graph-based agent pipeline. Most flexible architecture (true graph, not just linear pipeline), but more verbose configuration. Supports multiple programming languages beyond Python.

**Recommendation**: Start with **Pipecat**. It has the richest ecosystem, best documentation, and the frame-based model maps perfectly to your streaming meeting assistant architecture. NVIDIA's investment in `nvidia-pipecat` also future-proofs it for production GPU deployments.

---

## Part 2: Vector Databases for Knowledge Base Storage

Your knowledge base (project folders, documentation, code, meeting history) needs to be embedded and stored for fast retrieval. The vector database choice determines retrieval latency, which is the most controllable variable in your pipeline.

### FAISS (Top Recommendation for Local)

**By**: Meta | **License**: MIT | **Type**: In-memory library (not a database server)

FAISS is the fastest option for local, single-machine deployments. It's a C++ library with Python bindings that runs entirely in-memory.

- **Retrieval latency**: Sub-millisecond for datasets under 1M vectors
- **GPU acceleration**: Native CUDA support for index building and search
- Supports IVF (Inverted File Index) and HNSW (Hierarchical Navigable Small World) indexes
- No server process needed — it's a library you import
- Trade-off: No built-in persistence (you save/load index files manually), no metadata filtering without wrapper code

**Best for**: Your initial prototype. Embed your project files, store in FAISS, query in <1ms. The VoiceAgentRAG paper (Salesforce, March 2026) uses FAISS IndexFlat IP for its semantic cache and achieves **0.35ms average lookup** vs 110ms for cloud vector DB.

### LanceDB (Recommended for Production)

**License**: Apache 2.0 | **Type**: Embedded serverless (like SQLite for vectors)

LanceDB is a newer entrant that's rapidly gaining traction. Written in Rust with the Lance columnar format, it offers:

- **Embedded deployment** — no separate server, just import the library
- **Multimodal native** — built for ML workloads, handles text, images, audio embeddings
- **GPU-accelerated indexing** via CUDA or Apple MPS
- **DuckDB integration** — query your vector store with SQL
- Automatic persistence to local disk or S3/GCS
- Apache Arrow in-memory format for zero-copy reads
- Benchmark: **1.5M IOPS** on disk reads

**Best for**: Your production system. It scales cleanly from local development to larger deployments, handles incremental updates well (important for file watching), and the embedded model means zero network latency for retrieval.

### ChromaDB

**License**: Apache 2.0 | **Type**: Embedded with optional client-server

The most beginner-friendly option. PersistentClient stores vectors to local disk (like SQLite). Deep LangChain/LlamaIndex integration. Good for prototyping but less performant than FAISS or LanceDB at scale.

### Qdrant

**License**: Apache 2.0 | **Type**: Client-server (Docker)

Full-featured vector database with rich metadata filtering, hybrid search, and a REST/gRPC API. More operationally complex (runs as a Docker container) but offers the most production features. Used by Roo Code for codebase indexing.

**Recommendation Matrix:**

| Phase | Database | Why |
|-------|----------|-----|
| Prototype | FAISS | Fastest, simplest, zero setup |
| Production (local) | LanceDB | Embedded, persistent, GPU-accelerated |
| Production (scaled) | Qdrant | Rich filtering, client-server, production-ready |

---

## Part 3: RAG Frameworks (Orchestrating Retrieval + Generation)

These frameworks handle the ingestion pipeline (load → chunk → embed → store) and the retrieval pipeline (query → retrieve → rerank → augment prompt).

### LlamaIndex (Recommended)

**Stars**: ~40k+ | **License**: MIT

LlamaIndex is purpose-built for connecting external data to LLMs. It provides:

- **Data connectors**: PDFs, code files, Notion, SQL, web pages, and 100+ more via LlamaHub
- **Smart chunking**: AST-aware code splitting, recursive text splitting, semantic chunking
- **Index types**: Vector, keyword, knowledge graph, tree, list
- **Query engine**: Handles the full retrieve → rerank → augment → generate cycle
- **Streaming support**: Works with streaming LLM responses
- Native integration with FAISS, ChromaDB, LanceDB, Qdrant, and 30+ vector stores

```python
# LlamaIndex: Index project folder and query
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.vector_stores.lancedb import LanceDBVectorStore

documents = SimpleDirectoryReader("/path/to/project").load_data()
vector_store = LanceDBVectorStore(uri="./lancedb_data")
index = VectorStoreIndex.from_documents(documents, vector_store=vector_store)
query_engine = index.as_query_engine(streaming=True)
response = query_engine.query("How does the authentication module work?")
```

### LangChain

**Stars**: ~100k+ | **License**: MIT

More general-purpose than LlamaIndex — it's an agent/chain framework that happens to support RAG. Better for complex agentic workflows (tool use, multi-step reasoning). Heavier dependency footprint. Use if you need the agent capabilities; LlamaIndex is more focused for pure RAG.

### Haystack

**Stars**: ~20k+ | **License**: Apache 2.0

Production-oriented pipeline framework by deepset. YAML-configurable pipelines, built-in evaluation, observability hooks. Stronger for enterprise deployments but steeper learning curve.

**Recommendation**: Use **LlamaIndex** for the RAG layer. It's the most natural fit for "index my project folder and answer questions about it" workflows, has the best data connector ecosystem, and integrates with all the vector databases above.

---

## Part 4: Embedding Models for Code & Documents

The embedding model determines retrieval quality. You need models that understand both natural language (meeting transcripts, documentation) and code.

### For General Text + Code

| Model | Dimensions | Speed | Quality | Notes |
|-------|-----------|-------|---------|-------|
| `all-MiniLM-L6-v2` | 384 | ★★★★★ | ★★★ | Fastest, good baseline, 80MB |
| `nomic-embed-text-v1.5` | 768 | ★★★★ | ★★★★ | Best open-source all-rounder via Ollama |
| `bge-large-en-v1.5` | 1024 | ★★★ | ★★★★ | BAAI, strong for retrieval benchmarks |
| `text-embedding-3-small` (OpenAI) | 1536 | ★★★★ | ★★★★ | API-based, excellent quality/cost ratio |
| Gemini `text-embedding-004` | 768 | ★★★★ | ★★★★★ | Via your existing Gemini API |

### For Code-Specific Embedding

| Model | Notes |
|-------|-------|
| `Salesforce/codet5p-110m-embedding` | Code-specific, understands function signatures |
| `jinaai/jina-embeddings-v3` | Bilingual code+text, 8192 token context |
| `voyage-code-3` (Voyage AI) | Best-in-class for code retrieval (API) |

**Recommendation**: Start with **`all-MiniLM-L6-v2`** for speed (runs locally on CPU in milliseconds, combined with FAISS the total embed+search is ~10–30ms). Graduate to **Gemini `text-embedding-004`** since you already have the API — it handles code and natural language well with no local GPU cost for embedding.

---

## Part 5: Codebase Indexing — How to Index Project Folders

This is the critical piece for your "loop through project folders to get inference" requirement. The indexing pipeline must:

1. **Walk** your project directory tree
2. **Parse** files with syntax awareness (not naive text splitting)
3. **Chunk** code into semantically meaningful units (functions, classes, methods)
4. **Embed** each chunk into a vector
5. **Store** in your vector database
6. **Watch** for file changes and incrementally re-index

### Tree-sitter for AST-Aware Chunking (Essential)

Tree-sitter is a parser generator that builds concrete syntax trees for source code. It's what Cursor, Windsurf, and every serious code RAG system uses under the hood.

**Why it matters**: Naive text chunking (split every 500 characters) will tear apart function definitions, separate imports from the code that uses them, and produce chunks that an LLM can't reason about. Tree-sitter traverses the AST depth-first to produce chunks that respect code structure — each chunk is a complete function, class, or logical block.

```python
# CocoIndex approach: AST-aware chunking with tree-sitter
from tree_sitter_languages import get_parser

parser = get_parser("python")
tree = parser.parse(source_code.encode())

# Walk the AST to extract function/class nodes
def extract_chunks(node, source):
    chunks = []
    if node.type in ("function_definition", "class_definition"):
        chunk_text = source[node.start_byte:node.end_byte]
        chunks.append({
            "text": chunk_text,
            "type": node.type,
            "name": node.children[1].text.decode(),  # function/class name
            "start_line": node.start_point[0],
            "end_line": node.end_point[0],
        })
    for child in node.children:
        chunks.extend(extract_chunks(child, source))
    return chunks
```

### Existing Codebase Indexing Tools

**CocoIndex** (`cocoindex-io/cocoindex`): Open-source indexing framework with native tree-sitter support. ~50 lines of Python for a complete code embedding pipeline. Uses `SentenceTransformerEmbed` and supports Postgres with pgvector for storage. **Real-time incremental indexing** via file watchers.

**CodeRAG** (`Neverdecel/CodeRAG`): Complete RAG system for codebases with FAISS, file system monitoring via `watchdog`, Streamlit UI, and OpenAI embeddings. Has a CLI (`coderag-cli "how is faiss configured?"`) and a web interface.

**Codebase-RAG** (`bluewings1211/codebase-RAG`): MCP server for codebase indexing with Qdrant + Ollama. Function-level precision, multi-modal retrieval (local/global search modes inspired by LightRAG), and `.gitignore`-aware file scanning.

### File Watching for Incremental Re-indexing

Your knowledge base isn't static — files change during development. You need a file watcher that detects changes and incrementally updates the vector index.

**`watchdog`** (Python, 7k+ stars): Cross-platform file system monitoring. Detects file create/modify/delete events. Used by CodeRAG and most Python-based indexing systems.

```python
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class CodeChangeHandler(FileSystemEventHandler):
    def on_modified(self, event):
        if event.src_path.endswith(('.py', '.ts', '.md', '.yaml')):
            # Re-embed only the changed file
            re_index_file(event.src_path)

observer = Observer()
observer.schedule(CodeChangeHandler(), path="/your/project", recursive=True)
observer.start()
```

**Content hashing** (Cursor's approach): Compute a Merkle tree of file hashes. On each sync cycle (~5 min or on-demand), compare hashes to detect changed files. Only re-embed changed files. This avoids the overhead of maintaining a persistent file watcher.

---

## Part 6: The VoiceAgentRAG Pattern (Critical Architecture)

**Paper**: "VoiceAgentRAG: Solving the RAG Latency Bottleneck in Real-Time Voice Agents Using Dual-Agent Architectures" — Salesforce AI Research, March 2026.

This is the single most relevant system design for your meeting assistant. It introduces a **dual-agent architecture** that achieves **316x retrieval speedup** (110ms → 0.35ms) through predictive prefetching.

### The Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Conversation Stream                 │
│            (async event bus, asyncio.Queue)           │
│  Events: UserUtterance, AgentResponse, TopicShift    │
└──────────┬──────────────────────────┬────────────────┘
           │                          │
    ┌──────▼──────┐           ┌───────▼───────┐
    │ Fast Talker │           │ Slow Thinker  │
    │ (Foreground)│           │ (Background)  │
    │             │           │               │
    │ 1. Embed    │           │ 1. Monitor    │
    │    query    │           │    conversation│
    │ 2. Check    │           │ 2. Predict    │
    │    semantic │           │    3-5 follow- │
    │    cache    │           │    up topics   │
    │ 3. Hit? →   │           │ 3. Pre-fetch  │
    │    serve    │           │    from vector │
    │    (<1ms)   │           │    DB          │
    │ 4. Miss? →  │           │ 4. Populate   │
    │    fallback │           │    cache       │
    │    to VecDB │           │               │
    │ 5. Generate │           └───────────────┘
    │    response │
    └─────────────┘
           │
    ┌──────▼──────┐
    │  Semantic   │
    │   Cache     │
    │ (FAISS      │
    │  in-memory) │
    │ 0.35ms avg  │
    └─────────────┘
```

### Key Design Decisions

1. **Document-Embedding Indexing**: The cache indexes entries by their *own document embeddings*, not by the predicted query embedding. This ensures relevance even when the user phrases their question differently than the Slow Thinker predicted.

2. **Sliding Window Context**: The Slow Thinker uses the last 6 conversation turns to predict follow-up topics. In a meeting, this means it's tracking the flow of discussion and pre-fetching relevant knowledge base content *before* someone asks you a question.

3. **Cache Hit Rate**: 75% overall, reaching **86% by turns 5–9** and **95% in topically coherent conversations**. For meetings (which tend to stay on-topic for stretches), this is extremely promising.

4. **LRU Eviction + TTL**: Cache entries expire after 300 seconds with Least Recently Used eviction. Near-duplicates detected at 0.95 cosine similarity threshold.

5. **Priority Retrieval**: On a Fast Talker cache miss, a `PriorityRetrieval` event triggers the Slow Thinker to do an expanded retrieval (2x default top-k) to quickly warm the cache around the new topic.

### Adapting VoiceAgentRAG for Your Meeting Assistant

Your adaptation would look like:

- **Fast Talker** = the foreground agent that responds to questions directed at you. When someone asks "Joshua, what's the status of the UDM pipeline?", it checks the semantic cache first, falls back to your project folder vector index on miss, then sends context + question to Gemini.

- **Slow Thinker** = the background agent that listens to the *entire meeting conversation stream*. As the meeting discusses topic X, it's pre-fetching documentation, code snippets, and past meeting notes about topic X into the cache — so by the time someone asks you about it, the answer is already cached.

- **Knowledge Base** = your project folders (code, docs, configs) + past meeting transcripts + any reference documentation, all indexed in LanceDB/FAISS.

---

## Part 7: Recommended System Architecture

Bringing it all together for your two-laptop setup:

```
Personal Laptop (Meeting Machine)
┌─────────────────────────────────────────────────┐
│                                                  │
│  ┌──────────────┐    ┌───────────────────────┐  │
│  │ Audio Capture │───▶│ Diarization + ASR     │  │
│  │ (sounddevice/ │    │ (Diart + faster-      │  │
│  │  BlackHole)   │    │  whisper)              │  │
│  └──────────────┘    └──────────┬────────────┘  │
│                                  │               │
│                      ┌───────────▼────────────┐  │
│                      │ Conversation Stream    │  │
│                      │ (asyncio event bus)    │  │
│                      └───┬───────────────┬────┘  │
│                          │               │       │
│                   ┌──────▼──────┐ ┌──────▼─────┐ │
│                   │ Fast Talker │ │Slow Thinker│ │
│                   │ (foreground)│ │(background)│ │
│                   └──────┬──────┘ └──────┬─────┘ │
│                          │               │       │
│                   ┌──────▼───────────────▼─────┐ │
│                   │    Semantic Cache (FAISS)   │ │
│                   └──────────────┬─────────────┘ │
│                                  │               │
│                   ┌──────────────▼─────────────┐ │
│                   │  Knowledge Base (LanceDB)  │ │
│                   │  - Project code/docs       │ │
│                   │  - Past meeting transcripts│ │
│                   │  - Reference documentation │ │
│                   └──────────────┬─────────────┘ │
│                                  │               │
│                   ┌──────────────▼─────────────┐ │
│                   │  LLM API (Gemini/Claude)   │ │
│                   │  Streaming SSE response    │ │
│                   └──────────────┬─────────────┘ │
│                                  │               │
│                   ┌──────────────▼─────────────┐ │
│                   │  Display UI (React/Electron)│ │
│                   │  Shows answers on screen   │ │
│                   └────────────────────────────┘ │
│                                                  │
└─────────────────────────────────────────────────┘

Office Laptop (optional sync)
┌─────────────────────────────────┐
│  Project folders synced via     │
│  git / rsync / network share    │
│  → Indexed on personal laptop   │
└─────────────────────────────────┘
```

### Component Stack

| Layer | Tool | Why |
|-------|------|-----|
| Audio capture | `sounddevice` + BlackHole/PulseAudio | Captures meeting + mic audio |
| Diarization | Diart (pyannote streaming) | Real-time speaker labeling |
| ASR | faster-whisper (rolling buffer) | Near-real-time transcription |
| Orchestration | Pipecat (custom processors) | Pipeline wiring, interruption handling |
| RAG framework | LlamaIndex | Data ingestion, chunking, query engine |
| Code chunking | tree-sitter | AST-aware code splitting |
| Embedding | `all-MiniLM-L6-v2` (local) or Gemini embedding API | Fast local or high-quality API |
| Semantic cache | FAISS IndexFlat IP (in-memory) | Sub-millisecond cache lookups |
| Vector store | LanceDB (persistent, embedded) | Zero-server, incremental updates |
| File watching | `watchdog` | Detect project file changes |
| LLM | Gemini API (streaming) | Grounded response generation |
| Display | Electron/React or terminal overlay | Show answers without audio |

### Latency Budget Breakdown

| Step | Target | Tool |
|------|--------|------|
| Audio → transcript | ~500ms | Diart + faster-whisper |
| Transcript → query | ~10ms | Intent detection / keyword extraction |
| Cache lookup | ~0.35ms | FAISS semantic cache |
| Cache miss → retrieval | ~50ms | LanceDB local query |
| Context assembly | ~5ms | Prompt template construction |
| LLM first token | ~300–800ms | Gemini streaming |
| **Total (cache hit)** | **~800ms** | |
| **Total (cache miss)** | **~1.3s** | |

---

## Part 8: Implementation Roadmap

### Phase 1: Knowledge Base Foundation (Week 1)

1. Set up LanceDB locally on your personal laptop
2. Write an indexer using LlamaIndex + tree-sitter that walks your project folders
3. Use `all-MiniLM-L6-v2` for embeddings (local, fast, no API cost)
4. Build a simple CLI query tool: `python query.py "how does the auth module work?"`
5. Add `watchdog` for incremental re-indexing on file changes
6. Validate retrieval quality on your actual codebase

### Phase 2: Streaming Pipeline (Weeks 2–3)

1. Integrate with Pipecat: build custom `KnowledgeBaseRAGProcessor`
2. Wire up: `AudioInput → FasterWhisper → RAGProcessor → GeminiLLM → ScreenDisplay`
3. Implement the VoiceAgentRAG dual-agent pattern:
   - Fast Talker with FAISS semantic cache
   - Slow Thinker running as `asyncio.create_task()` monitoring the conversation stream
4. Add Diart for speaker diarization in parallel
5. Build minimal display UI (Electron/React with SSE endpoint, or even terminal-based)

### Phase 3: Meeting Intelligence (Weeks 3–4)

1. Add past meeting transcript indexing to the knowledge base
2. Implement speaker enrollment (from Phase 1 audio research) to label "Alice asked about X"
3. Add progressive summarization: every 60s, send transcript delta to LLM for running summary
4. Build the "question detection" heuristic: detect when a question is directed at you vs. general discussion
5. Tune the Slow Thinker's prediction prompt for your specific meeting patterns

### Phase 4: Refinement (Ongoing)

1. Switch to Gemini embedding API for better retrieval quality
2. Add metadata filtering (file type, recency, author) to retrieval
3. Experiment with hybrid retrieval (semantic + keyword via BM25)
4. Auto-enroll new speakers, auto-index new project repos
5. Add action item extraction and decision tracking

---

## Key References

| Resource | URL |
|----------|-----|
| Pipecat framework | github.com/pipecat-ai/pipecat |
| VoiceAgentRAG paper | arxiv.org/abs/2603.02206 |
| LlamaIndex docs | docs.llamaindex.ai |
| LanceDB | lancedb.com |
| FAISS | github.com/facebookresearch/faiss |
| CocoIndex (code indexing) | cocoindex.io |
| CodeRAG (codebase RAG + file watcher) | github.com/Neverdecel/CodeRAG |
| tree-sitter | tree-sitter.github.io |
| Cursor indexing deep dive | towardsdatascience.com/how-cursor-actually-indexes-your-codebase |
| NVIDIA voice-agent-examples | github.com/NVIDIA/voice-agent-examples |
| Modal low-latency voice bot | modal.com/blog/low-latency-voice-bot |
