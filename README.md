# RAG Code Analyzer

An **interactive CLI code understanding assistant** powered by tree-sitter, NetworkX, ChromaDB, and any LLM (via LiteLLM).

Ask natural-language questions about any codebase and get precise, structure-backed answers.

```
❯ how does this program start?
❯ what breaks if I change parse_file?
❯ what does CodeGraph do?
❯ how do I add a new language?
```

---

## Features

| Capability | Description |
|---|---|
| **Conversational** | Ask anything in plain English — no rigid syntax |
| **Structural Awareness** | Internally models functions, classes, and call relationships |
| **Flow Tracing** | Traces execution paths through the call graph |
| **Impact Analysis** | Finds what breaks if you change something |
| **Onboarding Guidance** | Explains entry points, usage patterns, how to contribute |
| **RAG-Enhanced** | Grounded in real code — no hallucinated reasoning |
| **Multi-model Support** | Use Gemini, OpenAI, Anthropic, or local models like Ollama |
| **Multi-language** | Python, JavaScript, TypeScript, C, C++, Rust, Go, Java |

---

## Quick Start

### 1. Install

```bash
git clone <repo>
cd Rag-code-analyzer
pip install -e .
```

### 2. Configure your LLM

The analyzer uses **LiteLLM**, so you can use almost any provider.

#### Using Google Gemini (Default)
```bash
export GOOGLE_API_KEY=your_key_here
# Get a key: https://aistudio.google.com/apikey
```

#### Using local models via Ollama
1. Install [Ollama](https://ollama.com/)
2. Run `ollama serve` and `ollama pull llama3`
3. Run rag with: `rag --model ollama/llama3`

#### Using other providers (OpenAI, Anthropic, etc.)
Set the appropriate API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.) and use the LiteLLM model string:
`rag --model anthropic/claude-3-opus`

---

### 3. Run

```bash
# Analyze current directory
rag

# Analyze a specific project
rag /path/to/your/project

# Use a specific model
rag --model ollama/llama3 /path/to/project

# Force re-index (clears cached embeddings)
rag --reindex /path/to/project
```

---

## Special Commands

| Command | Description |
|---|---|
| `help` | Show help |
| `stats` | Codebase statistics (functions, classes, edges) |
| `symbols` | List all indexed symbols |
| `reindex` | Re-index the project |
| `quit` / `exit` | Exit |

---

## Architecture

```
Query
  ├─ Query Router (intent classification + symbol extraction)
  ├─ Graph Retrieval (NetworkX call graph traversal)
  ├─ Semantic Retrieval (ChromaDB + sentence-transformers)
  └─ LLM (LiteLLM) → Grounded Answer (Gemini, Ollama, etc.)
```

### Components

| Module | Purpose |
|---|---|
| `indexer/walker.py` | File discovery with language detection |
| `indexer/parser.py` | tree-sitter AST parsing (8 languages) |
| `indexer/graph.py` | Call graph + dependency analysis (NetworkX) |
| `retrieval/embedder.py` | Sentence-transformer embeddings |
| `retrieval/store.py` | ChromaDB persistent vector store |
| `retrieval/retriever.py` | Hybrid graph + semantic retrieval |
| `analysis/query_router.py` | Intent classification (flow/impact/structural/onboarding) |
| `llm/client.py` | Unified LLM client (LiteLLM) |
| `llm/prompts.py` | Structured RAG prompt assembly |
| `cli/repl.py` | prompt_toolkit REPL |
| `cli/display.py` | Rich-based output rendering |

---

## Configuration

Options can be set via environment variables or CLI flags:

- `RAG_MODEL`: Default LLM model (e.g., `gemini/gemini-2.0-flash`)
- `RAG_API_BASE`: Optional API base URL (for LM Studio, etc.)
- `--model`: Override model at runtime
- `--base-url`: Override API base URL at runtime

The vector store is cached in `~/.cache/rag_analyzer/chroma/`. Use `--reindex` to rebuild it.
