"""
Entry point: python -m rag_analyzer [PATH] [--reindex]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rag",
        description="RAG-Based Code Analyzer — interactive CLI code understanding assistant",
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Path to the project/codebase to analyze (default: current directory)",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force re-indexing even if a cached index exists",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "LiteLLM model string (provider/model). Examples:\n"
            "  ollama/llama3          (local Ollama)\n"
            "  gemini/gemini-2.0-flash\n"
            "  gpt-4o-mini            (OpenAI)\n"
            "  anthropic/claude-3-haiku-20240307\n"
            "  groq/llama3-70b-8192\n"
            "Overrides the RAG_MODEL env var."
        ),
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional API base URL (e.g. http://localhost:1234/v1 for LM Studio).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for the chosen provider (overrides env vars).",
    )

    args = parser.parse_args()

    # Apply overrides before any imports that read config
    if args.api_key or args.model or args.base_url:
        import os
        from rag_analyzer.config import get_config
        cfg = get_config()
        if args.model:
            cfg.llm_model = args.model
        if args.base_url:
            cfg.llm_api_base = args.base_url
        if args.api_key:
            model = cfg.llm_model.lower()
            if model.startswith("gemini"):
                os.environ["GOOGLE_API_KEY"] = args.api_key
            elif model.startswith("gpt") or model.startswith("openai"):
                os.environ["OPENAI_API_KEY"] = args.api_key
            elif model.startswith("anthropic") or model.startswith("claude"):
                os.environ["ANTHROPIC_API_KEY"] = args.api_key
            elif model.startswith("groq"):
                os.environ["GROQ_API_KEY"] = args.api_key
            else:
                # Fallback: set it as a generic key or just let the user know
                os.environ["GOOGLE_API_KEY"] = args.api_key 
            cfg.google_api_key = args.api_key

    project_path = Path(args.path).resolve()
    if not project_path.exists():
        print(f"Error: path does not exist: {project_path}", file=sys.stderr)
        sys.exit(1)

    from rag_analyzer.cli.repl import REPL
    repl = REPL(str(project_path), reindex=args.reindex)
    repl.run()


if __name__ == "__main__":
    main()
