import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="kb_run", help="Folder under runs/ created by train_kb.py")
    ap.add_argument("--query", required=True, help="Natural language question")
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--level_mode", type=int, default=2, help="0=leaf, 1=aggregates, 2=all")
    args = ap.parse_args()

    os.environ.setdefault("LEANRAG_SKIP_MYSQL", "1")
    os.environ.setdefault("LEANRAG_GEMINI_EMBEDDINGS", "1")

    from tools.utils import GeminiManager
    import query_graph

    run_dir = (ROOT / "runs" / args.run_name).resolve()
    chunks_path = run_dir / "chunks.json"
    if not run_dir.exists():
        raise SystemExit(f"Run dir not found: {run_dir}")
    if not chunks_path.exists():
        raise SystemExit(f"Missing chunks.json: {chunks_path}")

    gemini = GeminiManager(model="gemini-2.5-flash-lite")

    cfg = {
        "chunks_file": str(chunks_path),
        "embeddings_func": query_graph.embedding,
        "working_dir": str(run_dir),
        "topk": args.topk,
        "level_mode": args.level_mode,
        "use_llm_func": gemini.generate_text,
    }

    ref, answer = query_graph.query_graph(cfg, db=None, query=args.query)
    print(answer)


if __name__ == "__main__":
    main()

