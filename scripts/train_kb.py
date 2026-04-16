import argparse
import asyncio
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read_text_files(folder: Path) -> list[str]:
    texts: list[str] = []
    for p in sorted(folder.glob("*.txt")):
        texts.append(p.read_text(encoding="utf-8", errors="ignore"))
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb_dir", default="knowledge_base", help="Folder with .txt docs")
    ap.add_argument("--run_name", default="kb_run", help="Output folder under runs/")
    ap.add_argument("--max_workers", type=int, default=6)
    args = ap.parse_args()

    os.environ.setdefault("LEANRAG_SKIP_MYSQL", "1")
    os.environ.setdefault("LEANRAG_GEMINI_EMBEDDINGS", "1")

    sys_path_added = str(ROOT)
    import sys

    if sys_path_added not in sys.path:
        sys.path.insert(0, sys_path_added)

    from file_chunk import chunk_documents
    from tools.utils import GeminiManager
    import build_graph
    from GraphExtraction.chunk import get_chunk, triple_extraction

    kb_dir = (ROOT / args.kb_dir).resolve()
    run_dir = (ROOT / "runs" / args.run_name).resolve()

    if not kb_dir.exists():
        raise SystemExit(f"Knowledge base folder not found: {kb_dir}")

    # Clear any previous run artifacts
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1) Chunk all docs
    texts = _read_text_files(kb_dir)
    if not texts:
        raise SystemExit(f"No .txt files found in: {kb_dir}")

    chunks = chunk_documents(texts, max_token_size=1024, overlap_token_size=128)
    chunks_path = run_dir / "chunks.json"
    chunks_path.write_text(__import__("json").dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) LLM-based entity + relation extraction
    gemini = GeminiManager(model="gemini-2.5-flash-lite")
    chunks_map = get_chunk(str(chunks_path))
    asyncio.run(triple_extraction(chunks_map, gemini.generate_text_asy, str(run_dir)))

    # 3) Build graph + abstraction (LLM aggregation) + vector index (Chroma)
    build_graph.WORKING_DIR = str(run_dir)
    global_config = {
        "max_workers": args.max_workers,
        "working_dir": str(run_dir),
        "use_llm_func": gemini.generate_text,
        "embeddings_func": build_graph.embedding,
        "special_community_report_llm_kwargs": {"response_format": {"type": "json_object"}},
    }
    build_graph.hierarchical_clustering(global_config)

    print(f"TRAINED_RUN_DIR: {run_dir}")
    print(f"CHUNKS_FILE: {chunks_path}")


if __name__ == "__main__":
    main()

