import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_small_doc() -> str:
    para = (
        "Unilever’s supply chain for household products spans factories, regional warehouses, and retail partners. "
        "This document outlines inventory policies, demand forecasting, transportation planning, and quality compliance. "
        "In 2026, the Mumbai plant increased capacity while the Rotterdam hub optimized cross-docking to reduce lead time. "
        "A London retail pilot measured promotion lift and pricing elasticity using weekly POS data. "
        "The procurement team worked with suppliers on packaging changes to cut carbon emissions and improve recyclability. "
        "Key risks include stockouts, late shipments, supplier delays, and regulatory compliance for detergents and cosmetics. "
        "Mitigations include safety stock, dual sourcing, lane diversification, and tighter inbound quality checks. "
    )
    return "\n\n".join([para for _ in range(70)])


def main() -> None:
    os.environ.setdefault("LEANRAG_LOCAL", "1")
    os.environ.setdefault("LEANRAG_SKIP_MYSQL", "1")
    os.environ.setdefault("LEANRAG_GEMINI_EMBEDDINGS", "1")

    from file_chunk import chunk_documents
    import build_graph
    import query_graph
    from tools.utils import GeminiManager
    from GraphExtraction.chunk import get_chunk, triple_extraction

    run_dir = ROOT / "runs" / "full_small_doc"
    _ensure_dir(run_dir)

    # 1) Chunk
    text = _build_small_doc()
    chunks = chunk_documents([text], max_token_size=1024, overlap_token_size=128)
    chunks_path = run_dir / "chunks.json"
    _write_json(chunks_path, chunks)

    # 2) LLM-based entity + relation extraction from chunks.json
    gemini = GeminiManager(model="gemini-2.5-flash-lite")
    chunks_map = get_chunk(str(chunks_path))
    asyncio.run(triple_extraction(chunks_map, gemini.generate_text_asy, str(run_dir)))

    # 3) Build graph (real build_graph + _cluster_utils)
    # Use Gemini for abstraction/aggregation summaries (JSON output)
    build_graph.WORKING_DIR = str(run_dir)
    global_config = {
        "max_workers": 4,
        "working_dir": str(run_dir),
        "use_llm_func": gemini.generate_text,
        "embeddings_func": build_graph.embedding,
        "special_community_report_llm_kwargs": {"response_format": {"type": "json_object"}},
    }
    build_graph.hierarchical_clustering(global_config)

    # 4) Retrieval (real query_graph)
    q_cfg = {
        "chunks_file": str(chunks_path),
        "embeddings_func": query_graph.embedding,
        "working_dir": str(run_dir),
        "topk": 10,
        "level_mode": 2,
        "use_llm_func": gemini.generate_text,
    }
    describe, response = query_graph.query_graph(q_cfg, db=None, query="What changes reduced lead time and emissions in 2026?")
    print("RUN_DIR:", run_dir)
    print("RETRIEVAL_CONTEXT_PREVIEW:\n", describe[:1200])
    print("\nRESPONSE_PREVIEW:\n", response[:800])


if __name__ == "__main__":
    main()

