import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from file_chunk import chunk_documents


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_chunks_map(chunks_json_path: Path) -> dict[str, str]:
    corpus = json.loads(chunks_json_path.read_text(encoding="utf-8"))
    return {item["hash_code"]: item["text"] for item in corpus}


def _sentences(text: str) -> list[str]:
    # Cheap sentence split; good enough for a deterministic test.
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip())
    return [p.strip() for p in parts if p.strip()]


def _extract_entities(text: str) -> list[str]:
    # Heuristic entity extraction:
    # - Capitalized tokens (proper nouns-ish)
    # - A few domain keywords frequently relevant to supply-chain / business docs
    candidates = []
    candidates += re.findall(r"\b[A-Z][a-zA-Z][a-zA-Z\-&]{1,}\b", text)
    keywords = [
        "inventory",
        "forecast",
        "demand",
        "factory",
        "warehouse",
        "retail",
        "supplier",
        "transport",
        "quality",
        "compliance",
        "carbon",
        "emissions",
        "logistics",
        "pricing",
        "promotion",
    ]
    lower = text.lower()
    for kw in keywords:
        if kw in lower:
            candidates.append(kw.title())
    # Normalize and filter noise
    bad = {"The", "This", "That", "We", "It", "In", "On", "For", "With", "As", "And", "Or", "But"}
    norm = []
    for c in candidates:
        c2 = c.strip("-&").strip()
        if len(c2) < 3:
            continue
        if c2 in bad:
            continue
        norm.append(c2)
    # Keep the most frequent to keep graph small and readable
    counts = Counter(norm)
    return [e for e, _ in counts.most_common(40)]


def _hash_embed(texts: list[str], dim: int = 1024) -> np.ndarray:
    # Deterministic local embedding (no external services).
    # Uses signed hashing into a fixed-size bag-of-tokens then L2-normalizes.
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        tokens = re.findall(r"[A-Za-z0-9]+", t.lower())
        if not tokens:
            continue
        for tok in tokens:
            h = hash(tok)
            j = h % dim
            s = 1.0 if (h & 1) == 0 else -1.0
            vecs[i, j] += s
        # L2 normalize
        n = float(np.linalg.norm(vecs[i]))
        if n > 0:
            vecs[i] /= n
    return vecs


@dataclass
class MiniRunPaths:
    run_dir: Path
    chunks_json: Path
    entity_jsonl: Path
    relation_jsonl: Path


def _make_run_paths(name: str) -> MiniRunPaths:
    run_dir = WORKSPACE_ROOT / "runs" / name
    _ensure_dir(run_dir)
    return MiniRunPaths(
        run_dir=run_dir,
        chunks_json=run_dir / "chunks.json",
        entity_jsonl=run_dir / "entity.jsonl",
        relation_jsonl=run_dir / "relation.jsonl",
    )


def _build_small_doc() -> str:
    # ~5 pages-ish (depending on formatting). We keep it deterministic for reproducible tests.
    para = (
        "Unilever’s supply chain for household products spans factories, regional warehouses, and retail partners. "
        "This document outlines inventory policies, demand forecasting, transportation planning, and quality compliance. "
        "In 2026, the Mumbai plant increased capacity while the Rotterdam hub optimized cross-docking to reduce lead time. "
        "A London retail pilot measured promotion lift and pricing elasticity using weekly POS data. "
        "The procurement team worked with suppliers on packaging changes to cut carbon emissions and improve recyclability. "
        "Key risks include stockouts, late shipments, supplier delays, and regulatory compliance for detergents and cosmetics. "
        "Mitigations include safety stock, dual sourcing, lane diversification, and tighter inbound quality checks. "
    )
    # 70 paragraphs ≈ multiple pages of text
    return "\n\n".join([para for _ in range(70)])


def main() -> None:
    paths = _make_run_paths("small_doc_e2e")

    text = _build_small_doc()
    chunks = chunk_documents([text], max_token_size=1024, overlap_token_size=128)
    _write_json(paths.chunks_json, chunks)

    chunk_map = _read_chunks_map(paths.chunks_json)

    # Build entities based on all chunk text (doc-level)
    entities = _extract_entities(text)
    entity_rows = []
    for e in entities:
        # description from a few supporting sentences
        support = []
        for s in _sentences(text):
            if e.lower() in s.lower():
                support.append(s)
            if len(support) >= 3:
                break
        desc = " ".join(support) if support else f"Entity mentioned in document: {e}"
        # attach to a representative chunk id (first matching chunk)
        source_id = next((cid for cid, ctext in chunk_map.items() if e.lower() in ctext.lower()), next(iter(chunk_map)))
        entity_rows.append(
            {
                "entity_name": e,
                "description": desc,
                "source_id": source_id,
                "degree": 0,
            }
        )
    _write_jsonl(paths.entity_jsonl, entity_rows)

    # Build simple co-occurrence relations inside each chunk
    relations = {}
    entity_set = set(entities)
    for cid, ctext in chunk_map.items():
        present = [e for e in entity_set if e.lower() in ctext.lower()]
        present = present[:20]  # cap to avoid quadratic blowups
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                a, b = present[i], present[j]
                key = (a, b)
                relations[key] = relations.get(key, 0) + 1
    relation_rows = []
    for (a, b), w in sorted(relations.items(), key=lambda x: x[1], reverse=True)[:200]:
        # use any chunk that contains both
        source_id = next((cid for cid, ctext in chunk_map.items() if a.lower() in ctext.lower() and b.lower() in ctext.lower()), next(iter(chunk_map)))
        relation_rows.append(
            {
                "src_tgt": a,
                "tgt_src": b,
                "description": f"Co-mentioned in document context (count={w}).",
                "weight": int(w),
                "source_id": source_id,
            }
        )
    _write_jsonl(paths.relation_jsonl, relation_rows)

    # Build a minimal “graph index” (pure local vectors) over entity descriptions
    descriptions = [r["description"] for r in entity_rows]
    vectors = _hash_embed(descriptions, dim=1024)
    all_entities = []
    for r, v in zip(entity_rows, vectors, strict=True):
        all_entities.append(
            {
                "entity_name": r["entity_name"],
                "description": r["description"],
                "source_id": r["source_id"],
                "degree": 0,
                "parent": "root",
                "vector": v.tolist(),
            }
        )
    _write_json(paths.run_dir / "all_entities_level0.json", all_entities)

    # Retrieval test
    query = "What changes reduced lead time and emissions in 2026?"
    qv = _hash_embed([query], dim=1024)[0]  # already normalized
    sims = vectors @ qv
    top_idx = np.argsort(-sims)[:8]
    top_entities = [entity_rows[i]["entity_name"] for i in top_idx]
    top_chunk_ids = [entity_rows[i]["source_id"] for i in top_idx]
    # Pick up to 5 chunks and show them as evidence
    seen = []
    for cid in top_chunk_ids:
        for part in str(cid).split("|"):
            if part not in seen and part in chunk_map:
                seen.append(part)
        if len(seen) >= 5:
            break
    evidence = "\n\n".join(chunk_map[c] for c in seen[:5])

    print("RUN_DIR:", paths.run_dir)
    print("CHUNKS:", len(chunks))
    print("ENTITIES:", len(entity_rows))
    print("RELATIONS:", len(relation_rows))
    print("QUERY:", query)
    print("TOP_ENTITIES:", top_entities)
    print("\nEVIDENCE_SNIPPETS:\n")
    print(evidence[:2000])


if __name__ == "__main__":
    main()

