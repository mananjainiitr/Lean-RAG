import argparse
import json
import os
from pathlib import Path


def _iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _load_all_entities_layers(path: Path) -> list[dict]:
    """
    `all_entities.json` is written as jsonl, where each line can be:
    - a list of entity dicts (layer)
    - a dict (root/community node)
    """
    layers = []
    if not path.exists():
        return layers
    for row in _iter_jsonl(path):
        layers.append(row)
    return layers


def _safe_str(x) -> str:
    if x is None:
        return ""
    return str(x)


def _dequote(s: str) -> str:
    """
    Many run artifacts store strings like "\"UNILEVER\"" (JSON-encoded quotes inside a string).
    For display, strip a single pair of wrapping quotes.
    """
    s = _safe_str(s).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].strip()
    return s


def _truncate(s: str, n: int = 240) -> str:
    s = _safe_str(s).replace("\n", " ").strip()
    return s if len(s) <= n else (s[: n - 1] + "…")


def _node_title(name: str, description: str) -> str:
    """
    vis-network uses `title` as the hover tooltip.
    Some renders display HTML literally, so keep this plain-text.
    """
    n = _dequote(name).strip()
    d = _truncate(_dequote(description or ""), 900).strip()
    if d:
        return f"{n}\n\n{d}"
    return n


def build_graph_data(run_dir: Path, max_edges: int) -> tuple[list[dict], list[dict]]:
    entity_path = run_dir / "entity.jsonl"
    relation_path = run_dir / "relation.jsonl"
    gen_rel_path = run_dir / "generate_relations.json"
    community_path = run_dir / "community.json"
    all_entities_path = run_dir / "all_entities.json"

    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    entity_desc_map: dict[str, str] = {}

    # Base entities
    for ent in _iter_jsonl(entity_path):
        name = _safe_str(ent.get("entity_name"))
        if not name:
            continue
        label = _dequote(name)
        desc = _dequote(ent.get("description", ""))
        if label and desc and label not in entity_desc_map:
            entity_desc_map[label] = desc
        nodes.setdefault(
            name,
            {
                "id": name,
                "label": label,
                "group": "entity",
                "title": _node_title(label, desc),
            },
        )

    # Communities / cluster nodes
    for com in _iter_jsonl(community_path):
        name = _safe_str(com.get("entity_name"))
        if not name:
            continue
        label = _dequote(name)
        desc = _dequote(com.get("entity_description", ""))
        if label and desc and label not in entity_desc_map:
            entity_desc_map[label] = desc
        nodes.setdefault(
            name,
            {
                "id": name,
                "label": label,
                "group": "cluster",
                "title": _node_title(label, desc),
            },
        )
        children = com.get("children") or []
        if isinstance(children, list):
            for child in children:
                c = _safe_str(child)
                if not c:
                    continue
                # ensure child node exists
                nodes.setdefault(
                    c,
                    {"id": c, "label": _dequote(c), "group": "entity", "title": _node_title(c, "")},
                )
                edges.append(
                    {
                        "from": name,
                        "to": c,
                        "arrows": "to",
                        "color": {"color": "#999999"},
                        "dashes": True,
                        "width": 1,
                        "label": "contains",
                        "type": "contains",
                    }
                )

    # Parent pointers from all_entities.json (hierarchy edges)
    parent_edges = 0
    for layer in _load_all_entities_layers(all_entities_path):
        if isinstance(layer, list):
            for item in layer:
                if not isinstance(item, dict):
                    continue
                name = _safe_str(item.get("entity_name"))
                parent = _safe_str(item.get("parent"))
                if not name or not parent or parent == "root" or parent == name:
                    continue
                nodes.setdefault(
                    name,
                    {"id": name, "label": _dequote(name), "group": "entity", "title": _node_title(name, "")},
                )
                nodes.setdefault(
                    parent,
                    {"id": parent, "label": _dequote(parent), "group": "cluster", "title": _node_title(parent, "")},
                )
                edges.append(
                    {
                        "from": parent,
                        "to": name,
                        "arrows": "to",
                        "color": {"color": "#4c78a8"},
                        "width": 2,
                        "label": "parent",
                        "type": "parent",
                    }
                )
                parent_edges += 1
        elif isinstance(layer, dict):
            # single node row; ignore
            continue

    # Raw relations (entity-entity)
    rel_edges = 0
    for rel in _iter_jsonl(relation_path):
        if rel_edges >= max_edges:
            break
        # Some extractors may emit a list per record; normalize to dict.
        if isinstance(rel, list):
            if not rel:
                continue
            rel = rel[0]
        if not isinstance(rel, dict):
            continue
        a = _safe_str(rel.get("src_tgt"))
        b = _safe_str(rel.get("tgt_src"))
        # Alternate keys used by GraphExtraction output.
        if not a:
            a = _safe_str(rel.get("src_id"))
        if not b:
            b = _safe_str(rel.get("tgt_id"))
        if not a or not b or a == b:
            continue
        w = rel.get("weight", 1)
        try:
            wv = float(w)
        except Exception:
            wv = 1.0
        nodes.setdefault(a, {"id": a, "label": _dequote(a), "group": "entity", "title": _node_title(a, "")})
        nodes.setdefault(b, {"id": b, "label": _dequote(b), "group": "entity", "title": _node_title(b, "")})
        edges.append(
            {
                "from": a,
                "to": b,
                "arrows": "",
                "color": {"color": "#72b7b2"},
                "width": max(1, min(8, int(wv))),
                "label": "",
                "title": _truncate(rel.get("description", ""), 400),
                "type": "relation",
            }
        )
        rel_edges += 1

    # Generated relations between clusters
    gen_edges = 0
    for rel in _iter_jsonl(gen_rel_path):
        if gen_edges >= max_edges:
            break
        a = _safe_str(rel.get("src_tgt"))
        b = _safe_str(rel.get("tgt_src"))
        if not a or not b or a == b:
            continue
        nodes.setdefault(a, {"id": a, "label": _dequote(a), "group": "cluster", "title": _node_title(a, "")})
        nodes.setdefault(b, {"id": b, "label": _dequote(b), "group": "cluster", "title": _node_title(b, "")})
        edges.append(
            {
                "from": a,
                "to": b,
                "arrows": "",
                "color": {"color": "#f58518"},
                "width": 2,
                "label": f"lvl {rel.get('level', '')}".strip(),
                "title": _truncate(rel.get("description", ""), 400),
                "type": "generated",
            }
        )
        gen_edges += 1

    # Also write a simple mapping file for external use.
    try:
        (run_dir / "entity_descriptions.json").write_text(
            json.dumps(entity_desc_map, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

    return list(nodes.values()), edges


def render_html(nodes: list[dict], edges: list[dict], title: str) -> str:
    data = {"nodes": nodes, "edges": edges}
    data_json = json.dumps(data, ensure_ascii=False)
    # vis-network via CDN; no python deps.
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif; margin: 0; }}
    #toolbar {{
      padding: 10px 12px;
      border-bottom: 1px solid #e5e7eb;
      display: flex;
      gap: 12px;
      align-items: center;
      flex-wrap: wrap;
    }}
    #mynetwork {{ width: 100vw; height: calc(100vh - 56px); }}
    .chip {{ padding: 4px 8px; border: 1px solid #e5e7eb; border-radius: 999px; }}
    input[type="text"] {{ padding: 6px 8px; border: 1px solid #d1d5db; border-radius: 8px; min-width: 240px; }}
  </style>
</head>
<body>
  <div id="toolbar">
    <strong>LeanRAG Graph Viewer</strong>
    <span class="chip">entities: {sum(1 for n in nodes if n.get("group") == "entity")}</span>
    <span class="chip">clusters: {sum(1 for n in nodes if n.get("group") == "cluster")}</span>
    <span class="chip">edges: {len(edges)}</span>
    <label><input type="checkbox" id="toggleParent" checked> parent</label>
    <label><input type="checkbox" id="toggleContains" checked> contains</label>
    <label><input type="checkbox" id="toggleRelation" checked> relations</label>
    <label><input type="checkbox" id="toggleGenerated" checked> generated</label>
    <input id="search" type="text" placeholder="Search node name (exact contains)…" />
    <button id="fit">Fit</button>
  </div>
  <div id="mynetwork"></div>

  <script>
    const raw = {data_json};
    const allNodes = raw.nodes;
    const allEdges = raw.edges;

    const nodes = new vis.DataSet(allNodes);
    const edges = new vis.DataSet(allEdges);

    const container = document.getElementById('mynetwork');
    const options = {{
      interaction: {{ hover: true, navigationButtons: true }},
      physics: {{
        stabilization: true,
        barnesHut: {{ gravitationalConstant: -12000, springLength: 180, springConstant: 0.04 }}
      }},
      nodes: {{
        shape: 'dot',
        font: {{ size: 14 }},
      }},
      groups: {{
        entity: {{ color: {{ background: '#54a24b', border: '#2f6b2a' }} }},
        cluster: {{ color: {{ background: '#e45756', border: '#a83234' }} }},
      }},
      edges: {{
        smooth: {{ type: 'dynamic' }},
        font: {{ size: 10, align: 'middle' }}
      }}
    }};

    const network = new vis.Network(container, {{ nodes, edges }}, options);

    function applyEdgeFilters() {{
      const showParent = document.getElementById('toggleParent').checked;
      const showContains = document.getElementById('toggleContains').checked;
      const showRelation = document.getElementById('toggleRelation').checked;
      const showGenerated = document.getElementById('toggleGenerated').checked;

      const filtered = allEdges.filter(e => {{
        if (e.type === 'parent') return showParent;
        if (e.type === 'contains') return showContains;
        if (e.type === 'relation') return showRelation;
        if (e.type === 'generated') return showGenerated;
        return true;
      }});
      edges.clear();
      edges.add(filtered);
    }}

    document.getElementById('toggleParent').addEventListener('change', applyEdgeFilters);
    document.getElementById('toggleContains').addEventListener('change', applyEdgeFilters);
    document.getElementById('toggleRelation').addEventListener('change', applyEdgeFilters);
    document.getElementById('toggleGenerated').addEventListener('change', applyEdgeFilters);
    document.getElementById('fit').addEventListener('click', () => network.fit({{ animation: true }}));

    document.getElementById('search').addEventListener('input', (e) => {{
      const q = (e.target.value || '').toLowerCase().trim();
      if (!q) return;
      const match = allNodes.find(n => (n.label || '').toLowerCase().includes(q));
      if (match) {{
        network.selectNodes([match.id]);
        network.focus(match.id, {{ scale: 1.4, animation: true }});
      }}
    }});

    applyEdgeFilters();
  </script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True, help="Path to runs/<name> directory")
    ap.add_argument("--out", type=str, default="", help="Output html path (default: <run_dir>/graph.html)")
    ap.add_argument("--max_edges", type=int, default=800, help="Max raw+generated edges to include (keeps UI responsive)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    if not run_dir.exists():
        raise SystemExit(f"run_dir not found: {run_dir}")

    out_path = Path(args.out).expanduser().resolve() if args.out else (run_dir / "graph.html")

    nodes, edges = build_graph_data(run_dir, max_edges=args.max_edges)
    html = render_html(nodes, edges, title=f"LeanRAG Graph - {run_dir.name}")
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()

