<div align="center">

# Vector Search Engine
Pure-Python vector database (Flat / HNSW / IVF) with BM25 hybrid search, MMR ranking, and clustering; stdlib only, no runtime dependencies.
[![CI](https://github.com/1nc0gn30/vector-search-engine/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/1nc0gn30/vector-search-engine/actions/workflows/ci.yml) [![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue?style=flat-square)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](https://opensource.org/licenses/MIT) [![Version 2.6.0](https://img.shields.io/badge/version-2.6.0-lightgrey?style=flat-square)](pyproject.toml)

</div>

| Dependencies | Python | Indexes | Local UI default |
| --- | --- | --- | --- |
| 0 (`dependencies = []` in `pyproject.toml`) | `>=3.9` (`pyproject.toml`) | `flat`, `hnsw`, `ivf` (`cli.py`) | `http://127.0.0.1:8121` (`server.py`) |

## 30-Second Quickstart

```bash
git clone https://github.com/1nc0gn30/vector-search-engine.git
cd vector-search-engine
python3 -m pip install -e ".[dev]"
vector-search create papers -d 128 -m cosine -i hnsw
vector-search insert papers --id p1 -d "HNSW graph indexing for ANN search" --embed
vector-search query papers -t "graph indexing" -k 5
python3 server.py --host 127.0.0.1 --port 8121
# open http://127.0.0.1:8121
```

```mermaid
flowchart LR
    CLI["CLI (vector-search)"] --> COL["VectorCollection"]
    TUI["TUI (bin/vector-search-engine-tui)"] --> COL
    UI["Studio (public/index.html :8121)"] --> COL
    MCP["MCP stdio server"] --> COL
    COL --> IDX["Flat / HNSW / IVF"]
    COL --> BM25["BM25 + RRF/linear fusion"]
    COL --> STORE["JSON / JSONL / .vdb"]
```

## CLI

| Command | Purpose |
| --- | --- |
| `vector-search create <name> -d 128 -m cosine -i hnsw` | Create collection (`flat`, `hnsw`, `ivf`) |
| `vector-search insert <name> --id p1 -d "text" --embed` | Insert item with auto-embedding |
| `vector-search query <name> -t "text" -k 5` | Dense nearest-neighbor query |
| `vector-search hybrid <name> "text" -a 0.5 --fusion rrf` | Hybrid dense + BM25 (`rrf`, `linear`) |
| `vector-search embed "text" -d 64` | Generate deterministic text embedding |
| `vector-search stats <name>` / `vector-search list` | Show stats / list collections |
| `vector-search cluster <name> -k 3 --method kmeans` | K-Means or hierarchical clustering |
| `vector-search benchmark -n 1000 -d 64 -k 10` | HNSW vs Flat benchmark |
| `vector-search serve --host 127.0.0.1 --port 8121` | Serve Studio UI + REST API |
| `vector-search mcp --data-dir ./.vector_store` | Start MCP JSON-RPC 2.0 stdio server |
| `vector-search diagnostics` (`doctor`, `platform`) | System and engine diagnostics |
| `vector-search test` / `pytest tests/` | Self-verification suite / full test run |
| `node bin/vector-search.js web` | Launcher: web UI on `8121` (default) |
| `python3 bin/vector-search-engine-tui --json` | TUI telemetry as JSON |

## API (`server.py` on `:8121`, full REST in `src/vector_search_engine/ui_server.py`)

| Method & path | Purpose |
| --- | --- |
| `GET /health`, `GET /api/health` | Liveness probe (`server.py`, `ui_server.py`) |
| `GET /api/stats`, `GET /stats` | Static workbench counters (`server.py`) |
| `GET /api/collections` / `POST /api/collections` | List / create collections |
| `POST /api/collections/<name>/insert` | Insert items |
| `POST /api/collections/<name>/query` | Dense query (MMR via `--diversity`) |
| `POST /api/collections/<name>/hybrid` | Hybrid dense + BM25 query |
| `GET /api/collections/<name>/stats` | Collection statistics |

MCP stdio tools (`src/vector_search_engine/mcp_server.py`): `vector_create_collection`, `vector_upsert`, `vector_query`, `vector_hybrid_search`, `vector_embed_text`, `vector_quantize`, `vector_collection_stats`, `vector_list_collections`, `vector_diagnostics`, `vector_cluster_analysis`.

<details>
<summary>Repository layout</summary>

```
.
├── bin/vector-search.js            # node launcher (web / desktop / CLI passthrough)
├── bin/vector-search-engine-tui    # Braille TUI (--json, --benchmark, --frames)
├── server.py                       # static workbench (:8121, /health, /api/stats)
├── public/index.html               # Vector Studio UI
├── src/vector_search_engine/
│   ├── cli.py                      # 12 subcommands (create…test)
│   ├── ui_server.py                # REST API (/api/collections/…)
│   ├── mcp_server.py               # MCP JSON-RPC 2.0 stdio server
│   ├── collection.py indexes/      # Flat / HNSW / IVF + filters
│   ├── hybrid_engine.py metrics.py # BM25/RRF/MMR + 7 distance metrics
│   ├── clustering.py               # K-Means++ / hierarchical / silhouette
│   └── compat.py                   # atomic writes, safe paths
├── tests/                          # 19 files, `pytest tests/`
├── package.json                    # v2.6.0, bins `vec` + `vector-search`
└── pyproject.toml                  # requires-python >=3.9, zero deps
```

</details>

## License

MIT. Built by **Neal Frazier Tech ([@1nc0gn30](https://github.com/1nc0gn30))** / **NullAI Platform ([nullai.tech](https://nullai.tech))**.
