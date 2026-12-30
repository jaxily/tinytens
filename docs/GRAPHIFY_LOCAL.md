# Local Graphify on tens

_December 29, 2026. Answers "can we run Graphify locally?": yes. The open-source Graphify CLI builds and serves a code graph entirely on `tens`, with no account, no API key and no LLM._

## What was installed

| Item | Value |
| --- | --- |
| Package | `graphifyy[mcp,leiden]` 0.9.138 from PyPI (Apache-2.0, repo Graphify-Labs/graphify) |
| Commands | `~/graphify/bin/graphify`, `~/graphify/bin/graphify-mcp` |
| Environment | Isolated uv tool env: `UV_TOOL_DIR=~/graphify/tools`, `UV_TOOL_BIN_DIR=~/graphify/bin`, `UV_CACHE_DIR=~/graphify/cache` |
| Untouched | `/home/jake/tt-metal/python_env`, `/dev/tenstorrent`, all running pack and decode jobs |
| Disk | `~/graphify` 1.1 GiB (includes a 4.1 MiB source snapshot and uv cache), `~/graphify-out` 5.6 MiB |

Install command used:

```bash
mkdir -p ~/graphify
export UV_TOOL_DIR=$HOME/graphify/tools UV_TOOL_BIN_DIR=$HOME/graphify/bin UV_CACHE_DIR=$HOME/graphify/cache
nice -n 19 ~/.local/bin/uv tool install "graphifyy[mcp,leiden]"
```

Before starting, `free -m` showed 14.4 GiB available, above the 6 GiB floor. The DeepSeek-R1-Distill-Llama-70B pack and the card jobs kept running throughout.

## Building the graph

Graphify writes `<out>/graphify-out/`, so `--out ~/graphify-out/tinytens` puts the graph in `~/graphify-out/tinytens/graphify-out/`.

To keep the scan away from the 105 GiB `weights/` tree and away from files the running jobs write, the source was snapshotted first with rsync into `~/graphify/src/tinytens`, excluding `weights/`, `__pycache__`, `build/`, `*.pt`, `*.npz` and `*.parquet`. The snapshot holds 77 Python files, 4 C++ kernels and the shell/log/JSON outputs.

```bash
cd ~/tinytens
rsync -a --exclude weights --exclude __pycache__ --exclude build \
  --exclude 'out/*.pt' --exclude 'out/*.npz' --exclude '*.parquet' ./ ~/graphify/src/tinytens/

cd ~/graphify/src/tinytens
export GRAPHIFY_BACKEND=none GRAPHIFY_NO_TIPS=1 OMP_NUM_THREADS=1
nice -n 19 graphify extract . --code-only --max-workers 1 --out ~/graphify-out/tinytens
nice -n 19 graphify cluster-only ~/graphify-out/tinytens --no-label
```

`--code-only` and `GRAPHIFY_BACKEND=none` keep it AST-only. `cluster-only --no-label` writes `GRAPH_REPORT.md` and `graph.html` without an LLM naming the communities.

| Result | Value |
| --- | --- |
| Files scanned | 260 code files (Python, C++, shell); 6 docs skipped by `--code-only` |
| Graph | 1,334 nodes, 2,980 edges, 121 communities |
| Edge confidence | 95% EXTRACTED, 5% INFERRED, 0% AMBIGUOUS |
| Build time | 9.4 s wall |
| Peak RSS | 111 MiB (well under the 2 GiB cap) |
| LLM tokens spent | 0 |

Outputs: `graph.json`, `graph.html`, `GRAPH_REPORT.md`, `manifest.json`, `cache/`.

`~/tt-metal/models/demos` was not graphed. It has about 3,800 Python/C++ files (94 MiB), which is not needed for the TinyTens questions and would add CPU load next to the pack job.

## Test queries

```bash
G=~/graphify-out/tinytens/graphify-out/graph.json
graphify def Fused --graph $G
graphify callers Fused.__init__ --graph $G
graphify explain Fused --all --graph $G
graphify affected Fused --graph $G
graphify path "pack_70b_stream.py" "decode_llama_card.py" --graph $G
graphify explain "decode_matmul.cpp" --all --graph $G
graphify outline probes/kernels/decode_matmul.cpp --graph $G
```

**Callers of `Fused`.** `def Fused` finds `probes/decode_fused.py:21`. `callers Fused` on the class name returns nothing, because constructor calls are edges into `Fused.__init__`. `callers Fused.__init__` lists 23 call sites in `bench_decode_ring.py`, `decode_8b_card.py`, `decode_llama_card.py` and `decode_spec_card.py`. `explain Fused --all` adds the six importing files. Checked against `grep -rn "Fused("`, the graph misses three call sites: `bench_multirow_mm.py:75`, `bench_multirow_od.py:22` and two `DF.Fused(` calls in `out/prof7.py`. Those files still show up as importers. The `callers` cross-check against ripgrep was skipped because ripgrep is not installed on `tens`. So use `affected Fused` or `explain Fused --all` for the full picture, and treat the caller list as near-complete rather than exact.

**Path between `pack_70b_stream.py` and `decode_llama_card.py`.**

```text
Shortest path (1 hops):
  pack_70b_stream.py --imports_from [EXTRACTED]--> decode_llama_card.py
Path confidence: EXTRACTED (weakest hop 1: imports_from)
```

This is correct: `pack_70b_stream.py:42` is `from decode_llama_card import Config, load_tokenizer`. `importers decode_llama_card` lists 9 importing files, including `pack_70b_stream.py:42`.

**Explain `decode_matmul.cpp`.** The file node has degree 5: it contains `remote_of()` (L47) and `kernel_main()` (L59), and imports `kernel_op_api`, `kernel_utils` and `dram_streaming_matmul_compressed` from `models/demos/deepseek_v3_b1/unified_kernels/`. The host-side loader `probes/decode_fused.py` (which sets `KERNEL = .../kernels/decode_matmul.cpp`) is not linked, because the reference is a path string rather than an import. Grep finds that link.

## Token savings

Token counts use `tiktoken` `cl100k_base`. "Graphify context" is the CLI output an agent would read. "Raw files" is every relevant source file pasted in full.

| Question | Graphify context | Raw files pasted | Raw tokens | Reduction |
| --- | ---: | --- | ---: | ---: |
| Callers of `Fused` (`def` + `callers Fused.__init__` + `explain --all`) | 812 | 8 Python files that construct or define `Fused` | 34,998 | 43× |
| Path `pack_70b_stream.py` ↔ `decode_llama_card.py` (`path` + `importers`) | 133 | the two files | 18,075 | 136× |
| Explain `decode_matmul.cpp` (`explain --all` + `outline`) | 210 | the kernel plus `decode_fused.py` | 7,252 | 35× |

Over MCP the same questions are smaller still: `shortest_path` 45 tokens, `get_node decode_matmul.cpp` 48 tokens, `get_neighbors Fused` 432 tokens.

The whole code corpus (82 Python/C++ files) is 142,102 tokens. Graphify's own `graphify benchmark` estimates 55.4× fewer tokens per query against reading the full corpus (about 1,605 tokens per query).

Caveat: the graph gives structure (who calls what, where it lives, how files connect) with file and line references. It does not replace reading the code when the question is about implementation details, such as the table layout inside `decode_matmul.cpp`. The practical pattern is to use Graphify to find the few relevant line ranges, then read only those ranges.

## MCP server over stdio

```bash
graphify-mcp --graph ~/graphify-out/tinytens/graphify-out/graph.json --transport stdio
```

A minimal JSON-RPC client started it over stdio. `initialize` answered in 1.55 s with server `graphify` 0.9.138. `tools/list` returned 13 tools:

| Tool | Purpose |
| --- | --- |
| `query_graph` | BFS/DFS search from a question, returns nodes and edges within a token budget |
| `affected` | Reverse traversal: callers, importers and referencing files of a node |
| `get_node` | Details for one node by label or ID |
| `get_neighbors` | Direct neighbors with edge details |
| `shortest_path` | Shortest path between two nodes |
| `get_community` | Nodes in one community |
| `god_nodes` | Most connected nodes |
| `graph_stats` | Node, edge, community and confidence counts |
| `import_cycles` | File-level circular imports |
| `get_section` | Text of a Markdown section |
| `list_prs`, `get_pr_impact`, `triage_prs` | GitHub PR impact tools (need GitHub access; not used) |

Test calls worked: `shortest_path` returned the same 1-hop import as the CLI. `query_graph` for "who calls or constructs Fused" returned only the `Fused` node (69 tokens), so for caller questions an agent should call `affected` or `get_neighbors` instead. The client closed stdin, the server exited with code 0, and no `graphify-mcp` process was left running.

Suggested MCP client config (local, no auth):

```json
{
  "mcpServers": {
    "graphify-tinytens": {
      "command": "/home/jake/graphify/bin/graphify-mcp",
      "args": ["--graph", "/home/jake/graphify-out/tinytens/graphify-out/graph.json", "--transport", "stdio"]
    }
  }
}
```

## Keeping it fresh

After code changes, refresh the snapshot and run `graphify update ~/graphify/src/tinytens` (AST only, no LLM), or rebuild with the extract command above. Query measurements are saved on `tens` in `~/graphify-out/tinytens/measure/`.
