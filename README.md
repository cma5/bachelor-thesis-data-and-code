# Bachelor Thesis Data and Code

This repository contains the supplemental data, scripts, benchmark logs, and
prototype system components for the bachelor thesis. The project is organized
as a set of small, reproducible work areas rather than one installable Python
package.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `system/expanded_cache_architecture/` | Global Caching Server: FastAPI prototype for the expanded semantic intent-cache architecture with exact matching, semantic judging, static answers, and dynamic MCP routes. |
| `system/mcp/` | Local JSON-backed FIFA World Cup 2026 MCP server used by the cache prototype. |
| `system/semantic-llm-replay/` | Replay generator and HTTP replay runner for benchmark traffic. |
| `benchmark-analysis/` | Reproducible analysis of benchmark JSONL logs, including routing, latency, token, cost, and semantic-hit quality summaries. |
| `benchmark-analysis/evaluation/` | Final routing and latency figures plus a short explanation of the evaluated routes. |
| `data/google_trends/pytrends/` | Google Trends download and plotting script for match-related search interest. |
| `data/reddit/visualize_r_fussball/` | Reddit comment extraction, question extraction, redaction, and visualization scripts for `r/fussball` data. |

## Setup

Use a separate virtual environment per work area when possible. Most folders
with executable Python scripts have their own `requirements.txt` because the
prototype server, analysis scripts, Google Trends tooling, and Reddit tooling
have different dependency profiles.

Example:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r benchmark-analysis/requirements.txt
```

For the FastAPI cache prototype:

```bash
cd system/expanded_cache_architecture
pip install -r requirements.txt
```

Some scripts need external services or credentials:

- `system/expanded_cache_architecture/` requires `OPENAI_API_KEY` unless mock
  generation is enabled.
- `data/google_trends/pytrends/` contacts Google Trends through `pytrends`.
- `data/reddit/visualize_r_fussball/reddit_questions/filter_genuine_questions_batch.py`
  uses the OpenAI Batch API.

## Main Workflows

### Run the cache prototype

See `system/expanded_cache_architecture/README.md` for the request flow,
environment variables, and FastAPI startup notes. The companion MCP server is
documented in `system/mcp/README.md`.

### Generate and replay benchmark traffic

```bash
cd system/semantic-llm-replay
python3 generate_replay.py
python3 replay.py --endpoint http://127.0.0.1:8000/chat --speed 60
```

The replay package writes JSONL response logs that can be analyzed later.

### Analyze benchmark results

```bash
cd benchmark-analysis
pip install -r requirements.txt
python3 benchmark_analysis.py \
  --short 'upload/responses_16-22(1).jsonl' \
  --long upload/responses-17.02.jsonl \
  --annotations analysis_output/semantic_hit_annotation.csv \
  --out analysis_output
```

The generated summary lives in `analysis_output/summary.json`; the evaluated
route figures are in `evaluation/`.

### Prepare Reddit-derived data

```bash
cd data/reddit/visualize_r_fussball
pip install -r requirements.txt
python3 visualize_reddit_comments_match.py reddit_fussball_posts_full.jsonl
python3 extract_reddit_questions.py reddit_fussball_posts_full.jsonl
```

Use `redact_reddit_user_info.py` before sharing raw Reddit exports outside the
local analysis context.

### Fetch Google Trends data

```bash
cd data/google_trends/pytrends
pip install -r requirements.txt
python3 fetch_trends.py --query "Deutschland Paraguay"
```

The script caches successful CSV downloads and creates a PDF plot for the
requested time window.

## Documentation and Requirements Coverage

The following work areas include local documentation and dependency files:

- `benchmark-analysis/README.md`
- `benchmark-analysis/evaluation/README.md`
- `benchmark-analysis/requirements.txt`
- `data/google_trends/pytrends/README.md`
- `data/google_trends/pytrends/requirements.txt`
- `data/reddit/visualize_r_fussball/README.md`
- `data/reddit/visualize_r_fussball/requirements.txt`
- `system/expanded_cache_architecture/README.md`
- `system/expanded_cache_architecture/requirements.txt`
- `system/mcp/README.md`
- `system/mcp/requirements.txt`
- `system/semantic-llm-replay/README.md`
- `system/semantic-llm-replay/requirements.txt`

Large JSONL, CSV, PDF, PNG, and ZIP files are data or generated artifacts. They
are intentionally documented from the nearest workflow folder rather than with
one README per output directory.
