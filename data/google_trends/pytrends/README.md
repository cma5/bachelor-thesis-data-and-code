# Google Trends Data

This folder contains the Google Trends fetch-and-plot script used for
match-related search-interest curves in Germany.

## Files

- `fetch_trends.py`: downloads Google Trends interest data through `pytrends`,
  caches the CSV result, and creates a PDF plot with match-event markers.
- `requirements.txt`: dependencies for the script.

Generated CSV and PDF files are named from the query and local time window, for
example `deutschland_paraguay_hourly_2026-06-29_1800_2026-06-30_1800.csv`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python3 fetch_trends.py --query "Deutschland Paraguay"
```

Useful options:

```bash
# Force a fresh Google Trends request even if a cached CSV exists
python3 fetch_trends.py --query "Deutschland Paraguay" --refresh

# Change the plotted local time window
python3 fetch_trends.py \
  --query "zdf live" \
  --start-time "2026-06-29 18:00" \
  --end-time "2026-06-30 18:00"
```

The script contacts Google Trends and may encounter HTTP 429 rate limiting. It
retries with exponential waits and reuses already downloaded CSV files by
default.
