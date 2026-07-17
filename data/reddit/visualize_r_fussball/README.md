# Reddit r/fussball Processing

This folder contains scripts and derived artifacts for analyzing `r/fussball`
discussion around Germany vs Paraguay at the FIFA World Cup 2026.

## Files

- `reddit_fussball_posts_full.jsonl`: expanded Reddit thread export.
- `visualize_reddit_comments_match.py`: extracts comments from the JSONL file,
  bins them over time, and writes CSV/plot outputs.
- `extract_reddit_questions.py`: extracts likely German questions from comments
  and labels them as before, during, or after the match.
- `redact_reddit_user_info.py`: recursively redacts usernames, author IDs,
  flair fields, profile links, user mentions, and direct contact details.
- `reddit_comment_plots_8min/`: generated comment-frequency outputs.
- `reddit_questions/`: extracted question outputs and optional batch-filtering
  scripts/results.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Comment Timeline

```bash
python3 visualize_reddit_comments_match.py reddit_fussball_posts_full.jsonl \
  --start-time "2026-06-29 18:00" \
  --end-time "2026-06-30 18:00" \
  --freq 8min \
  --outdir reddit_comment_plots_8min
```

This writes extracted comments, frequency counts, and timeline plots.

## Question Extraction

```bash
python3 extract_reddit_questions.py reddit_fussball_posts_full.jsonl \
  --outdir reddit_questions \
  --bin-minutes 5
```

The output includes `questions_extracted.csv`, `questions_extracted.jsonl`,
`questions_by_phase.csv`, and a question-frequency CSV.

## Redaction

Before sharing raw Reddit exports, create a redacted copy:

```bash
python3 redact_reddit_user_info.py reddit_fussball_posts_full.jsonl
```

By default this writes `reddit_fussball_posts_full_redacted.jsonl`. Use
`--dry-run` to inspect redaction counts without writing a file.

## Optional OpenAI Batch Filtering

The script in `reddit_questions/filter_genuine_questions_batch.py` filters or
rewrites candidate questions with the OpenAI Batch API. It requires
`OPENAI_API_KEY` and the `openai` dependency listed in `requirements.txt`.
