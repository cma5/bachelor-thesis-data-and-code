#!/usr/bin/env python3
"""Extract likely questions from expanded Reddit thread JSONL.

The default time boundaries match Germany vs Paraguay on 29/30 June 2026:

* analysis start: 2026-06-29 18:02:51 Europe/Berlin
* kickoff:        2026-06-29 22:30:00 Europe/Berlin
* game end:       2026-06-30 01:28:00 Europe/Berlin
* analysis end:   2026-07-01 09:59:41 Europe/Berlin

Every extracted question is labelled ``before``, ``during``, or ``after``.
The script accepts both raw JSONL thread records and the optional
``{"source": ..., "thread_json": [...]}`` wrapper.

Example:

    python extract_reddit_questions.py reddit_fussball_posts_full.jsonl \
      --outdir reddit_questions --bin-minutes 5
"""

import argparse
import csv
import html
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


DEFAULT_TIMEZONE = "Europe/Berlin"
DEFAULT_ANALYSIS_START = "2026-06-29 18:02:51"
DEFAULT_KICKOFF = "2026-06-29 22:30:00"
DEFAULT_GAME_END = "2026-06-30 01:28:00"
DEFAULT_ANALYSIS_END = "2026-07-01 09:59:41"

QUESTION_WORD_RE = re.compile(
    r"^(?:aber\s+|also\s+|und\s+|oder\s+|mal\s+)*"
    r"(?:wer|wen|wem|wessen|was|wann|wo|wohin|woher|warum|wieso|weshalb|"
    r"wie|welch(?:e|er|es|en|em)|wieviel|wie\s+viel|wie\s+viele)\b",
    re.IGNORECASE,
)

YES_NO_RE = re.compile(
    r"^(?:aber\s+|also\s+|und\s+|oder\s+|mal\s+)*"
    r"(?:ist|sind|war|waren|wäre|wären|hat|haben|hatte|hatten|kann|können|"
    r"konnte|konnten|könnte|könnten|soll|sollen|sollte|sollten|muss|müssen|"
    r"müsste|müssten|darf|dürfen|wird|werden|würde|würden|gibt|gab|geht|"
    r"ging|kommt|kam|macht|meint|glaubt|denkt|findet|kennt|weiß|wisst|"
    r"habt|seid|könnt|wollt)\b",
    re.IGNORECASE,
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
WHITESPACE_RE = re.compile(r"\s+")

OUTPUT_FIELDS = [
    "phase",
    "created_datetime_local",
    "created_datetime_utc",
    "question",
    "detection",
    "confidence",
    "comment_fullname",
    "comment_id",
    "submission_id",
    "submission_title",
    "author",
    "score",
    "parent_id",
    "permalink",
    "source_line",
]


def parse_local_datetime(value, timezone):
    """Parse an ISO-like value and return it in the requested timezone."""
    tz = ZoneInfo(timezone)
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=tz)
    return parsed.astimezone(tz)


def validate_boundaries(analysis_start, kickoff, game_end, analysis_end):
    if not analysis_start <= kickoff < game_end <= analysis_end:
        raise ValueError(
            "Times must satisfy: analysis-start <= kickoff < game-end <= analysis-end"
        )


def iter_comment_things(node):
    """Recursively yield Reddit ``t1`` objects without traversing twice."""
    if isinstance(node, list):
        for item in node:
            yield from iter_comment_things(item)
        return
    if not isinstance(node, dict):
        return

    kind = node.get("kind")
    data = node.get("data", {})
    if kind == "t1" and isinstance(data, dict):
        yield node
        replies = data.get("replies")
        if isinstance(replies, dict):
            yield from iter_comment_things(replies)
        return
    if kind == "Listing" and isinstance(data, dict):
        yield from iter_comment_things(data.get("children", []))
        return

    for value in node.values():
        if isinstance(value, (dict, list)):
            yield from iter_comment_things(value)


def submission_metadata(thread_json):
    try:
        data = thread_json[0]["data"]["children"][0]["data"]
        return data.get("name"), data.get("title")
    except (IndexError, KeyError, TypeError):
        return None, None


def clean_body(body):
    """Remove quoted Markdown and normalize text before sentence splitting."""
    if not isinstance(body, str):
        return ""
    unquoted_lines = [
        line for line in html.unescape(body).splitlines() if not line.lstrip().startswith(">")
    ]
    text = "\n".join(unquoted_lines)
    text = MARKDOWN_LINK_RE.sub(r"\1", text)
    text = URL_RE.sub("", text)
    return text.strip()


def normalize_candidate(text):
    text = text.strip(" \t\r\n-*•_`\"'“”„")
    return WHITESPACE_RE.sub(" ", text).strip()


def question_classification(sentence):
    """Return (detection, confidence), or None when text is not question-like."""
    if sentence.endswith("?") or "?" in sentence:
        if QUESTION_WORD_RE.search(sentence):
            return "question_mark+question_word", "high"
        if YES_NO_RE.search(sentence):
            return "question_mark+verb_first", "high"
        return "question_mark", "high"
    if QUESTION_WORD_RE.search(sentence):
        return "question_word_without_mark", "medium"
    if YES_NO_RE.search(sentence):
        return "verb_first_without_mark", "medium"
    return None


def extract_questions(body, include_implicit=True, min_chars=4, max_chars=500):
    """Return unique question-like sentences from one comment body."""
    text = clean_body(body)
    if not text:
        return []

    results = []
    seen = set()
    for piece in SENTENCE_SPLIT_RE.split(text):
        sentence = normalize_candidate(piece)
        if not min_chars <= len(sentence) <= max_chars:
            continue
        classification = question_classification(sentence)
        if classification is None:
            continue
        detection, confidence = classification
        if not include_implicit and "without_mark" in detection:
            continue
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        results.append((sentence, detection, confidence))
    return results


def phase_for(timestamp, kickoff, game_end):
    if timestamp < kickoff:
        return "before"
    if timestamp <= game_end:
        return "during"
    return "after"


def floor_to_bin(timestamp, minutes):
    """Floor an aware datetime to a local wall-clock minute bin."""
    midnight = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed_seconds = int((timestamp - midnight).total_seconds())
    bin_seconds = minutes * 60
    return midnight + timedelta(seconds=elapsed_seconds - elapsed_seconds % bin_seconds)


def read_questions(
    input_path,
    timezone,
    analysis_start,
    kickoff,
    game_end,
    analysis_end,
    include_implicit,
):
    tz = ZoneInfo(timezone)
    rows = []
    seen_comments = set()
    comment_counts = Counter()
    comments_with_questions = Counter()
    threads_read = 0

    with Path(input_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc.msg} at column {exc.colno}"
                ) from exc

            thread_json = record.get("thread_json") if isinstance(record, dict) else record
            if not isinstance(thread_json, list):
                raise ValueError(
                    f"Line {line_number} is not a Reddit thread JSON or thread_json wrapper"
                )

            threads_read += 1
            submission_id, submission_title = submission_metadata(thread_json)
            for thing in iter_comment_things(thread_json):
                data = thing.get("data", {})
                comment_id = data.get("id")
                fullname = data.get("name") or (f"t1_{comment_id}" if comment_id else None)
                if not fullname or fullname in seen_comments:
                    continue
                seen_comments.add(fullname)

                try:
                    created_utc = float(data["created_utc"])
                except (KeyError, TypeError, ValueError):
                    continue
                created_local = datetime.fromtimestamp(created_utc, tz=ZoneInfo("UTC")).astimezone(tz)
                if created_local < analysis_start or created_local > analysis_end:
                    continue

                phase = phase_for(created_local, kickoff, game_end)
                comment_counts[phase] += 1
                found = extract_questions(data.get("body"), include_implicit=include_implicit)
                if found:
                    comments_with_questions[phase] += 1

                for question, detection, confidence in found:
                    rows.append(
                        {
                            "phase": phase,
                            "created_datetime_local": created_local.isoformat(),
                            "created_datetime_utc": datetime.fromtimestamp(
                                created_utc, tz=ZoneInfo("UTC")
                            ).isoformat(),
                            "question": question,
                            "detection": detection,
                            "confidence": confidence,
                            "comment_fullname": fullname,
                            "comment_id": comment_id,
                            "submission_id": submission_id or data.get("link_id"),
                            "submission_title": submission_title,
                            "author": data.get("author"),
                            "score": data.get("score"),
                            "parent_id": data.get("parent_id"),
                            "permalink": data.get("permalink"),
                            "source_line": line_number,
                            "_created_local": created_local,
                        }
                    )

    rows.sort(key=lambda row: row["_created_local"])
    return rows, comment_counts, comments_with_questions, threads_read


def write_questions_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in OUTPUT_FIELDS})


def write_questions_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            record = {field: row.get(field) for field in OUTPUT_FIELDS}
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_summary_csv(path, rows, comment_counts, comments_with_questions):
    question_counts = Counter(row["phase"] for row in rows)
    fields = [
        "phase",
        "comments",
        "comments_with_questions",
        "questions",
        "questions_per_100_comments",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for phase in ("before", "during", "after"):
            comments = comment_counts[phase]
            writer.writerow(
                {
                    "phase": phase,
                    "comments": comments,
                    "comments_with_questions": comments_with_questions[phase],
                    "questions": question_counts[phase],
                    "questions_per_100_comments": (
                        round(question_counts[phase] / comments * 100, 3) if comments else 0
                    ),
                }
            )


def write_frequency_csv(path, rows, analysis_start, analysis_end, bin_minutes):
    counts = defaultdict(int)
    for row in rows:
        counts[(floor_to_bin(row["_created_local"], bin_minutes), row["phase"])] += 1

    fields = ["time_local", "before", "during", "after", "total_questions"]
    step = timedelta(minutes=bin_minutes)
    cursor = floor_to_bin(analysis_start, bin_minutes)
    final_bin = floor_to_bin(analysis_end, bin_minutes)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        while cursor <= final_bin:
            phase_counts = {
                phase: counts[(cursor, phase)] for phase in ("before", "during", "after")
            }
            writer.writerow(
                {
                    "time_local": cursor.isoformat(),
                    **phase_counts,
                    "total_questions": sum(phase_counts.values()),
                }
            )
            cursor += step


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract and phase-label German questions from expanded Reddit JSONL."
    )
    parser.add_argument("input_jsonl", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path("reddit_questions"))
    parser.add_argument("--timezone", default=DEFAULT_TIMEZONE)
    parser.add_argument("--analysis-start", default=DEFAULT_ANALYSIS_START)
    parser.add_argument("--kickoff", default=DEFAULT_KICKOFF)
    parser.add_argument("--game-end", default=DEFAULT_GAME_END)
    parser.add_argument("--analysis-end", default=DEFAULT_ANALYSIS_END)
    parser.add_argument("--bin-minutes", type=int, default=5)
    parser.add_argument(
        "--explicit-only",
        action="store_true",
        help="Keep only sentences containing a question mark; omit likely unpunctuated questions.",
    )
    args = parser.parse_args()
    if args.bin_minutes < 1 or args.bin_minutes > 1440:
        parser.error("--bin-minutes must be between 1 and 1440")
    return args


def main():
    args = parse_args()
    try:
        analysis_start = parse_local_datetime(args.analysis_start, args.timezone)
        kickoff = parse_local_datetime(args.kickoff, args.timezone)
        game_end = parse_local_datetime(args.game_end, args.timezone)
        analysis_end = parse_local_datetime(args.analysis_end, args.timezone)
        validate_boundaries(analysis_start, kickoff, game_end, analysis_end)
    except (ValueError, KeyError) as exc:
        raise SystemExit(f"Invalid time configuration: {exc}") from exc

    args.outdir.mkdir(parents=True, exist_ok=True)

    rows, comment_counts, comments_with_questions, threads_read = read_questions(
        args.input_jsonl,
        args.timezone,
        analysis_start,
        kickoff,
        game_end,
        analysis_end,
        include_implicit=not args.explicit_only,
    )

    questions_csv = args.outdir / "questions_extracted.csv"
    questions_jsonl = args.outdir / "questions_extracted.jsonl"
    summary_csv = args.outdir / "questions_by_phase.csv"
    frequency_csv = args.outdir / f"question_frequency_{args.bin_minutes}min.csv"

    write_questions_csv(questions_csv, rows)
    write_questions_jsonl(questions_jsonl, rows)
    write_summary_csv(summary_csv, rows, comment_counts, comments_with_questions)
    write_frequency_csv(
        frequency_csv,
        rows,
        analysis_start,
        analysis_end,
        args.bin_minutes,
    )

    question_counts = Counter(row["phase"] for row in rows)
    print(f"Threads read: {threads_read:,}")
    print(f"Unique comments in range: {sum(comment_counts.values()):,}")
    print(f"Questions extracted: {len(rows):,}")
    for phase in ("before", "during", "after"):
        print(
            f"  {phase}: {question_counts[phase]:,} questions from "
            f"{comment_counts[phase]:,} comments"
        )
    print("Created:")
    for path in (questions_csv, questions_jsonl, summary_csv, frequency_csv):
        print(path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        sys.exit(1)
