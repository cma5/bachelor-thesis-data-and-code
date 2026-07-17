#!/usr/bin/env python3
"""Redact Reddit usernames and other user-identifying fields from JSONL exports.

The script preserves the input JSON shape while recursively replacing author
metadata, author flair, user mentions, profile links, and common direct contact
details. It is designed for Reddit thread JSONL files where each line is either
a raw Reddit thread list or a wrapper object containing ``thread_json``.

Example:

    python redact_reddit_user_info.py reddit_fussball_posts_full.jsonl

    python redact_reddit_user_info.py reddit_fussball_posts_full.jsonl \
      --output reddit_fussball_posts_full_redacted.jsonl --dry-run
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


DEFAULT_OUTPUT_SUFFIX = "_redacted"
REDACTED_USER = "[REDACTED_USER]"
REDACTED_USER_ID = "[REDACTED_USER_ID]"
REDACTED_FLAIR = "[REDACTED_FLAIR]"
REDACTED_CONTACT = "[REDACTED_CONTACT]"
REDACTED_URL = "[REDACTED_URL]"

AUTHOR_NAME_KEYS = {
    "author",
    "approved_by",
    "banned_by",
    "mod_reason_by",
    "removed_by",
}

AUTHOR_ID_KEYS = {
    "author_fullname",
}

AUTHOR_FLAIR_KEYS = {
    "author_flair_background_color",
    "author_flair_css_class",
    "author_flair_richtext",
    "author_flair_template_id",
    "author_flair_text",
    "author_flair_text_color",
    "author_flair_type",
}

USER_REPORT_KEYS = {
    "mod_reports",
    "user_reports",
}

PROFILE_URL_RE = re.compile(
    r"https?://(?:old\.|www\.)?reddit\.com/(?:user|u)/[A-Za-z0-9_-]+/?",
    re.IGNORECASE,
)
USER_MENTION_RE = re.compile(r"(?<![\w/])/?u/[A-Za-z0-9_-]{3,20}\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d[\d\s()./-]{7,}\d)(?!\w)"
)


def default_output_path(input_path):
    return input_path.with_name(
        f"{input_path.stem}{DEFAULT_OUTPUT_SUFFIX}{input_path.suffix}"
    )


def collect_author_values(node, values):
    """Collect explicit Reddit author names/ids before text redaction."""
    if isinstance(node, list):
        for item in node:
            collect_author_values(item, values)
        return

    if not isinstance(node, dict):
        return

    for key, value in node.items():
        if key in AUTHOR_NAME_KEYS | AUTHOR_ID_KEYS and isinstance(value, str):
            if value and value not in {"[deleted]", "AutoModerator"}:
                values.add(value)
        if isinstance(value, (dict, list)):
            collect_author_values(value, values)


def compile_author_value_re(author_values):
    escaped = [
        re.escape(value)
        for value in sorted(author_values, key=len, reverse=True)
        if len(value) >= 3
    ]
    if not escaped:
        return None
    return re.compile(r"(?<![\w-])(?:" + "|".join(escaped) + r")(?![\w-])")


def redact_text(value, author_value_re, stats):
    original = value
    value = PROFILE_URL_RE.sub(REDACTED_URL, value)
    value = USER_MENTION_RE.sub(REDACTED_USER, value)
    value = EMAIL_RE.sub(REDACTED_CONTACT, value)
    value = IPV4_RE.sub(REDACTED_CONTACT, value)
    value = PHONE_RE.sub(REDACTED_CONTACT, value)

    if author_value_re is not None:
        value = author_value_re.sub(REDACTED_USER, value)

    if value != original:
        stats["strings_with_inline_redactions"] += 1
    return value


def redact_node(node, author_value_re, stats):
    if isinstance(node, list):
        return [redact_node(item, author_value_re, stats) for item in node]

    if not isinstance(node, dict):
        if isinstance(node, str):
            return redact_text(node, author_value_re, stats)
        return node

    redacted = {}
    for key, value in node.items():
        if key in AUTHOR_NAME_KEYS:
            redacted[key] = None if value is None else REDACTED_USER
            stats[f"field:{key}"] += 1
            continue

        if key in AUTHOR_ID_KEYS:
            redacted[key] = None if value is None else REDACTED_USER_ID
            stats[f"field:{key}"] += 1
            continue

        if key in AUTHOR_FLAIR_KEYS:
            if isinstance(value, list):
                redacted[key] = []
            elif value is None:
                redacted[key] = None
            else:
                redacted[key] = REDACTED_FLAIR
            stats[f"field:{key}"] += 1
            continue

        if key in USER_REPORT_KEYS:
            redacted[key] = []
            stats[f"field:{key}"] += 1
            continue

        redacted[key] = redact_node(value, author_value_re, stats)

    return redacted


def iter_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                yield line_number, None
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in line {line_number}: {exc.msg} at column {exc.colno}"
                ) from exc


def redact_jsonl(input_path, output_path, dry_run=False):
    author_values = set()
    non_empty_lines = 0
    for _, record in iter_jsonl(input_path):
        if record is None:
            continue
        non_empty_lines += 1
        collect_author_values(record, author_values)

    author_value_re = compile_author_value_re(author_values)
    stats = Counter()
    stats["lines"] = non_empty_lines
    stats["unique_author_values_found"] = len(author_values)

    if dry_run:
        for _, record in iter_jsonl(input_path):
            if record is not None:
                redact_node(record, author_value_re, stats)
        return stats

    with output_path.open("w", encoding="utf-8") as output:
        for _, record in iter_jsonl(input_path):
            if record is None:
                output.write("\n")
                continue
            redacted = redact_node(record, author_value_re, stats)
            output.write(json.dumps(redacted, ensure_ascii=False, separators=(",", ":")))
            output.write("\n")

    return stats


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Redact Reddit usernames and other user-identifying information."
    )
    parser.add_argument("input", type=Path, help="Input Reddit JSONL file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output JSONL file. Defaults to INPUT_stem_redacted.jsonl",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be redacted without writing an output file",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output file",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    input_path = args.input
    output_path = args.output or default_output_path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not args.dry_run and output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_path} already exists; pass --overwrite to replace it"
        )

    stats = redact_jsonl(input_path, output_path, dry_run=args.dry_run)
    print(f"Read {stats['lines']:,} JSONL records from {input_path}")
    print(f"Found {stats['unique_author_values_found']:,} explicit author values")
    if args.dry_run:
        print("Dry run only; no file written")
    else:
        print(f"Wrote redacted JSONL to {output_path}")
    print("Redaction summary:")
    for key, count in sorted(stats.items()):
        if key in {"lines", "unique_author_values_found"}:
            continue
        print(f"  {key}: {count:,}")


if __name__ == "__main__":
    main()
