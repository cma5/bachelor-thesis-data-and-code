#!/usr/bin/env python3
"""Replay timestamped semantic-LLM queries at an adjustable relative speed."""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp has no UTC offset: {value!r}")
    return parsed


def decode_body(body: bytes) -> Any:
    text = body.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def send_query(
    endpoint: str,
    timeframe: str,
    question: str,
    timeout: float,
) -> tuple[int, Any, str | None]:
    # The timeframe is deliberately the first payload field/argument.
    payload = json.dumps(
        {"timeframe": timeframe, "question": question}, ensure_ascii=False
    ).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, decode_body(response.read()), None
    except urllib.error.HTTPError as exc:
        return exc.code, decode_body(exc.read()), str(exc)
    except (urllib.error.URLError, TimeoutError) as exc:
        return 0, None, str(exc)


def completed_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def build_parser() -> argparse.ArgumentParser:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(directory / "replay.csv"))
    parser.add_argument("--output", default=str(directory / "responses.jsonl"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/chat")
    parser.add_argument(
        "--speed",
        type=float,
        default=60.0,
        help="Relative replay speed: 1=real time, 60=one hour per minute",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print scheduled requests immediately without HTTP or waiting",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.speed <= 0:
        raise SystemExit("--speed must be greater than zero")
    if args.delay < 0 or args.timeout <= 0:
        raise SystemExit("--delay must be non-negative and --timeout positive")
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be non-negative")

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    with input_path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise SystemExit(f"No replay events found in {input_path}")
    required = {"timeframe", "query"}
    if missing := required - set(rows[0]):
        raise SystemExit(f"Replay file misses columns: {sorted(missing)}")

    skip = completed_count(output_path) if args.resume else 0
    selected = rows[skip:]
    if args.limit is not None:
        selected = selected[: args.limit]
    if not selected:
        print("No events to replay")
        return

    if args.dry_run:
        for index, row in enumerate(selected, skip + 1):
            print(json.dumps({"sequence": index, "timeframe": row["timeframe"], "question": row["query"]}, ensure_ascii=False))
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    source_origin = parse_time(selected[0]["timeframe"])
    wall_origin = time.monotonic()
    sent = 0
    with output_path.open(mode, encoding="utf-8") as destination:
        for index, row in enumerate(selected, skip + 1):
            source_time = parse_time(row["timeframe"])
            target_elapsed = (source_time - source_origin).total_seconds() / args.speed
            remaining = target_elapsed - (time.monotonic() - wall_origin)
            if remaining > 0:
                time.sleep(remaining)
            if sent and args.delay:
                time.sleep(args.delay)

            sent_at = datetime.now().astimezone()
            started = time.monotonic()
            status, response, error = send_query(
                args.endpoint, row["timeframe"], row["query"], args.timeout
            )
            record = {
                "sequence": index,
                "source_timeframe": row["timeframe"],
                "sent_at": sent_at.isoformat(timespec="milliseconds"),
                "latency_ms": round((time.monotonic() - started) * 1000, 3),
                "source": row.get("source"),
                "phase": row.get("phase"),
                "topic": row.get("topic"),
                "question": row["query"],
                "http_status": status,
                "response": response,
                "error": error,
            }
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")
            destination.flush()
            sent += 1
            print(f"[{index}] HTTP {status}: {row['query']}", flush=True)
            if args.stop_on_error and (error or not 200 <= status < 300):
                raise SystemExit(f"Stopped after request {index}: {error or status}")
    print(f"Saved {sent} responses to {output_path}")


if __name__ == "__main__":
    main()
