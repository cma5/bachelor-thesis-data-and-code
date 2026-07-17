#!/usr/bin/env python3
"""Create a timestamped Google/Reddit replay file for the semantic LLM."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import random
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Query:
    text: str
    source: str
    topic: str
    kind: str


@dataclass(frozen=True)
class SignalPoint:
    time: datetime
    value: float


@dataclass(frozen=True)
class ReplayEvent:
    timeframe: datetime
    source: str
    phase: str
    topic: str
    query: str
    kind: str
    signal: str
    interest: float | None
    graph_weight: float | None
    source_sequence: int


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp has no UTC offset: {value!r}")
    return parsed


def resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def load_queries(path: Path) -> list[Query]:
    """Safely read the literal ``queries = [...]`` assignment without importing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    value: ast.expr | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "queries"
            for target in node.targets
        ):
            value = node.value
            break
    if value is None:
        raise ValueError(f"No 'queries = [...]' assignment found in {path}")
    raw = ast.literal_eval(value)
    result: list[Query] = []
    for index, item in enumerate(raw, 1):
        if not isinstance(item, tuple) or len(item) != 4:
            raise ValueError(f"Query #{index} is not a four-element tuple")
        text, source, topic, kind = (str(part).strip() for part in item)
        # One input block contains this harmless duplicated prefix.
        if source == "google/google/spiel_allgemein":
            source = "google/spiel_allgemein"
        result.append(Query(text, source, topic, kind))
    return result


def load_signal(path: Path) -> list[SignalPoint]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Empty signal file: {path}") from exc
        if len(header) != 2:
            raise ValueError(f"Expected two CSV columns in {path}, got {header}")
        points = [SignalPoint(parse_time(row[0]), float(row[1])) for row in reader]
    if len(points) < 2:
        raise ValueError(f"Signal file needs at least two rows: {path}")
    if any(right.time <= left.time for left, right in zip(points, points[1:])):
        raise ValueError(f"Signal timestamps are not strictly increasing: {path}")
    return points


def interpolate(at: datetime, points: list[SignalPoint]) -> float:
    """Piecewise-linear interpolation, clamped at both signal endpoints."""
    if at <= points[0].time:
        return points[0].value
    if at >= points[-1].time:
        return points[-1].value
    times = [point.time for point in points]
    right_index = bisect_right(times, at)
    left, right = points[right_index - 1], points[right_index]
    fraction = (at - left.time).total_seconds() / (
        right.time - left.time
    ).total_seconds()
    return left.value + fraction * (right.value - left.value)


def phase_for(at: datetime, match_start: datetime, match_end: datetime) -> str:
    if at < match_start:
        return "before"
    if at < match_end:
        return "during"
    return "after"


def time_grid(start: datetime, end: datetime, seconds: int) -> list[tuple[datetime, datetime]]:
    slots: list[tuple[datetime, datetime]] = []
    cursor = start
    while cursor < end:
        right = min(end, cursor + timedelta(seconds=seconds))
        slots.append((cursor, right))
        cursor = right
    return slots


def pick_weighted_slots(
    slots: list[tuple[datetime, datetime]],
    points: list[SignalPoint],
    count: int,
    rng: random.Random,
) -> list[tuple[datetime, float]]:
    """Sample exact event count from linearly interpolated slot intensities."""
    if count <= 0:
        return []
    weights: list[float] = []
    values: list[float] = []
    for left, right in slots:
        middle = left + (right - left) / 2
        value = max(0.0, interpolate(middle, points))
        values.append(value)
        weights.append(value * (right - left).total_seconds())
    if not any(weights):
        return []
    selected = rng.choices(range(len(slots)), weights=weights, k=count)
    result: list[tuple[datetime, float]] = []
    for index in selected:
        left, right = slots[index]
        offset = rng.random() * (right - left).total_seconds()
        result.append((left + timedelta(seconds=offset), values[index]))
    return sorted(result, key=lambda item: item[0])


def evenly_spaced(
    start: datetime, end: datetime, count: int
) -> Iterable[datetime]:
    if count <= 0:
        return []
    span = end - start
    return (start + span * ((index + 0.5) / count) for index in range(count))


def google_events(
    *,
    queries: list[Query],
    source_name: str,
    signal_name: str,
    signal: list[SignalPoint],
    graph_weight: float,
    start: datetime,
    end: datetime,
    grid_seconds: int,
    output_scale: float,
    match_start: datetime,
    match_end: datetime,
    rng: random.Random,
) -> list[ReplayEvent]:
    bank = [query for query in queries if query.source == source_name]
    if not bank:
        raise ValueError(f"No query bank for {source_name}")
    slots = time_grid(start, end, grid_seconds)
    target = round(graph_weight * output_scale)
    moments = pick_weighted_slots(slots, signal, target, rng)
    events: list[ReplayEvent] = []
    for sequence, (moment, interest) in enumerate(moments, 1):
        query = rng.choice(bank)
        events.append(
            ReplayEvent(
                timeframe=moment,
                source=source_name,
                phase=phase_for(moment, match_start, match_end),
                topic=query.topic,
                query=query.text,
                kind=query.kind,
                signal=signal_name,
                interest=interest,
                graph_weight=graph_weight,
                source_sequence=sequence,
            )
        )
    return events


def reddit_events(
    queries: list[Query],
    phase_windows: dict[str, tuple[datetime, datetime]],
) -> list[ReplayEvent]:
    mapping = {
        "reddit/vor_spiel": "before",
        "reddit/während_spiel": "during",
        "reddit/nach_spiel": "after",
    }
    events: list[ReplayEvent] = []
    sequence = 0
    for source_name, phase in mapping.items():
        bank = [query for query in queries if query.source == source_name]
        if not bank:
            raise ValueError(f"No Reddit queries for {source_name}")
        start, end = phase_windows[phase]
        for moment, query in zip(evenly_spaced(start, end, len(bank)), bank):
            sequence += 1
            events.append(
                ReplayEvent(
                    timeframe=moment,
                    source=source_name,
                    phase=phase,
                    topic=query.topic,
                    query=query.text,
                    kind=query.kind,
                    signal="reddit_sequence",
                    interest=None,
                    graph_weight=None,
                    source_sequence=sequence,
                )
            )
    return events


def write_replay(path: Path, events: list[ReplayEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timeframe",
        "source",
        "phase",
        "topic",
        "query",
        "kind",
        "signal",
        "interest",
        "graph_weight",
        "source_sequence",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for event in sorted(events, key=lambda item: (item.timeframe, item.source)):
            writer.writerow(
                {
                    "timeframe": event.timeframe.isoformat(timespec="milliseconds"),
                    "source": event.source,
                    "phase": event.phase,
                    "topic": event.topic,
                    "query": event.query,
                    "kind": event.kind,
                    "signal": event.signal,
                    "interest": "" if event.interest is None else f"{event.interest:.3f}",
                    "graph_weight": ""
                    if event.graph_weight is None
                    else f"{event.graph_weight:g}",
                    "source_sequence": event.source_sequence,
                }
            )


def create_replay_file(
    config_path: str | Path,
    output_path: str | Path | None = None,
    *,
    seed: int | None = None,
    output_scale: float | None = None,
    grid_seconds: int | None = None,
) -> Path:
    """Create and return the replay CSV path.

    Graph weights are interpreted as exact event budgets for their active
    windows. The interpolated Google Trends values control temporal placement.
    """
    config_path = Path(config_path).resolve()
    config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent
    seed = int(config["seed"] if seed is None else seed)
    output_scale = float(config["output_scale"] if output_scale is None else output_scale)
    grid_seconds = int(config["grid_seconds"] if grid_seconds is None else grid_seconds)
    if output_scale < 0:
        raise ValueError("output_scale must be non-negative")
    if grid_seconds <= 0:
        raise ValueError("grid_seconds must be positive")

    timeline = config["timeline"]
    start = parse_time(timeline["start"])
    match_start = parse_time(timeline["match_start"])
    match_end = parse_time(timeline["match_end"])
    end = parse_time(timeline["end"])
    if not start < match_start < match_end < end:
        raise ValueError("Expected start < match_start < match_end < end")

    queries = load_queries(resolve(base, config["query_file"]))
    rng = random.Random(seed)
    events: list[ReplayEvent] = []
    windows = {
        "all": (start, end),
        "before_during": (start, match_end),
        "after": (match_end, end),
    }
    for graph in config["google_graphs"]:
        active_start, active_end = windows[graph["window"]]
        points = load_signal(resolve(base, graph["signal_file"]))
        if points[0].time > active_start or points[-1].time < active_end:
            raise ValueError(f"Signal {graph['signal_file']} does not cover its active window")
        events.extend(
            google_events(
                queries=queries,
                source_name=graph["query_source"],
                signal_name=graph["name"],
                signal=points,
                graph_weight=float(graph["weight"]),
                start=active_start,
                end=active_end,
                grid_seconds=grid_seconds,
                output_scale=output_scale,
                match_start=match_start,
                match_end=match_end,
                rng=rng,
            )
        )
    events.extend(
        reddit_events(
            queries,
            {
                "before": (start, match_start),
                "during": (match_start, match_end),
                "after": (match_end, end),
            },
        )
    )
    destination = resolve(base, output_path or config["output_file"])
    write_replay(destination, events)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-scale", type=float)
    parser.add_argument(
        "--grid-seconds",
        type=int,
        help="Interpolation/sampling resolution (default from config: 60 seconds)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    path = create_replay_file(
        args.config,
        args.output,
        seed=args.seed,
        output_scale=args.output_scale,
        grid_seconds=args.grid_seconds,
    )
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    print(f"Generated {len(rows)} replay events in {path}")
    print("Sources: " + ", ".join(f"{name}={count}" for name, count in sorted(counts.items())))


if __name__ == "__main__":
    main()
