#!/usr/bin/env python3
"""Reproducible analysis of the semantic-cache benchmark JSONL logs.

The short run contains real gpt-5.4-mini answer generations.  The long run
uses mocked answer generation, but real embedding/judge/planner calls.  The
first part of the long run is excluded because it reused the cache populated by
the short run.  By default, the cutoff equals the largest sequence number in
the short run (542 for the supplied data).

No credentials are read or written by this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np


HIT_SOURCES = {
    "exact_cache",
    "exact_mcp",
    "semantic_judge_cache",
    "semantic_judge_mcp",
}
EXACT_SOURCES = {"exact_cache", "exact_mcp"}
SEMANTIC_SOURCES = {"semantic_judge_cache", "semantic_judge_mcp"}
STATIC_HIT_SOURCES = {"exact_cache", "semantic_judge_cache"}
DYNAMIC_HIT_SOURCES = {"exact_mcp", "semantic_judge_mcp"}
CREATION_SOURCES = {"llm", "mcp_route_created", "mcp_static_fallback"}

# Official list prices per 1M tokens, retrieved 2026-07-16.  Pricing is kept
# explicit so a later rerun can update it without touching the calculations.
PRICES = {
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    "gpt-5-nano": {"input": 0.05, "cached_input": 0.005, "output": 0.40},
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
    return rows


def response_source(row: dict) -> str:
    response = row.get("response") or {}
    return response.get("source") or "no_response"


def api_requests(row: dict) -> list[dict]:
    response = row.get("response") or {}
    profiling = response.get("profiling") or {}
    return profiling.get("api_requests") or []


def usages(row: dict) -> list[dict]:
    output = []
    for request in api_requests(row):
        for item in request.get("token_usage") or []:
            usage = item.get("usage") or {}
            output.append(
                {
                    "api": request.get("name", "unknown"),
                    "label": item.get("label", "unknown"),
                    "prompt": int(usage.get("prompt_tokens") or 0),
                    "completion": int(usage.get("completion_tokens") or 0),
                    "total": int(usage.get("total_tokens") or 0),
                    "cached": int(usage.get("cached_tokens") or 0),
                    "reasoning": int(usage.get("reasoning_tokens") or 0),
                }
            )
    return output


def model_for_api(api_name: str) -> str:
    if api_name == "openai.chat.completions.generate_answer":
        return "gpt-5.4-mini"
    return "gpt-5-nano"


def usage_cost(usage: dict) -> float:
    model = model_for_api(usage["api"])
    price = PRICES[model]
    uncached = max(usage["prompt"] - usage["cached"], 0)
    return (
        uncached * price["input"]
        + usage["cached"] * price["cached_input"]
        + usage["completion"] * price["output"]
    ) / 1_000_000


def row_cost(row: dict) -> float:
    return sum(usage_cost(item) for item in usages(row))


def row_completion_tokens(row: dict, api_contains: str | None = None) -> int:
    selected = usages(row)
    if api_contains:
        selected = [item for item in selected if api_contains in item["api"]]
    return sum(item["completion"] for item in selected)


def quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p90": None, "p95": None, "p99": None}
    data = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(data)),
        "p50": float(np.quantile(data, 0.50)),
        "p90": float(np.quantile(data, 0.90)),
        "p95": float(np.quantile(data, 0.95)),
        "p99": float(np.quantile(data, 0.99)),
    }


def mode_for_row(row: dict) -> str | None:
    source = response_source(row)
    if source in STATIC_HIT_SOURCES or source in {"llm", "mcp_static_fallback"}:
        return "static"
    if source in DYNAMIC_HIT_SOURCES or source == "mcp_route_created":
        return "dynamic"
    return None


def creation_map(short_rows: list[dict], long_rows: list[dict]) -> dict[int, dict]:
    """First observed creation per intent, preferring the real short run."""
    result: dict[int, dict] = {}
    for origin, rows in (("short_real", short_rows), ("long_mock_chat", long_rows)):
        for row in rows:
            if response_source(row) not in CREATION_SOURCES:
                continue
            response = row.get("response") or {}
            intent_id = response.get("intent_id")
            if intent_id is None or intent_id in result:
                continue
            result[int(intent_id)] = {
                "origin": origin,
                "row": row,
                "mode": mode_for_row(row),
                "latency_ms": float(row.get("latency_ms") or 0.0),
                "cost_usd": row_cost(row),
                "completion_tokens": row_completion_tokens(row),
                "planner_completion_tokens": row_completion_tokens(row, "mcp_planner"),
                "answer_completion_tokens": row_completion_tokens(row, "generate_answer"),
                "has_real_answer_tokens": origin == "short_real"
                and any("generate_answer" in item["api"] for item in usages(row)),
            }
    return result


def pct(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else 100.0 * numerator / denominator


def round_or_none(value: float | None, digits: int = 4):
    return None if value is None else round(value, digits)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--short", type=Path, default=Path("upload/responses_16-22(1).jsonl"))
    parser.add_argument("--long", type=Path, default=Path("upload/responses-17.02.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("analysis_output"))
    parser.add_argument("--cutoff", type=int, default=None)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="Optional completed semantic-hit annotation CSV.",
    )
    args = parser.parse_args()

    short_rows = load_jsonl(args.short)
    long_rows = load_jsonl(args.long)
    cutoff = args.cutoff if args.cutoff is not None else max(row["sequence"] for row in short_rows)
    evaluation_rows = [row for row in long_rows if int(row["sequence"]) > cutoff]
    valid_rows = [
        row
        for row in evaluation_rows
        if int(row.get("http_status") or 0) < 400 and response_source(row) != "no_response"
    ]
    args.out.mkdir(parents=True, exist_ok=True)

    source_counts = Counter(response_source(row) for row in evaluation_rows)
    path_rows = []
    for source, count in sorted(source_counts.items(), key=lambda item: (-item[1], item[0])):
        group = [row for row in evaluation_rows if response_source(row) == source]
        latency = quantiles([float(row["latency_ms"]) for row in group])
        path_rows.append(
            {
                "source": source,
                "n": count,
                "share_valid_pct": round_or_none(pct(count, len(valid_rows)), 3),
                "latency_mean_ms": round_or_none(latency["mean"], 3),
                "latency_p50_ms": round_or_none(latency["p50"], 3),
                "latency_p90_ms": round_or_none(latency["p90"], 3),
                "latency_p95_ms": round_or_none(latency["p95"], 3),
                "latency_p99_ms": round_or_none(latency["p99"], 3),
            }
        )
    write_csv(
        args.out / "latency_by_path.csv",
        path_rows,
        [
            "source",
            "n",
            "share_valid_pct",
            "latency_mean_ms",
            "latency_p50_ms",
            "latency_p90_ms",
            "latency_p95_ms",
            "latency_p99_ms",
        ],
    )

    creation = creation_map(short_rows, long_rows)
    real_static_creations = [
        item for item in creation.values() if item["mode"] == "static" and item["has_real_answer_tokens"]
    ]
    real_creation_costs = [item["cost_usd"] for item in real_static_creations]
    real_answer_tokens = [item["answer_completion_tokens"] for item in real_static_creations]
    real_static_latencies = [item["latency_ms"] for item in real_static_creations]
    dynamic_creations = [item for item in creation.values() if item["mode"] == "dynamic"]
    dynamic_costs = [item["cost_usd"] for item in dynamic_creations if item["cost_usd"] > 0]
    dynamic_tokens = [item["completion_tokens"] for item in dynamic_creations if item["completion_tokens"] > 0]
    dynamic_latencies = [item["latency_ms"] for item in dynamic_creations]
    real_answer_usages = [
        item
        for row in short_rows
        for item in usages(row)
        if item["api"] == "openai.chat.completions.generate_answer"
    ]
    real_answer_costs = [usage_cost(item) for item in real_answer_usages]

    fallback = {
        "static_cost": median(real_creation_costs),
        "static_answer_tokens": median(real_answer_tokens),
        "static_total_tokens": median([item["completion_tokens"] for item in real_static_creations]),
        "static_latency": median(real_static_latencies),
        "answer_only_cost": median(real_answer_costs),
        "dynamic_cost": median(dynamic_costs),
        "dynamic_total_tokens": median(dynamic_tokens),
        "dynamic_latency": median(dynamic_latencies),
    }

    hits = [row for row in valid_rows if response_source(row) in HIT_SOURCES]
    savings_records = []
    for row in hits:
        response = row.get("response") or {}
        intent_id = response.get("intent_id")
        mode = mode_for_row(row)
        original = creation.get(int(intent_id)) if intent_id is not None else None
        actual_cost = row_cost(row)
        actual_completion = row_completion_tokens(row)
        actual_latency = float(row.get("latency_ms") or 0.0)

        direct_complete = bool(
            original
            and (
                mode == "dynamic"
                or (mode == "static" and original["has_real_answer_tokens"])
            )
        )
        if direct_complete:
            baseline_cost = original["cost_usd"]
            baseline_completion = original["completion_tokens"]
            baseline_answer_completion = original["answer_completion_tokens"]
            baseline_latency = original["latency_ms"]
        elif mode == "static":
            baseline_cost = fallback["static_cost"]
            baseline_completion = fallback["static_total_tokens"]
            baseline_answer_completion = fallback["static_answer_tokens"]
            baseline_latency = fallback["static_latency"]
        else:
            baseline_cost = fallback["dynamic_cost"]
            baseline_completion = fallback["dynamic_total_tokens"]
            baseline_answer_completion = 0
            baseline_latency = fallback["dynamic_latency"]

        savings_records.append(
            {
                "sequence": row["sequence"],
                "source": response_source(row),
                "intent_id": intent_id,
                "mode": mode,
                "direct_complete": direct_complete,
                "actual_cost_usd": actual_cost,
                "baseline_cost_usd": baseline_cost,
                "saved_cost_usd": baseline_cost - actual_cost,
                "actual_completion_tokens": actual_completion,
                "baseline_completion_tokens": baseline_completion,
                "saved_completion_tokens": baseline_completion - actual_completion,
                "baseline_answer_completion_tokens": baseline_answer_completion,
                "actual_latency_ms": actual_latency,
                "baseline_latency_ms": baseline_latency,
                "saved_latency_ms": baseline_latency - actual_latency,
            }
        )

    write_csv(
        args.out / "hit_savings_by_request.csv",
        savings_records,
        list(savings_records[0].keys()) if savings_records else [],
    )

    hit_groups = []
    for source in sorted(HIT_SOURCES):
        group = [item for item in savings_records if item["source"] == source]
        if not group:
            continue
        direct = [item for item in group if item["direct_complete"]]
        hit_groups.append(
            {
                "source": source,
                "n": len(group),
                "direct_coverage_pct": round_or_none(pct(len(direct), len(group)), 2),
                "estimated_saved_completion_tokens": round(sum(item["saved_completion_tokens"] for item in group)),
                "estimated_saved_cost_usd": round(sum(item["saved_cost_usd"] for item in group), 6),
                "median_latency_saving_pct": round_or_none(
                    median(
                        [
                            100.0 * item["saved_latency_ms"] / item["baseline_latency_ms"]
                            for item in group
                            if item["baseline_latency_ms"] > 0
                        ]
                    ),
                    2,
                ),
            }
        )
    write_csv(
        args.out / "savings_by_hit_path.csv",
        hit_groups,
        [
            "source",
            "n",
            "direct_coverage_pct",
            "estimated_saved_completion_tokens",
            "estimated_saved_cost_usd",
            "median_latency_saving_pct",
        ],
    )

    annotation_rows = []
    for row in valid_rows:
        if response_source(row) not in SEMANTIC_SOURCES:
            continue
        response = row.get("response") or {}
        candidates = (response.get("profiling") or {}).get("semantic_candidates") or []
        selected_intent = response.get("intent_id")
        selected = next(
            (candidate for candidate in candidates if candidate.get("intent_id") == selected_intent),
            candidates[0] if candidates else {},
        )
        annotation_rows.append(
            {
                "sequence": row.get("sequence"),
                "phase": row.get("phase"),
                "topic": row.get("topic"),
                "question": row.get("question"),
                "selected_intent_id": selected_intent,
                "matched_question": selected.get("matched_question", ""),
                "similarity": selected.get("similarity", ""),
                "judge_confidence": (response.get("profiling") or {}).get("semantic_judge_confidence", ""),
                "response_source": response_source(row),
                "same_intent_1_0": "",
                "cached_answer_usable_1_0": "",
                "comment": "",
            }
        )
    write_csv(
        args.out / "semantic_hit_annotation_template.csv",
        annotation_rows,
        [
            "sequence",
            "phase",
            "topic",
            "question",
            "selected_intent_id",
            "matched_question",
            "similarity",
            "judge_confidence",
            "response_source",
            "same_intent_1_0",
            "cached_answer_usable_1_0",
            "comment",
        ],
    )
    completed_annotations = None
    if args.annotations is not None:
        with args.annotations.open("r", newline="", encoding="utf-8-sig") as handle:
            completed_annotations = list(csv.DictReader(handle))
        expected_sequences = {int(row["sequence"]) for row in annotation_rows}
        actual_sequences = {int(row["sequence"]) for row in completed_annotations}
        if len(completed_annotations) != len(annotation_rows) or actual_sequences != expected_sequences:
            raise ValueError(
                "Annotation rows do not match the semantic hits in the evaluated long run."
            )
        invalid_labels = [
            row.get("sequence")
            for row in completed_annotations
            if (row.get("same_intent_1_0") or "").strip() not in {"0", "1"}
        ]
        if invalid_labels:
            raise ValueError(f"Missing or invalid same-intent labels: {invalid_labels[:10]}")

    short_valid = [row for row in short_rows if row.get("response") is not None]
    short_token_totals = defaultdict(int)
    short_costs = defaultdict(float)
    for row in short_valid:
        for item in usages(row):
            model = model_for_api(item["api"])
            short_token_totals[f"{model}_prompt"] += item["prompt"]
            short_token_totals[f"{model}_cached_prompt"] += item["cached"]
            short_token_totals[f"{model}_completion"] += item["completion"]
            short_token_totals[f"{model}_reasoning"] += item["reasoning"]
            short_costs[model] += usage_cost(item)

    total_saved_completion = sum(item["saved_completion_tokens"] for item in savings_records)
    total_baseline_completion = sum(item["baseline_completion_tokens"] for item in savings_records)
    total_saved_cost = sum(item["saved_cost_usd"] for item in savings_records)
    total_baseline_cost = sum(item["baseline_cost_usd"] for item in savings_records)
    total_latency_saved = sum(item["saved_latency_ms"] for item in savings_records)
    total_baseline_hit_latency = sum(item["baseline_latency_ms"] for item in savings_records)
    direct_records = [item for item in savings_records if item["direct_complete"]]

    long_usages = [item for row in valid_rows for item in usages(row)]
    observed_long_completion = sum(item["completion"] for item in long_usages)
    observed_long_cost = sum(usage_cost(item) for item in long_usages)
    answer_call_count = sum(
        1
        for row in valid_rows
        for request in api_requests(row)
        if request.get("name") == "openai.chat.completions.generate_answer"
    )
    planner_call_count = sum(
        1
        for row in valid_rows
        for request in api_requests(row)
        if request.get("name") == "openai.chat.completions.mcp_planner"
    )
    judge_call_count = sum(
        1
        for row in valid_rows
        for request in api_requests(row)
        if request.get("name") == "openai.chat.completions.semantic_judge"
    )
    embedding_call_count = sum(
        1
        for row in valid_rows
        for request in api_requests(row)
        if request.get("name") == "openai.embeddings.create"
    )
    nonhit_judge_usages = [
        item
        for row in valid_rows
        if response_source(row) not in HIT_SOURCES
        for item in usages(row)
        if item["api"] == "openai.chat.completions.semantic_judge"
    ]
    nonhit_judge_completion = sum(item["completion"] for item in nonhit_judge_usages)
    nonhit_judge_cost = sum(usage_cost(item) for item in nonhit_judge_usages)
    estimated_mock_answer_completion = answer_call_count * fallback["static_answer_tokens"]
    estimated_mock_answer_cost = answer_call_count * fallback["answer_only_cost"]
    estimated_hybrid_completion = observed_long_completion + estimated_mock_answer_completion
    estimated_hybrid_cost = observed_long_cost + estimated_mock_answer_cost
    estimated_net_saved_completion = total_saved_completion - nonhit_judge_completion
    estimated_net_saved_cost = total_saved_cost - nonhit_judge_cost
    estimated_no_cache_completion = estimated_hybrid_completion + estimated_net_saved_completion
    estimated_no_cache_cost = estimated_hybrid_cost + estimated_net_saved_cost

    quality_metrics = None
    if completed_annotations is not None:
        annotation_labels = {
            int(row["sequence"]): int((row.get("same_intent_1_0") or "").strip())
            for row in completed_annotations
        }
        false_sequences = {sequence for sequence, label in annotation_labels.items() if label == 0}
        false_count = len(false_sequences)
        annotation_count = len(completed_annotations)
        correct_count = annotation_count - false_count
        false_rate = false_count / annotation_count
        z = 1.959963984540054
        denominator = 1 + z * z / annotation_count
        center = (false_rate + z * z / (2 * annotation_count)) / denominator
        half_width = (
            z
            * math.sqrt(
                false_rate * (1 - false_rate) / annotation_count
                + z * z / (4 * annotation_count * annotation_count)
            )
            / denominator
        )
        false_savings = [
            row for row in savings_records if int(row["sequence"]) in false_sequences
        ]
        false_saved_completion = sum(row["saved_completion_tokens"] for row in false_savings)
        false_saved_cost = sum(row["saved_cost_usd"] for row in false_savings)
        quality_adjusted_saved_completion = estimated_net_saved_completion - false_saved_completion
        quality_adjusted_saved_cost = estimated_net_saved_cost - false_saved_cost

        phase_metrics = {}
        for phase in sorted({row.get("phase") or "unknown" for row in completed_annotations}):
            group = [row for row in completed_annotations if (row.get("phase") or "unknown") == phase]
            phase_false = sum((row.get("same_intent_1_0") or "").strip() == "0" for row in group)
            phase_metrics[phase] = {
                "n": len(group),
                "false_hits": phase_false,
                "false_hit_rate_pct": round_or_none(pct(phase_false, len(group)), 3),
            }

        usable_labels = [
            (row.get("cached_answer_usable_1_0") or "").strip()
            for row in completed_annotations
        ]
        quality_metrics = {
            "annotated_semantic_hits": annotation_count,
            "correct_same_intent_hits": correct_count,
            "false_hits": false_count,
            "semantic_precision_pct": round_or_none(pct(correct_count, annotation_count), 3),
            "semantic_false_hit_rate_pct": round_or_none(pct(false_count, annotation_count), 3),
            "false_hit_rate_wilson_95_pct": [
                round(100 * (center - half_width), 3),
                round(100 * (center + half_width), 3),
            ],
            "false_semantic_hits_as_share_of_successful_requests_pct": round_or_none(
                pct(false_count, len(valid_rows)), 3
            ),
            "correct_semantic_hits_as_share_of_successful_requests_pct": round_or_none(
                pct(correct_count, len(valid_rows)), 3
            ),
            "answer_usability_labels_completed": sum(label in {"0", "1"} for label in usable_labels),
            "phase_breakdown": phase_metrics,
            "estimated_tokens_attributed_to_false_hits": round(false_saved_completion),
            "estimated_cost_usd_attributed_to_false_hits": round(false_saved_cost, 6),
            "quality_adjusted_saved_completion_tokens": round(quality_adjusted_saved_completion),
            "quality_adjusted_completion_token_reduction_pct": round_or_none(
                pct(quality_adjusted_saved_completion, estimated_no_cache_completion), 3
            ),
            "quality_adjusted_saved_model_cost_usd_excluding_embeddings": round(
                quality_adjusted_saved_cost, 6
            ),
            "quality_adjusted_model_cost_reduction_pct": round_or_none(
                pct(quality_adjusted_saved_cost, estimated_no_cache_cost), 3
            ),
        }

    static_request_count = sum(
        1 for row in valid_rows if mode_for_row(row) == "static"
    )
    no_cache_model_call_count = len(valid_rows) + static_request_count
    hybrid_model_call_count = planner_call_count + judge_call_count + answer_call_count

    successful_count = len(valid_rows)
    hit_count = len(hits)
    exact_count = sum(source_counts[source] for source in EXACT_SOURCES)
    semantic_count = sum(source_counts[source] for source in SEMANTIC_SOURCES)
    overall_latency = quantiles([float(row["latency_ms"]) for row in valid_rows])

    summary = {
        "data": {
            "short_rows": len(short_rows),
            "long_rows": len(long_rows),
            "excluded_long_sequences_leq": cutoff,
            "evaluation_submitted_requests": len(evaluation_rows),
            "evaluation_successful_responses": successful_count,
            "evaluation_transport_failures": len(evaluation_rows) - successful_count,
        },
        "configuration": {
            "embedding_model": "text-embedding-3-small",
            "chat_model": "gpt-5.4-mini",
            "judge_and_planner_model": "gpt-5-nano",
            "judge_reasoning_effort": "minimal",
            "similarity_threshold": 0.90,
            "semantic_top_k": 5,
            "long_run_chat_generation": "mocked",
            "short_run_chat_generation": "real",
        },
        "routing": {
            "hit_count": hit_count,
            "hit_rate_pct": round_or_none(pct(hit_count, successful_count), 3),
            "exact_hit_count": exact_count,
            "exact_hit_rate_pct": round_or_none(pct(exact_count, successful_count), 3),
            "semantic_hit_count": semantic_count,
            "semantic_hit_rate_pct": round_or_none(pct(semantic_count, successful_count), 3),
            "source_counts": dict(source_counts),
        },
        "latency_observed_long_after_cutoff_ms": {
            key: round_or_none(value, 3) for key, value in overall_latency.items()
        },
        "short_real_run_tokens": dict(short_token_totals),
        "short_real_run_model_cost_usd_excluding_embeddings": {
            model: round(value, 6) for model, value in short_costs.items()
        },
        "model_calls_long_after_cutoff": {
            "embedding_calls": embedding_call_count,
            "semantic_judge_calls": judge_call_count,
            "planner_calls": planner_call_count,
            "answer_generation_calls_mocked": answer_call_count,
            "estimated_no_cache_model_calls": no_cache_model_call_count,
            "hybrid_model_calls": hybrid_model_call_count,
            "estimated_model_call_reduction_pct": round_or_none(
                pct(no_cache_model_call_count - hybrid_model_call_count, no_cache_model_call_count), 3
            ),
            "estimated_answer_generation_call_reduction_pct": round_or_none(
                pct(static_request_count - answer_call_count, static_request_count), 3
            ),
            "estimated_planner_call_reduction_pct": round_or_none(
                pct(len(valid_rows) - planner_call_count, len(valid_rows)), 3
            ),
        },
        "whole_workload_counterfactual": {
            "estimated_hybrid_completion_tokens": round(estimated_hybrid_completion),
            "estimated_no_cache_completion_tokens": round(estimated_no_cache_completion),
            "estimated_saved_completion_tokens": round(estimated_net_saved_completion),
            "estimated_completion_token_reduction_pct": round_or_none(
                pct(estimated_net_saved_completion, estimated_no_cache_completion), 3
            ),
            "estimated_hybrid_model_cost_usd_excluding_embeddings": round(estimated_hybrid_cost, 6),
            "estimated_no_cache_model_cost_usd_excluding_embeddings": round(estimated_no_cache_cost, 6),
            "estimated_saved_model_cost_usd_excluding_embeddings": round(estimated_net_saved_cost, 6),
            "estimated_model_cost_reduction_pct": round_or_none(
                pct(estimated_net_saved_cost, estimated_no_cache_cost), 3
            ),
            "mock_answer_completion_tokens_imputed": round(estimated_mock_answer_completion),
            "mock_answer_cost_usd_imputed": round(estimated_mock_answer_cost, 6),
            "nonhit_judge_overhead_completion_tokens": nonhit_judge_completion,
            "nonhit_judge_overhead_cost_usd": round(nonhit_judge_cost, 6),
        },
        "semantic_quality": quality_metrics,
        "hit_counterfactual": {
            "method": "Per-intent creation cost/latency; missing static answer generations use the median real short-run static creation.",
            "directly_covered_hits": len(direct_records),
            "direct_coverage_pct": round_or_none(pct(len(direct_records), len(savings_records)), 3),
            "estimated_baseline_completion_tokens_for_hits": round(total_baseline_completion),
            "estimated_saved_completion_tokens_for_hits": round(total_saved_completion),
            "estimated_completion_token_reduction_pct": round_or_none(
                pct(total_saved_completion, total_baseline_completion), 3
            ),
            "estimated_baseline_model_cost_usd_for_hits_excluding_embeddings": round(total_baseline_cost, 6),
            "estimated_saved_model_cost_usd_for_hits_excluding_embeddings": round(total_saved_cost, 6),
            "estimated_model_cost_reduction_pct": round_or_none(pct(total_saved_cost, total_baseline_cost), 3),
            "estimated_baseline_latency_ms_for_hits": round(total_baseline_hit_latency, 3),
            "estimated_saved_latency_ms_for_hits": round(total_latency_saved, 3),
            "estimated_hit_latency_reduction_pct": round_or_none(
                pct(total_latency_saved, total_baseline_hit_latency), 3
            ),
        },
        "fallback_medians": {key: round(value, 6) for key, value in fallback.items()},
        "limitations": [
            "The first 542 long-run requests are excluded because the cache was already populated by the short run.",
            "The long run mocked gpt-5.4-mini answer generation; its answer-token totals and miss latency are not real measurements.",
            "Embedding token counts are not present in the logs, so dollar costs exclude embedding charges.",
            "The reported semantic false-hit rate covers intent equivalence; cached-answer usability was not annotated.",
            "A false-miss rate requires reference labels for rejected candidates and misses and is not reported.",
            "Intent-level counterfactuals assume a repeated request would have costs similar to the first observed creation of that intent.",
        ],
    }
    with (args.out / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    # Figure 1: path distribution.
    plot_sources = [row for row in path_rows if row["source"] != "no_response"]
    display_labels = {
        "exact_cache": "Exakt statisch",
        "exact_mcp": "Exakte Route",
        "llm": "Statische Neuerzeugung",
        "semantic_judge_cache": "Semantisch statisch",
        "mcp_route_created": "Neue Route",
        "mcp_static_fallback": "Statischer Fallback",
        "semantic_judge_mcp": "Semantische Route",
    }
    labels = [display_labels.get(row["source"], row["source"]) for row in plot_sources]
    values = [row["n"] for row in plot_sources]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    bars = ax.barh(labels[::-1], values[::-1], color="#3B82F6")
    ax.set_xlabel("Anzahl erfolgreicher Anfragen")
    ax.set_title("Entscheidungspfade im ausgewerteten langen Lauf")
    ax.set_xlim(0, max(values) * 1.10)
    ax.grid(axis="x", alpha=0.2)
    for bar, value in zip(bars, values[::-1]):
        ax.text(bar.get_width() + max(values) * 0.008, bar.get_y() + bar.get_height() / 2, f"{value}", va="center")
    fig.tight_layout()
    fig.savefig(args.out / "routing_distribution.pdf")
    fig.savefig(args.out / "routing_distribution.png", dpi=180)
    plt.close(fig)

    # Figure 2: latency by path on a log scale (median and p95).
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(plot_sources))
    medians = [row["latency_p50_ms"] for row in plot_sources]
    p95s = [row["latency_p95_ms"] for row in plot_sources]
    width = 0.36
    ax.bar(x - width / 2, medians, width, label="Median", color="#2563EB")
    ax.bar(x + width / 2, p95s, width, label="95. Perzentil", color="#F59E0B")
    ax.set_yscale("log")
    ax.set_ylabel("Latenz in ms (logarithmisch)")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_title("End-to-End-Latenz nach Entscheidungspfad")
    ax.legend()
    ax.grid(axis="y", which="both", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.out / "latency_by_path.pdf")
    fig.savefig(args.out / "latency_by_path.png", dpi=180)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
