import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

from fastapi import APIRouter, HTTPException

from . import llm
from .intents import (
    create_intent,
    find_exact_intent,
    get_latest_answer_for_intent,
    get_semantic_candidates,
    save_new_answer,
    save_question,
    update_intent_with_answer_reference,
)
from .mcp_service import (
    MCPRouteExecutionError,
    build_mcp_route,
    delete_mcp_route,
    execute_mcp_route,
    get_mcp_catalog_for_chat,
    get_mcp_route,
    save_built_mcp_route,
)
from .models import ChatRequest

router = APIRouter()
logger = logging.getLogger(__name__)
T = TypeVar("T")


class ChatTrace:
    def __init__(self) -> None:
        self.started_at = time.perf_counter()
        self.path: list[str] = []
        self.api_requests: list[dict[str, Any]] = []
        self.semantic_candidates: list[dict[str, Any]] = []
        self.semantic_judge_confidence: float | None = None

    def add_path(self, step: str) -> None:
        self.path.append(step)

    def set_semantic_candidates(self, candidates: list[Any]) -> None:
        self.semantic_candidates = [
            {
                "intent_id": candidate.intent_id,
                "matched_question": candidate.matched_question,
                "similarity": round(candidate.similarity, 6),
                "cosine_distance": round(1.0 - candidate.similarity, 6),
                "response_mode": candidate.response_mode,
            }
            for candidate in candidates
        ]

    def set_semantic_judge_confidence(self, confidence: float | None) -> None:
        self.semantic_judge_confidence = (
            round(confidence, 6)
            if confidence is not None
            else None
        )

    def profile_api(
        self,
        name: str,
        func: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        started_at = time.perf_counter()
        usage_token = llm.begin_completion_usage_capture()
        success = False
        try:
            result = func(*args, **kwargs)
            success = True
            return result
        finally:
            completion_usages = llm.end_completion_usage_capture(usage_token)
            api_request = {
                "name": name,
                "duration_ms": round(
                    (time.perf_counter() - started_at) * 1000,
                    2,
                ),
                "success": success,
            }
            if completion_usages:
                api_request["token_usage"] = completion_usages
            self.api_requests.append(api_request)

    def profiling(self) -> dict[str, Any]:
        return {
            "total_ms": round(
                (time.perf_counter() - self.started_at) * 1000,
                2,
            ),
            "api_requests": self.api_requests,
            "semantic_candidates": self.semantic_candidates,
            "semantic_judge_confidence": self.semantic_judge_confidence,
        }


def _finish_response(response: dict, trace: ChatTrace) -> dict:
    response["path"] = trace.path
    response["profiling"] = trace.profiling()
    logger.info(
        "chat completed source=%s intent_id=%s path=%s total_ms=%s api_requests=%s",
        response.get("source"),
        response.get("intent_id"),
        " -> ".join(trace.path),
        response["profiling"]["total_ms"],
        response["profiling"]["api_requests"],
    )
    logger.info(
        "semantic reuse metrics candidates=%s judge_confidence=%s",
        response["profiling"]["semantic_candidates"],
        response["profiling"]["semantic_judge_confidence"],
    )
    return response


def _save_static_answer(intent_id: int, answer: str) -> int:
    previous = get_latest_answer_for_intent(intent_id)
    previous_answer_id = previous[1] if previous is not None else None
    answer_id = save_new_answer(
        intent_id,
        answer,
        previous_version_id=previous_answer_id,
    )
    update_intent_with_answer_reference(intent_id, answer_id)
    return answer_id


def _mcp_static_fallback_response(
    *,
    source: str,
    question: str,
    intent_id: int,
    route,
    exc: MCPRouteExecutionError,
    trace: ChatTrace,
    candidate_count: int | None = None,
    route_refreshed: bool | None = None,
) -> dict:
    trace.add_path("mcp_static_fallback")
    answer = trace.profile_api(
        "openai.chat.completions.generate_answer",
        llm.generate_answer,
        question,
    )
    _save_static_answer(intent_id, answer)
    delete_mcp_route(intent_id)

    response = {
        "source": source,
        "answer": answer,
        "intent_id": intent_id,
        "error": {
            "type": "mcp_error_static_fallback",
            "message": str(exc),
        },
        "mcp_call": route.public_call(),
        "mcp_calls": route.public_calls(),
    }
    if candidate_count is not None:
        response["candidate_count"] = candidate_count
    if route_refreshed is not None:
        response["route_refreshed"] = route_refreshed
    return response


def _serve_cached_intent(
    intent_id: int,
    question: str,
    source_prefix: str,
    trace: ChatTrace,
) -> dict | None:
    route = get_mcp_route(intent_id)
    if route is not None:
        trace.add_path(f"{source_prefix}_mcp_route_found")
        route_refreshed = False
        try:
            answer = trace.profile_api(
                "mcp.call_tool",
                execute_mcp_route,
                route,
                question,
            )
        except MCPRouteExecutionError as exc:
            return _mcp_static_fallback_response(
                source=f"{source_prefix}_mcp_static_fallback",
                question=question,
                intent_id=intent_id,
                route=route,
                exc=exc,
                trace=trace,
                route_refreshed=route_refreshed,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "source": f"{source_prefix}_mcp",
            "answer": answer,
            "intent_id": intent_id,
            "mcp_call": route.public_call(),
            "mcp_calls": route.public_calls(),
            "route_refreshed": route_refreshed,
        }

    answer_row = get_latest_answer_for_intent(intent_id)
    if answer_row is None:
        trace.add_path(f"{source_prefix}_intent_without_answer")
        return None
    trace.add_path(f"{source_prefix}_static_cache_hit")
    answer, _ = answer_row
    return {
        "source": f"{source_prefix}_cache",
        "answer": answer,
        "intent_id": intent_id,
    }


@router.post("/chat")
def chat(request: ChatRequest):
    trace = ChatTrace()
    question = request.question.strip()

    # 1. Exact-ish match: lowercase, punctuation normalization and spelling fix.
    exact_intent_id = find_exact_intent(question)
    if exact_intent_id is not None:
        trace.add_path("exact_intent_match")
        cached = _serve_cached_intent(
            exact_intent_id,
            question,
            "exact",
            trace,
        )
        if cached is not None:
            return _finish_response(cached, trace)
    else:
        trace.add_path("exact_intent_miss")

    # 2. Retrieve up to five unique intents above the similarity threshold,
    # then let a judge model either select one or reject the entire set.
    question_embedding = trace.profile_api(
        "openai.embeddings.create",
        llm.get_embedding,
        question,
    )
    candidates = get_semantic_candidates(question_embedding)
    trace.set_semantic_candidates(candidates)
    trace.add_path(f"semantic_candidates:{len(candidates)}")
    if candidates:
        selected_intent_id, semantic_judge_confidence = trace.profile_api(
            "openai.chat.completions.semantic_judge",
            llm.judge_semantic_candidates,
            question,
            candidates,
        )
        trace.set_semantic_judge_confidence(semantic_judge_confidence)
    else:
        selected_intent_id = None
        trace.set_semantic_judge_confidence(None)

    if selected_intent_id is not None:
        trace.add_path("semantic_judge_selected")
        cached = _serve_cached_intent(
            selected_intent_id,
            question,
            "semantic_judge",
            trace,
        )
        if cached is not None:
            save_question(question, question_embedding, selected_intent_id)
            cached["candidate_count"] = len(candidates)
            return _finish_response(cached, trace)
    else:
        trace.add_path("semantic_judge_rejected")

    # 3. Before generating a static answer, ask the model whether a registered
    # MCP tool should own this intent. A dynamic intent stores no completed
    # answer; its first request returns the newly created artifacts, and later
    # exact or semantic hits execute the tool and render fresh data.
    try:
        service_catalog = trace.profile_api(
            "mcp.catalog",
            get_mcp_catalog_for_chat,
        )
    except RuntimeError:
        trace.add_path("mcp_catalog_unavailable")
        service_catalog = []
    if service_catalog:
        mcp_plan = trace.profile_api(
            "openai.chat.completions.mcp_planner",
            llm.plan_mcp_response,
            question,
            service_catalog,
        )
    else:
        mcp_plan = None
    if mcp_plan is not None:
        trace.add_path("mcp_planner_selected")
        intent_id = create_intent(description=question)
        try:
            route = build_mcp_route(intent_id, mcp_plan, service_catalog)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        try:
            answer = trace.profile_api(
                "mcp.call_tool",
                execute_mcp_route,
                route,
                question,
            )
        except MCPRouteExecutionError as exc:
            response = _mcp_static_fallback_response(
                source="mcp_static_fallback",
                question=question,
                intent_id=intent_id,
                route=route,
                exc=exc,
                trace=trace,
                candidate_count=len(candidates),
            )
            save_question(question, question_embedding, intent_id)
            return _finish_response(response, trace)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        route = save_built_mcp_route(route)
        save_question(question, question_embedding, intent_id)
        trace.add_path("mcp_route_created")
        return _finish_response({
            "source": "mcp_route_created",
            "answer": answer,
            "intent_id": intent_id,
            "answer_template": route.answer_template,
            "mcp_call": route.public_call(),
            "mcp_calls": route.public_calls(),
            "candidate_count": len(candidates),
        }, trace)
    trace.add_path("mcp_planner_rejected")

    # 4. No reusable or dynamic response was accepted; generate a static answer.
    answer = trace.profile_api(
        "openai.chat.completions.generate_answer",
        llm.generate_answer,
        question,
    )
    intent_id = create_intent(description=question)
    answer_id = save_new_answer(intent_id, answer)
    update_intent_with_answer_reference(intent_id, answer_id)
    save_question(question, question_embedding, intent_id)

    trace.add_path("llm_static_answer_created")
    return _finish_response({
        "source": "llm",
        "answer": answer,
        "intent_id": intent_id,
        "candidate_count": len(candidates),
    }, trace)
