import json
import logging
import random
import re
from contextvars import Token, ContextVar
from string import Formatter
from typing import Any, Optional

from openai import OpenAI

from . import config
from .intents import SemanticCandidate

_client = OpenAI(api_key=config.OPENAI_API_KEY)
logger = logging.getLogger(__name__)
_completion_usage_capture: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "completion_usage_capture",
    default=None,
)


def _completion_usage(response: Any) -> dict[str, int | None]:
    usage = getattr(response, "usage", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    if isinstance(prompt_details, dict):
        cached_tokens = prompt_details.get("cached_tokens")
    else:
        cached_tokens = getattr(prompt_details, "cached_tokens", None)
    if isinstance(completion_details, dict):
        reasoning_tokens = completion_details.get("reasoning_tokens")
        accepted_prediction_tokens = completion_details.get(
            "accepted_prediction_tokens"
        )
        rejected_prediction_tokens = completion_details.get(
            "rejected_prediction_tokens"
        )
    else:
        reasoning_tokens = getattr(completion_details, "reasoning_tokens", None)
        accepted_prediction_tokens = getattr(
            completion_details,
            "accepted_prediction_tokens",
            None,
        )
        rejected_prediction_tokens = getattr(
            completion_details,
            "rejected_prediction_tokens",
            None,
        )
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "accepted_prediction_tokens": accepted_prediction_tokens,
        "rejected_prediction_tokens": rejected_prediction_tokens,
    }


def _log_completion_usage(label: str, response: Any) -> None:
    usage = _completion_usage(response)
    logger.info("%s_usage=%s", label, usage)
    captured_usages = _completion_usage_capture.get()
    if captured_usages is not None:
        captured_usages.append({"label": label, "usage": usage})


def begin_completion_usage_capture() -> Token[list[dict[str, Any]] | None]:
    return _completion_usage_capture.set([])


def end_completion_usage_capture(
    token: Token[list[dict[str, Any]] | None],
) -> list[dict[str, Any]]:
    captured_usages = _completion_usage_capture.get() or []
    _completion_usage_capture.reset(token)
    return captured_usages


def get_embedding(text: str) -> list[float]:
    response = _client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding


def generate_answer(prompt: str) -> str:
    if config.CHAT_MODEL_MOCK_RANDOM:
        del prompt
        return f"mock-chat-random-{random.random():.12f}"

    response = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
    )
    _log_completion_usage("chat_model", response)
    return response.choices[0].message.content or ""


def _json_completion(system_prompt: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = _client.chat.completions.create(
        model=config.JUDGE_MODEL,
        reasoning_effort=config.JUDGE_REASONING_EFFORT,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    _log_completion_usage("judge_model", response)
    content = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def judge_semantic_candidates(
    question: str,
    candidates: list[SemanticCandidate],
) -> tuple[Optional[int], float | None]:
    """Return the top candidate ID and judge confidence, or reject it."""
    if not candidates:
        return None, None

    candidate = candidates[0]
    result = _json_completion(
        system_prompt=(
            "You are a strict semantic cache reuse scorer. Compare only the "
            "new user question with the cached matched_question and score "
            "whether they express the same information need. Ignore whether "
            "the cached response is static or MCP-backed; a missing cached "
            "answer is not a penalty. Score high for paraphrases that ask for "
            "the same entity, constraint, timeframe, and requested action. "
            "Score low for different entities, different dates/timeframes, "
            "or broader/narrower questions. Use this calibration: 1.0 means "
            "definitely the same intent; 0.8 means safely reusable; 0.5 means "
            "related but uncertain; 0.25 means probably not reusable; 0.0 "
            "means unrelated. Return JSON with exactly one key, confidence, "
            "as a number from 0.0 to 1.0. Do not return a reason, selected ID, "
            "or any other key."
        ),
        payload={
            "question": question,
            "matched_question": candidate.matched_question,
        },
    )

    try:
        confidence = float(result.get("confidence"))
    except (TypeError, ValueError):
        return None, None
    confidence = max(0.0, min(1.0, confidence))
    if confidence >= config.SEMANTIC_JUDGE_CONFIDENCE_THRESHOLD:
        return candidate.intent_id, confidence
    return None, confidence


def plan_mcp_response(
    question: str,
    service_catalog: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Create a validated MCP call and answer-rendering template, or reject MCP."""
    if not service_catalog:
        return None

    result = _json_completion(
        system_prompt=(
            "Route to one listed MCP tool only if it can supply the needed "
            "dynamic facts; otherwise return use_mcp=false. If routed, return "
            "JSON: use_mcp=true, service_name, tool_name, tool_arguments, "
            "answer_template. Use only catalog names and schema-valid args; "
            "omit null optionals. answer_template is program-rendered: only "
            "{answer} or {answer.field} paths are allowed. For complete tool "
            "text use output_format=text and {answer}; for fields use "
            "output_format=structured and nested paths. Do not use "
            "game_date=today unless the user explicitly says today/heute; "
        ),
        payload={
            "services": _compact_service_catalog_for_planner(service_catalog),
            "question": question,
        },
    )
    #print(_compact_service_catalog_for_planner(service_catalog))
    #print("--------------------------------------------")
    #print(result)
    #print("--------------------------------------------")
    if not bool(result.get("use_mcp")):
        return None


    service_name = result.get("service_name")
    tool_name = result.get("tool_name")
    arguments = result.get("tool_arguments")
    template = result.get("answer_template")
    if not isinstance(arguments, dict) or not isinstance(template, str):
        return None
    arguments = {
        key: value
        for key, value in arguments.items()
        if value is not None
    }
    if (
        arguments.get("game_date") == "today"
        and not re.search(
            r"\b(today|tonight|heute|heutig(?:e|en|er|es)?)\b",
            question,
            flags=re.IGNORECASE,
        )
    ):
        arguments.pop("game_date", None)
    template = template.strip()
    if not _is_valid_program_template(template):
        return None

    selected_service = next(
        (
            service
            for service in service_catalog
            if isinstance(service, dict) and service.get("name") == service_name
        ),
        None,
    )
    if selected_service is None:
        return None
    selected_tool = next(
        (
            tool
            for tool in selected_service.get("tools", [])
            if isinstance(tool, dict) and tool.get("name") == tool_name
        ),
        None,
    )
    if selected_tool is None:
        return None

    schema = selected_tool.get("input_schema") or selected_tool.get("inputSchema")
    if isinstance(schema, dict):
        required = schema.get("required", [])
        if isinstance(required, list) and any(key not in arguments for key in required):
            return None

        uses_structured_fields = any(
            field_name not in (None, "answer")
            for _, field_name, _, _ in Formatter().parse(template)
        )
        properties = schema.get("properties", {})
        output_format_schema = (
            properties.get("output_format")
            if isinstance(properties, dict)
            else None
        )
        supported_formats = (
            output_format_schema.get("enum", [])
            if isinstance(output_format_schema, dict)
            else []
        )
        if (
            not uses_structured_fields
            and arguments.get("output_format") == "structured"
        ):
            if not supported_formats or "text" in supported_formats:
                arguments["output_format"] = "text"
            else:
                return None
        if (
            uses_structured_fields
            and isinstance(properties, dict)
            and "output_format" in properties
            and arguments.get("output_format") != "structured"
        ):
            return None

    return {
        "service_name": str(service_name),
        "tool_name": str(tool_name),
        "tool_arguments": arguments,
        "answer_template": template,
    }


def _compact_service_catalog_for_planner(
    service_catalog: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only fields the planner needs to choose and call a tool."""
    compact_catalog: list[dict[str, Any]] = []
    for service in service_catalog:
        if not isinstance(service, dict):
            continue
        compact_tools: list[dict[str, Any]] = []
        for tool in service.get("tools", []):
            if not isinstance(tool, dict):
                continue
            compact_tools.append(
                {
                    "name": tool.get("name"),
                    "description": tool.get("description", ""),
                    "input_schema": _compact_json_schema(
                        tool.get("input_schema") or tool.get("inputSchema") or {}
                    ),
                }
            )
        compact_catalog.append(
            {
                "name": service.get("name"),
                "description": service.get("description", ""),
                "tools": compact_tools,
            }
        )
    return compact_catalog


def _compact_json_schema(value: Any) -> Any:
    if isinstance(value, dict):
        ignored_keys = {
            "$schema",
            "additionalProperties",
            "default",
            "examples",
            "title",
        }
        return {
            key: _compact_json_schema(child)
            for key, child in value.items()
            if key not in ignored_keys and child not in ({}, [], None)
        }
    if isinstance(value, list):
        return [_compact_json_schema(item) for item in value]
    return value


def _is_valid_program_template(template: str) -> bool:
    """Accept only safe answer paths understood by the program renderer."""
    if not template:
        return False

    found_placeholder = False
    try:
        parts = Formatter().parse(template)
        for _, field_name, format_spec, conversion in parts:
            if field_name is None:
                continue
            found_placeholder = True
            if format_spec or conversion or field_name == "":
                return False
            path = field_name.split(".")
            if path[0] != "answer":
                return False
            if any(
                not (segment.isidentifier() or segment.isdigit())
                for segment in path[1:]
            ):
                return False
    except ValueError:
        return False
    return found_placeholder


def judge_mcp_service(
    question: str,
    service_catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    """Judge whether one registered MCP service/tool can answer directly."""
    if not service_catalog:
        return {
            "can_answer": False,
            "service_name": None,
            "tool_name": None,
            "confidence": 0.0,
            "reason": "No MCP service catalog is configured.",
        }

    result = _json_completion(
        system_prompt=(
            "You route questions to MCP services. Mark can_answer true only if "
            "one listed service/tool can directly obtain the complete answer, "
            "not merely provide tangential data. Return JSON with can_answer, "
            "service_name, tool_name, confidence from 0 to 1, and reason. Use "
            "only names present in the catalog."
        ),
        payload={"question": question, "services": service_catalog},
    )

    valid_services = {
        str(service.get("name")): service
        for service in service_catalog
        if isinstance(service, dict) and service.get("name")
    }
    service_name = result.get("service_name")
    can_answer = bool(result.get("can_answer")) and service_name in valid_services

    try:
        confidence = max(0.0, min(1.0, float(result.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    return {
        "can_answer": can_answer,
        "service_name": service_name if can_answer else None,
        "tool_name": result.get("tool_name") if can_answer else None,
        "confidence": confidence if can_answer else 0.0,
        "reason": str(result.get("reason", "")),
    }


class LocalLLM:
    def get_embedding(self, text: str) -> list[float]:
        return [0.0] * 1536

    def generate_answer(self, prompt: str) -> str:
        return "Local model answer"

    def judge_semantic_candidates(
        self,
        question: str,
        candidates: list[SemanticCandidate],
    ) -> tuple[Optional[int], float | None]:
        return None, None

    def judge_mcp_service(
        self,
        question: str,
        service_catalog: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {"can_answer": False, "confidence": 0.0}

    def plan_mcp_response(
        self,
        question: str,
        service_catalog: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        return None
