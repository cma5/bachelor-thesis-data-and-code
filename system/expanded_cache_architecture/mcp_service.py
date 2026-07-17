import asyncio
import json
from dataclasses import asdict, dataclass
from string import Formatter
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from . import config
from .db import db_lock, transaction, conn


@dataclass(frozen=True)
class MCPRouteDecision:
    question_id: int
    question: str
    can_answer: bool
    service_name: str | None
    tool_name: str | None
    confidence: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MCPToolCall:
    result_name: str
    service_name: str
    server_url: str
    tool_name: str
    tool_arguments: dict[str, Any]

    def to_storage_dict(self) -> dict[str, Any]:
        return asdict(self)

    def public_dict(self) -> dict[str, Any]:
        return {
            "result_name": self.result_name,
            "service_name": self.service_name,
            "tool_name": self.tool_name,
            "arguments": self.tool_arguments,
        }


@dataclass(frozen=True)
class MCPExecutionRoute:
    intent_id: int
    calls: tuple[MCPToolCall, ...]
    answer_template: str
    template_engine: str

    @property
    def primary_call(self) -> MCPToolCall:
        if len(self.calls) != 1:
            raise ValueError(
                "This version can execute exactly one MCP call per route"
            )
        return self.calls[0]

    def public_call(self) -> dict[str, Any]:
        return self.primary_call.public_dict()

    def public_calls(self) -> list[dict[str, Any]]:
        return [call.public_dict() for call in self.calls]


class MCPRouteExecutionError(RuntimeError):
    """Raised when an MCP route was valid, but the tool call did not answer."""

    def __init__(self, message: str, call: MCPToolCall):
        super().__init__(message)
        self.call = call


# ---------------------------------------------------------------------------
# Actual MCP server discovery
# ---------------------------------------------------------------------------

async def _discover_mcp_catalog_async() -> list[dict[str, Any]]:
    """
    Connect to a Streamable HTTP MCP server, initialize the MCP session, and
    retrieve its exposed tools.

    This is different from sending normal application JSON directly to /mcp.
    The MCP SDK handles JSON-RPC, the required Accept headers, initialization,
    session handling, and tools/list.
    """
    if not config.MCP_SERVER_URL:
        raise RuntimeError("MCP_SERVER_URL is not configured")

    try:
        async with streamable_http_client(config.MCP_SERVER_URL) as streams:
            # MCP v1 currently returns read stream, write stream, and a
            # get-session-id callback. Only the first two are needed here.
            read_stream, write_stream = streams[0], streams[1]

            async with ClientSession(read_stream, write_stream) as session:
                initialization = await session.initialize()
                listed_tools = await session.list_tools()
    except Exception as exc:
        raise RuntimeError(
            f"Could not connect to MCP server at {config.MCP_SERVER_URL}: {exc}"
        ) from exc

    discovered_name = None
    server_info = getattr(initialization, "serverInfo", None)
    if server_info is not None:
        discovered_name = getattr(server_info, "name", None)

    service_name = (
        config.MCP_SERVICE_NAME
        or discovered_name
        or config.MCP_SERVER_URL
    )

    tools: list[dict[str, Any]] = []
    for tool in listed_tools.tools:
        input_schema = getattr(tool, "inputSchema", None)
        if input_schema is None:
            input_schema = getattr(tool, "input_schema", {})
        output_schema = getattr(tool, "outputSchema", None)
        if output_schema is None:
            output_schema = getattr(tool, "output_schema", {})

        tools.append(
            {
                "name": str(tool.name),
                "description": str(tool.description or ""),
                "input_schema": input_schema or {},
                "output_schema": output_schema or {},
            }
        )

    return [
        {
            "name": service_name,
            "description": (
                f"Tools dynamically discovered from the MCP server "
                f"{config.MCP_SERVER_URL}"
            ),
            "url": config.MCP_SERVER_URL,
            "tools": tools,
        }
    ]


def discover_mcp_catalog() -> list[dict[str, Any]]:
    """
    Synchronous wrapper used by the synchronous FastAPI route.

    FastAPI executes normal `def` route handlers in a worker thread, so
    asyncio.run() does not collide with the application's main event loop.
    """
    return asyncio.run(_discover_mcp_catalog_async())


def get_mcp_catalog_for_chat() -> list[dict[str, Any]]:
    """Return the tools the inline chat planner is allowed to select."""
    if config.MCP_SERVICE_CATALOG:
        return [
            service
            for service in config.MCP_SERVICE_CATALOG
            if isinstance(service, dict)
            and isinstance(service.get("url") or config.MCP_SERVER_URL, str)
            and (service.get("url") or config.MCP_SERVER_URL).startswith(
                ("http://", "https://")
            )
        ]
    if config.MCP_SERVER_URL:
        return discover_mcp_catalog()
    return []


def _server_url_for_service(
    service_name: str,
    service_catalog: list[dict[str, Any]],
) -> str:
    service = next(
        (
            item
            for item in service_catalog
            if isinstance(item, dict) and item.get("name") == service_name
        ),
        None,
    )
    if service is None:
        raise ValueError(f"Unknown MCP service: {service_name}")

    server_url = service.get("url") or config.MCP_SERVER_URL
    if not isinstance(server_url, str) or not server_url.startswith(
        ("http://", "https://")
    ):
        raise ValueError(
            f"MCP service {service_name} does not have a callable HTTP URL"
        )
    return server_url


def save_mcp_route(
    intent_id: int,
    plan: dict[str, Any],
    service_catalog: list[dict[str, Any]],
) -> MCPExecutionRoute:
    """Persist a model-produced plan after resolving its trusted server URL."""
    route = build_mcp_route(intent_id, plan, service_catalog)
    return save_built_mcp_route(route)


def build_mcp_route(
    intent_id: int,
    plan: dict[str, Any],
    service_catalog: list[dict[str, Any]],
) -> MCPExecutionRoute:
    """Create a validated MCP route without persisting it."""
    service_name = str(plan["service_name"])
    call = MCPToolCall(
        result_name="answer",
        service_name=service_name,
        server_url=_server_url_for_service(service_name, service_catalog),
        tool_name=str(plan["tool_name"]),
        tool_arguments=dict(plan["tool_arguments"]),
    )
    route = MCPExecutionRoute(
        intent_id=intent_id,
        calls=(call,),
        answer_template=str(plan["answer_template"]),
        template_engine="program_v2",
    )
    return route


def save_built_mcp_route(route: MCPExecutionRoute) -> MCPExecutionRoute:
    """Persist an already validated MCP route."""
    call = route.primary_call
    with transaction() as db:
        db.execute(
            """
            INSERT INTO intent_mcp_routes
                (
                    intent_id,
                    service_name,
                    server_url,
                    tool_name,
                    tool_arguments_json,
                    tool_calls_json,
                    answer_template,
                    template_engine
                )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(intent_id) DO UPDATE SET
                service_name = excluded.service_name,
                server_url = excluded.server_url,
                tool_name = excluded.tool_name,
                tool_arguments_json = excluded.tool_arguments_json,
                tool_calls_json = excluded.tool_calls_json,
                answer_template = excluded.answer_template,
                template_engine = excluded.template_engine,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                route.intent_id,
                call.service_name,
                call.server_url,
                call.tool_name,
                json.dumps(call.tool_arguments, ensure_ascii=False),
                json.dumps(
                    [call.to_storage_dict()],
                    ensure_ascii=False,
                ),
                route.answer_template,
                route.template_engine,
            ),
        )
    return route


def delete_mcp_route(intent_id: int) -> None:
    """Remove a dynamic route so the intent can fall back to static answers."""
    with transaction() as db:
        db.execute(
            "DELETE FROM intent_mcp_routes WHERE intent_id = ?",
            (intent_id,),
        )


def get_mcp_route(intent_id: int) -> MCPExecutionRoute | None:
    with db_lock:
        row = conn.execute(
            """
            SELECT
                service_name,
                server_url,
                tool_name,
                tool_arguments_json,
                tool_calls_json,
                answer_template,
                template_engine
            FROM intent_mcp_routes
            WHERE intent_id = ?
            """,
            (intent_id,),
        ).fetchone()
    if row is None:
        return None

    calls: list[MCPToolCall] = []
    stored_calls = row["tool_calls_json"]
    if stored_calls:
        try:
            parsed_calls = json.loads(stored_calls)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Stored MCP calls for intent {intent_id} are invalid"
            ) from exc
        if not isinstance(parsed_calls, list):
            raise ValueError(
                f"Stored MCP calls for intent {intent_id} are not a list"
            )
        for stored_call in parsed_calls:
            if not isinstance(stored_call, dict):
                raise ValueError(
                    f"Stored MCP call for intent {intent_id} is invalid"
                )
            arguments = stored_call.get("tool_arguments")
            if not isinstance(arguments, dict):
                raise ValueError(
                    f"Stored MCP arguments for intent {intent_id} are invalid"
                )
            calls.append(
                MCPToolCall(
                    result_name=str(stored_call.get("result_name", "answer")),
                    service_name=str(stored_call["service_name"]),
                    server_url=str(stored_call["server_url"]),
                    tool_name=str(stored_call["tool_name"]),
                    tool_arguments=arguments,
                )
            )
    else:
        # Compatibility path for routes created by the LLM-template version.
        try:
            arguments = json.loads(row["tool_arguments_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Stored MCP arguments for intent {intent_id} are invalid"
            ) from exc
        if not isinstance(arguments, dict):
            raise ValueError(
                f"Stored MCP arguments for intent {intent_id} are not an object"
            )
        calls.append(
            MCPToolCall(
                result_name="answer",
                service_name=str(row["service_name"]),
                server_url=str(row["server_url"]),
                tool_name=str(row["tool_name"]),
                tool_arguments=arguments,
            )
        )

    return MCPExecutionRoute(
        intent_id=intent_id,
        calls=tuple(calls),
        answer_template=str(row["answer_template"]),
        template_engine=str(row["template_engine"]),
    )


async def _call_mcp_tool_async(call: MCPToolCall) -> Any:
    try:
        async with streamable_http_client(call.server_url) as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    call.tool_name,
                    arguments=call.tool_arguments,
                )
    except Exception as exc:
        raise MCPRouteExecutionError(
            f"MCP call {call.service_name}.{call.tool_name} failed: {exc}",
            call,
        ) from exc

    if bool(getattr(result, "isError", False)) or bool(
        getattr(result, "is_error", False)
    ):
        detail = _extract_mcp_error_detail(result)
        message = f"MCP call {call.service_name}.{call.tool_name} returned an error"
        if detail:
            message = f"{message}: {detail}"
        raise MCPRouteExecutionError(message, call)
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json", by_alias=True)
    return str(result)


def _extract_mcp_error_detail(result: Any) -> str | None:
    if hasattr(result, "model_dump"):
        result = result.model_dump(mode="json", by_alias=True)

    if not isinstance(result, dict):
        return None

    content = result.get("content")
    if not isinstance(content, list):
        return None

    text_parts = [
        str(item["text"]).strip()
        for item in content
        if isinstance(item, dict)
        and item.get("type") == "text"
        and isinstance(item.get("text"), str)
        and item["text"].strip()
    ]
    return "\n".join(text_parts) if text_parts else None


def _extract_answer_value(
    raw_result: Any,
    call: MCPToolCall,
    prefer_structured: bool,
) -> Any:
    if isinstance(raw_result, dict):
        structured = raw_result.get("structuredContent")
        if structured is None:
            structured = raw_result.get("structured_content")
        if prefer_structured and structured is not None:
            return structured

        content = raw_result.get("content")
        if isinstance(content, list):
            text_parts = [
                str(item["text"])
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
                and "text" in item
            ]
            if text_parts:
                text = "\n".join(text_parts)
                if call.tool_arguments.get("output_format") == "structured":
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        pass
                else:
                    # Some MCP servers serialize a response envelope even in
                    # text mode. Prefer its human-readable message/answer over
                    # leaking the whole JSON object to the user.
                    try:
                        parsed_text = json.loads(text)
                    except json.JSONDecodeError:
                        parsed_text = None
                    if isinstance(parsed_text, dict):
                        for key in ("answer", "message"):
                            value = parsed_text.get(key)
                            if isinstance(value, str) and value:
                                return value
                return text
        if structured is not None:
            return structured
    return raw_result


def _resolve_template_path(answer: Any, field_name: str) -> Any:
    value = answer
    for segment in field_name.split(".")[1:]:
        if isinstance(value, dict) and segment in value:
            value = value[segment]
        elif isinstance(value, list) and segment.isdigit():
            index = int(segment)
            if index >= len(value):
                raise ValueError(f"Template list index is out of range: {field_name}")
            value = value[index]
        else:
            raise ValueError(f"MCP result has no template field: {field_name}")
    return value


def _template_value_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (dict, list, bool)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def render_response_template(answer_template: str, answer: Any) -> str:
    """Render safe {answer} paths without evaluating code or calling an LLM."""
    rendered: list[str] = []
    try:
        parts = Formatter().parse(answer_template)
        for literal, field_name, format_spec, conversion in parts:
            rendered.append(literal)
            if field_name is None:
                continue
            if (
                format_spec
                or conversion
                or field_name.split(".")[0] != "answer"
            ):
                raise ValueError(f"Unsupported template field: {field_name}")
            rendered.append(
                _template_value_to_text(
                    _resolve_template_path(answer, field_name)
                )
            )
    except ValueError as exc:
        raise ValueError(f"Could not render MCP response template: {exc}") from exc
    return "".join(rendered)


def execute_mcp_route(route: MCPExecutionRoute, question: str) -> str:
    """Fetch fresh MCP data and render it deterministically, with no LLM call."""
    del question  # Kept in the public signature for route-handler compatibility.
    call = route.primary_call
    raw_result = asyncio.run(_call_mcp_tool_async(call))
    uses_structured_fields = any(
        field_name not in (None, "answer")
        for _, field_name, _, _ in Formatter().parse(route.answer_template)
    )
    answer = _extract_answer_value(
        raw_result,
        call,
        prefer_structured=(
            uses_structured_fields
            or call.tool_arguments.get("output_format") == "structured"
        ),
    )
    return render_response_template(route.answer_template, answer)


# ---------------------------------------------------------------------------
# Optional legacy plain-JSON capability service
# ---------------------------------------------------------------------------

def _call_external_capability_service(question: str) -> dict[str, Any]:
    """
    Call a normal HTTP capability endpoint.

    Do not set MCP_CAPABILITY_CHECK_URL to a protocol MCP endpoint such as
    http://127.0.0.1:8001/mcp. Use MCP_SERVER_URL for that.
    """
    if not config.MCP_CAPABILITY_CHECK_URL:
        raise RuntimeError("MCP_CAPABILITY_CHECK_URL is not configured")

    payload = json.dumps({"question": question}).encode("utf-8")
    request = Request(
        config.MCP_CAPABILITY_CHECK_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(
            request,
            timeout=config.MCP_HTTP_TIMEOUT_SECONDS,
        ) as response:
            body = response.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"MCP capability service failed: {exc}") from exc

    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError("MCP capability service must return a JSON object")
    return parsed


# ---------------------------------------------------------------------------
# Decision handling
# ---------------------------------------------------------------------------

def _normalize_decision(
    question_id: int,
    question: str,
    raw: dict[str, Any],
) -> MCPRouteDecision:
    service_name = raw.get("service_name")
    tool_name = raw.get("tool_name")
    can_answer = bool(raw.get("can_answer")) and bool(
        service_name or tool_name
    )

    try:
        confidence = max(
            0.0,
            min(1.0, float(raw.get("confidence", 0.0))),
        )
    except (TypeError, ValueError):
        confidence = 0.0

    return MCPRouteDecision(
        question_id=question_id,
        question=question,
        can_answer=can_answer,
        service_name=(
            str(service_name)
            if can_answer and service_name
            else None
        ),
        tool_name=(
            str(tool_name)
            if can_answer and tool_name
            else None
        ),
        confidence=confidence if can_answer else 0.0,
        reason=str(raw.get("reason", "")),
    )


def check_question(
    question_id: int,
    question: str,
    service_catalog: list[dict[str, Any]] | None = None,
) -> MCPRouteDecision:
    if config.MCP_CAPABILITY_CHECK_URL:
        raw = _call_external_capability_service(question)
    else:
        catalog = (
            service_catalog
            if service_catalog is not None
            else config.MCP_SERVICE_CATALOG
        )

        if not catalog and config.MCP_SERVER_URL:
            catalog = discover_mcp_catalog()

        if catalog:
            from . import llm

            raw = llm.judge_mcp_service(question, catalog)
        else:
            raw = {
                "can_answer": False,
                "service_name": None,
                "tool_name": None,
                "confidence": 0.0,
                "reason": (
                    "No MCP_SERVER_URL, capability endpoint, or static "
                    "service catalog is configured."
                ),
            }

    return _normalize_decision(question_id, question, raw)


def _load_questions(
    limit: int,
    only_unchecked: bool,
) -> list[tuple[int, str, int]]:
    query = """
        SELECT q.id, q.question, q.intent_id
        FROM questions q
    """

    if only_unchecked:
        query += """
            LEFT JOIN question_mcp_routes r ON r.question_id = q.id
            WHERE r.question_id IS NULL
        """

    query += " ORDER BY q.id ASC LIMIT ?"

    with db_lock:
        rows = conn.execute(query, (limit,)).fetchall()

    return [
        (int(row["id"]), str(row["question"]), int(row["intent_id"]))
        for row in rows
    ]


def _save_decision(decision: MCPRouteDecision) -> None:
    with transaction() as db:
        db.execute(
            """
            INSERT INTO question_mcp_routes
                (
                    question_id,
                    can_answer,
                    service_name,
                    tool_name,
                    confidence,
                    reason,
                    checked_at
                )
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(question_id) DO UPDATE SET
                can_answer = excluded.can_answer,
                service_name = excluded.service_name,
                tool_name = excluded.tool_name,
                confidence = excluded.confidence,
                reason = excluded.reason,
                checked_at = CURRENT_TIMESTAMP
            """,
            (
                decision.question_id,
                int(decision.can_answer),
                decision.service_name,
                decision.tool_name,
                decision.confidence,
                decision.reason,
            ),
        )


def scan_questions(
    limit: int = 100,
    only_unchecked: bool = True,
) -> list[MCPRouteDecision]:
    questions = _load_questions(limit, only_unchecked)
    if not questions:
        return []

    # Discover tools once per scan rather than opening a new MCP session for
    # every stored question.
    catalog: list[dict[str, Any]] | None = None
    if (
        not config.MCP_CAPABILITY_CHECK_URL
        and config.MCP_SERVER_URL
    ):
        catalog = discover_mcp_catalog()
    elif config.MCP_SERVICE_CATALOG:
        catalog = config.MCP_SERVICE_CATALOG

    decisions: list[MCPRouteDecision] = []
    callable_catalog = [
        service
        for service in (catalog or [])
        if isinstance(service, dict)
        and isinstance(service.get("url") or config.MCP_SERVER_URL, str)
        and (service.get("url") or config.MCP_SERVER_URL).startswith(
            ("http://", "https://")
        )
    ]

    for question_id, question, intent_id in questions:
        decision = check_question(
            question_id,
            question,
            service_catalog=catalog,
        )
        _save_decision(decision)
        if decision.can_answer and callable_catalog:
            from . import llm

            plan = llm.plan_mcp_response(question, callable_catalog)
            if plan is not None:
                save_mcp_route(intent_id, plan, callable_catalog)
        decisions.append(decision)

    return decisions
