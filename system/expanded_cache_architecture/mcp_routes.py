from fastapi import APIRouter, HTTPException

from .mcp_service import scan_questions
from .models import MCPQuestionScanRequest

router = APIRouter(prefix="/mcp", tags=["mcp"])


@router.post("/check-questions")
def check_questions(request: MCPQuestionScanRequest):
    """Check stored questions against configured MCP capabilities and persist results."""
    try:
        decisions = scan_questions(
            limit=request.limit,
            only_unchecked=request.only_unchecked,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "checked": len(decisions),
        "directly_answerable": sum(decision.can_answer for decision in decisions),
        "results": [decision.to_dict() for decision in decisions],
    }
