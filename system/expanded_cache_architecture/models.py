from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


class MCPQuestionScanRequest(BaseModel):
    limit: int = Field(default=100, ge=1, le=10_000)
    only_unchecked: bool = True
