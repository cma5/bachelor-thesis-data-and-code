import json
from dataclasses import asdict, dataclass
from typing import Optional

from . import config
from .db import db_lock, transaction, conn
from .embeddings import cosine_similarity
from .normalization import normalize_for_exact_match


@dataclass(frozen=True)
class SemanticCandidate:
    intent_id: int
    matched_question: str
    answer: str | None
    response_mode: str
    mcp_service_name: str | None
    mcp_tool_name: str | None
    similarity: float

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------
# Intent / Answer CRUD
# ---------------------

def create_intent(description: str | None = None) -> int:
    with transaction() as db:
        cursor = db.execute(
            "INSERT INTO intents (description) VALUES (?)",
            (description,),
        )
        return int(cursor.lastrowid)


def update_intent_with_answer_reference(intent_id: int, answer_id: int) -> int:
    with transaction() as db:
        db.execute(
            "UPDATE intents SET current_answer_id = ? WHERE id = ?",
            (answer_id, intent_id),
        )
    return intent_id


def save_new_answer(
    intent_id: int,
    answer: str,
    previous_version_id: int | None = None,
) -> int:
    with transaction() as db:
        row = db.execute(
            """
            SELECT COALESCE(MAX(version), 0) AS current_version
            FROM answers
            WHERE intent_id = ?
            """,
            (intent_id,),
        ).fetchone()
        next_version = int(row["current_version"]) + 1
        cursor = db.execute(
            """
            INSERT INTO answers
                (intent_id, answer_text, version, previous_version_id)
            VALUES (?, ?, ?, ?)
            """,
            (intent_id, answer, next_version, previous_version_id),
        )
        return int(cursor.lastrowid)


def save_question(question: str, embedding: list[float], intent_id: int) -> None:
    normalized = normalize_for_exact_match(question)
    serialized_embedding = json.dumps(embedding)
    with transaction() as db:
        existing = db.execute(
            "SELECT id FROM questions WHERE question = ? LIMIT 1",
            (question,),
        ).fetchone()
        if existing:
            db.execute(
                """
                UPDATE questions
                SET normalized_question = ?, embedding = ?, intent_id = ?
                WHERE id = ?
                """,
                (normalized, serialized_embedding, intent_id, int(existing["id"])),
            )
        else:
            db.execute(
                """
                INSERT INTO questions
                    (question, normalized_question, embedding, intent_id)
                VALUES (?, ?, ?, ?)
                """,
                (question, normalized, serialized_embedding, intent_id),
            )


def get_latest_answer_for_intent(intent_id: int) -> Optional[tuple[str, int]]:
    with db_lock:
        row = conn.execute(
            """
            SELECT a.answer_text, a.id
            FROM intents i
            JOIN answers a ON i.current_answer_id = a.id
            WHERE i.id = ?
            """,
            (intent_id,),
        ).fetchone()
    if not row:
        return None
    return str(row["answer_text"]), int(row["id"])


def find_exact_intent(question: str) -> Optional[int]:
    """Return one unambiguous intent for a normalized exact question."""
    normalized = normalize_for_exact_match(question)
    with db_lock:
        rows = conn.execute(
            """
            SELECT DISTINCT intent_id
            FROM questions
            WHERE normalized_question = ?
            """,
            (normalized,),
        ).fetchall()

    intent_ids = {int(row["intent_id"]) for row in rows}
    if len(intent_ids) != 1:
        return None
    return intent_ids.pop()


def backfill_normalized_questions() -> int:
    with db_lock:
        rows = conn.execute(
            """
            SELECT id, question
            FROM questions
            WHERE normalized_question IS NULL OR normalized_question = ''
            """
        ).fetchall()

    if not rows:
        return 0

    with transaction() as db:
        db.executemany(
            "UPDATE questions SET normalized_question = ? WHERE id = ?",
            [
                (normalize_for_exact_match(str(row["question"])), int(row["id"]))
                for row in rows
            ],
        )
    return len(rows)


def check_exact_match(question: str) -> Optional[tuple[str, int]]:
    """Resolve a normalized exact match to the current answer for its intent.

    If the same normalized phrase points at multiple intents, the match is
    treated as ambiguous and semantic judging gets a chance to decide instead.
    """
    intent_id = find_exact_intent(question)
    if intent_id is None:
        return None
    answer_row = get_latest_answer_for_intent(intent_id)
    if not answer_row:
        return None
    return answer_row[0], intent_id


def get_semantic_candidates(
    question_embedding: list[float],
    threshold: float = config.SIMILARITY_THRESHOLD,
    limit: int = config.SEMANTIC_TOP_K,
) -> list[SemanticCandidate]:
    """Return up to `limit` best candidates above threshold, unique by intent."""
    with db_lock:
        rows = conn.execute(
            """
            SELECT
                q.question,
                q.embedding,
                q.intent_id,
                a.answer_text,
                r.service_name,
                r.tool_name
            FROM questions q
            JOIN intents i ON q.intent_id = i.id
            LEFT JOIN answers a ON i.current_answer_id = a.id
            LEFT JOIN intent_mcp_routes r ON r.intent_id = i.id
            WHERE a.id IS NOT NULL OR r.intent_id IS NOT NULL
            """
        ).fetchall()

    best_by_intent: dict[int, SemanticCandidate] = {}
    for row in rows:
        try:
            stored_embedding = json.loads(row["embedding"])
            similarity = cosine_similarity(question_embedding, stored_embedding)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue

        if similarity < threshold:
            continue

        intent_id = int(row["intent_id"])
        candidate = SemanticCandidate(
            intent_id=intent_id,
            matched_question=str(row["question"]),
            answer=(
                str(row["answer_text"])
                if row["answer_text"] is not None
                else None
            ),
            response_mode=("mcp" if row["tool_name"] is not None else "static"),
            mcp_service_name=(
                str(row["service_name"])
                if row["service_name"] is not None
                else None
            ),
            mcp_tool_name=(
                str(row["tool_name"])
                if row["tool_name"] is not None
                else None
            ),
            similarity=similarity,
        )
        previous = best_by_intent.get(intent_id)
        if previous is None or candidate.similarity > previous.similarity:
            best_by_intent[intent_id] = candidate

    return sorted(
        best_by_intent.values(),
        key=lambda candidate: candidate.similarity,
        reverse=True,
    )[:limit]