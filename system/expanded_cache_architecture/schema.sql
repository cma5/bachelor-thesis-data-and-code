PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS intents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    description TEXT,
    current_answer_id INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (current_answer_id) REFERENCES answers(id)
);

CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    intent_id INTEGER NOT NULL,
    answer_text TEXT NOT NULL,
    version INTEGER NOT NULL,
    previous_version_id INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (intent_id) REFERENCES intents(id),
    FOREIGN KEY (previous_version_id) REFERENCES answers(id),
    UNIQUE (intent_id, version)
);

CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL UNIQUE,
    normalized_question TEXT,
    embedding TEXT NOT NULL,
    intent_id INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (intent_id) REFERENCES intents(id)
);

CREATE INDEX IF NOT EXISTS idx_questions_normalized
    ON questions(normalized_question);
CREATE INDEX IF NOT EXISTS idx_questions_intent
    ON questions(intent_id);

CREATE TABLE IF NOT EXISTS question_mcp_routes (
    question_id INTEGER PRIMARY KEY,
    can_answer INTEGER NOT NULL,
    service_name TEXT,
    tool_name TEXT,
    confidence REAL,
    reason TEXT,
    checked_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE
);

-- Dynamic intents never store a completed answer. The ordered JSON call list
-- currently contains exactly one item, leaving room for multi-tool execution
-- later. answer_template is interpreted by program_v2 without an LLM call.
CREATE TABLE IF NOT EXISTS intent_mcp_routes (
    intent_id INTEGER PRIMARY KEY,
    service_name TEXT NOT NULL,
    server_url TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    tool_arguments_json TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL,
    answer_template TEXT NOT NULL,
    template_engine TEXT NOT NULL DEFAULT 'program_v2',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (intent_id) REFERENCES intents(id) ON DELETE CASCADE
);