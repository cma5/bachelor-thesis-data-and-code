# Expanded intent-cache architecture

This version adds static and dynamic response modes around the intent cache.

## Request flow

```mermaid
flowchart TD
    U["POST /chat"] --> E{"Exact intent match?"}

    E -- Yes --> R["Load cached route"]
    E -- No --> S["Embedding + semantic candidates"]
    S --> J["Semantic reuse judge"]
    J --> M{"Intent selected?"}
    M -- Yes --> R
    M -- No --> P["MCP suitability planner"]

    P --> C{"MCP suitable?"}
    C -- No --> L["Generate static LLM answer"]
    C -- Yes --> N["Create program_v2 MCP route"]

    R --> V{"Response type"}
    V -- Static --> A["Return cached answer"]
    V -- program_v2 --> X["Execute single stored MCP call"]

    N --> X

    X --> F{"MCP output format"}
    F -- Text --> T["Use text as {answer}"]
    F -- Structured --> D["Resolve {answer.field} paths"]

    T --> G["Program template renderer"]
    D --> G

    G --> O["Return fresh rendered answer"]
    A --> O
    L --> O

    subgraph Cache["SQLite cache"]
        I["intents"]
        Q["questions + embeddings"]
        AN["versioned static answers"]
        MR["intent_mcp_routes<br/>single MCP call<br/>answer_template<br/>template_engine"]
    end

    S <--> Q
    R <--> I
    R <--> MR
    L --> I
    L --> AN
    N --> I
    N --> MR
    RP --> MR
```


1. **Exact-ish lookup**
   - Lowercases the question.
   - Removes periods and commas.
   - Collapses whitespace.
   - Uses `pyspellchecker` for a conservative dictionary correction.
   - Looks up the normalized question and follows its `intent_id`.
   - A static intent returns its current cached answer.
   - A dynamic intent calls its stored MCP tool and renders the fresh result through a deterministic program template. No model is called while rendering a cache hit.
   - If one normalized phrase points to multiple intents, it is treated as ambiguous and falls through to semantic judging.

2. **Semantic retrieval plus judge**
   - Embeds the incoming question.
   - Calculates cosine similarity against stored questions.
   - Keeps only candidates at or above `SIMILARITY_THRESHOLD`.
   - Deduplicates candidates by intent and retains the best representative question for each intent.
   - Sends the top `SEMANTIC_TOP_K` candidates (default: 5) to a judge model.
   - Candidates may contain either a cached answer or a dynamic MCP route.
   - The judge selects one known intent or rejects every candidate. A selected MCP intent executes the tool instead of returning stale text.

3. **Inline MCP planning**
   - If the judge rejects all candidates, the chat model first checks the callable MCP catalog.
   - If a tool is appropriate, the model does not generate or cache an answer. It creates a validated MCP call (service, tool, and JSON arguments) plus a program template.
   - Use `{answer}` when the MCP tool already returns a complete localized response. The planner enforces `output_format: "text"`, and the program passes that text through unchanged.
   - For composed responses, the planner requests `output_format: "structured"` when supported and uses fields such as `{answer.homeGoals}` in fixed prose.
   - When the same intent is requested again, the MCP call runs and the fresh result is rendered through the template.

4. **static generation**
   - If MCP is not appropriate, the chat model generates a normal answer.
   - A new intent and versioned answer are created, and the question is linked to that intent.

## MCP capability scan

`POST /mcp/check-questions` scans stored questions and persists whether each can be answered directly by a configured MCP service/tool. When a callable catalog is available, positive decisions also create or update the intent's MCP call and answer template. Future cache hits then use the dynamic route even if that intent still has an older static answer.

After deploying this version over an existing database, run one scan with `"only_unchecked": false` so questions checked by the earlier version can also receive dynamic routes.

Routes created by an earlier template implementation are detected through `template_engine`. On their first cache hit they are replanned once and saved as `program_v2`; following hits do not invoke a model. The v2 planner also removes optional null arguments and removes `game_date: "today"` unless the question explicitly says today/heute.

## Program template examples

If the MCP tool returns a complete text answer:

```text
Template: {answer}
MCP text: Deutschland und Paraguay spielten 1 zu 1.
Output:   Deutschland und Paraguay spielten 1 zu 1.
```

If the question needs fixed prose plus structured fields:

```text
Template: Mir geht's super, und dir? Deutschland spielte heute {answer.goalsGermany} zu {answer.goalsOpponent} gegen {answer.opponent}.
```

The renderer supports `{answer}` and dot-separated paths such as `{answer.score.home}`. Missing fields produce an error instead of invented text. Literal braces can be escaped as `{{` and `}}`.

Root `{answer}` templates always use text output. Structured output must reference at least one nested field. If a text-mode MCP server still returns a JSON envelope, the renderer uses its string `answer` or `message` field instead of displaying the complete JSON object.

Calls are persisted as an ordered JSON list with a result name. This version validates and executes exactly one call named `answer`; the storage shape is ready for multiple named results later.

Request body:

```json
{
  "limit": 100,
  "only_unchecked": true
}
```

There are two configuration modes:

### External capability service

Set `MCP_CAPABILITY_CHECK_URL` to an endpoint that accepts:

```json
{"question": "What is the weather in Berlin?"}
```

and returns:

```json
{
  "can_answer": true,
  "service_name": "weather-mcp",
  "tool_name": "get_forecast",
  "confidence": 0.98,
  "reason": "The tool provides current forecasts by location."
}
```

### Static MCP catalog plus judge model

Set `MCP_SERVICE_CATALOG_JSON`, for example:

```json
[
  {
    "name": "weather-mcp",
    "description": "Current weather and forecasts by location",
    "tools": [
      {
        "name": "get_forecast",
        "description": "Returns a forecast for a city",
        "input_schema": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    ],
    "url": "http://127.0.0.1:8001/mcp"
  }
]
```

The judge model decides whether one listed service/tool can directly answer each question. For execution, each static service must have an HTTP `url`, or `MCP_SERVER_URL` must provide the shared endpoint.

## Important environment variables

```dotenv
OPENAI_API_KEY=...
DB_PATH=cache.db
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-5.4-mini
JUDGE_MODEL=gpt-5-nano
JUDGE_REASONING_EFFORT=minimal
CHAT_MODEL_MOCK_RANDOM=true
SIMILARITY_THRESHOLD=0.90
SEMANTIC_TOP_K=5
SPELLCHECK_ENABLED=true
SPELLCHECK_LANGUAGE=de
SPELLCHECK_DISTANCE=1
SPELLCHECK_MIN_WORD_LENGTH=4
SPELLCHECK_EXTRA_WORDS=OpenAI,MCP,FastAPI
MCP_SERVER_URL=http://127.0.0.1:8001/mcp
MCP_SERVICE_NAME=CurrentWorldCupMock
MCP_MAX_TOOL_CALLS=4

MCP_CAPABILITY_CHECK_URL=
MCP_SERVICE_CATALOG_JSON=[]
```

## Run

Install dependencies and start the FastAPI application using the module path appropriate to your package layout, for example:

```bash
pip install -r requirements.txt
uvicorn your_package.main:app --reload
```
