# World Cup MCP Server

This folder contains a local, JSON-backed MCP server for FIFA World Cup 2026
data. It is used by the expanded cache prototype to answer dynamic questions
without calling an external sports API.

## Files

- `mcp_world_cup_server.py`: FastMCP server exposing tools for matches, teams,
  squads, groups, standings, scores, scorers, and related World Cup facts.
- `2026/*.json`: static tournament data snapshot.
- `de.json`: German language mapping table used for localized responses.
- `requirements.txt`: dependency needed to run the MCP server.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 mcp_world_cup_server.py
```

The default host is `127.0.0.1` and the default port is `8001`. Override them
with environment variables:

```bash
MCP_WORLD_CUP_HOST=127.0.0.1 MCP_WORLD_CUP_PORT=8001 python3 mcp_world_cup_server.py
```

Set `MCP_WORLD_CUP_DATA_DIR` if the JSON data is stored outside this folder.

## Notes

The server reads only local JSON files. It does not fetch live scores, call a
translation API, or update tournament data at runtime.
