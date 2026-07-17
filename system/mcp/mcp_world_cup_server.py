"""JSON-backed FIFA World Cup 2026 MCP server.

Runtime data comes from the ``worldcup*.json`` files beside this module (or
from ``MCP_WORLD_CUP_DATA_DIR``).  Language mappings such as ``de.json`` are
generated ahead of time by ``generate_mapping_tables.py``.  The server makes
no API or translation-service calls.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from difflib import get_close_matches
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp.server.fastmcp import FastMCP


SERVER_NAME = "CurrentWorldCup"
DEFAULT_TIMEZONE = "Europe/Berlin"
DATA_DIR = Path(os.getenv("MCP_WORLD_CUP_DATA_DIR", Path(__file__).resolve().parent))
MCP_HOST = os.getenv("MCP_WORLD_CUP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MCP_WORLD_CUP_PORT", "8001"))


def _read_json(filename: str) -> Any:
    path = DATA_DIR / filename
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required data file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON in {path}: {exc}") from exc


TOURNAMENT = _read_json("2026/worldcup.json")
RAW_MATCHES: list[dict[str, Any]] = TOURNAMENT["matches"]
MATCHES: list[dict[str, Any]] = [
    {**match, "_num": match.get("num", index + 1)} for index, match in enumerate(RAW_MATCHES)
]
MATCH_BY_NUM = {match["_num"]: match for match in MATCHES}
TEAMS = {team["name"]: team for team in _read_json("2026/worldcup.teams.json")}
SQUADS = {squad["name"]: squad for squad in _read_json("2026/worldcup.squads.json")}
GROUPS = _read_json("2026/worldcup.groups.json")["groups"]
STADIUMS = _read_json("2026/worldcup.stadiums.json")["stadiums"]
DATA_UPDATED_AT = datetime.fromtimestamp(
    (DATA_DIR / "2026/worldcup.json").stat().st_mtime, tz=timezone.utc
).replace(microsecond=0).isoformat()


EN = {
    "language": "en",
    "teams": {name: name for name in TEAMS},
    "continents": {team["continent"]: team["continent"] for team in TEAMS.values()},
    "rounds": {match["round"]: match["round"] for match in MATCHES},
    "positions": {"GK": "Goalkeeper", "DF": "Defender", "MF": "Midfielder", "FW": "Forward"},
    "statuses": {"scheduled": "scheduled", "live": "live", "finished": "finished"},
    "labels": {
        "goal": "goal", "own_goal": "own goal", "penalties": "penalties",
        "extra_time": "extra time", "winner_of": "Winner of match {num}",
        "loser_of": "Loser of match {num}",
    },
    "messages": {
        "matches_count": "There are {count} World Cup match(es) on {date}.",
        "static_warning": "Static JSON snapshot; this is not a live feed.",
        "provide_search": "Provide game_id or at least one team name. Call get_todays_games first to obtain game IDs.",
        "unknown_id": "No game exists with game_id '{value}'.",
        "unknown_team": "Unknown team: {value}",
        "unknown_opponent": "Unknown opponent: {value}",
        "no_match": "No matching game was found in the tournament data.",
        "ambiguous": "Several games matched. Call get_game_details again with one of these game IDs.",
        "invalid_format": "output_format must be 'structured' or 'text'.",
        "query_count": "Found {count} matching World Cup game(s).",
        "no_query_match": "No games matched the request.",
    },
}


mcp = FastMCP(
    SERVER_NAME,
    stateless_http=True,
    json_response=True,
    host=MCP_HOST,
    port=MCP_PORT,
    instructions=(
        "World Cup 2026 data loaded from local JSON; no live API is used. "
        "Choose exactly one narrow tool that matches the user's intent. The client LLM "
        "does the intent routing; tools do not parse natural-language questions. Each "
        "tool returns a concise, localized final answer in 'answer' plus optional "
        "structured data. Prefer get_top_scorers, get_games_on_date, get_team_games, "
        "get_match_result, get_group_standings, get_player_goals, or get_team_info. "
        "Pass language='en' or language='de' and output_format='structured' or 'text'."
    ),
)


def _language(value: str) -> tuple[str, dict[str, Any]]:
    aliases = {"english": "en", "englisch": "en", "german": "de", "deutsch": "de"}
    language = aliases.get(value.casefold().strip(), value.casefold().strip())
    if language == "en":
        return language, EN
    path = DATA_DIR / f"{language}.json"
    if not path.is_file():
        raise ValueError(f"No mapping table exists for language '{value}'.")
    mapping = _read_json(path.name)
    return language, mapping


def _output_format(value: str) -> str:
    normalized = value.casefold().strip()
    if normalized not in {"structured", "text"}:
        raise ValueError(EN["messages"]["invalid_format"])
    return normalized


def _timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone '{name}'. Use an IANA timezone such as 'Europe/Berlin'.") from exc


def _kickoff(match: dict[str, Any]) -> datetime:
    parsed = re.fullmatch(r"(\d{2}):(\d{2}) UTC([+-]\d{1,2})", match["time"])
    if not parsed:
        raise RuntimeError(f"Unsupported kickoff format in match {match['_num']}: {match['time']}")
    hour, minute, offset = map(int, parsed.groups())
    return datetime.fromisoformat(match["date"]).replace(
        hour=hour, minute=minute, tzinfo=timezone(timedelta(hours=offset))
    )


def _parse_date(raw_date: str | None, timezone_name: str) -> date:
    today = datetime.now(_timezone(timezone_name)).date()
    if raw_date is None or raw_date.casefold().strip() == "today":
        return today
    relative = {"tomorrow": 1, "yesterday": -1}
    normalized = raw_date.casefold().strip()
    if normalized in relative:
        return today + timedelta(days=relative[normalized])
    try:
        return date.fromisoformat(raw_date)
    except ValueError as exc:
        raise ValueError("game_date must be 'today', 'tomorrow', 'yesterday', or YYYY-MM-DD.") from exc


def _score_pair(match: dict[str, Any]) -> list[int] | None:
    score = match.get("score")
    if not isinstance(score, dict):
        return None
    for key in ("p", "et", "ft"):
        if key in score:
            return score[key]
    return None


def _display_score_pair(match: dict[str, Any]) -> list[int] | None:
    """Return the football score, excluding a separate penalty shoot-out."""
    score = match.get("score")
    if not isinstance(score, dict):
        return None
    return score.get("et") or score.get("ft")


def _winner(match: dict[str, Any]) -> str | None:
    score = _score_pair(match)
    if score is None or score[0] == score[1]:
        return None
    return match["team1"] if score[0] > score[1] else match["team2"]


def _loser(match: dict[str, Any]) -> str | None:
    winner = _winner(match)
    if winner is None:
        return None
    return match["team2"] if winner == match["team1"] else match["team1"]


def _resolve_reference(value: str, seen: set[str] | None = None) -> str | None:
    if value in TEAMS:
        return value
    reference = re.fullmatch(r"([WL])(\d+)", value)
    if not reference:
        return None
    seen = seen or set()
    if value in seen:
        return None
    seen.add(value)
    source = MATCH_BY_NUM.get(int(reference.group(2)))
    if source is None:
        return None
    selected = _winner(source) if reference.group(1) == "W" else _loser(source)
    return _resolve_reference(selected, seen) if selected else None


def _participant(value: str, language: str, mapping: dict[str, Any]) -> str:
    resolved = _resolve_reference(value)
    if resolved:
        return mapping["teams"].get(resolved, resolved)
    reference = re.fullmatch(r"([WL])(\d+)", value)
    if reference:
        key = "winner_of" if reference.group(1) == "W" else "loser_of"
        return mapping["labels"][key].format(num=reference.group(2))
    return value


def _status(match: dict[str, Any]) -> str:
    if isinstance(match.get("score"), dict):
        return "finished"
    now = datetime.now(timezone.utc)
    kickoff = _kickoff(match).astimezone(timezone.utc)
    return "live" if kickoff <= now <= kickoff + timedelta(hours=3) else "scheduled"


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _aliases(mapping: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for name, metadata in TEAMS.items():
        for alias in (name, mapping["teams"].get(name, name), metadata["fifa_code"]):
            result[_normalize(alias)] = name
    result.update({"united states": "USA", "us": "USA", "holland": "Netherlands"})
    return result


def _resolve_team(value: str, mapping: dict[str, Any]) -> tuple[str | None, list[str]]:
    aliases = _aliases(mapping)
    normalized = _normalize(value)
    if normalized in aliases:
        return aliases[normalized], []
    close = get_close_matches(normalized, aliases, n=3, cutoff=0.55)
    suggestions = list(dict.fromkeys(mapping["teams"].get(aliases[item], aliases[item]) for item in close))
    return None, suggestions


def _game_id(match: dict[str, Any]) -> str:
    return f"WC26-{match['_num']:03d}"


def _score_data(match: dict[str, Any]) -> dict[str, Any] | None:
    score = match.get("score")
    if not isinstance(score, dict):
        return None
    return {
        "half_time": score.get("ht"),
        "full_time": score.get("ft"),
        "extra_time": score.get("et"),
        "penalties": score.get("p"),
        "deciding_score": _score_pair(match),
    }


def _events(match: dict[str, Any], language: str, mapping: dict[str, Any]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for side, field in (("team1", "goals1"), ("team2", "goals2")):
        for goal in match.get(field, []):
            own_goal = bool(goal.get("owngoal"))
            events.append({
                "language": language,
                "minute": goal["minute"],
                "type": mapping["labels"]["own_goal" if own_goal else "goal"],
                "team": _participant(match[side], language, mapping),
                "player": goal["name"],
                "own_goal": own_goal,
            })
    events.sort(key=lambda event: int(re.match(r"\d+", str(event["minute"])).group()))
    return events


def _summary(match: dict[str, Any], timezone_name: str, language: str, mapping: dict[str, Any]) -> dict[str, Any]:
    home = _participant(match["team1"], language, mapping)
    away = _participant(match["team2"], language, mapping)
    score = _display_score_pair(match)
    penalties = match.get("score", {}).get("p") if isinstance(match.get("score"), dict) else None
    return {
        "language": language,
        "game_id": _game_id(match),
        "match_number": match["_num"],
        "match": f"{home} vs {away}",
        "home_team": home,
        "away_team": away,
        "kickoff": _kickoff(match).astimezone(_timezone(timezone_name)).isoformat(),
        "timezone": timezone_name,
        "round": mapping["rounds"].get(match["round"], match["round"]),
        "group": match.get("group"),
        "status": mapping["statuses"][_status(match)],
        "score": f"{score[0]}-{score[1]}" if score else None,
        "penalty_score": f"{penalties[0]}-{penalties[1]}" if penalties else None,
        "ground": match["ground"],
        "is_live_data": False,
    }


def _team_details(name: str, language: str, mapping: dict[str, Any]) -> dict[str, Any] | None:
    resolved = _resolve_reference(name)
    if not resolved or resolved not in TEAMS:
        return None
    metadata = TEAMS[resolved]
    squad = SQUADS.get(resolved, {})
    players = [
        {
            "language": language,
            **player,
            "position": mapping["positions"].get(player["pos"], player["pos"]),
        }
        for player in squad.get("players", [])
    ]
    return {
        "language": language,
        "name": mapping["teams"].get(resolved, resolved),
        "canonical_name": resolved,
        "fifa_code": metadata["fifa_code"],
        "flag": metadata.get("flag_icon"),
        "group": metadata.get("group"),
        "confederation": metadata.get("confed"),
        "continent": mapping["continents"].get(metadata["continent"], metadata["continent"]),
        "squad": players,
    }


def _text_for_games(games: list[dict[str, Any]], day: date, timezone_name: str, language: str, mapping: dict[str, Any]) -> str:
    header = mapping["messages"]["matches_count"].format(count=len(games), date=day.isoformat())
    lines = [header]
    for match in games:
        summary = _summary(match, timezone_name, language, mapping)
        kickoff = datetime.fromisoformat(summary["kickoff"]).strftime("%Y-%m-%d %H:%M")
        score = f" {summary['score']}" if summary["score"] else ""
        if summary["penalty_score"]:
            score += f" ({mapping['labels']['penalties']} {summary['penalty_score']})"
        lines.append(f"{summary['match']}{score} — {summary['round']}, {kickoff}, {summary['ground']} ({summary['status']})")
    return "\n".join(lines)


def _text_for_game(match: dict[str, Any], timezone_name: str, language: str, mapping: dict[str, Any]) -> str:
    summary = _summary(match, timezone_name, language, mapping)
    kickoff = datetime.fromisoformat(summary["kickoff"]).strftime("%Y-%m-%d %H:%M")
    score = f" {summary['score']}" if summary["score"] else ""
    if summary["penalty_score"]:
        score += f" ({mapping['labels']['penalties']} {summary['penalty_score']})"
    lines = [f"{summary['match']}{score} — {summary['round']}, {kickoff}, {summary['ground']} ({summary['status']})"]
    for event in _events(match, language, mapping):
        lines.append(f"{event['minute']}' {event['type']}: {event['player']} ({event['team']})")
    return "\n".join(lines)


def _envelope(language: str, output_format: str, **values: Any) -> dict[str, Any]:
    answer = values.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("MCP tool did not produce a valid final answer.")
    return {
        "language": language,
        "output_format": output_format,
        **values,
        "data_updated_at": DATA_UPDATED_AT,
        "is_live_data": False,
    }


def _full_game(match: dict[str, Any], timezone_name: str, language: str, mapping: dict[str, Any]) -> dict[str, Any]:
    """Build the complete, self-contained representation of one game."""
    return {
        **_summary(match, timezone_name, language, mapping),
        "language": language,
        "tournament": TOURNAMENT["name"],
        "score_details": _score_data(match),
        "events": _events(match, language, mapping),
        "home_team_details": _team_details(match["team1"], language, mapping),
        "away_team_details": _team_details(match["team2"], language, mapping),
    }


def _teams_in_match(match: dict[str, Any]) -> set[str]:
    return {
        team for team in (_resolve_reference(match["team1"]), _resolve_reference(match["team2"]))
        if team is not None
    }


def _query_team(question: str, mapping: dict[str, Any]) -> list[str]:
    """Find explicitly mentioned teams, preferring longer aliases."""
    normalized = f" {_normalize(question)} "
    found: list[str] = []
    aliases = sorted(_aliases(mapping).items(), key=lambda item: len(item[0]), reverse=True)
    for alias, canonical in aliases:
        if len(alias) < 3 and alias not in {"us"}:
            continue
        if f" {alias} " in normalized and canonical not in found:
            found.append(canonical)
    return found[:2]


def _match_number(value: str | None) -> int | None:
    if not value:
        return None
    parsed = re.fullmatch(r"(?:WC26-)?0*(\d{1,3})", value.strip(), re.IGNORECASE)
    return int(parsed.group(1)) if parsed else None


def _standings(matches: list[dict[str, Any]], group: str | None, language: str, mapping: dict[str, Any]) -> list[dict[str, Any]]:
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for match in matches:
        if not match.get("group"):
            continue
        match_group = re.sub(r"^group\s+", "", str(match["group"]), flags=re.IGNORECASE).upper()
        if group and match_group != re.sub(r"^group\s+", "", group, flags=re.IGNORECASE).upper():
            continue
        home, away = _resolve_reference(match["team1"]), _resolve_reference(match["team2"])
        score = _display_score_pair(match)
        if not home or not away or score is None:
            continue
        for team in (home, away):
            table.setdefault((match_group, team), {"group": match_group, "team": mapping["teams"].get(team, team), "played": 0, "won": 0, "drawn": 0, "lost": 0, "goals_for": 0, "goals_against": 0, "points": 0})
        home_row, away_row = table[(match_group, home)], table[(match_group, away)]
        home_row["played"] += 1
        away_row["played"] += 1
        home_row["goals_for"] += score[0]
        home_row["goals_against"] += score[1]
        away_row["goals_for"] += score[1]
        away_row["goals_against"] += score[0]
        if score[0] == score[1]:
            home_row["drawn"] += 1
            away_row["drawn"] += 1
            home_row["points"] += 1
            away_row["points"] += 1
        else:
            winner, loser = (home_row, away_row) if score[0] > score[1] else (away_row, home_row)
            winner["won"] += 1
            winner["points"] += 3
            loser["lost"] += 1
    rows = list(table.values())
    for row in rows:
        row["goal_difference"] = row["goals_for"] - row["goals_against"]
    rows.sort(key=lambda row: (row["group"], -row["points"], -row["goal_difference"], -row["goals_for"], row["team"]))
    positions: dict[str, int] = {}
    for row in rows:
        positions[row["group"]] = positions.get(row["group"], 0) + 1
        row["position"] = positions[row["group"]]
    return rows


def _query_statistics(matches: list[dict[str, Any]], language: str, mapping: dict[str, Any]) -> dict[str, Any]:
    scorers: dict[str, int] = {}
    team_goals: dict[str, int] = {}
    finished = 0
    for match in matches:
        score = _display_score_pair(match)
        if score:
            finished += 1
            for side, goals in (("team1", score[0]), ("team2", score[1])):
                team = _participant(match[side], language, mapping)
                team_goals[team] = team_goals.get(team, 0) + goals
        for event in _events(match, language, mapping):
            if not event["own_goal"]:
                scorers[event["player"]] = scorers.get(event["player"], 0) + 1
    ranked_scorers = sorted(scorers.items(), key=lambda item: (-item[1], item[0]))
    return {
        "games": len(matches),
        "finished_games": finished,
        "total_goals": sum(team_goals.values()),
        "goals_by_team": dict(sorted(team_goals.items(), key=lambda item: (-item[1], item[0]))),
        "top_scorers": [{"player": player, "goals": goals} for player, goals in ranked_scorers],
    }


def _query_answer(
    matches: list[dict[str, Any]], question: str, timezone_name: str,
    language: str, mapping: dict[str, Any], standings: list[dict[str, Any]],
    statistics: dict[str, Any], limit: int,
) -> str:
    if not matches:
        return mapping["messages"].get("no_query_match", "No games matched the request.")
    lines = [mapping["messages"].get("query_count", "Found {count} matching World Cup game(s).").format(count=len(matches))]
    detail_words = {"score", "result", "when", "where", "scored", "goal", "who", "game", "match"}
    normalized = set(_normalize(question).split())
    selected = matches[:limit]
    for match in selected:
        lines.append(_text_for_game(match, timezone_name, language, mapping) if len(matches) == 1 and normalized & detail_words else _text_for_games([match], _kickoff(match).astimezone(_timezone(timezone_name)).date(), timezone_name, language, mapping).split("\n", 1)[-1])
    if len(matches) > limit:
        lines.append(f"{len(matches) - limit} additional matching game(s) omitted from this response.")
    if normalized & {"goal", "goals", "scorer", "scorers", "scored"}:
        lines.append(f"Total goals: {statistics['total_goals']}.")
        if statistics["top_scorers"]:
            leaders = ", ".join(f"{item['player']} ({item['goals']})" for item in statistics["top_scorers"][:10])
            lines.append(f"Top scorers: {leaders}.")
    if standings:
        lines.append("Standings: " + "; ".join(f"Group {row['group']} {row['position']}. {row['team']} {row['points']} pts ({row['goal_difference']:+d})" for row in standings))
    return "\n".join(lines)


def _legacy_ask_world_cup(
    question: str,
    game_id: str | None = None,
    team: str | None = None,
    opponent: str | None = None,
    game_date: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    round: str | None = None,
    group: str | None = None,
    venue: str | None = None,
    status: str | None = None,
    player: str | None = None,
    timezone: str = DEFAULT_TIMEZONE,
    language: str = "en",
    output_format: str = "structured",
    limit: int = 25,
) -> dict[str, Any]:
    """Answer almost any question about World Cup games in one call.

    The natural-language question is used to infer game IDs, teams, dates,
    groups, rounds, venues, status and players. Optional filters override or
    refine that inference. The response never requires a second call merely
    because multiple games match: it includes the matches, full game details,
    aggregate goals/scorers, computed group standings, and relevant squads.

    Args:
        question: The user's complete question; pass it verbatim.
        game_id: Optional WC26-NNN or numeric match number.
        team: Optional team name, localized name, or FIFA code.
        opponent: Optional second team.
        game_date: today, tomorrow, yesterday, or YYYY-MM-DD.
        date_from: Optional inclusive YYYY-MM-DD lower bound.
        date_to: Optional inclusive YYYY-MM-DD upper bound.
        round: Optional round/stage name.
        group: Optional group, such as A or Group A.
        venue: Optional stadium/ground text.
        status: Optional scheduled, live, or finished.
        player: Optional scorer/player name.
        timezone: IANA timezone for date selection and kickoff display.
        language: en/English, de/German, or another generated mapping.
        output_format: structured for data plus answer, or text for answer only.
        limit: Maximum games returned, from 1 to 100.
    """
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    zone = _timezone(timezone)
    if not question or not question.strip():
        raise ValueError("question must contain the user's complete request.")
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100.")

    normalized_question = _normalize(question)
    inferred_id = re.search(r"\b(?:wc26[- ]?0*)?(\d{1,3})\b", question, re.IGNORECASE) if "wc26" in question.casefold() else None
    number = _match_number(game_id) or (int(inferred_id.group(1)) if inferred_id else None)
    filters: dict[str, Any] = {}
    matches = list(MATCHES)
    if number is not None:
        matches = [MATCH_BY_NUM[number]] if number in MATCH_BY_NUM else []
        filters["game_id"] = f"WC26-{number:03d}"

    explicit_teams: list[str] = []
    for value in (team, opponent):
        if value:
            resolved, suggestions = _resolve_team(value, mapping)
            if not resolved:
                hint = f" Suggestions: {', '.join(suggestions)}." if suggestions else ""
                raise ValueError(f"Unknown team: {value}.{hint}")
            explicit_teams.append(resolved)
    requested_teams = explicit_teams or _query_team(question, mapping)
    for requested in requested_teams:
        matches = [match for match in matches if requested in _teams_in_match(match)]
    if requested_teams:
        filters["teams"] = [mapping["teams"].get(value, value) for value in requested_teams]

    inferred_date: str | None = None
    iso_date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", question)
    for relative in ("today", "tomorrow", "yesterday"):
        if relative in normalized_question.split():
            inferred_date = relative
            break
    inferred_date = inferred_date or (iso_date.group() if iso_date else None)
    selected_date = game_date or inferred_date
    if selected_date:
        day = _parse_date(selected_date, timezone)
        matches = [match for match in matches if _kickoff(match).astimezone(zone).date() == day]
        filters["date"] = day.isoformat()
    for raw, key, comparison in ((date_from, "date_from", "from"), (date_to, "date_to", "to")):
        if raw:
            try:
                boundary = date.fromisoformat(raw)
            except ValueError as exc:
                raise ValueError(f"{key} must be YYYY-MM-DD.") from exc
            matches = [match for match in matches if (_kickoff(match).astimezone(zone).date() >= boundary if comparison == "from" else _kickoff(match).astimezone(zone).date() <= boundary)]
            filters[key] = boundary.isoformat()

    inferred_group = re.search(r"\bgroup\s+([a-z])\b", question, re.IGNORECASE)
    selected_group = group or (inferred_group.group(1).upper() if inferred_group else None)
    if selected_group:
        selected_group = re.sub(r"^group\s+", "", selected_group, flags=re.IGNORECASE).upper()
        matches = [match for match in matches if re.sub(r"^group\s+", "", str(match.get("group", "")), flags=re.IGNORECASE).upper() == selected_group]
        filters["group"] = selected_group

    selected_round = round
    if not selected_round:
        for canonical, localized in mapping["rounds"].items():
            if _normalize(canonical) in normalized_question or _normalize(localized) in normalized_question:
                selected_round = canonical
                break
    if selected_round:
        round_key = _normalize(selected_round)
        matches = [match for match in matches if round_key in {_normalize(match["round"]), _normalize(mapping["rounds"].get(match["round"], match["round"]))}]
        filters["round"] = selected_round

    selected_venue = venue
    if not selected_venue:
        grounds = sorted({str(match.get("ground", "")) for match in MATCHES}, key=len, reverse=True)
        selected_venue = next((ground for ground in grounds if ground and _normalize(ground) in normalized_question), None)
    if selected_venue:
        needle = _normalize(selected_venue)
        matches = [match for match in matches if needle in _normalize(str(match.get("ground", "")))]
        filters["venue"] = selected_venue

    selected_status = status or next((value for value in ("scheduled", "live", "finished") if value in normalized_question.split()), None)
    if selected_status:
        selected_status = selected_status.casefold().strip()
        if selected_status not in {"scheduled", "live", "finished"}:
            raise ValueError("status must be scheduled, live, or finished.")
        matches = [match for match in matches if _status(match) == selected_status]
        filters["status"] = selected_status

    if player:
        needle = _normalize(player)
        matches = [match for match in matches if any(needle in _normalize(event["player"]) for event in _events(match, language, mapping))]
        filters["player"] = player

    matches.sort(key=_kickoff)
    wants_standings = bool(re.search(r"\b(standings|table|points|rank|ranking)\b", normalized_question))
    standings = _standings(MATCHES, selected_group, language, mapping) if wants_standings else []
    statistics = _query_statistics(matches, language, mapping)
    answer = _query_answer(matches, question, timezone, language, mapping, standings, statistics, limit)
    common = {
        "question": question,
        "tournament": TOURNAMENT["name"],
        "filters": filters,
        "match_count": len(matches),
        "answer": answer,
        "warning": mapping["messages"]["static_warning"],
    }
    if output_format == "text":
        return _envelope(language, output_format, **common)
    selected_matches = matches[:limit]
    team_details = [details for value in requested_teams if (details := _team_details(value, language, mapping))]
    return _envelope(
        language, output_format, **common,
        games=[_full_game(match, timezone, language, mapping) for match in selected_matches],
        truncated=len(matches) > limit,
        aggregate_statistics=statistics,
        standings=standings,
        teams=team_details,
        tournament_context={
            "total_games": len(MATCHES),
            "groups": GROUPS,
            "stadiums": STADIUMS,
        },
    )


def _localized(language: str, english: str, german: str) -> str:
    return german if language == "de" else english


def _required_team(value: str, mapping: dict[str, Any]) -> str:
    resolved, suggestions = _resolve_team(value, mapping)
    if resolved:
        return resolved
    hint = f" Suggestions: {', '.join(suggestions)}." if suggestions else ""
    raise ValueError(f"Unknown team: {value}.{hint}")


def _compact_match(match: dict[str, Any], timezone_name: str, language: str, mapping: dict[str, Any]) -> str:
    summary = _summary(match, timezone_name, language, mapping)
    kickoff = datetime.fromisoformat(summary["kickoff"]).strftime("%Y-%m-%d %H:%M")
    score = f" {summary['score']}" if summary["score"] else ""
    if summary["penalty_score"]:
        score += f" ({mapping['labels']['penalties']} {summary['penalty_score']})"
    return f"{summary['match']}{score} — {kickoff}, {summary['ground']}"


@mcp.tool()
def get_top_scorers(
    limit: int = 1,
    team: str | None = None,
    language: str = "en",
    output_format: str = "text",
) -> dict[str, Any]:
    """Return only the tournament's leading goal scorer(s).

    Use this for questions such as "Who has scored the most goals?" or
    "Wer hat die meisten Tore geschossen?". Set team to restrict the ranking
    to matches involving one team. No question text is accepted.
    """
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50.")
    matches = [match for match in MATCHES if isinstance(match.get("score"), dict)]
    canonical_team = None
    if team:
        canonical_team = _required_team(team, mapping)
        matches = [match for match in matches if canonical_team in _teams_in_match(match)]
    scorers = _query_statistics(matches, language, mapping)["top_scorers"][:limit]
    if scorers:
        rendered = ", ".join(
            f"{row['player']} — {row['goals']} "
            f"{_localized(language, 'goal' if row['goals'] == 1 else 'goals', 'Tor' if row['goals'] == 1 else 'Tore')}"
            for row in scorers
        )
        answer = f"{rendered}."
    else:
        answer = _localized(language, "No goals are recorded yet.", "Bisher sind keine Tore erfasst.")
    values: dict[str, Any] = {"answer": answer, "scorers": scorers}
    if canonical_team:
        values["team"] = mapping["teams"].get(canonical_team, canonical_team)
    return _envelope(language, output_format, **values)


@mcp.tool()
def get_games_on_date(
    game_date: str = "today",
    timezone: str = DEFAULT_TIMEZONE,
    team: str | None = None,
    language: str = "en",
    output_format: str = "text",
) -> dict[str, Any]:
    """Return the games on one date, optionally restricted to a team."""
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    zone = _timezone(timezone)
    day = _parse_date(game_date, timezone)
    canonical_team = _required_team(team, mapping) if team else None
    matches = [
        match for match in MATCHES
        if _kickoff(match).astimezone(zone).date() == day
        and (canonical_team is None or canonical_team in _teams_in_match(match))
    ]
    matches.sort(key=_kickoff)
    if matches:
        answer = "\n".join(_compact_match(match, timezone, language, mapping) for match in matches)
    else:
        answer = _localized(language, f"No games on {day.isoformat()}.", f"Am {day.isoformat()} finden keine Spiele statt.")
    return _envelope(
        language, output_format, answer=answer, date=day.isoformat(), timezone=timezone,
        game_count=len(matches), games=[_summary(match, timezone, language, mapping) for match in matches],
    )


@mcp.tool()
def get_team_games(
    team: str,
    selection: str = "all",
    limit: int = 10,
    timezone: str = DEFAULT_TIMEZONE,
    language: str = "en",
    output_format: str = "text",
) -> dict[str, Any]:
    """Return a team's next, last, upcoming, finished, or all games.

    selection must be next, last, upcoming, results, or all. Use next/last for
    singular questions so the response contains exactly one game.
    """
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    _timezone(timezone)
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50.")
    selection = selection.casefold().strip()
    if selection not in {"next", "last", "upcoming", "results", "all"}:
        raise ValueError("selection must be next, last, upcoming, results, or all.")
    canonical = _required_team(team, mapping)
    matches = sorted([match for match in MATCHES if canonical in _teams_in_match(match)], key=_kickoff)
    finished = [match for match in matches if isinstance(match.get("score"), dict)]
    upcoming = [match for match in matches if not isinstance(match.get("score"), dict)]
    if selection == "next":
        selected = upcoming[:1]
    elif selection == "last":
        selected = finished[-1:]
    elif selection == "upcoming":
        selected = upcoming[:limit]
    elif selection == "results":
        selected = list(reversed(finished[-limit:]))
    else:
        selected = matches[:limit]
    if selected:
        answer = "\n".join(_compact_match(match, timezone, language, mapping) for match in selected)
    else:
        label = mapping["teams"].get(canonical, canonical)
        answer = _localized(language, f"No matching games found for {label}.", f"Keine passenden Spiele für {label} gefunden.")
    return _envelope(
        language, output_format, answer=answer, team=mapping["teams"].get(canonical, canonical),
        selection=selection, game_count=len(selected),
        games=[_full_game(match, timezone, language, mapping) for match in selected],
    )


@mcp.tool()
def get_match_result(
    game_id: str | None = None,
    team: str | None = None,
    opponent: str | None = None,
    game_date: str | None = None,
    timezone: str = DEFAULT_TIMEZONE,
    language: str = "en",
    output_format: str = "text",
) -> dict[str, Any]:
    """Return concise result details for a match selected by ID or teams."""
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    zone = _timezone(timezone)
    matches = list(MATCHES)
    if game_id:
        number = _match_number(game_id)
        matches = [MATCH_BY_NUM[number]] if number in MATCH_BY_NUM else []
    else:
        if not team:
            raise ValueError("Provide game_id or team.")
        for value in (team, opponent):
            if value:
                canonical = _required_team(value, mapping)
                matches = [match for match in matches if canonical in _teams_in_match(match)]
        if game_date:
            day = _parse_date(game_date, timezone)
            matches = [match for match in matches if _kickoff(match).astimezone(zone).date() == day]
    matches.sort(key=_kickoff)
    if not matches:
        answer = _localized(language, "No matching game found.", "Kein passendes Spiel gefunden.")
    else:
        answer = "\n".join(_text_for_game(match, timezone, language, mapping) for match in matches[:10])
    return _envelope(
        language, output_format, answer=answer, match_count=len(matches),
        games=[_full_game(match, timezone, language, mapping) for match in matches[:10]],
        truncated=len(matches) > 10,
    )


@mcp.tool()
def get_group_standings(
    group: str,
    language: str = "en",
    output_format: str = "text",
) -> dict[str, Any]:
    """Return the computed table for exactly one World Cup group."""
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    normalized_group = re.sub(r"^group\s+", "", group, flags=re.IGNORECASE).upper()
    rows = _standings(MATCHES, normalized_group, language, mapping)
    if rows:
        answer = "\n".join(
            f"{row['position']}. {row['team']} — {row['points']} {_localized(language, 'pts', 'Pkt.')}, {row['goal_difference']:+d}"
            for row in rows
        )
    else:
        answer = _localized(language, f"No standings available for Group {normalized_group}.", f"Für Gruppe {normalized_group} ist keine Tabelle verfügbar.")
    return _envelope(language, output_format, answer=answer, group=normalized_group, standings=rows)


@mcp.tool()
def get_player_goals(
    player: str,
    team: str | None = None,
    language: str = "en",
    output_format: str = "text",
) -> dict[str, Any]:
    """Return the recorded goal total and scoring games for one player."""
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    canonical_team = _required_team(team, mapping) if team else None
    needle = _normalize(player)
    totals: dict[str, int] = {}
    scoring_matches: list[dict[str, Any]] = []
    for match in MATCHES:
        if canonical_team and canonical_team not in _teams_in_match(match):
            continue
        matched = False
        for event in _events(match, language, mapping):
            if needle in _normalize(event["player"]) and not event["own_goal"]:
                totals[event["player"]] = totals.get(event["player"], 0) + 1
                matched = True
        if matched:
            scoring_matches.append(match)
    total = sum(totals.values())
    names = ", ".join(totals) or player
    answer = _localized(language, f"{names}: {total} goal(s).", f"{names}: {total} Tor(e).")
    return _envelope(
        language, output_format, answer=answer, query=player, goals=total,
        matched_players=[{"player": name, "goals": goals} for name, goals in totals.items()],
        scoring_games=[_summary(match, DEFAULT_TIMEZONE, language, mapping) for match in scoring_matches],
    )


@mcp.tool()
def get_team_info(
    team: str,
    include_squad: bool = True,
    language: str = "en",
    output_format: str = "text",
) -> dict[str, Any]:
    """Return team metadata and, when requested, its squad."""
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    canonical = _required_team(team, mapping)
    details = _team_details(canonical, language, mapping)
    if details is None:
        raise ValueError(f"No details available for {team}.")
    squad = details["squad"] if include_squad else []
    answer = f"{details['name']} — Group {details.get('group')}, {details.get('confederation')}"
    if include_squad:
        answer += "\n" + ", ".join(f"{player['name']} ({player['position']})" for player in squad)
    result_details = {**details, "squad": squad}
    return _envelope(language, output_format, answer=answer, team=result_details)


@mcp.tool()
def get_todays_games(
    timezone: str = DEFAULT_TIMEZONE,
    language: str = "en",
    game_date: str | None = None,
    output_format: str = "structured",
) -> dict[str, Any]:
    """Get matches on a date with a final localized answer.

    Args:
        timezone: IANA timezone used for date selection and kickoff display.
        language: ``en``/English, ``de``/German, or another generated mapping.
        game_date: today, tomorrow, yesterday, or YYYY-MM-DD.
        output_format: ``structured`` for objects plus a final answer, or
            ``text`` for a concise final answer.
    """
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    _timezone(timezone)
    day = _parse_date(game_date, timezone)
    games = sorted(
        [match for match in MATCHES if _kickoff(match).astimezone(_timezone(timezone)).date() == day],
        key=_kickoff,
    )
    common = {
        "tournament": TOURNAMENT["name"],
        "date": day.isoformat(),
        "timezone": timezone,
        "game_count": len(games),
        "warning": mapping["messages"]["static_warning"],
    }
    answer = _text_for_games(games, day, timezone, language, mapping)
    if output_format == "text":
        return _envelope(language, output_format, **common, answer=answer)
    counts = {
        mapping["statuses"][status]: sum(_status(match) == status for match in games)
        for status in ("scheduled", "live", "finished")
    }
    return _envelope(
        language, output_format, **common,
        games=[_summary(match, timezone, language, mapping) for match in games],
        status_counts=counts,
        message=mapping["messages"]["matches_count"].format(count=len(games), date=day.isoformat()),
        answer=answer,
    )


@mcp.tool()
def get_game_details(
    game_id: str | None = None,
    team: str | None = None,
    opponent: str | None = None,
    game_date: str | None = None,
    timezone: str = DEFAULT_TIMEZONE,
    language: str = "en",
    output_format: str = "structured",
) -> dict[str, Any]:
    """Get one match by game ID or team names with a final localized answer.

    Args:
        game_id: ``WC26-NNN`` or the numeric match number.
        team: Team name in English/localized form, or FIFA code.
        opponent: Optional opposing team.
        game_date: Optional today, tomorrow, yesterday, or YYYY-MM-DD.
        timezone: IANA timezone used for kickoff display and date filtering.
        language: ``en``/English, ``de``/German, or another generated mapping.
        output_format: ``structured`` for objects plus a final answer, or
            ``text`` for a concise final answer.
    """
    language, mapping = _language(language)
    output_format = _output_format(output_format)
    _timezone(timezone)
    message_key: str | None = None

    if game_id:
        number_match = re.fullmatch(r"(?:WC26-)?0*(\d{1,3})", game_id.strip(), re.IGNORECASE)
        match = MATCH_BY_NUM.get(int(number_match.group(1))) if number_match else None
        matches = [match] if match else []
        if not matches:
            message_key = "unknown_id"
            message = mapping["messages"][message_key].format(value=game_id)
    else:
        if not team and not opponent:
            raise ValueError(mapping["messages"]["provide_search"])
        matches = list(MATCHES)
        for value, label in ((team, "team"), (opponent, "opponent")):
            if not value:
                continue
            resolved, suggestions = _resolve_team(value, mapping)
            if resolved is None:
                message = mapping["messages"][f"unknown_{label}"].format(value=value)
                if suggestions:
                    message = f"{message} Suggestions: {', '.join(suggestions)}."
                raise ValueError(message)
            matches = [
                match for match in matches
                if resolved in {_resolve_reference(match["team1"]), _resolve_reference(match["team2"])}
            ]
        if game_date is not None:
            day = _parse_date(game_date, timezone)
            matches = [match for match in matches if _kickoff(match).astimezone(_timezone(timezone)).date() == day]
        if not matches:
            message_key = "no_match"
            message = mapping["messages"][message_key]

    if not matches:
        raise ValueError(message)
    if len(matches) > 1:
        candidate_ids = ", ".join(_game_id(match) for match in matches)
        raise ValueError(f"{mapping['messages']['ambiguous']} Candidates: {candidate_ids}.")

    match = matches[0]
    answer = _text_for_game(match, timezone, language, mapping)
    if output_format == "text":
        return _envelope(
            language, output_format, found=True, ambiguous=False,
            answer=answer,
            warning=mapping["messages"]["static_warning"],
        )
    game = _full_game(match, timezone, language, mapping)
    return _envelope(
        language, output_format, found=True, ambiguous=False, game=game,
        answer=answer,
        warning=mapping["messages"]["static_warning"],
    )


if __name__ == "__main__":
    print(f"Starting {SERVER_NAME} at http://{MCP_HOST}:{MCP_PORT}/mcp")
    mcp.run(transport="streamable-http")