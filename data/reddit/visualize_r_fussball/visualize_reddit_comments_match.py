#!/usr/bin/env python3
"""Visualisiere Reddit-Kommentare in einem festen Zeitfenster mit Spielmarkern.

Die Eingabe ist die von ``reddit_full_comments_jsonl.py`` erzeugte JSONL-Datei.
Jede nicht-leere Zeile muss entweder ein roher Reddit-Thread
(``[post_listing, comments_listing]``) oder ein Objekt mit ``thread_json`` sein.

Beispiel:

    python visualize_reddit_comments_match.py reddit_fussball_posts_full.jsonl \
      --start-time "2026-06-29 18:00" \
      --end-time "2026-06-30 18:00" \
      --freq 8min \
      --outdir reddit_comment_plots_8min

Das Zeitfenster ist links geschlossen und rechts offen: Ein Kommentar exakt bei
``--end-time`` gehört bereits zum folgenden Zeitraum. So entstehen in 24
Stunden genau 180 lückenlose 8-Minuten-Bins.
"""

import argparse
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd


DEFAULT_TIMEZONE = "Europe/Berlin"
MATCH_EVENTS = [
    ("2026-06-29 22:30", "Anpfiff"),
    ("2026-06-29 23:18", "Halbzeit (0:1)"),
    ("2026-06-29 23:33", "2. Halbzeit"),
    ("2026-06-30 00:22", "Ende reguläre Spielzeit (1:1)"),
    ("2026-06-30 00:27", "Beginn Verlängerung"),
    ("2026-06-30 01:13", "Ende Verlängerung (1:1)"),
    ("2026-06-30 01:16", "Beginn Elfmeterschießen"),
    ("2026-06-30 01:28", "Spielende (4:5 n. E.)"),
]


def iter_comment_things(node):
    """Gib rekursiv alle Reddit-Kommentarobjekte (kind == ``t1``) zurück."""
    if isinstance(node, list):
        for item in node:
            yield from iter_comment_things(item)
        return

    if not isinstance(node, dict):
        return

    kind = node.get("kind")
    data = node.get("data", {})

    if kind == "t1" and isinstance(data, dict):
        yield node
        replies = data.get("replies")
        if isinstance(replies, dict):
            yield from iter_comment_things(replies)
    elif kind == "Listing" and isinstance(data, dict):
        yield from iter_comment_things(data.get("children", []))
    else:
        for value in node.values():
            if isinstance(value, (dict, list)):
                yield from iter_comment_things(value)


def extract_comments(full_json, timezone=DEFAULT_TIMEZONE, allow_empty=False):
    """Extrahiere und dedupliziere Kommentare aus einem Reddit-Thread."""
    tz = ZoneInfo(timezone)
    rows = []
    seen_ids = set()

    for thing in iter_comment_things(full_json):
        data = thing.get("data", {})
        comment_id = data.get("id")
        fullname = data.get("name") or (f"t1_{comment_id}" if comment_id else None)
        if not fullname or fullname in seen_ids:
            continue

        created_utc = data.get("created_utc")
        if created_utc is None:
            continue
        try:
            created_utc = float(created_utc)
        except (TypeError, ValueError):
            continue

        created_dt_utc = pd.to_datetime(created_utc, unit="s", utc=True)
        created_dt_local = created_dt_utc.tz_convert(tz)
        rows.append(
            {
                "fullname": fullname,
                "id": comment_id,
                "parent_id": data.get("parent_id"),
                "link_id": data.get("link_id"),
                "author": data.get("author"),
                "created_utc": created_utc,
                "created_datetime_utc": created_dt_utc,
                "created_datetime_local": created_dt_local,
                "score": data.get("score"),
                "body": data.get("body"),
                "is_submitter": data.get("is_submitter"),
                "permalink": data.get("permalink"),
            }
        )
        seen_ids.add(fullname)

    df = pd.DataFrame(rows)
    if df.empty and not allow_empty:
        raise ValueError("Keine Kommentare mit created_utc-Zeitstempel gefunden.")
    if df.empty:
        return df

    df = df.sort_values("created_datetime_local").reset_index(drop=True)
    df["comment_number"] = range(1, len(df) + 1)
    return df


def submission_metadata(full_json):
    """Lies Submission-ID und Titel aus einem rohen Reddit-Thread."""
    try:
        data = full_json[0]["data"]["children"][0]["data"]
        return data.get("name"), data.get("title")
    except (IndexError, KeyError, TypeError):
        return None, None


def extract_comments_jsonl(input_path, timezone=DEFAULT_TIMEZONE):
    """Lies alle Threads einer JSONL-Datei und kombiniere ihre Kommentare."""
    frames = []
    threads_read = 0

    with Path(input_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Ungültiges JSON in Zeile {line_number}: "
                    f"{exc.msg} in Spalte {exc.colno}"
                ) from exc

            full_json = record.get("thread_json") if isinstance(record, dict) else record
            if not isinstance(full_json, list):
                raise ValueError(
                    f"Zeile {line_number} ist weder ein roher Reddit-Thread "
                    "noch ein thread_json-Wrapper."
                )

            threads_read += 1
            submission_id, submission_title = submission_metadata(full_json)
            thread_df = extract_comments(full_json, timezone=timezone, allow_empty=True)
            if thread_df.empty:
                continue
            thread_df["source_line"] = line_number
            thread_df["submission_id"] = submission_id
            thread_df["submission_title"] = submission_title
            frames.append(thread_df)

    if not frames:
        raise ValueError("Keine Kommentare mit created_utc-Zeitstempel gefunden.")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="fullname", keep="first")
    df = df.sort_values("created_datetime_local").reset_index(drop=True)
    df["comment_number"] = range(1, len(df) + 1)
    return df, threads_read


def parse_local_timestamp(value, timezone):
    """Interpretiere naive Zeitangaben in der gewählten lokalen Zeitzone."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(ZoneInfo(timezone))
    return timestamp.tz_convert(ZoneInfo(timezone))


def select_time_range(df, start_text, end_text, timezone):
    """Wähle das links geschlossene, rechts offene Analysefenster."""
    start = parse_local_timestamp(start_text, timezone)
    end = parse_local_timestamp(end_text, timezone)
    if end <= start:
        raise ValueError("--end-time muss später als --start-time sein.")

    selected = df[
        (df["created_datetime_local"] >= start)
        & (df["created_datetime_local"] < end)
    ].copy()
    if selected.empty:
        raise ValueError("Keine Kommentare im gewählten Zeitraum gefunden.")
    return selected.reset_index(drop=True), start, end


def build_time_series(df, freq, start, end):
    """Erzeuge vollständige, am Startzeitpunkt verankerte Frequenz-Bins."""
    try:
        bucket_size = pd.Timedelta(freq)
    except ValueError as exc:
        raise ValueError(f"Ungültige Frequenz für --freq: {freq!r}") from exc
    if bucket_size <= pd.Timedelta(0):
        raise ValueError("--freq muss größer als null sein.")

    duration = end - start
    if duration % bucket_size != pd.Timedelta(0):
        raise ValueError(
            "Das Zeitfenster muss ohne Rest durch --freq teilbar sein, damit "
            "die Bins exakt mit dem Vergleichsraster übereinstimmen."
        )

    indexed = df.set_index("created_datetime_local").sort_index()
    counts = indexed["fullname"].resample(
        freq,
        origin=start,
        label="left",
        closed="left",
    ).count()
    complete_index = pd.date_range(
        start=start,
        end=end,
        freq=freq,
        inclusive="left",
    )
    counts = counts.reindex(complete_index, fill_value=0)
    result = counts.rename("comments").to_frame()
    result["cumulative_comments"] = result["comments"].cumsum()
    return result, bucket_size


def visible_match_events(start, end, timezone):
    """Liefere nur Ereignisse innerhalb des Plotfensters."""
    events = []
    for timestamp_text, label in MATCH_EVENTS:
        timestamp = parse_local_timestamp(timestamp_text, timezone)
        if start <= timestamp < end:
            events.append((timestamp, label))
    return events


def format_time_axis(ax, start, end, timezone):
    """Formatiere die X-Achse wie im Google-Trends-Vergleichsdiagramm."""
    tz = ZoneInfo(timezone)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1, tz=tz))

    def format_hour_tick(value, position):
        timestamp = pd.Timestamp(mdates.num2date(value, tz=tz))
        if position == 0 or timestamp.hour == 0:
            return timestamp.strftime("%d.%m.\n%H:%M")
        return timestamp.strftime("%H:%M")

    ax.xaxis.set_major_formatter(FuncFormatter(format_hour_tick))
    ax.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=[30], tz=tz))
    ax.tick_params(axis="x", which="major", labelsize=7)
    ax.grid(which="major", axis="x", color="#777777", alpha=0.25, linewidth=0.8)
    ax.grid(which="minor", axis="x", color="#999999", alpha=0.13, linewidth=0.6)
    ax.grid(which="major", axis="y", alpha=0.25)
    ax.set_xlim(start, end)
    ax.margins(x=0)


def add_match_markers(ax, events, show_numbers=True, show_event_box=True):
    """Zeichne rote Ereignislinien, Nummern und die Ereignisliste."""
    for number, (timestamp, _label) in enumerate(events, start=1):
        ax.axvline(
            timestamp,
            color="#c62828",
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            zorder=2,
        )
        if show_numbers:
            text_y = 0.98 - ((number - 1) % 3) * 0.075
            ax.annotate(
                str(number),
                xy=(timestamp, text_y),
                xycoords=("data", "axes fraction"),
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="white",
                bbox={
                    "boxstyle": "circle,pad=0.18",
                    "facecolor": "#c62828",
                    "edgecolor": "none",
                    "alpha": 0.9,
                },
                zorder=4,
            )

    if not events or not show_event_box:
        return

    event_lines = ["Spielereignisse (MESZ)"]
    current_date = None
    for number, (timestamp, label) in enumerate(events, start=1):
        if timestamp.date() != current_date:
            current_date = timestamp.date()
            event_lines.append(timestamp.strftime("%d.%m.%Y"))
        event_lines.append(f"{number}. {timestamp.strftime('%H:%M')} – {label}")
    ax.text(
        0.985,
        0.98,
        "\n".join(event_lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#fff8f8",
            "edgecolor": "#c62828",
            "alpha": 0.94,
        },
        zorder=5,
    )


def bar_width_days(bucket_size):
    """Gib 85 Prozent einer Bin-Breite in Matplotlib-Tagen zurück."""
    return bucket_size.total_seconds() / 86_400 * 0.85


def finish_plot(fig, output_path):
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative(counts, output_path, start, end, timezone, events):
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(
        counts.index,
        counts["cumulative_comments"],
        color="#1a73e8",
        linewidth=1.8,
    )
    ax.fill_between(
        counts.index,
        counts["cumulative_comments"],
        color="#1a73e8",
        alpha=0.12,
    )
    ax.set_title("Kumulierte Reddit-Kommentare")
    ax.set_xlabel(f"Zeit ({timezone})")
    ax.set_ylabel("Kumulierte Kommentare")
    ax.set_ylim(bottom=0)
    format_time_axis(ax, start, end, timezone)
    add_match_markers(ax, events)
    finish_plot(fig, output_path)


def plot_frequency(
    counts,
    output_path,
    start,
    end,
    timezone,
    events,
    freq_label,
    bucket_size,
):
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.bar(
        counts.index,
        counts["comments"],
        width=bar_width_days(bucket_size),
        align="edge",
        color="#1a73e8",
        alpha=0.85,
    )
    ax.set_title("Reddit-Kommentarfrequenz")
    ax.set_xlabel(f"Zeit ({timezone})")
    ax.set_ylabel(f"Kommentare pro {freq_label}")
    ax.set_ylim(bottom=0)
    format_time_axis(ax, start, end, timezone)
    add_match_markers(ax, events)
    finish_plot(fig, output_path)


def plot_combined(
    counts,
    output_path,
    start,
    end,
    timezone,
    events,
    title,
    freq_label,
    bucket_size,
):
    fig, axes = plt.subplots(2, 1, figsize=(16, 11), sharex=True)
    axes[0].plot(
        counts.index,
        counts["cumulative_comments"],
        color="#1a73e8",
        linewidth=1.8,
    )
    axes[0].fill_between(
        counts.index,
        counts["cumulative_comments"],
        color="#1a73e8",
        alpha=0.12,
    )
    axes[0].set_title("Kumulierte Kommentare")
    axes[0].set_ylabel("Kumulierte Kommentare")
    axes[0].set_ylim(bottom=0)

    axes[1].bar(
        counts.index,
        counts["comments"],
        width=bar_width_days(bucket_size),
        align="edge",
        color="#1a73e8",
        alpha=0.85,
    )
    axes[1].set_title("Kommentarfrequenz")
    axes[1].set_xlabel(f"Zeit ({timezone})")
    axes[1].set_ylabel(f"Kommentare pro {freq_label}")
    axes[1].set_ylim(bottom=0)

    for axis in axes:
        format_time_axis(axis, start, end, timezone)
    add_match_markers(axes[0], events, show_numbers=True, show_event_box=True)
    add_match_markers(axes[1], events, show_numbers=False, show_event_box=False)
    fig.suptitle(title, fontsize=16)
    finish_plot(fig, output_path)


def summarize(df, counts, timezone, freq, threads_read, start, end):
    peak_time = counts["comments"].idxmax()
    peak_count = int(counts["comments"].max())
    print("\nZusammenfassung\n---------------")
    print(f"Gelesene Threads: {threads_read:,}")
    print(f"Kommentare im Zeitraum: {len(df):,}")
    print(f"Zeitzone: {timezone}")
    print(f"Zeitfenster: {start} bis {end} (Ende exklusiv)")
    print(f"Bin-Größe: {freq}")
    print(f"Anzahl Bins: {len(counts):,}")
    print(f"Stärkstes Bin: {peak_time} mit {peak_count:,} Kommentaren\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_jsonl",
        help="Expanded Reddit JSONL, z. B. reddit_fussball_posts_full.jsonl",
    )
    parser.add_argument(
        "--timezone",
        default=DEFAULT_TIMEZONE,
        help="IANA-Zeitzone für Daten und Diagramme (default: %(default)s)",
    )
    parser.add_argument(
        "--freq",
        default="8min",
        help="Bin-Größe, z. B. 1min, 8min, 15min oder 1h (default: %(default)s)",
    )
    parser.add_argument(
        "--outdir",
        "--output-dir",
        type=Path,
        default=Path("reddit_comment_plots_8min"),
        help="Ausgabeordner fuer CSV- und PNG-Dateien (default: %(default)s)",
    )
    parser.add_argument(
        "--title",
        default="Reddit-Kommentaraktivität zum Spiel",
        help="Titel des kombinierten Diagramms (default: %(default)s)",
    )
    parser.add_argument(
        "--start-time",
        "--start",
        default="2026-06-29 18:00",
        help="Inklusiver Beginn in lokaler Zeit (default: %(default)s)",
    )
    parser.add_argument(
        "--end-time",
        "--end",
        default="2026-06-30 18:00",
        help="Exklusives Ende in lokaler Zeit (default: %(default)s)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    df, threads_read = extract_comments_jsonl(
        args.input_jsonl,
        timezone=args.timezone,
    )
    df, start, end = select_time_range(
        df,
        args.start_time,
        args.end_time,
        args.timezone,
    )
    counts, bucket_size = build_time_series(df, args.freq, start, end)
    events = visible_match_events(start, end, args.timezone)

    comments_csv = args.outdir / "comments_extracted.csv"
    frequency_csv = args.outdir / "comments_frequency.csv"
    cumulative_png = args.outdir / "comments_cumulative_timeline.png"
    frequency_png = args.outdir / "comments_frequency.pdf"
    combined_png = args.outdir / "comments_timeline_and_frequency.png"

    df_for_csv = df.copy()
    df_for_csv["created_datetime_utc"] = df_for_csv["created_datetime_utc"].astype(str)
    df_for_csv["created_datetime_local"] = df_for_csv[
        "created_datetime_local"
    ].astype(str)
    df_for_csv.to_csv(comments_csv, index=False)

    counts_for_csv = counts.copy()
    counts_for_csv.index = counts_for_csv.index.astype(str)
    counts_for_csv.index.name = "bin_start_europe_berlin"
    counts_for_csv.to_csv(frequency_csv)

    plot_cumulative(
        counts,
        cumulative_png,
        start,
        end,
        args.timezone,
        events,
    )
    plot_frequency(
        counts,
        frequency_png,
        start,
        end,
        args.timezone,
        events,
        args.freq,
        bucket_size,
    )
    plot_combined(
        counts,
        combined_png,
        start,
        end,
        args.timezone,
        events,
        args.title,
        args.freq,
        bucket_size,
    )

    summarize(
        df,
        counts,
        args.timezone,
        args.freq,
        threads_read,
        start,
        end,
    )
    print("Erstellte Dateien\n-----------------")
    for path in (
        comments_csv,
        frequency_csv,
        cumulative_png,
        frequency_png,
        combined_png,
    ):
        print(path)


if __name__ == "__main__":
    main()
