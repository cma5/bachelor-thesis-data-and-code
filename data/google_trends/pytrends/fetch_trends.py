#!/usr/bin/env python3
"""Plot hourly-or-finer Google Trends interest for a query in Germany."""

import argparse
import re
import time
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
from pytrends.exceptions import TooManyRequestsError
from pytrends.request import TrendReq


GEO = "DE"
LOCAL_TZ = "Europe/Berlin"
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


def parse_local_timestamp(value: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(LOCAL_TZ)
    return timestamp.tz_convert(LOCAL_TZ)


def fetch_hourly_interest(
    query: str,
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
    max_attempts: int,
    retry_wait: float,
) -> pd.DataFrame:
    if end_local < start_local:
        raise ValueError("--end-time must not be earlier than --start-time.")
    if end_local - start_local > pd.Timedelta(days=7):
        raise ValueError(
            "The interval exceeds seven days; Google Trends may not return "
            "hourly data. Choose an interval of at most seven days."
        )
    if any(
        value != 0
        for value in (
            start_local.minute,
            start_local.second,
            end_local.minute,
            end_local.second,
        )
    ):
        raise ValueError("--start-time and --end-time must fall on whole hours.")

    # get_historical_interest() is disabled in pytrends 4.9.2. A custom
    # datetime range of less than seven days is returned hourly by Trends.
    # Custom datetime components are UTC, so translate the requested local
    # endpoints before building the payload.
    request_start = start_local.tz_convert("UTC")
    request_end = end_local.tz_convert("UTC")
    timeframe = (
        f"{request_start.strftime('%Y-%m-%dT%H')} "
        f"{request_end.strftime('%Y-%m-%dT%H')}"
    )
    # pytrends uses the opposite sign from the conventional UTC offset.
    offset_minutes = int(-start_local.utcoffset().total_seconds() / 60)
    data = None
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            wait = retry_wait * (2 ** (attempt - 2))
            print(f"HTTP 429: waiting {wait:.0f} seconds before retry ...")
            time.sleep(wait)
        try:
            # Leave TrendReq retries/backoff at zero: its optional retry branch
            # is incompatible with urllib3 2.x (`method_whitelist`).
            trends = TrendReq(hl="de-DE", tz=offset_minutes, timeout=(10, 30))
            print(f"Downloading {query!r} (attempt {attempt}/{max_attempts})")
            trends.build_payload(
                kw_list=[query],
                cat=0,
                timeframe=timeframe,
                geo=GEO,
                gprop="",
            )
            data = trends.interest_over_time()
            break
        except TooManyRequestsError as error:
            if attempt == max_attempts:
                raise RuntimeError(
                    "Google Trends still returns HTTP 429. Stop requesting for a "
                    "while, then rerun; any successful CSV will be reused."
                ) from error

    if data is None:
        raise RuntimeError("Google Trends request failed without returning data.")

    if data.empty or query not in data.columns:
        raise RuntimeError("Google Trends returned no usable data.")

    data = data.drop(columns=["isPartial"], errors="ignore")
    timestamps = pd.DatetimeIndex(pd.to_datetime(data.index))
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize("UTC")
    else:
        timestamps = timestamps.tz_convert("UTC")
    data.index = timestamps.tz_convert(LOCAL_TZ)
    data = data.sort_index()

    data = data.loc[(data.index >= start_local) & (data.index <= end_local)]

    if data.empty or data.index.min() > start_local or data.index.max() < end_local:
        raise RuntimeError(
            "Google Trends did not return the complete requested time interval."
        )
    intervals = data.index.to_series().diff().dropna()
    if not intervals.empty and intervals.max() > pd.Timedelta(hours=1):
        raise RuntimeError(
            f"The returned series contains a gap of {intervals.max()}, which is "
            "larger than one hour."
        )
    if not intervals.empty:
        print(
            f"Received {len(data)} observations; typical resolution: "
            f"{intervals.median()}."
        )
    return data


def load_cached_data(
    csv_path: Path,
    query: str,
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
) -> pd.DataFrame | None:
    if not csv_path.exists():
        return None
    try:
        data = pd.read_csv(csv_path, index_col=0)
        data.index = pd.to_datetime(data.index, utc=True).tz_convert(LOCAL_TZ)
        data = data.loc[(data.index >= start_local) & (data.index <= end_local)]
        if (
            query not in data.columns
            or data.empty
            or data.index.min() > start_local
            or data.index.max() < end_local
        ):
            return None
        intervals = data.index.to_series().diff().dropna()
        if not intervals.empty and intervals.max() > pd.Timedelta(hours=1):
            return None
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    print(f"Using existing data: {csv_path}")
    return data


def save_csv_atomically(data: pd.DataFrame, csv_path: Path) -> None:
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    data.rename_axis("timestamp_europe_berlin").to_csv(temporary)
    temporary.replace(csv_path)


def make_plot(
    data: pd.DataFrame,
    query: str,
    plot_path: Path,
    grid_minutes: int,
) -> None:
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(data.index, data[query], color="#1a73e8", linewidth=1.8)
    ax.fill_between(data.index, data[query], color="#1a73e8", alpha=0.12)

    ax.set_title(f'Google Trends: "{query}" in Deutschland')
    ax.set_xlabel(f"Zeit ({LOCAL_TZ})")
    ax.set_ylabel("Relatives Suchinteresse (0–100)")
    # Beschriftete Stundenlinien plus optionales Halbstundenraster.
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1, tz=LOCAL_TZ))

    def format_hour_tick(value: float, position: int) -> str:
        timestamp = pd.Timestamp(mdates.num2date(value, tz=data.index.tz))
        if position == 0 or timestamp.hour == 0:
            return timestamp.strftime("%d.%m.\n%H:%M")
        return timestamp.strftime("%H:%M")

    ax.xaxis.set_major_formatter(FuncFormatter(format_hour_tick))
    ax.tick_params(axis="x", which="major", labelsize=7)
    if grid_minutes == 30:
        ax.xaxis.set_minor_locator(
            mdates.MinuteLocator(byminute=[30], tz=LOCAL_TZ)
        )
    ax.grid(which="major", axis="x", color="#777777", alpha=0.25, linewidth=0.8)
    ax.grid(which="minor", axis="x", color="#999999", alpha=0.13, linewidth=0.6)
    ax.grid(which="major", axis="y", alpha=0.25)

    # Spielereignisse werden nur eingezeichnet, wenn sie im Plotfenster liegen.
    window_start = data.index.min()
    window_end = data.index.max()
    visible_events = []
    for timestamp_text, label in MATCH_EVENTS:
        timestamp = pd.Timestamp(timestamp_text, tz=LOCAL_TZ)
        if window_start <= timestamp <= window_end:
            visible_events.append((timestamp, label))

    for index, (timestamp, label) in enumerate(visible_events, start=1):
        ax.axvline(
            timestamp,
            color="#c62828",
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            zorder=2,
        )
        # Nummern auf drei Höhen bleiben auch bei nahen Ereignissen lesbar.
        text_y = 0.98 - ((index - 1) % 3) * 0.075
        ax.annotate(
            str(index),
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

    if visible_events:
        event_lines = ["Spielereignisse (MESZ)"]
        current_date = None
        for index, (timestamp, label) in enumerate(visible_events, start=1):
            if timestamp.date() != current_date:
                current_date = timestamp.date()
                event_lines.append(timestamp.strftime("%d.%m.%Y"))
            event_lines.append(f"{index}. {timestamp.strftime('%H:%M')} – {label}")
        ax.text(
            0.985,
            0.98,
            "\n".join(event_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            linespacing=1.4,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#fff8f8",
                "edgecolor": "#c62828",
                "alpha": 0.94,
            },
            zorder=5,
        )
    ax.set_ylim(bottom=0)
    ax.set_xlim(data.index.min(), data.index.max())
    ax.margins(x=0)
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query",
        default="Deutschland Paraguay",
        help="Google Trends search query (default: %(default)s)",
    )
    parser.add_argument(
        "--start-time",
        "--start",
        default="2026-06-27 00:00",
        help=f"Inclusive start in {LOCAL_TZ} (default: %(default)s)",
    )
    parser.add_argument(
        "--end-time",
        "--end",
        default="2026-07-01 23:00",
        help=f"Inclusive end in {LOCAL_TZ} (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory for the CSV and PDF output.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum attempts when Google returns HTTP 429 (default: %(default)s)",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=120.0,
        help="Initial 429 wait in seconds; doubles per retry (default: %(default)s)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore an existing CSV and request the data again.",
    )
    parser.add_argument(
        "--grid-minutes",
        type=int,
        choices=(30, 60),
        default=30,
        help="Zeitachsenraster in Minuten: 30 oder 60 (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query = args.query.strip()
    if not query:
        raise ValueError("--query must not be empty.")

    start_local = parse_local_timestamp(args.start_time)
    end_local = parse_local_timestamp(args.end_time)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = re.sub(r"[^\w-]+", "_", query.lower(), flags=re.UNICODE).strip("_")
    stamp = (
        f"{start_local.strftime('%Y-%m-%d_%H%M')}_"
        f"{end_local.strftime('%Y-%m-%d_%H%M')}"
    )
    csv_path = output_dir / f"{slug}_hourly_{stamp}.csv"
    plot_path = output_dir / f"{slug}_hourly_{stamp}.pdf"

    data = None if args.refresh else load_cached_data(
        csv_path, query, start_local, end_local
    )
    if data is None:
        data = fetch_hourly_interest(
            query,
            start_local,
            end_local,
            max_attempts=max(1, args.max_attempts),
            retry_wait=max(0.0, args.retry_wait),
        )
        save_csv_atomically(data, csv_path)
    make_plot(data, query, plot_path, args.grid_minutes)
    print(f"Saved {len(data)} observations to {csv_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
