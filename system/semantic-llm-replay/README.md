# Replay-Benchmark für das semantische LLM

Das Paket erzeugt aus den drei Google-Trends-Kurven und der Query-Bank eine
zeitlich sortierte `replay.csv` und spielt sie anschließend sequenziell gegen
einen HTTP-Endpunkt ab.

## Modellierung

- Die CSV-Dateien werden trotz `hourly` im Namen als 8-Minuten-Reihen gelesen.
- Standardmäßig wird jede Minute linear zwischen den 8-Minuten-Ankern
  interpoliert (`grid_seconds: 60`). Kleinere Werte erzeugen eine feinere
  Verteilung.
- Die Google-Gewichte sind Ereignisbudgets: 380 für `spiel_allgemein`, 23 für
  `vor_während_spiel`, 10 für `nach_spiel`. Die Trends-Kurven bestimmen, zu
  welchen Zeitpunkten diese Queries auftreten.
- Google-Queries werden innerhalb ihrer semantischen Gruppe zufällig gewählt.
  Der Seed macht die Datei reproduzierbar.
- Alle 465 Reddit-Queries werden genau einmal, in ihrer Originalreihenfolge und
  gleichmäßig innerhalb ihrer Phase verteilt: 21 vor, 258 während und 186 nach
  dem Spiel.
- Die Standard-Spielgrenzen sind 29.06. 22:30 bis 30.06. 01:28 Uhr. Das Ende
  folgt dem ersten Ausschlag der Nach-Spiel-Kurve. Alle Grenzen können in
  `config.json` geändert werden.
- Die erste CSV-Spalte ist `timeframe`. Beim HTTP-Aufruf ist `timeframe` auch
  das erste Feld im JSON-Body, gefolgt von `question`.

Mit den Standardwerten enthält die Replay-Datei 878 Ereignisse: 413 Google und
465 Reddit.

## Replay-Datei erzeugen

```bash
python3 generate_replay.py
```

Nützliche Varianten:

```bash
# Doppelte Google-Last; Reddit bleibt unverändert
python3 generate_replay.py --output-scale 2

# Feinere Interpolation auf 30 Sekunden
python3 generate_replay.py --grid-seconds 30

# Anderer deterministischer Query-Mix
python3 generate_replay.py --seed 42 --output replay_seed_42.csv
```

Die Funktion kann auch direkt importiert werden:

```python
from generate_replay import create_replay_file

path = create_replay_file("config.json", "replay.csv")
```

## Replay ausführen

```bash
python3 replay.py \
  --endpoint http://127.0.0.1:8000/chat \
  --speed 60
```

`--speed 1` entspricht Echtzeit, `--speed 60` komprimiert eine Stunde auf eine
Minute und `--speed 3600` komprimiert eine Stunde auf eine Sekunde. Die Planung
nutzt eine monotone Referenzzeit; die Laufzeit einzelner Requests addiert sich
daher nicht künstlich auf die Abstände.

Der gesendete Body sieht so aus:

```json
{
  "timeframe": "2026-06-29T18:01:23.456+02:00",
  "question": "..."
}
```

Weitere Optionen:

```bash
# Nur prüfen, ohne HTTP und ohne Warten
python3 replay.py --dry-run --limit 10

# Nach einem abgebrochenen Lauf anhand vorhandener JSONL-Zeilen fortsetzen
python3 replay.py --resume --output responses.jsonl

# Beim ersten HTTP-Fehler stoppen
python3 replay.py --stop-on-error
```

Antworten werden als JSONL mit Quellzeit, Sendezeit, Latenz, HTTP-Status,
Antwort und Fehler gespeichert.
