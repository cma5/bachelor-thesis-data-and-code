# Untersuchte Routen

Die Abbildungen in diesem Ordner zeigen, welchen Entscheidungspfad eine Anfrage
im ausgewerteten langen Benchmark-Lauf genommen hat. Ausgewertet wurden 8.003
Anfragen nach dem Cutoff; davon lieferten 7.999 eine erfolgreiche Antwort. Die
ersten 542 Sequenzen des langen Laufs sind ausgeschlossen, weil der Cache durch
den kurzen Lauf bereits befüllt war.

## Entscheidungspfade

| Plot-Label | Log-Quelle | Bedeutung | Anzahl | Anteil an erfolgreichen Antworten |
| --- | --- | --- | ---: | ---: |
| Exakt statisch | `exact_cache` | Die normalisierte Anfrage entsprach exakt einem bereits gespeicherten statischen Intent. Die Antwort konnte direkt aus dem statischen Cache gelesen werden. | 6.641 | 83,023 % |
| Exakte Route | `exact_mcp` | Die Anfrage entsprach exakt einem bereits bekannten dynamischen MCP-Intent. Die Route musste nicht neu geplant werden, sondern konnte direkt wiederverwendet werden. | 596 | 7,451 % |
| Statische Neuerzeugung | `llm` | Es gab keinen Treffer. Das System erzeugte eine neue statische Antwort mit dem Chat-Modell und legte den Intent anschließend für spätere Treffer ab. | 594 | 7,426 % |
| Semantisch statisch | `semantic_judge_cache` | Es gab keinen exakten Treffer, aber die semantische Suche fand einen ähnlichen statischen Intent. Ein Judge-Modell bestätigte die Wiederverwendbarkeit, danach wurde die zwischengespeicherte Antwort genutzt. | 113 | 1,413 % |
| Neue Route | `mcp_route_created` | Es gab keinen passenden dynamischen Treffer. Das Planner-Modell erzeugte eine neue MCP-Route, die anschließend ausgeführt bzw. für spätere Anfragen gespeichert wurde. | 33 | 0,413 % |
| Statischer Fallback | `mcp_static_fallback` | Die dynamische Planung führte nicht zu einer verwendbaren Route oder wurde nicht genutzt; stattdessen wurde eine statische Antwort erzeugt. | 12 | 0,150 % |
| Semantische Route | `semantic_judge_mcp` | Die semantische Suche fand einen ähnlichen dynamischen MCP-Intent. Der Judge bestätigte den Treffer, sodass eine bestehende Route wiederverwendet werden konnte. | 10 | 0,125 % |
| Keine Antwort | `no_response` | Die Anfrage lieferte keine verwertbare Antwort, z. B. wegen eines Transport- oder Laufzeitfehlers. Diese Fälle sind in den Routing-Anteilen erfolgreicher Antworten nicht enthalten. | 4 | 0,050 % bezogen auf alle ausgewerteten Anfragen |

## Gruppierung

Für die Interpretation werden die Routen in drei Gruppen betrachtet:

- **Exakte Treffer:** `exact_cache` und `exact_mcp`. Diese Pfade sind am billigsten
  und schnellsten, weil weder semantischer Judge noch neue Antwort- oder
  Routenplanung nötig sind.
- **Semantische Treffer:** `semantic_judge_cache` und `semantic_judge_mcp`. Diese
  Pfade sparen eine Neuerzeugung, verursachen aber zusätzlichen Aufwand für
  Embedding-Suche und Judge-Entscheidung. Die manuelle Annotation ergab 110
  korrekte semantische Treffer und 13 False Hits, also 89,431 % Precision.
- **Neuerzeugungen:** `llm`, `mcp_route_created` und `mcp_static_fallback`. Diese
  Pfade sind Misses oder Fallbacks. Sie befüllen den Cache bzw. die
  Routenbasis für spätere Anfragen, sind aber in der aktuellen Anfrage deutlich
  langsamer.

## Latenzinterpretation

Die Latenzabbildung verwendet eine logarithmische y-Achse, weil die Pfade stark
unterschiedliche Größenordnungen haben. Exakte statische Treffer liegen im
Median bei 1,576 ms, exakte MCP-Routen bei 23,975 ms. Semantische und neu
erzeugte Pfade liegen dagegen typischerweise im Sekundenbereich, weil dort
zusätzliche Modellaufrufe notwendig sind.

## Methodische Hinweise

Der lange Lauf mockte die eigentliche Chat-Antwortgenerierung. Deshalb sind
Tokens, Kosten und Miss-Latenzen für statische Neuerzeugungen teilweise
hochgerechnet. Embedding-Kosten sind nicht enthalten, weil die Logs keine
Embedding-Tokenzahlen enthalten.
