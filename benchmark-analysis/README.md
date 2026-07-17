# Evaluation und vorläufige Ergebnisse

Enthalten sind:

- `benchmark_analysis.py`: reproduzierbare Auswertung; der Cutoff wird standardmäßig aus der höchsten Sequenz des kurzen Laufs bestimmt.
- `analysis_output/semantic_hit_annotation.csv`: ausgefüllte Intent-Annotation der 123 semantischen Treffer.
- `analysis_output/summary.json` und die weiteren CSV-Dateien: berechnete Kennzahlen und Detailwerte.
- `figures/evaluation/`: Abbildungen als PDF und PNG.

## Erneute Ausführung

```bash
python benchmark_analysis.py \
  --short replay_files/responses-partial-benchmark-with-answer-inference.jsonl \
  --long replay_files/responses-full-benchmark.jsonl \
  --annotations analysis_output/semantic_hit_annotation.csv \
  --out analysis_output
```

## Wichtige methodische Grenzen

- Sequenzen 1 bis 542 des langen Laufs werden ausgeschlossen, weil der Cache durch den kurzen Lauf bereits befüllt war.
- Im langen Lauf war die Chat-Antwortgenerierung gemockt. Fehlende Chat-Completion-Tokens werden nur in der gekennzeichneten Hochrechnung mit dem Median der realen kurzen Generierungen ergänzt.
- Die Kostenrechnung schließt Embedding-Kosten aus, weil keine Embedding-Tokenanzahl erfasst wurde.
- Die Intent-Annotation ergibt 13 False Hits unter 123 semantischen Treffern, also eine False-Hit-Rate von 10,57 %. Die separate Antwortverwendbarkeit wurde nicht gelabelt.
- API-Preise sind auf den 16. Juli 2026 datiert.
