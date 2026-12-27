# Reasoning with one output token

Can a dense student follow more steps by revisiting the same weights? Each new map has two starting points, two answer choices and one correct destination per start. Both answers must be correct. Independent fair choices would solve about 16 pairs per column. Always picking the same option solves none.

See the [experiment design](LOOP.md) for controls and [the longer reasoning tests](reports/inquiry.md) for the separate output-budget comparison. Only completed measurements appear below.

## Where to repeat

The initial scan selected blocks 4 through 9, counting from zero. It compared three sites using the mean negative log probability of the correct next token on 48 calibration pairs. Lower is better. Only replay at one quarter strength entered selection. The original scored 0.873. This screen measures prediction, before fitting or testing any new puzzles.

| Blocks | Quarter replay | Amplify once | Full replay |
|---|---:|---:|---:|
| 4–9 | 0.777 | 0.884 | 0.786 |
| 10–15 | 0.838 | 0.859 | 1.107 |
| 16–21 | 0.819 | 0.886 | 0.726 |
