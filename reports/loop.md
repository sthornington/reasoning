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

## New maps

Each distance has 64 pairs. Training stops at four moves. The six-move column tests longer paths. Time covers 640 batched prompts including prompt processing after warmup. Single-query latency is the median over ten warm runs. Peak GiB is allocated Torch GPU memory during the batched student test. The teacher uses a different runtime. Missed pairs are those the teacher alone got right in each comparison.

| Model | Visits | 1 | 2 | 3 | 4 | 6 | Pairs / 320 | Missed | Seconds | Single ms | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 26 | 64 | 27 | 6 | 2 | 1 | 100 | — | 10.3 | 42.6 | 6.71 |
| Replay | 32 | 63 | 26 | 11 | 4 | 1 | 105 | — | 12.7 | 51.9 | 6.81 |
| Amplified | 26 | 63 | 14 | 5 | 2 | 0 | 84 | — | 10.4 | 43.6 | 6.71 |
| Full replay | 32 | 63 | 19 | 5 | 3 | 2 | 92 | — | 12.7 | 51.1 | 6.81 |

The first four columns below partition all 320 pairs. A repeated choice stays the same after the start changes. A reversed pair chooses the opposite destination both times. An outside answer can be another station or a formatting error. The last column counts individual responses outside the two stations on offer.

| Model | Both correct | Both reversed | Repeated choice | Any outside | Outside / 640 |
|---|---:|---:|---:|---:|---:|
| Original | 100 | 7 | 187 | 26 | 28 |
| Replay | 105 | 15 | 185 | 15 | 16 |
| Amplified | 84 | 5 | 223 | 8 | 11 |
| Full replay | 92 | 7 | 213 | 8 | 8 |

Pairs are resampled within each distance, with 5,000 bootstrap draws. Intervals apply to this sample and seed. They do not establish equivalence.

| Change | Gained | Lost | Net pp | 95% interval, pp |
|---|---:|---:|---:|---:|
| Untrained replay | 9 | 4 | +1.6 | -0.6 to +3.8 |
| Full replay | 6 | 14 | -2.5 | -5.3 to +0.3 |
| Amplification to replay | 26 | 5 | +6.6 | +3.4 to +10.0 |

## New maps and changed wording

Each distance has 64 pairs. Training stops at four moves. The six-move column tests longer paths. Time covers 640 batched prompts including prompt processing after warmup. Single-query latency is the median over ten warm runs. Peak GiB is allocated Torch GPU memory during the batched student test. The teacher uses a different runtime. Missed pairs are those the teacher alone got right in each comparison.

| Model | Visits | 1 | 2 | 3 | 4 | 6 | Pairs / 320 | Missed | Seconds | Single ms | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 26 | 31 | 16 | 4 | 1 | 0 | 52 | — | 10.2 | 41.1 | 6.70 |
| Replay | 32 | 39 | 14 | 4 | 4 | 1 | 62 | — | 12.6 | 50.3 | 6.79 |
| Amplified | 26 | 32 | 16 | 3 | 5 | 2 | 58 | — | 10.3 | 42.3 | 6.70 |
| Full replay | 32 | 33 | 14 | 6 | 6 | 1 | 60 | — | 12.5 | 49.4 | 6.79 |

The first four columns below partition all 320 pairs. A repeated choice stays the same after the start changes. A reversed pair chooses the opposite destination both times. An outside answer can be another station or a formatting error. The last column counts individual responses outside the two stations on offer.

| Model | Both correct | Both reversed | Repeated choice | Any outside | Outside / 640 |
|---|---:|---:|---:|---:|---:|
| Original | 52 | 6 | 154 | 108 | 138 |
| Replay | 62 | 8 | 131 | 119 | 157 |
| Amplified | 58 | 9 | 135 | 118 | 158 |
| Full replay | 60 | 6 | 120 | 134 | 204 |

Pairs are resampled within each distance, with 5,000 bootstrap draws. Intervals apply to this sample and seed. They do not establish equivalence.

| Change | Gained | Lost | Net pp | 95% interval, pp |
|---|---:|---:|---:|---:|
| Untrained replay | 16 | 6 | +3.1 | +0.3 to +5.6 |
| Full replay | 25 | 17 | +2.5 | -1.6 to +6.2 |
| Amplification to replay | 20 | 16 | +1.2 | -2.5 to +5.0 |

## Other abilities after training

Prior problems and archive decisions are development checks. Each archive decision requires supporting evidence or a justified abstention. The serialized files store unique weights once. A separate execution plan specifies repeat visits. Each loss counts an original success that the trained student misses, regardless of offsetting gains.

| Model | Earlier problems / 283 | Lost | Archive / 120 | Lost | Parameters, B | Weights, GB |
|---|---:|---:|---:|---:|---:|---:|
| Original | 141 | 0 | 113 | 0 | 3.222 | 6.444 |
