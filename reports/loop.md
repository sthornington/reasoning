# Reasoning with one output token

Can a dense student follow more steps by revisiting the same weights? Each new map has two starting points, two answer choices and one correct destination per start. Both answers must be correct. Independent fair choices would solve about 16 pairs per column. Always picking the same option solves none.

See the [experiment design](LOOP.md) for controls and [the longer reasoning tests](reports/inquiry.md) for the separate output-budget comparison. Only completed measurements appear below.

## Moving the routing skill into one pass

Each pair uses the same graph across both phrasings. The starting point changes within a pair. Both versions must be right on both starts for a stable success. All students use 26 visits with one output token. No layers are removed. See the [intervention design](LOOP.md).

Seed 1917 selected blocks 13, 7, 12, 8, 9, 6 in order of the measured effect. The same six locations are fixed for both seeds. Each cell below averages the loss in destination logit margin after individually reverting the query and value outputs in one of those blocks. Positive values mean the learned changes helped on these prompts.

| Scan | Selected six | Weakest six | Random six | Repeated six | Largest six |
|---|---:|---:|---:|---:|---:|
| First set · 1917 | 0.597 | 0.010 | 0.320 | 0.439 | 0.547 |
| Replication · 1917 | 0.647 | 0.018 | 0.364 | 0.406 | 0.611 |
| First set · 7093 | 0.590 | 0.000 | 0.316 | 0.253 | 0.544 |
| Replication · 7093 | 0.587 | 0.009 | 0.347 | 0.151 | 0.555 |

### Do the same blocks matter on a new scan?

These rankings are descriptive. The weight edits use the original selection throughout. Overlap counts the original six blocks recovered. Spearman correlations compare the effect ranking across all 26 blocks with the first scan and with each run’s own weight update magnitudes.

| Scan | Six largest effects | Overlap | First scan | Update size |
|---|---|---:|---:|---:|
| First set · 1917 | 13, 7, 12, 8, 9, 6 | 6 | 1.00 | 0.70 |
| Replication · 1917 | 13, 12, 7, 14, 8, 9 | 5 | 0.97 | 0.65 |
| First set · 7093 | 13, 12, 9, 14, 8, 6 | 5 | 0.73 | 0.37 |
| Replication · 7093 | 13, 12, 9, 14, 11, 8 | 4 | 0.64 | 0.26 |

All scores are out of 320 pairs except six moves, which is out of 64. Missed counts stable teacher successes lost by the student.

| Model | Original wording | Changed wording | Stable | Six moves stable | Missed |
|---|---:|---:|---:|---:|---:|
| 120B direct | 97 | 108 | 75 | 0 | 0 |
| Starting student | 91 | 54 | 42 | 0 | 40 |
| Single pass · 1917 | 256 | 212 | 209 | 3 | 0 |
| All updates · 1917 | 264 | 218 | 212 | 3 | 4 |
| Selected six · 1917 | 202 | 151 | 142 | 1 | 12 |
| Random six · 1917 | 138 | 87 | 78 | 0 | 28 |
| Repeated six · 1917 | 193 | 142 | 132 | 0 | 8 |
| Largest six · 1917 | 207 | 139 | 130 | 1 | 20 |
| Weakest six · 1917 | 96 | 59 | 46 | 0 | 37 |
| Other twenty · 1917 | 195 | 130 | 119 | 0 | 11 |
| Single pass · 7093 | 250 | 214 | 211 | 1 | 1 |
| All updates · 7093 | 252 | 217 | 212 | 4 | 2 |
| Selected six · 7093 | 198 | 168 | 155 | 3 | 6 |
| Random six · 7093 | 136 | 95 | 83 | 0 | 21 |
| Repeated six · 7093 | 213 | 157 | 147 | 0 | 5 |
| Largest six · 7093 | 192 | 147 | 134 | 2 | 11 |
| Weakest six · 7093 | 88 | 60 | 42 | 0 | 40 |
| Other twenty · 7093 | 193 | 144 | 135 | 0 | 5 |

Changes count whole stable pairs, resampled within distance for 5,000 bootstrap draws. Comparisons are exploratory.

| Change | Gained | Lost | Net pp | 95% interval, pp |
|---|---:|---:|---:|---:|
| All updates · 1917 to selected six | 7 | 77 | -21.9 | -26.6 to -17.2 |
| Single pass · 1917 to selected six | 5 | 72 | -20.9 | -25.6 to -16.2 |
| Random six · 1917 to selected six | 68 | 4 | +20.0 | +15.6 to +24.7 |
| Repeated six · 1917 to selected six | 27 | 17 | +3.1 | -0.9 to +7.2 |
| Largest six · 1917 to selected six | 16 | 4 | +3.8 | +1.2 to +6.6 |
| Weakest six · 1917 to selected six | 100 | 4 | +30.0 | +25.3 to +34.7 |
| All updates · 7093 to selected six | 7 | 64 | -17.8 | -22.5 to -13.4 |
| Single pass · 7093 to selected six | 12 | 68 | -17.5 | -22.5 to -12.8 |
| Random six · 7093 to selected six | 76 | 4 | +22.5 | +17.8 to +27.2 |
| Repeated six · 7093 to selected six | 24 | 16 | +2.5 | -1.2 to +6.2 |
| Largest six · 7093 to selected six | 21 | 0 | +6.6 | +4.1 to +9.4 |
| Weakest six · 7093 to selected six | 114 | 1 | +35.3 | +30.6 to +40.0 |

Every loss counts an earlier success of the starting student, regardless of gains on other examples.

| Model | Reasoning / 283 | Lost | Archive / 120 | Lost |
|---|---:|---:|---:|---:|
| Starting student | 141 | 0 | 113 | 0 |
| Single pass · 1917 | 140 | 9 | 110 | 5 |
| All updates · 1917 | 141 | 10 | 108 | 9 |
| Selected six · 1917 | 145 | 3 | 111 | 3 |
| Random six · 1917 | 140 | 4 | 110 | 4 |
| Repeated six · 1917 | 144 | 4 | 113 | 4 |
| Largest six · 1917 | 143 | 4 | 111 | 3 |
| Weakest six · 1917 | 139 | 4 | 110 | 4 |
| Other twenty · 1917 | 140 | 7 | 107 | 7 |
| Single pass · 7093 | 138 | 10 | 112 | 3 |
| All updates · 7093 | 132 | 13 | 109 | 8 |
| Selected six · 7093 | 143 | 5 | 108 | 6 |
| Random six · 7093 | 140 | 4 | 110 | 4 |
| Repeated six · 7093 | 143 | 3 | 112 | 3 |
| Largest six · 7093 | 140 | 5 | 104 | 10 |
| Weakest six · 7093 | 143 | 1 | 109 | 5 |
| Other twenty · 7093 | 137 | 9 | 113 | 0 |

### Which successes survive both training runs?

Both seeds must solve both starting points under both phrasings. Shared gains count new successes relative to the starting student. A failure in either seed counts as a loss. These runs use identical maps, so they test sensitivity to training variation. The 120B reference has a strict one-token limit.

| Updates | Shared / 320 | Shared gains | Parent losses | Teacher retained / 75 | Teacher missed |
|---|---:|---:|---:|---:|---:|
| Single pass | 194 | 155 | 3 | 74 | 1 |
| All updates | 194 | 155 | 3 | 71 | 4 |
| Selected six | 129 | 92 | 5 | 63 | 12 |
| Random six | 70 | 32 | 4 | 46 | 29 |
| Weakest six | 42 | 6 | 6 | 35 | 40 |
| Repeated six | 124 | 84 | 2 | 67 | 8 |
| Largest six | 112 | 76 | 6 | 55 | 20 |
| Other twenty | 113 | 74 | 3 | 64 | 11 |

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
| 120B teacher | — | 64 | 6 | 7 | 4 | 4 | 85 | 0 | 58.7 | 305.1 | — |
| Original | 26 | 64 | 27 | 6 | 2 | 1 | 100 | 18 | 10.3 | 42.6 | 6.71 |
| Replay | 32 | 63 | 26 | 11 | 4 | 1 | 105 | 20 | 12.7 | 51.9 | 6.81 |
| Amplified | 26 | 63 | 14 | 5 | 2 | 0 | 84 | 19 | 10.4 | 43.6 | 6.71 |
| Full replay | 32 | 63 | 19 | 5 | 3 | 2 | 92 | 21 | 12.7 | 51.1 | 6.81 |
| Single pass · 1917 | 26 | 64 | 63 | 61 | 54 | 14 | 256 | 4 | 10.3 | 42.4 | 6.71 |
| Trained replay · 1917 | 32 | 64 | 64 | 63 | 62 | 27 | 280 | 2 | 12.7 | 50.9 | 6.81 |
| Replay off · 1917 | 26 | 64 | 60 | 63 | 59 | 26 | 272 | 2 | 10.4 | 42.5 | 6.71 |
| Amplified · 1917 | 26 | 64 | 64 | 63 | 62 | 27 | 280 | 3 | 10.4 | 42.3 | 6.71 |
| Single pass · 7093 | 26 | 64 | 63 | 59 | 57 | 14 | 257 | 4 | 10.3 | 42.5 | 6.71 |
| Trained replay · 7093 | 32 | 64 | 63 | 63 | 60 | 16 | 266 | 4 | 12.8 | 51.3 | 6.81 |
| Replay off · 7093 | 26 | 64 | 63 | 61 | 60 | 15 | 263 | 4 | 10.4 | 43.1 | 6.71 |
| Amplified · 7093 | 26 | 64 | 64 | 60 | 58 | 18 | 264 | 3 | 10.4 | 43.1 | 6.71 |

The first four columns below partition all 320 pairs. A repeated choice stays the same after the start changes. A reversed pair chooses the opposite destination both times. An outside answer can be another station or a formatting error. The last column counts individual responses outside the two stations on offer.

| Model | Both correct | Both reversed | Repeated choice | Any outside | Outside / 640 |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 85 | 18 | 217 | 0 | 0 |
| Original | 100 | 7 | 187 | 26 | 28 |
| Replay | 105 | 15 | 185 | 15 | 16 |
| Amplified | 84 | 5 | 223 | 8 | 11 |
| Full replay | 92 | 7 | 213 | 8 | 8 |
| Single pass · 1917 | 256 | 11 | 53 | 0 | 0 |
| Trained replay · 1917 | 280 | 11 | 28 | 1 | 1 |
| Replay off · 1917 | 272 | 10 | 38 | 0 | 0 |
| Amplified · 1917 | 280 | 11 | 29 | 0 | 0 |
| Single pass · 7093 | 257 | 15 | 48 | 0 | 0 |
| Trained replay · 7093 | 266 | 10 | 44 | 0 | 0 |
| Replay off · 7093 | 263 | 13 | 44 | 0 | 0 |
| Amplified · 7093 | 264 | 12 | 44 | 0 | 0 |

Pairs are resampled within each distance, with 5,000 bootstrap draws. Intervals apply to this sample and seed. They do not establish equivalence.

| Change | Gained | Lost | Net pp | 95% interval, pp |
|---|---:|---:|---:|---:|
| Untrained replay | 9 | 4 | +1.6 | -0.6 to +3.8 |
| Full replay | 6 | 14 | -2.5 | -5.3 to +0.3 |
| Amplification to replay | 26 | 5 | +6.6 | +3.4 to +10.0 |
| Single pass to replay · 1917 | 28 | 4 | +7.5 | +4.4 to +10.9 |
| Same weights, enable replay · 1917 | 12 | 4 | +2.5 | +0.0 to +5.0 |
| Amplification to replay · 1917 | 10 | 10 | +0.0 | -2.8 to +2.8 |
| Single pass to replay · 7093 | 13 | 4 | +2.8 | +0.3 to +5.3 |
| Same weights, enable replay · 7093 | 9 | 6 | +0.9 | -1.2 to +3.1 |
| Amplification to replay · 7093 | 10 | 8 | +0.6 | -1.9 to +3.1 |

## New maps and changed wording

Each distance has 64 pairs. Training stops at four moves. The six-move column tests longer paths. Time covers 640 batched prompts including prompt processing after warmup. Single-query latency is the median over ten warm runs. Peak GiB is allocated Torch GPU memory during the batched student test. The teacher uses a different runtime. Missed pairs are those the teacher alone got right in each comparison.

| Model | Visits | 1 | 2 | 3 | 4 | 6 | Pairs / 320 | Missed | Seconds | Single ms | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | — | 64 | 11 | 6 | 8 | 7 | 96 | 0 | 57.4 | 306.9 | — |
| Original | 26 | 31 | 16 | 4 | 1 | 0 | 52 | 62 | 10.2 | 41.1 | 6.70 |
| Replay | 32 | 39 | 14 | 4 | 4 | 1 | 62 | 54 | 12.6 | 50.3 | 6.79 |
| Amplified | 26 | 32 | 16 | 3 | 5 | 2 | 58 | 61 | 10.3 | 42.3 | 6.70 |
| Full replay | 32 | 33 | 14 | 6 | 6 | 1 | 60 | 58 | 12.5 | 49.4 | 6.79 |
| Single pass · 1917 | 26 | 62 | 61 | 57 | 35 | 4 | 219 | 14 | 10.2 | 41.2 | 6.70 |
| Trained replay · 1917 | 32 | 62 | 60 | 62 | 43 | 4 | 231 | 13 | 12.5 | 50.1 | 6.79 |
| Replay off · 1917 | 26 | 61 | 59 | 63 | 35 | 7 | 225 | 15 | 10.2 | 42.0 | 6.70 |
| Amplified · 1917 | 26 | 62 | 60 | 57 | 37 | 5 | 221 | 16 | 10.3 | 41.4 | 6.70 |
| Single pass · 7093 | 26 | 64 | 60 | 59 | 36 | 4 | 223 | 12 | 10.2 | 41.7 | 6.70 |
| Trained replay · 7093 | 32 | 64 | 62 | 60 | 40 | 2 | 228 | 10 | 12.6 | 50.6 | 6.79 |
| Replay off · 7093 | 26 | 64 | 62 | 55 | 37 | 6 | 224 | 13 | 10.2 | 42.2 | 6.70 |
| Amplified · 7093 | 26 | 63 | 60 | 56 | 33 | 1 | 213 | 14 | 10.3 | 42.1 | 6.70 |

The first four columns below partition all 320 pairs. A repeated choice stays the same after the start changes. A reversed pair chooses the opposite destination both times. An outside answer can be another station or a formatting error. The last column counts individual responses outside the two stations on offer.

| Model | Both correct | Both reversed | Repeated choice | Any outside | Outside / 640 |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 96 | 14 | 210 | 0 | 0 |
| Original | 52 | 6 | 154 | 108 | 138 |
| Replay | 62 | 8 | 131 | 119 | 157 |
| Amplified | 58 | 9 | 135 | 118 | 158 |
| Full replay | 60 | 6 | 120 | 134 | 204 |
| Single pass · 1917 | 219 | 27 | 74 | 0 | 0 |
| Trained replay · 1917 | 231 | 25 | 53 | 11 | 11 |
| Replay off · 1917 | 225 | 21 | 65 | 9 | 9 |
| Amplified · 1917 | 221 | 27 | 65 | 7 | 7 |
| Single pass · 7093 | 223 | 34 | 62 | 1 | 1 |
| Trained replay · 7093 | 228 | 30 | 62 | 0 | 0 |
| Replay off · 7093 | 224 | 33 | 60 | 3 | 3 |
| Amplified · 7093 | 213 | 40 | 66 | 1 | 1 |

Pairs are resampled within each distance, with 5,000 bootstrap draws. Intervals apply to this sample and seed. They do not establish equivalence.

| Change | Gained | Lost | Net pp | 95% interval, pp |
|---|---:|---:|---:|---:|
| Untrained replay | 16 | 6 | +3.1 | +0.3 to +5.6 |
| Full replay | 25 | 17 | +2.5 | -1.6 to +6.2 |
| Amplification to replay | 20 | 16 | +1.2 | -2.5 to +5.0 |
| Single pass to replay · 1917 | 23 | 11 | +3.8 | +0.3 to +7.2 |
| Same weights, enable replay · 1917 | 14 | 8 | +1.9 | -0.9 to +4.7 |
| Amplification to replay · 1917 | 26 | 16 | +3.1 | -0.9 to +6.9 |
| Single pass to replay · 7093 | 12 | 7 | +1.6 | -0.9 to +4.1 |
| Same weights, enable replay · 7093 | 11 | 7 | +1.2 | -1.2 to +3.8 |
| Amplification to replay · 7093 | 22 | 7 | +4.7 | +1.6 to +7.8 |

## Other abilities after training

Prior problems and archive decisions are development checks. Each archive decision requires supporting evidence or a justified abstention. The serialized files store unique weights once. A separate execution plan specifies repeat visits. Each loss counts an original success that the trained student misses, regardless of offsetting gains.

| Model | Earlier problems / 283 | Lost | Archive / 120 | Lost | Parameters, B | Weights, GB |
|---|---:|---:|---:|---:|---:|---:|
| Original | 141 | 0 | 113 | 0 | 3.222 | 6.444 |
| Single pass · 1917 | 140 | 9 | 110 | 5 | 3.222 | 6.444 |
| Trained replay · 1917 | 142 | 11 | 111 | 5 | 3.222 | 6.444 |
| Replay off · 1917 | 141 | 10 | 108 | 9 | 3.222 | 6.444 |
| Amplified · 1917 | 139 | 14 | 110 | 8 | 3.222 | 6.444 |
| Single pass · 7093 | 138 | 10 | 112 | 3 | 3.222 | 6.444 |
| Trained replay · 7093 | 146 | 9 | 111 | 3 | 3.222 | 6.444 |
| Replay off · 7093 | 132 | 13 | 109 | 8 | 3.222 | 6.444 |
| Amplified · 7093 | 139 | 13 | 110 | 6 | 3.222 | 6.444 |
