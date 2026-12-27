# What the student still needs to learn

In short-answer mode the teacher solved 158 of 256 hard reasoning pairs and its 3.22B student solved 10 before the new training. The teacher also struggled with the optional search command. These are separate problems. [See puzzles, games and research](reports/cognition.md), [the protocol](INQUIRY.md) and [the project objective](MISSION.md).

Tables show completed measurements only. The study is ongoing. A result on the original 256 pairs can guide development. Further training informed by those results needs fresh confirmation.

## Reasoning without tools

Each column requires both variants correct on 64 pairs. The score for a date pair requires the model to distinguish the day before an anniversary from the anniversary itself. A teacher-only success is a pair the student missed. The two overlap columns use the teacher in the same decoding mode as the student. Extended runs enable deliberation with a 768-token cap instead of the direct 12-token cap. This changes both the mode and the budget.

| Model | Groups | Years | Rank | Difference | Total | Teacher only | Student only |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 63 | 63 | 2 | 30 | 158 | 0 | 0 |
| 3B before | 6 | 0 | 2 | 2 | 10 | 150 | 2 |
| Verified keys | 6 | 0 | 2 | 3 | 11 | 149 | 2 |
| Varied corrections | 6 | 0 | 2 | 4 | 12 | 148 | 2 |
| Varied corrections · seed 2 | 6 | 0 | 1 | 3 | 10 | 149 | 1 |
| Raw teacher | 6 | 0 | 3 | 2 | 11 | 150 | 3 |
| Final answers only | 6 | 0 | 2 | 2 | 10 | 150 | 2 |
| Teacher successes | 6 | 0 | 5 | 3 | 14 | 149 | 5 |
| Verified keys · seed 2 | 5 | 0 | 1 | 4 | 10 | 149 | 1 |
| Raw teacher · seed 2 | 6 | 0 | 0 | 2 | 8 | 150 | 0 |
| Keys · Q6_K | 7 | 0 | 3 | 0 | 10 | 151 | 3 |
| Keys · Q4_K_M | 5 | 0 | 1 | 3 | 9 | 150 | 1 |
| Keys · Q3_K_M | 5 | 1 | 2 | 1 | 9 | 151 | 2 |
| Guided teacher, direct student | 7 | 0 | 4 | 2 | 13 | 149 | 4 |
| 120B with 768-token budget | 64 | 64 | 64 | 64 | 256 | 0 | 0 |
| 3B after 120B training · 768 tokens | 64 | 28 | 36 | 62 | 190 | 66 | 0 |

The first 768-token student run omitted the model’s default reasoning-format instructions. All 512 extracted final answers were empty. This run cannot establish reasoning ability. The repeat uses the native format instructions and the same questions and cap.

**3B after 120B training · 768 tokens** had 433 correct individual responses out of 512. There were 62 empty extracted answers and 62 unfinished generations affecting 51 pairs. The score counts timeouts as failures. A longer budget may still give a wrong answer.

## Teaching material

The teacher sees the best available preceding records at each training step. Only exact completed actions count as verified. A correct decision includes its report number. Both the original and verified-only imitations use the teacher’s own output. The verified-key control uses generated labels. The final-answer control repeats terminal states to match the training count.

| Model | First query /128 | Second query /128 | Decision /640 | Total /896 |
|---|---:|---:|---:|---:|
| 120B direct | 0 | 90 | 299 | 389 |
| 120B guided | 0 | 99 | 191 | 290 |

The direct teacher had no verified first query. Copying only its correct examples would leave the student without any demonstrations of how to begin a search.

## Development

Each column covers 24 organizations. Complete requires all five versions correct. A miss means the model failed where the teacher passed, counting individual versions. We report misses against the original instructions and the more explicit search instructions separately. On tasks where the teacher cannot start a search, its success count is a weak standard.

| Model | Original | Flipped | Absent | Distraction | Supplied | Complete | Missed vs direct | Missed vs guided |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 0 | 0 | 0 | 0 | 14 | 0 | 0 | 1 |
| 3B before | 0 | 0 | 0 | 0 | 12 | 0 | 2 | 3 |
| Verified keys | 21 | 24 | 24 | 23 | 21 | 20 | 1 | 1 |
| Varied corrections | 18 | 20 | 21 | 21 | 18 | 13 | 1 | 1 |
| Varied corrections · seed 2 | 18 | 18 | 23 | 23 | 18 | 10 | 2 | 2 |
| Raw teacher | 0 | 0 | 0 | 0 | 13 | 0 | 1 | 2 |
| Final answers only | 0 | 0 | 0 | 0 | 21 | 0 | 1 | 1 |
| Teacher successes | 13 | 9 | 19 | 15 | 17 | 2 | 0 | 0 |
| Verified keys · seed 2 | 20 | 24 | 24 | 24 | 20 | 18 | 3 | 3 |
| Raw teacher · seed 2 | 0 | 0 | 0 | 0 | 13 | 0 | 1 | 2 |
| Keys · Q6_K | 20 | 24 | 24 | 23 | 21 | 20 | 1 | 1 |
| Keys · Q4_K_M | 19 | 23 | 23 | 22 | 21 | 18 | 1 | 1 |
| Keys · Q3_K_M | 22 | 24 | 12 | 23 | 21 | 12 | 1 | 1 |
| 120B guided | 0 | 0 | 0 | 0 | 15 | 0 | 0 | 0 |
| 3B before · guided | 0 | 0 | 0 | 0 | 5 | 0 | 9 | 10 |
| Guided teacher, direct student | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 |
| Guided teacher and student | 0 | 0 | 0 | 0 | 6 | 0 | 8 | 9 |
| Guided teacher, direct student · seed 2 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 |

## Unseen products and prompts

Each column covers 80 organizations. Complete requires all five versions correct. A miss means the model failed where the teacher passed, counting individual versions. We report misses against the original instructions and the more explicit search instructions separately. On tasks where the teacher cannot start a search, its success count is a weak standard.

| Model | Original | Flipped | Absent | Distraction | Supplied | Complete | Missed vs direct | Missed vs guided |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 0 | 0 | 0 | 0 | 54 | 0 | 0 | 8 |
| 3B before | 0 | 0 | 0 | 0 | 49 | 0 | 14 | 13 |
| Verified keys | 37 | 37 | 47 | 35 | 47 | 0 | 19 | 16 |
| Varied corrections | 51 | 58 | 11 | 35 | 55 | 5 | 10 | 10 |
| Varied corrections · seed 2 | 50 | 56 | 13 | 39 | 52 | 7 | 13 | 11 |
| Raw teacher | 0 | 0 | 0 | 0 | 52 | 0 | 7 | 9 |
| Final answers only | 0 | 0 | 0 | 0 | 46 | 0 | 20 | 17 |
| Teacher successes | 2 | 1 | 3 | 2 | 53 | 0 | 10 | 10 |
| Verified keys · seed 2 | 38 | 38 | 46 | 38 | 42 | 0 | 24 | 21 |
| Raw teacher · seed 2 | 0 | 0 | 0 | 0 | 54 | 0 | 3 | 7 |
| Keys · Q6_K | 37 | 38 | 48 | 36 | 47 | 0 | 19 | 16 |
| Keys · Q4_K_M | 40 | 37 | 54 | 39 | 43 | 0 | 23 | 20 |
| Keys · Q3_K_M | 45 | 39 | 0 | 40 | 43 | 0 | 22 | 19 |
| 120B guided | 0 | 0 | 0 | 0 | 49 | 0 | 13 | 0 |
| 3B before · guided | 0 | 0 | 0 | 0 | 0 | 0 | 54 | 49 |
| Guided teacher, direct student | 0 | 0 | 0 | 0 | 51 | 0 | 6 | 8 |
| Guided teacher and student | 0 | 0 | 0 | 0 | 1 | 0 | 53 | 48 |
| Guided teacher, direct student · seed 2 | 0 | 0 | 0 | 0 | 51 | 0 | 6 | 8 |

## New wording after the correction study

Each column covers 80 organizations. Complete requires all five versions correct. A miss means the model failed where the teacher passed, counting individual versions. We report misses against the original instructions and the more explicit search instructions separately. On tasks where the teacher cannot start a search, its success count is a weak standard.

| Model | Original | Flipped | Absent | Distraction | Supplied | Complete | Missed vs direct | Missed vs guided |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Verified keys | 68 | 62 | 31 | 54 | 70 | 21 | — | 4 |
| Varied corrections | 66 | 64 | 13 | 58 | 70 | 8 | — | 1 |
| Varied corrections · seed 2 | 64 | 66 | 24 | 58 | 66 | 17 | — | 6 |
| Verified keys · seed 2 | 62 | 58 | 33 | 43 | 66 | 12 | — | 6 |
| 120B guided | 0 | 0 | 0 | 0 | 22 | 0 | — | 0 |
| 3B before · guided | 0 | 0 | 0 | 0 | 0 | 0 | — | 22 |
| Guided teacher and student | 0 | 0 | 0 | 0 | 0 | 0 | — | 22 |

## Deployment cost and regression checks

All rows in this table use the same dense architecture with 3,221,978,112 parameters. GGUF reduces precision, so a file reduction alone demonstrates no reduction in parameter count. Bytes cover the weight files. Runtime overhead and the local search index are extra. The earlier reasoning check uses 768 problems. Decisions count all 400 cases in the main search test, including 80 where evidence is supplied. Time covers the 400 calls and any follow-up searches for the GGUF, excluding startup, on the GB10.

| Student | GB | Earlier reasoning | Grounded decisions | Search test seconds |
|---|---:|---:|---:|---:|
| 3B before | 6.444 | 395 | 49 | — |
| Verified keys | 6.444 | 406 | 203 | — |
| Varied corrections | 6.444 | 404 | 210 | — |
| Varied corrections · seed 2 | 6.444 | 399 | 210 | — |
| Raw teacher | 6.444 | 383 | 52 | — |
| Final answers only | 6.444 | 409 | 46 | — |
| Teacher successes | 6.444 | 399 | 61 | — |
| Verified keys · seed 2 | 6.444 | 398 | 202 | — |
| Raw teacher · seed 2 | 6.444 | 388 | 54 | — |
| Keys · Q6_K | 2.813 | 407 | 206 | 34.7 |
| Keys · Q4_K_M | 2.144 | 378 | 213 | 29.1 |
| Keys · Q3_K_M | 1.779 | 365 | 167 | 26.1 |
| Guided teacher, direct student | 6.444 | 386 | 51 | — |

## Why corrected evidence failed

For each of 80 pairs the model sees the same correct records. We vary only presentation. The last column changes all four features together. A point requires both choices and report numbers right. These are diagnostic replays after observing failures. Generalization requires a separate set of new corrections.

| Training | Unchanged | Order | Correction wording | Question wording | Report wording | All |
|---|---:|---:|---:|---:|---:|---:|
| Verified keys | 2 | 4 | 69 | 15 | 0 | 78 |
| Varied corrections | 38 | 29 | 64 | 52 | 17 | 61 |
| Varied corrections · seed 2 | 30 | 32 | 66 | 48 | 6 | 56 |

## Removing entire layers

We temporarily remove each layer and measure the largest average change in next-token distributions across eight training groups. We then remove layers with the smallest such changes, without retraining. Three random four-layer cuts and the single most sensitive layer give comparisons. These are development results. A successful reload checks the saved model, while preservation still requires comparison against the teacher.

| Cut | Parameters (B) | Earlier reasoning | Grounded decisions |
|---|---:|---:|---:|
| Unchanged | 3.222 | 141/283 | 113/120 |
| Ranked 1 | 3.114 | 124/283 | 32/120 |
| Ranked 2 | 3.005 | 101/283 | 6/120 |
| Ranked 4 | 2.788 | 70/283 | 5/120 |
| Ranked 6 | 2.571 | 22/283 | 0/120 |
| Random 0 | 2.788 | 47/283 | 0/120 |
| Random 1 | 2.788 | 39/283 | 1/120 |
| Random 2 | 2.788 | 37/283 | 5/120 |
| Most Sensitive | 3.114 | 0/283 | 0/120 |

The exported 22-layer model reproduced development outputs after reloading.
