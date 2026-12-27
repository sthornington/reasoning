# What the student still needs to learn

The 120B teacher solved 158 of 256 hard reasoning pairs. Its 3.22B student solved 10 before the new training. The teacher also struggled with the optional search command. These are separate problems. [Read the protocol](INQUIRY.md) and [the project objective](MISSION.md).

Tables show completed measurements only. The study is ongoing. A result on the original 256 pairs can guide development. Further training informed by those results needs fresh confirmation.

## Reasoning without tools

Each column requires both variants correct on 64 pairs. The score for a date pair requires the model to distinguish the day before an anniversary from the anniversary itself. A teacher-only success is a pair the student missed.

| Model | Groups | Years | Rank | Difference | Total | Teacher only | Student only |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 63 | 63 | 2 | 30 | 158 | 0 | 0 |
| 3B before | 6 | 0 | 2 | 2 | 10 | 150 | 2 |

## Teaching material

The teacher sees the best available preceding records at each training step. Only exact completed actions count as verified. A correct decision includes its report number. Both the original and verified-only imitations use the teacher’s own output. The verified-key control uses generated labels. The final-answer control repeats terminal states to match the training count.

| Model | First query /128 | Second query /128 | Decision /640 | Total /896 |
|---|---:|---:|---:|---:|
| 120B direct | 0 | 90 | 299 | 389 |

The direct teacher had no verified first query. Copying only its correct examples would leave the student without any demonstrations of how to begin a search.

## Development

Each column covers 24 organizations. Complete requires all five versions correct. A miss means the model failed where the direct teacher passed, counting individual versions. On tasks where the teacher cannot start a search, its success count is a weak standard.

| Model | Original | Flipped | Absent | Distraction | Supplied | Complete | Teacher successes missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 0 | 0 | 0 | 0 | 14 | 0 | 0 |
| 3B before | 0 | 0 | 0 | 0 | 12 | 0 | 2 |

## Unseen products and prompts

Each column covers 80 organizations. Complete requires all five versions correct. A miss means the model failed where the direct teacher passed, counting individual versions. On tasks where the teacher cannot start a search, its success count is a weak standard.

| Model | Original | Flipped | Absent | Distraction | Supplied | Complete | Teacher successes missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 0 | 0 | 0 | 0 | 54 | 0 | 0 |
| 3B before | 0 | 0 | 0 | 0 | 49 | 0 | 14 |

## Deployment cost and regression checks

All rows in this table use the same dense architecture with 3,221,978,112 parameters. GGUF reduces precision, so a file reduction alone demonstrates no reduction in parameter count. Bytes cover the weight files. Runtime overhead and the local search index are extra. The earlier reasoning check uses 768 problems. Decisions count all 400 cases in the main search test, including 80 where evidence is supplied. Time covers the 400 calls and any follow-up searches for the GGUF, excluding startup, on the GB10.

| Student | GB | Earlier reasoning | Grounded decisions | Search test seconds |
|---|---:|---:|---:|---:|
| 3B before | 6.444 | 395 | 49 | — |
