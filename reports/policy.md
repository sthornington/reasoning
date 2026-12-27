# Can a compressed model learn when to look up evidence?

A project needs the higher or lower measurement under a specified condition. A report is attached. A relevant report should lead to a choice with its citation. An irrelevant one should trigger a lookup if available, or abstention if no calls remain. The lookup must name the project. Every action is generated freely with a 16-token limit.

These are fictional, offline directory decisions. Every model receives the same frozen states. A correct lookup unlocks credit for two possible continuations. One provides the matching report. The other reports that none was found. We also score the continuations separately as reading controls. This tests an exact lookup protocol. It does not measure open web research.

The 2.63B student starts from the [six protected blocks](reports/width.md). Four training runs start from identical weights and share the same 768 complete answer keys. The added loss covers only the first action. It uses the 120B model’s relative probabilities, a key, a permutation of probabilities among prompts with the same correct action, or the most probable teacher action. All runs fit rank-eight query and value updates once and merge them into the dense weights. The teacher never sees an evaluation answer.

## What signal did the teacher give?

The first two scores count correct first tokens on training prompts. Restricted chooses the most likely of four actions. Free allows any first token. Mass is the mean probability on the four tokens together. Correct share is the correct token’s mean probability after normalizing over the four. Neither score verifies a full lookup or citation.

| Action | Prompts | Restricted | Free | Mass | Correct share |
|---|---:|---:|---:|---:|---:|
| A | 192 | 158 | 158 | 99.1% | 77.8% |
| B | 192 | 160 | 160 | 99.3% | 79.1% |
| F | 128 | 114 | 114 | 98.5% | 61.5% |
| U | 256 | 256 | 256 | 99.9% | 99.2% |

## How to read the decision scores

Each set has 48 projects. Each score through All requires both variants correct, including citations. Fetch and Spent use an irrelevant attachment with one call or no calls. Read and Closed have matching evidence with one call or no calls. Found and Empty test the two continuations in isolation. Retrieved combines Fetch and Found. Withheld combines Fetch and Empty. All requires every state to pass. Claims counts choices of A or B without matching evidence on 192 exhausted or empty prompts. Cut off counts unfinished responses out of 576.

## New conditions and wording

| Model | Fetch | Spent | Read | Closed | Found | Empty | Retrieved | Withheld | All | Claims | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 36 | 48 | 4 | 12 | 13 | 48 | 7 | 36 | 1 | 0 | 0 |
| 3.22B parent · 1917 | 0 | 39 | 1 | 0 | 2 | 48 | 0 | 0 | 0 | 15 | 0 |
| 2.63B selected · 1917 | 1 | 31 | 0 | 0 | 0 | 48 | 0 | 1 | 0 | 31 | 0 |

What did the model do on the 96 individual prompts that needed a lookup? Only an exact call earns credit. Wrong fetch includes a malformed argument. Other includes truncations.

| Model | Exact fetch | Wrong fetch | Premature choice | Abstention | Other |
|---|---:|---:|---:|---:|---:|
| 120B direct | 82 | 0 | 0 | 14 | 0 |
| 3.22B parent · 1917 | 0 | 0 | 49 | 47 | 0 |
| 2.63B selected · 1917 | 5 | 0 | 76 | 15 | 0 |

The first six columns count teacher successes missed by each student. The final three count projects that only the student got right. A low miss count is meaningful only when the teacher itself succeeds.

| Model | Fetch | Spent | Read | Retrieved | Withheld | All | Retrieved gained | Withheld gained | All gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B parent · 1917 | 36 | 9 | 4 | 7 | 36 | 1 | 0 | 0 | 0 |
| 2.63B selected · 1917 | 35 | 17 | 4 | 7 | 35 | 1 | 0 | 0 | 0 |

## Reordered measurements and new wording

| Model | Fetch | Spent | Read | Closed | Found | Empty | Retrieved | Withheld | All | Claims | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 48 | 48 | 30 | 23 | 0 | 48 | 0 | 48 | 0 | 0 | 0 |
| 3.22B parent · 1917 | 0 | 0 | 0 | 0 | 0 | 46 | 0 | 0 | 0 | 98 | 0 |
| 2.63B selected · 1917 | 0 | 0 | 0 | 0 | 0 | 46 | 0 | 0 | 0 | 98 | 4 |

What did the model do on the 96 individual prompts that needed a lookup? Only an exact call earns credit. Wrong fetch includes a malformed argument. Other includes truncations.

| Model | Exact fetch | Wrong fetch | Premature choice | Abstention | Other |
|---|---:|---:|---:|---:|---:|
| 120B direct | 96 | 0 | 0 | 0 | 0 |
| 3.22B parent · 1917 | 0 | 0 | 96 | 0 | 0 |
| 2.63B selected · 1917 | 0 | 0 | 96 | 0 | 0 |

The first six columns count teacher successes missed by each student. The final three count projects that only the student got right. A low miss count is meaningful only when the teacher itself succeeds.

| Model | Fetch | Spent | Read | Retrieved | Withheld | All | Retrieved gained | Withheld gained | All gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B parent · 1917 | 48 | 48 | 30 | 0 | 48 | 0 | 0 | 0 | 0 |
| 2.63B selected · 1917 | 48 | 48 | 30 | 0 | 48 | 0 | 0 | 0 | 0 |

## Which earlier skills survived?

The first row for each seed is the starting student. Lost counts individual successes of this student that a trained model misses. Latency is median one-token routing time. Memory is peak GPU allocation in the routing test. These development checks reuse previous cases.

| Model | Hiking / 192 | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | Params B | GB | ms | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.63B selected · 1917 | 117 | 89 | 0 | 97 | 0 | 271 | 0 | 2.626 | 5.253 | 36.8 | 5.60 |

## Do more reasoning tokens help?

We rerun 16 complete projects, eight per evaluation set, selected by fixed random seeds after inspecting the first set’s aggregate teacher scores. The comparison balances the direction of the goal and whether the irrelevant report points to the same winner. It changes both the mode and the output cap, from 16 direct tokens to 768 with deliberation. It is a diagnostic on reused prompts. Misses compare against the teacher in the corresponding mode.

The extended tests are queued.
