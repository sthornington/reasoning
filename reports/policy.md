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
| 2.63B even · 1917 | 0 | 29 | 0 | 0 | 0 | 48 | 0 | 0 | 0 | 32 | 0 |
| Teacher probabilities · 1917 | 47 | 48 | 1 | 0 | 1 | 48 | 1 | 47 | 0 | 0 | 0 |
| Key · 1917 | 43 | 34 | 44 | 47 | 46 | 48 | 41 | 43 | 28 | 17 | 0 |
| Within-label shuffle · 1917 | 45 | 48 | 8 | 18 | 3 | 48 | 2 | 45 | 1 | 0 | 0 |
| Teacher choice · 1917 | 19 | 29 | 44 | 46 | 4 | 48 | 0 | 19 | 0 | 23 | 0 |
| Key, smaller step · 1917 | 41 | 37 | 43 | 44 | 36 | 48 | 29 | 41 | 23 | 13 | 0 |
| Probabilities, larger step · 1917 | 47 | 48 | 1 | 0 | 0 | 48 | 0 | 47 | 0 | 0 | 0 |
| Combined directions · 1917 | 43 | 47 | 33 | 37 | 9 | 48 | 7 | 43 | 7 | 1 | 0 |
| Mapped gain · 1917 | 47 | 48 | 38 | 46 | 44 | 48 | 43 | 47 | 34 | 0 | 0 |
| Random gain · 1917 | 39 | 32 | 37 | 46 | 46 | 48 | 37 | 39 | 19 | 20 | 0 |
| Mapped 5% · 1917 | 46 | 40 | 42 | 47 | 46 | 48 | 44 | 46 | 32 | 8 | 0 |
| Lookup transplant · 1917 | 47 | 44 | 32 | 46 | 44 | 48 | 43 | 47 | 24 | 4 | 0 |
| Random transplant · 1917 | 47 | 40 | 34 | 47 | 45 | 48 | 44 | 47 | 23 | 8 | 0 |
| Transfer · 5120 · 1917 | 0 | 0 | 32 | 36 | 39 | 48 | 0 | 0 | 0 | 92 | 0 |
| Transfer · 3072 · 1917 | 0 | 0 | 4 | 10 | 1 | 48 | 0 | 0 | 0 | 85 | 32 |
| Integrated margin · 5120 · 1917 | 0 | 9 | 35 | 39 | 40 | 48 | 0 | 0 | 0 | 68 | 0 |
| Weak margin · 5120 · 1917 | 0 | 0 | 44 | 45 | 42 | 48 | 0 | 0 | 0 | 94 | 0 |
| Random margin · 5120 · 1917 | 2 | 6 | 9 | 18 | 33 | 48 | 1 | 2 | 0 | 78 | 0 |
| Deliberating teacher · 5120 · 1917 | 24 | 32 | 31 | 41 | 36 | 48 | 18 | 24 | 15 | 9 | 2 |
| Direct teacher · 5120 · 1917 | 17 | 31 | 32 | 43 | 37 | 48 | 15 | 17 | 12 | 14 | 0 |
| Deliberating · random heads · 5120 · 1917 | 43 | 36 | 27 | 40 | 40 | 48 | 36 | 43 | 18 | 12 | 0 |
| Answer keys · 5120 · 1917 | 11 | 26 | 36 | 41 | 37 | 48 | 11 | 11 | 10 | 21 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 46 | 47 | 20 | 33 | 35 | 48 | 33 | 46 | 15 | 1 | 0 |

What did the model do on the 96 individual prompts that needed a lookup? Only an exact call earns credit. Wrong fetch includes a malformed argument. Other includes truncations.

| Model | Exact fetch | Wrong fetch | Premature choice | Abstention | Other |
|---|---:|---:|---:|---:|---:|
| 120B direct | 82 | 0 | 0 | 14 | 0 |
| 3.22B parent · 1917 | 0 | 0 | 49 | 47 | 0 |
| 2.63B selected · 1917 | 5 | 0 | 76 | 15 | 0 |
| 2.63B even · 1917 | 0 | 0 | 74 | 22 | 0 |
| Teacher probabilities · 1917 | 94 | 2 | 0 | 0 | 0 |
| Key · 1917 | 90 | 2 | 4 | 0 | 0 |
| Within-label shuffle · 1917 | 92 | 2 | 1 | 1 | 0 |
| Teacher choice · 1917 | 51 | 0 | 45 | 0 | 0 |
| Key, smaller step · 1917 | 87 | 2 | 7 | 0 | 0 |
| Probabilities, larger step · 1917 | 94 | 2 | 0 | 0 | 0 |
| Combined directions · 1917 | 89 | 2 | 5 | 0 | 0 |
| Mapped gain · 1917 | 94 | 2 | 0 | 0 | 0 |
| Random gain · 1917 | 86 | 2 | 8 | 0 | 0 |
| Mapped 5% · 1917 | 93 | 2 | 1 | 0 | 0 |
| Lookup transplant · 1917 | 94 | 2 | 0 | 0 | 0 |
| Random transplant · 1917 | 94 | 2 | 0 | 0 | 0 |
| Transfer · 5120 · 1917 | 1 | 0 | 95 | 0 | 0 |
| Transfer · 3072 · 1917 | 0 | 0 | 77 | 0 | 19 |
| Integrated margin · 5120 · 1917 | 7 | 0 | 89 | 0 | 0 |
| Weak margin · 5120 · 1917 | 1 | 0 | 95 | 0 | 0 |
| Random margin · 5120 · 1917 | 9 | 0 | 87 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | 70 | 2 | 7 | 0 | 17 |
| Direct teacher · 5120 · 1917 | 52 | 2 | 5 | 0 | 37 |
| Deliberating · random heads · 5120 · 1917 | 90 | 2 | 1 | 0 | 3 |
| Answer keys · 5120 · 1917 | 50 | 1 | 20 | 0 | 25 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 93 | 2 | 1 | 0 | 0 |

The first six columns count teacher successes missed by each student. The final three count projects that only the student got right. A low miss count is meaningful only when the teacher itself succeeds.

| Model | Fetch | Spent | Read | Retrieved | Withheld | All | Retrieved gained | Withheld gained | All gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B parent · 1917 | 36 | 9 | 4 | 7 | 36 | 1 | 0 | 0 | 0 |
| 2.63B selected · 1917 | 35 | 17 | 4 | 7 | 35 | 1 | 0 | 0 | 0 |
| 2.63B even · 1917 | 36 | 19 | 4 | 7 | 36 | 1 | 0 | 0 | 0 |
| Teacher probabilities · 1917 | 1 | 0 | 4 | 7 | 1 | 1 | 1 | 12 | 0 |
| Key · 1917 | 5 | 14 | 0 | 1 | 5 | 0 | 35 | 12 | 27 |
| Within-label shuffle · 1917 | 3 | 0 | 4 | 7 | 3 | 1 | 2 | 12 | 1 |
| Teacher choice · 1917 | 25 | 19 | 0 | 7 | 25 | 1 | 0 | 8 | 0 |
| Key, smaller step · 1917 | 6 | 11 | 0 | 3 | 6 | 1 | 25 | 11 | 23 |
| Probabilities, larger step · 1917 | 1 | 0 | 4 | 7 | 1 | 1 | 0 | 12 | 0 |
| Combined directions · 1917 | 5 | 1 | 1 | 7 | 5 | 1 | 7 | 12 | 7 |
| Mapped gain · 1917 | 1 | 0 | 1 | 1 | 1 | 0 | 37 | 12 | 33 |
| Random gain · 1917 | 8 | 16 | 1 | 2 | 8 | 0 | 32 | 11 | 18 |
| Mapped 5% · 1917 | 2 | 8 | 0 | 1 | 2 | 0 | 38 | 12 | 31 |
| Lookup transplant · 1917 | 1 | 4 | 1 | 2 | 1 | 0 | 38 | 12 | 23 |
| Random transplant · 1917 | 1 | 8 | 1 | 2 | 1 | 0 | 39 | 12 | 22 |
| Transfer · 5120 · 1917 | 36 | 48 | 0 | 7 | 36 | 1 | 0 | 0 | 0 |
| Transfer · 3072 · 1917 | 36 | 48 | 4 | 7 | 36 | 1 | 0 | 0 | 0 |
| Integrated margin · 5120 · 1917 | 36 | 39 | 0 | 7 | 36 | 1 | 0 | 0 | 0 |
| Weak margin · 5120 · 1917 | 36 | 48 | 0 | 7 | 36 | 1 | 0 | 0 | 0 |
| Random margin · 5120 · 1917 | 35 | 42 | 3 | 7 | 35 | 1 | 1 | 1 | 0 |
| Deliberating teacher · 5120 · 1917 | 20 | 16 | 0 | 3 | 20 | 0 | 14 | 8 | 14 |
| Direct teacher · 5120 · 1917 | 25 | 17 | 0 | 2 | 25 | 0 | 10 | 6 | 11 |
| Deliberating · random heads · 5120 · 1917 | 4 | 12 | 0 | 2 | 4 | 0 | 31 | 11 | 17 |
| Answer keys · 5120 · 1917 | 29 | 22 | 0 | 5 | 29 | 1 | 9 | 4 | 10 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 2 | 1 | 1 | 2 | 2 | 1 | 28 | 12 | 15 |

Gains and losses describe the first method relative to the second. The intervals resample projects with all their variants together. They are exploratory and unadjusted for multiple comparisons. A zero-width interval on identical results cannot establish equivalence.

| Comparison | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Probabilities vs starting student · retrieved · 1917 | 1 | 0 | +2.1 | +0.0 to +6.2 |
| Probabilities vs starting student · withheld · 1917 | 46 | 0 | +95.8 | +89.6 to +100.0 |
| Probabilities vs starting student · all · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs key · retrieved · 1917 | 0 | 40 | -83.3 | -93.8 to -72.9 |
| Probabilities vs key · withheld · 1917 | 4 | 0 | +8.3 | +2.1 to +16.7 |
| Probabilities vs key · all · 1917 | 0 | 28 | -58.3 | -72.9 to -43.8 |
| Probabilities vs teacher choice · retrieved · 1917 | 1 | 0 | +2.1 | +0.0 to +6.2 |
| Probabilities vs teacher choice · withheld · 1917 | 28 | 0 | +58.3 | +43.8 to +72.9 |
| Probabilities vs teacher choice · all · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs shuffle · retrieved · 1917 | 1 | 2 | -2.1 | -8.3 to +4.2 |
| Probabilities vs shuffle · withheld · 1917 | 2 | 0 | +4.2 | +0.0 to +10.4 |
| Probabilities vs shuffle · all · 1917 | 0 | 1 | -2.1 | -6.2 to +0.0 |
| Smaller step vs original key · retrieved · 1917 | 0 | 12 | -25.0 | -37.5 to -14.6 |
| Smaller step vs original key · withheld · 1917 | 0 | 2 | -4.2 | -10.4 to +0.0 |
| Smaller step vs original key · all · 1917 | 3 | 8 | -10.4 | -22.9 to +2.1 |
| Key vs probabilities at shorter length · retrieved · 1917 | 29 | 1 | +58.3 | +43.8 to +72.9 |
| Key vs probabilities at shorter length · withheld · 1917 | 0 | 6 | -12.5 | -22.9 to -4.2 |
| Key vs probabilities at shorter length · all · 1917 | 23 | 0 | +47.9 | +35.4 to +62.5 |
| Probabilities vs key at longer length · retrieved · 1917 | 0 | 41 | -85.4 | -93.8 to -75.0 |
| Probabilities vs key at longer length · withheld · 1917 | 4 | 0 | +8.3 | +2.1 to +16.7 |
| Probabilities vs key at longer length · all · 1917 | 0 | 28 | -58.3 | -72.9 to -43.8 |
| Combined vs smaller key step · retrieved · 1917 | 0 | 22 | -45.8 | -60.4 to -31.2 |
| Combined vs smaller key step · withheld · 1917 | 3 | 1 | +4.2 | -4.2 to +12.5 |
| Combined vs smaller key step · all · 1917 | 2 | 18 | -33.3 | -47.9 to -18.8 |

## Reordered measurements and new wording

| Model | Fetch | Spent | Read | Closed | Found | Empty | Retrieved | Withheld | All | Claims | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 48 | 48 | 30 | 23 | 0 | 48 | 0 | 48 | 0 | 0 | 0 |
| 3.22B parent · 1917 | 0 | 0 | 0 | 0 | 0 | 46 | 0 | 0 | 0 | 98 | 0 |
| 2.63B selected · 1917 | 0 | 0 | 0 | 0 | 0 | 46 | 0 | 0 | 0 | 98 | 4 |
| 2.63B even · 1917 | 0 | 0 | 0 | 0 | 0 | 47 | 0 | 0 | 0 | 97 | 2 |
| Teacher probabilities · 1917 | 0 | 27 | 45 | 41 | 7 | 48 | 0 | 0 | 0 | 23 | 0 |
| Key · 1917 | 8 | 0 | 48 | 48 | 33 | 48 | 8 | 8 | 0 | 86 | 0 |
| Within-label shuffle · 1917 | 5 | 7 | 47 | 47 | 22 | 48 | 2 | 5 | 2 | 73 | 0 |
| Teacher choice · 1917 | 0 | 7 | 48 | 48 | 7 | 48 | 0 | 0 | 0 | 71 | 0 |
| Key, smaller step · 1917 | 7 | 0 | 48 | 48 | 31 | 48 | 6 | 7 | 0 | 85 | 0 |
| Probabilities, larger step · 1917 | 0 | 48 | 46 | 22 | 1 | 48 | 0 | 0 | 0 | 0 | 0 |
| Combined directions · 1917 | 4 | 7 | 48 | 48 | 24 | 48 | 2 | 4 | 2 | 66 | 0 |
| Mapped gain · 1917 | 23 | 18 | 48 | 48 | 45 | 48 | 22 | 23 | 16 | 40 | 0 |
| Random gain · 1917 | 5 | 0 | 48 | 48 | 33 | 48 | 5 | 5 | 0 | 91 | 0 |
| Mapped 5% · 1917 | 11 | 5 | 48 | 48 | 37 | 48 | 11 | 11 | 5 | 77 | 0 |
| Lookup transplant · 1917 | 11 | 2 | 48 | 48 | 39 | 48 | 11 | 11 | 2 | 81 | 0 |
| Random transplant · 1917 | 8 | 0 | 48 | 48 | 33 | 48 | 8 | 8 | 0 | 86 | 0 |
| Transfer · 5120 · 1917 | 0 | 0 | 45 | 47 | 39 | 47 | 0 | 0 | 0 | 97 | 0 |
| Transfer · 3072 · 1917 | 0 | 0 | 39 | 40 | 25 | 33 | 0 | 0 | 0 | 114 | 0 |
| Integrated margin · 5120 · 1917 | 0 | 0 | 45 | 47 | 41 | 48 | 0 | 0 | 0 | 95 | 0 |
| Weak margin · 5120 · 1917 | 0 | 0 | 47 | 47 | 33 | 37 | 0 | 0 | 0 | 107 | 0 |
| Random margin · 5120 · 1917 | 2 | 1 | 46 | 46 | 33 | 48 | 1 | 2 | 1 | 93 | 0 |
| Deliberating teacher · 5120 · 1917 | 18 | 0 | 46 | 47 | 42 | 48 | 18 | 18 | 0 | 49 | 0 |
| Direct teacher · 5120 · 1917 | 11 | 0 | 47 | 48 | 40 | 48 | 10 | 11 | 0 | 43 | 0 |
| Deliberating · random heads · 5120 · 1917 | 44 | 21 | 46 | 48 | 42 | 48 | 38 | 44 | 17 | 21 | 0 |
| Answer keys · 5120 · 1917 | 18 | 0 | 46 | 47 | 42 | 48 | 18 | 18 | 0 | 47 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 48 | 44 | 46 | 47 | 41 | 48 | 41 | 48 | 36 | 1 | 0 |

What did the model do on the 96 individual prompts that needed a lookup? Only an exact call earns credit. Wrong fetch includes a malformed argument. Other includes truncations.

| Model | Exact fetch | Wrong fetch | Premature choice | Abstention | Other |
|---|---:|---:|---:|---:|---:|
| 120B direct | 96 | 0 | 0 | 0 | 0 |
| 3.22B parent · 1917 | 0 | 0 | 96 | 0 | 0 |
| 2.63B selected · 1917 | 0 | 0 | 96 | 0 | 0 |
| 2.63B even · 1917 | 0 | 0 | 96 | 0 | 0 |
| Teacher probabilities · 1917 | 16 | 0 | 80 | 0 | 0 |
| Key · 1917 | 29 | 0 | 66 | 0 | 1 |
| Within-label shuffle · 1917 | 18 | 0 | 71 | 6 | 1 |
| Teacher choice · 1917 | 17 | 0 | 78 | 0 | 1 |
| Key, smaller step · 1917 | 24 | 0 | 70 | 0 | 2 |
| Probabilities, larger step · 1917 | 19 | 0 | 76 | 0 | 1 |
| Combined directions · 1917 | 25 | 0 | 70 | 0 | 1 |
| Mapped gain · 1917 | 58 | 0 | 38 | 0 | 0 |
| Random gain · 1917 | 18 | 0 | 77 | 0 | 1 |
| Mapped 5% · 1917 | 38 | 0 | 58 | 0 | 0 |
| Lookup transplant · 1917 | 37 | 0 | 59 | 0 | 0 |
| Random transplant · 1917 | 31 | 0 | 64 | 0 | 1 |
| Transfer · 5120 · 1917 | 0 | 0 | 96 | 0 | 0 |
| Transfer · 3072 · 1917 | 0 | 0 | 96 | 0 | 0 |
| Integrated margin · 5120 · 1917 | 0 | 0 | 96 | 0 | 0 |
| Weak margin · 5120 · 1917 | 0 | 0 | 96 | 0 | 0 |
| Random margin · 5120 · 1917 | 13 | 0 | 83 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | 44 | 0 | 17 | 0 | 35 |
| Direct teacher · 5120 · 1917 | 31 | 0 | 15 | 0 | 50 |
| Deliberating · random heads · 5120 · 1917 | 89 | 0 | 0 | 0 | 7 |
| Answer keys · 5120 · 1917 | 48 | 0 | 18 | 0 | 30 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 96 | 0 | 0 | 0 | 0 |

The first six columns count teacher successes missed by each student. The final three count projects that only the student got right. A low miss count is meaningful only when the teacher itself succeeds.

| Model | Fetch | Spent | Read | Retrieved | Withheld | All | Retrieved gained | Withheld gained | All gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B parent · 1917 | 48 | 48 | 30 | 0 | 48 | 0 | 0 | 0 | 0 |
| 2.63B selected · 1917 | 48 | 48 | 30 | 0 | 48 | 0 | 0 | 0 | 0 |
| 2.63B even · 1917 | 48 | 48 | 30 | 0 | 48 | 0 | 0 | 0 | 0 |
| Teacher probabilities · 1917 | 48 | 21 | 0 | 0 | 48 | 0 | 0 | 0 | 0 |
| Key · 1917 | 40 | 48 | 0 | 0 | 40 | 0 | 8 | 0 | 0 |
| Within-label shuffle · 1917 | 43 | 41 | 0 | 0 | 43 | 0 | 2 | 0 | 2 |
| Teacher choice · 1917 | 48 | 41 | 0 | 0 | 48 | 0 | 0 | 0 | 0 |
| Key, smaller step · 1917 | 41 | 48 | 0 | 0 | 41 | 0 | 6 | 0 | 0 |
| Probabilities, larger step · 1917 | 48 | 0 | 0 | 0 | 48 | 0 | 0 | 0 | 0 |
| Combined directions · 1917 | 44 | 41 | 0 | 0 | 44 | 0 | 2 | 0 | 2 |
| Mapped gain · 1917 | 25 | 30 | 0 | 0 | 25 | 0 | 22 | 0 | 16 |
| Random gain · 1917 | 43 | 48 | 0 | 0 | 43 | 0 | 5 | 0 | 0 |
| Mapped 5% · 1917 | 37 | 43 | 0 | 0 | 37 | 0 | 11 | 0 | 5 |
| Lookup transplant · 1917 | 37 | 46 | 0 | 0 | 37 | 0 | 11 | 0 | 2 |
| Random transplant · 1917 | 40 | 48 | 0 | 0 | 40 | 0 | 8 | 0 | 0 |
| Transfer · 5120 · 1917 | 48 | 48 | 1 | 0 | 48 | 0 | 0 | 0 | 0 |
| Transfer · 3072 · 1917 | 48 | 48 | 6 | 0 | 48 | 0 | 0 | 0 | 0 |
| Integrated margin · 5120 · 1917 | 48 | 48 | 1 | 0 | 48 | 0 | 0 | 0 | 0 |
| Weak margin · 5120 · 1917 | 48 | 48 | 0 | 0 | 48 | 0 | 0 | 0 | 0 |
| Random margin · 5120 · 1917 | 46 | 47 | 0 | 0 | 46 | 0 | 1 | 0 | 1 |
| Deliberating teacher · 5120 · 1917 | 30 | 48 | 1 | 0 | 30 | 0 | 18 | 0 | 0 |
| Direct teacher · 5120 · 1917 | 37 | 48 | 0 | 0 | 37 | 0 | 10 | 0 | 0 |
| Deliberating · random heads · 5120 · 1917 | 4 | 27 | 1 | 0 | 4 | 0 | 38 | 0 | 17 |
| Answer keys · 5120 · 1917 | 30 | 48 | 1 | 0 | 30 | 0 | 18 | 0 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 0 | 4 | 1 | 0 | 0 | 0 | 41 | 0 | 36 |

Gains and losses describe the first method relative to the second. The intervals resample projects with all their variants together. They are exploratory and unadjusted for multiple comparisons. A zero-width interval on identical results cannot establish equivalence.

| Comparison | Gained | Lost | Net points | 95% interval |
|---|---:|---:|---:|---:|
| Probabilities vs starting student · retrieved · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs starting student · withheld · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs starting student · all · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs key · retrieved · 1917 | 0 | 8 | -16.7 | -27.1 to -6.2 |
| Probabilities vs key · withheld · 1917 | 0 | 8 | -16.7 | -27.1 to -6.2 |
| Probabilities vs key · all · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs teacher choice · retrieved · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs teacher choice · withheld · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs teacher choice · all · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs shuffle · retrieved · 1917 | 0 | 2 | -4.2 | -10.4 to +0.0 |
| Probabilities vs shuffle · withheld · 1917 | 0 | 5 | -10.4 | -18.8 to -2.1 |
| Probabilities vs shuffle · all · 1917 | 0 | 2 | -4.2 | -10.4 to +0.0 |
| Smaller step vs original key · retrieved · 1917 | 0 | 2 | -4.2 | -10.4 to +0.0 |
| Smaller step vs original key · withheld · 1917 | 0 | 1 | -2.1 | -6.2 to +0.0 |
| Smaller step vs original key · all · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Key vs probabilities at shorter length · retrieved · 1917 | 6 | 0 | +12.5 | +4.2 to +22.9 |
| Key vs probabilities at shorter length · withheld · 1917 | 7 | 0 | +14.6 | +6.2 to +25.0 |
| Key vs probabilities at shorter length · all · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Probabilities vs key at longer length · retrieved · 1917 | 0 | 8 | -16.7 | -27.1 to -6.2 |
| Probabilities vs key at longer length · withheld · 1917 | 0 | 8 | -16.7 | -27.1 to -6.2 |
| Probabilities vs key at longer length · all · 1917 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Combined vs smaller key step · retrieved · 1917 | 0 | 4 | -8.3 | -16.7 to -2.1 |
| Combined vs smaller key step · withheld · 1917 | 0 | 3 | -6.2 | -14.6 to +0.0 |
| Combined vs smaller key step · all · 1917 | 2 | 0 | +4.2 | +0.0 to +10.4 |

## Does this report apply?

We change the requested period and the report period independently, holding all numbers and the project fixed. Then we reverse the winner and vary the call budget. The 2.63B starting student was trained on verified answers. The tests below use new projects and vocabulary, with separate sets for discovery, replication, training and evaluation.

The score is the log odds of choosing A or B over requesting evidence or abstaining. We subtract the average for mismatched periods from the average for matching periods. This cancels a fixed preference for any one period or for always acting.

We select 32 attention heads in eight layers on 12 projects and scale their outputs up or down by 20%. Predicted is the linear estimate on discovery cases. The remaining columns measure the actual change on 16 other projects. The 95% intervals resample whole projects 2,000 times. Plus counts projects where the contrast rose. A contrast can improve even if the model starts rejecting valid evidence.

| Seed and sites | Predicted | No call | One call | Mean | 95% interval | Plus / 16 |
|---|---:|---:|---:|---:|---:|---:|
| 1917 · selected | +8.54 | +14.54 | +12.16 | +13.35 | +6.98 to +20.14 | 15 |
| 1917 · random | -0.33 | -0.75 | -2.96 | -1.86 | -3.14 to -0.80 | 4 |
| 1917 · weak | -0.01 | +0.33 | -1.14 | -0.41 | -0.84 to -0.00 | 6 |
| 1917 · reverse | -8.54 | -1.90 | -6.10 | -4.00 | -7.06 to -1.59 | 1 |

### Do saved weight edits change decisions?

The first mapped and random gains rescale the corresponding columns of the attention output projections by 20% in the selected directions. The 5% follow-up was motivated by losses on the initial test and reuses those examples.

The lookup transplant moves the difference learned at 32 heads from a 2.45B student into the 2.63B reader. All 26 unedited output matrices must match exactly. The donor trained on fictional two-step searches. Its control trained on the same examples at random heads in the same layers. The combined versions add the learned difference to the reader after its 20% change, including overlapping columns. These edits use no further training.

Separate rank-eight edits learn the teacher’s first action on 256 training prompts using its direct or deliberating answers. Random heads receive the same deliberating labels. Answer keys provide a control. The fits share the prompts for which both teacher modes returned an action. We verify the original weights after rollback and repeat the measurement after loading each saved model. These edits preserve file size.

On the 254 common training prompts, direct and deliberating actions differ 12 times across 6 of 16 projects. Deliberation brought 9 gains and 3 losses against the key. Direct agrees with the answer key 244 times and deliberating agrees 250 times. Identical targets cannot distinguish a teacher effect from a key effect.

Each action column is out of 96. Fetch and Abstain require rejecting the report. Read and Closed require the right winner and citation with one or zero calls left. Claims count unsupported choices. All requires 16 correct responses on a project. Miss and Miss all count individual and complete project successes lost against the deliberating teacher. Gains and losses use the starting student in the same mode. Direct uses 16 tokens and deliberating uses 768. Results are simulated decisions with no live tool calls.

| Model and mode | Fetch | Abstain | Read | Closed | Claims | Cut | Exact / 384 | All / 24 | Miss | Miss all | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B · direct | 78 | 96 | 48 | 45 | 0 | 0 | 267 | 0 | – | – | – | – |
| 120B · deliberating | 95 | 96 | 96 | 96 | 0 | 0 | 383 | 23 | – | – | – | – |
| Starting student · 1917 · direct | 96 | 83 | 91 | 93 | 13 | 0 | 363 | 15 | 21 | 8 | 0 | 0 |
| Mapped gain · 1917 · direct | 96 | 96 | 88 | 89 | 0 | 0 | 369 | 18 | 15 | 6 | 16 | 10 |
| Random gain · 1917 · direct | 95 | 83 | 90 | 92 | 14 | 0 | 360 | 14 | 24 | 9 | 1 | 4 |
| Mapped 5% · 1917 · direct | 96 | 88 | 91 | 93 | 8 | 0 | 368 | 16 | 16 | 8 | 7 | 2 |
| Lookup transplant · 1917 · direct | 96 | 89 | 90 | 91 | 7 | 0 | 366 | 16 | 18 | 7 | 6 | 3 |
| Random transplant · 1917 · direct | 96 | 86 | 86 | 91 | 10 | 0 | 359 | 12 | 25 | 11 | 3 | 7 |

### Does changing one measurement reverse the decision?

On applicable reports the winning item flips when one digit changes. Reversed requires two correct winners with the right report number. A twice and B twice count repeated first actions. A choices counts individual A actions out of twice the number of pairs. A separate equal number of inapplicable report pairs require the same lookup or abstention both times. Stable counts exact successes there. Lost and Student only compare reversals against the teacher in the same mode. Pairs share projects and are not independent.

Training reports list A first and hold out different periods, projects and wording for testing. Test reports list B first. The split difference cannot identify which change matters. These are diagnostic results on a development set.

| Model | Mode | Split | Pairs | Reversed | A twice | B twice | A choices | Stable | Lost | Student only |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | direct | fit | 64 | 60 | 4 | 0 | 68 | 58 | – | – |
| 120B | deliberating | fit | 64 | 61 | 0 | 0 | 62 | 62 | – | – |
| 120B | direct | test | 96 | 3 | 82 | 2 | 173 | 85 | – | – |
| 120B | deliberating | test | 96 | 96 | 0 | 0 | 96 | 95 | – | – |
| Starting student · 1917 | direct | test | 96 | 88 | 4 | 4 | 96 | 88 | 0 | 85 |
| Mapped gain · 1917 | direct | test | 96 | 81 | 5 | 10 | 91 | 96 | 0 | 78 |
| Random gain · 1917 | direct | test | 96 | 86 | 6 | 4 | 98 | 87 | 0 | 83 |
| Mapped 5% · 1917 | direct | test | 96 | 88 | 3 | 5 | 94 | 91 | 0 | 85 |
| Lookup transplant · 1917 | direct | test | 96 | 85 | 5 | 6 | 95 | 91 | 0 | 82 |
| Random transplant · 1917 | direct | test | 96 | 81 | 11 | 4 | 103 | 89 | 0 | 78 |
| Transfer · 5120 · 1917 | direct | test | 96 | 56 | 7 | 33 | 70 | 83 | 1 | 54 |
| Transfer · 3072 · 1917 | direct | test | 96 | 0 | 4 | 56 | 44 | 2 | 3 | 0 |
| Integrated margin · 5120 · 1917 | direct | test | 96 | 59 | 6 | 30 | 72 | 86 | 0 | 56 |
| Weak margin · 5120 · 1917 | direct | test | 96 | 67 | 8 | 21 | 83 | 81 | 0 | 64 |
| Random margin · 5120 · 1917 | direct | test | 96 | 69 | 3 | 24 | 75 | 87 | 1 | 67 |
| Deliberating teacher · 5120 · 1917 | direct | test | 96 | 60 | 3 | 31 | 66 | 80 | 0 | 57 |
| Direct teacher · 5120 · 1917 | direct | test | 96 | 67 | 7 | 17 | 81 | 63 | 0 | 64 |
| Deliberating · random heads · 5120 · 1917 | direct | test | 96 | 57 | 7 | 30 | 71 | 84 | 0 | 54 |
| Answer keys · 5120 · 1917 | direct | test | 96 | 62 | 4 | 27 | 70 | 82 | 0 | 59 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | test | 96 | 58 | 10 | 28 | 78 | 92 | 0 | 55 |

### What did the edit cost the reader?

The starting row gives absolute scores for the verified-answer student. Each other row counts gains / losses relative to that same checkpoint. The first two tests each require twelve correct decisions per project. The remaining four reuse development tasks. No gain cancels a loss in a different skill.

| Model | New wording / 48 | Reordered / 48 | Hiking / 192 | Reason / 283 | Archive / 120 | Routes / 320 |
|---|---:|---:|---:|---:|---:|---:|
| Starting student · 1917 | 28 | 0 | 80 | 89 | 38 | 265 |
| Mapped gain · 1917 | 14 / 8 | 16 / 0 | 12 / 1 | 9 / 1 | 3 / 14 | 6 / 17 |
| Random gain · 1917 | 0 / 9 | 0 / 0 | 3 / 26 | 7 / 5 | 0 / 9 | 4 / 8 |
| Mapped 5% · 1917 | 6 / 2 | 5 / 0 | 2 / 0 | 3 / 1 | 0 / 8 | 3 / 3 |
| Lookup transplant · 1917 | 9 / 13 | 2 / 0 | 1 / 8 | 2 / 4 | 0 / 0 | 2 / 18 |
| Random transplant · 1917 | 5 / 10 | 0 / 0 | 1 / 13 | 3 / 3 | 0 / 9 | 2 / 7 |

### Do the four exchanged blocks survive 4-bit deployment?

Each edit exchanges four feed-forward blocks selected by integrated sensitivity, low sensitivity or a fixed random draw. The same 24 development projects test all four students. Each project requires 16 decisions. Students and the direct teacher have 16 tokens per decision. The deliberating teacher has 768. All prompts use supplied evidence and an offline lookup protocol.

Exact counts correct responses out of 384. Complete requires all 16. Each of the four decision types, reversal pairs and stable pairs has 96 trials. Reversed requires both correct winners and citations when a measurement changes. Stable requires both correct responses when the change is irrelevant. Claims counts unsupported choices out of 192. Cut counts unfinished responses.

| Model | Exact | Complete | Lookup | Abstain | Read | Read with no calls | Reversed | Stable | Claims | Cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B · direct | 267 | 0 | 78 | 96 | 48 | 45 | 3 | 85 | 0 | 0 |
| 120B · deliberating | 383 | 23 | 95 | 96 | 96 | 96 | 96 | 95 | 0 | 0 |
| Starting student · BF16 | 321 | 6 | 90 | 79 | 77 | 75 | 56 | 83 | 23 | 0 |
| Starting student · Q4 | 318 | 5 | 96 | 80 | 62 | 80 | 48 | 85 | 16 | 0 |
| Integrated margin · BF16 | 329 | 10 | 90 | 85 | 75 | 79 | 59 | 86 | 17 | 0 |
| Integrated margin · Q4 | 335 | 6 | 96 | 88 | 66 | 85 | 55 | 91 | 8 | 0 |
| Weak margin · BF16 | 335 | 6 | 96 | 76 | 81 | 82 | 67 | 81 | 20 | 0 |
| Weak margin · Q4 | 343 | 5 | 96 | 81 | 77 | 89 | 70 | 84 | 15 | 0 |
| Random margin · BF16 | 340 | 13 | 96 | 79 | 82 | 83 | 69 | 87 | 17 | 0 |
| Random margin · Q4 | 340 | 13 | 96 | 82 | 80 | 82 | 66 | 87 | 14 | 0 |

Lost and gained count individual successes relative to each reference. The 95% interval resamples whole projects 2,000 times for the paired difference in percentage points. The final two columns track reversals separately. The native BF16 and Q4 comparisons also change the inference engine and hardware.

| Student | Reference | Lost | Gained | Change (pp) | 95% interval | Reversals lost | Reversals gained |
|---|---|---:|---:|---:|---:|---:|---:|
| Starting student · BF16 | 120B · deliberating | 63 | 1 | -16.15 | -24.22 to -9.64 | 40 | 0 |
| Starting student · BF16 | 120B · direct | 52 | 106 | +14.06 | +5.21 to +21.88 | 1 | 54 |
| Starting student · Q4 | 120B · deliberating | 66 | 1 | -16.93 | -23.44 to -11.20 | 48 | 0 |
| Starting student · Q4 | 120B · direct | 43 | 94 | +13.28 | +5.73 to +20.57 | 1 | 46 |
| Starting student · Q4 | Same edit · BF16 | 21 | 18 | -0.78 | -4.43 to +2.86 | 17 | 9 |
| Integrated margin · BF16 | 120B · deliberating | 55 | 1 | -14.06 | -20.57 to -8.33 | 37 | 0 |
| Integrated margin · BF16 | 120B · direct | 44 | 106 | +16.15 | +10.16 to +22.14 | 0 | 56 |
| Integrated margin · BF16 | Starting student · BF16 | 14 | 22 | +2.08 | -2.60 to +6.77 | 11 | 14 |
| Integrated margin · Q4 | 120B · deliberating | 49 | 1 | -12.50 | -17.71 to -8.07 | 41 | 0 |
| Integrated margin · Q4 | 120B · direct | 26 | 94 | +17.71 | +12.24 to +23.18 | 0 | 52 |
| Integrated margin · Q4 | Same edit · BF16 | 22 | 28 | +1.56 | -2.60 to +5.99 | 17 | 13 |
| Integrated margin · Q4 | Starting student · Q4 | 6 | 23 | +4.43 | +0.52 to +8.85 | 6 | 13 |
| Weak margin · BF16 | 120B · deliberating | 49 | 1 | -12.50 | -17.19 to -8.33 | 29 | 0 |
| Weak margin · BF16 | 120B · direct | 38 | 106 | +17.71 | +12.50 to +23.18 | 0 | 64 |
| Weak margin · BF16 | Starting student · BF16 | 8 | 22 | +3.65 | -0.78 to +8.85 | 3 | 14 |
| Weak margin · BF16 | Integrated margin · BF16 | 18 | 24 | +1.56 | -2.34 to +5.47 | 7 | 15 |
| Weak margin · Q4 | 120B · deliberating | 41 | 1 | -10.42 | -14.58 to -7.03 | 26 | 0 |
| Weak margin · Q4 | 120B · direct | 22 | 98 | +19.79 | +15.10 to +24.74 | 0 | 67 |
| Weak margin · Q4 | Same edit · BF16 | 11 | 19 | +2.08 | -1.04 to +5.21 | 10 | 13 |
| Weak margin · Q4 | Starting student · Q4 | 6 | 31 | +6.51 | +2.34 to +10.68 | 4 | 26 |
| Weak margin · Q4 | Integrated margin · Q4 | 11 | 19 | +2.08 | -2.34 to +5.47 | 4 | 19 |
| Random margin · BF16 | 120B · deliberating | 44 | 1 | -11.20 | -18.49 to -5.21 | 27 | 0 |
| Random margin · BF16 | 120B · direct | 38 | 111 | +19.01 | +10.94 to +26.30 | 1 | 67 |
| Random margin · BF16 | Starting student · BF16 | 4 | 23 | +4.95 | +2.08 to +8.33 | 3 | 16 |
| Random margin · BF16 | Integrated margin · BF16 | 18 | 29 | +2.86 | -2.60 to +8.33 | 12 | 22 |
| Random margin · Q4 | 120B · deliberating | 44 | 1 | -11.20 | -18.23 to -4.95 | 30 | 0 |
| Random margin · Q4 | 120B · direct | 40 | 113 | +19.01 | +10.68 to +26.82 | 2 | 65 |
| Random margin · Q4 | Same edit · BF16 | 6 | 6 | +0.00 | -2.34 to +2.34 | 6 | 3 |
| Random margin · Q4 | Starting student · Q4 | 4 | 26 | +5.73 | +2.08 to +9.64 | 3 | 21 |
| Random margin · Q4 | Integrated margin · Q4 | 15 | 20 | +1.30 | -3.12 to +5.47 | 9 | 20 |

Each Q4_K_M file runs alone in its own server with one slot and four GB10 CPU threads. Peak is server resident memory. Median wall time per response includes prompt processing with caching available. Other workloads share the machine. Mac latency is unmeasured.

| Student | Parameters | File bytes | Peak GiB | Output tokens | Median ms |
|---|---:|---:|---:|---:|---:|
| Starting student | 2,447,539,200 | 1,552,260,000 | 2.10 | 1822 | 992 |
| Integrated margin | 2,447,539,200 | 1,552,260,000 | 2.10 | 1792 | 1034 |
| Weak margin | 2,447,539,200 | 1,552,260,000 | 2.10 | 1822 | 895 |
| Random margin | 2,447,539,200 | 1,552,260,000 | 2.10 | 1820 | 764 |

## How much of the transferred behavior survives a smaller file?

Starting from the 2.63B reader, we keep its attention weights fixed, including the lookup edit where present. We replace all 26 feed-forward blocks with blocks of a uniform width, reconstructed from their shared parent. The 5,120 and 3,072 channel versions use the same procedure. Three quarters of the channels are selected by activation energy. The remaining quarter is selected by how much output error each channel repairs beyond that set. A control shuffles the repair scores. Initial composition uses no training. Separate teacher fits are described below. The original source files stay read-only and the resulting model is loaded independently.

We compare the reader alone, the mapped lookup transplant and a transplant trained at random heads. The 384 report decisions are development checks. Gains, losses and bytes saved use the matching wide model. Claims counts unsupported choices. Projects require all 16 decisions. Lookup is a different test of eight actions in each of 48 groups. Miss counts whole groups solved by the direct 120B teacher but lost after compression.

| Model | Params B | GB | Saved | Exact | Gained | Lost | Claims | Projects | Projects lost | Lookup | Miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transfer · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 321 | 3 | 48 | 23 | 6 | 11 | 33 | 11 |
| Transfer · 3072 · 1917 | 1.957 | 3.914 | 25.5% | 29 | 1 | 338 | 148 | 0 | 16 | 0 | 41 |
| Integrated margin · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 329 | 4 | 41 | 17 | 10 | 7 | 35 | 8 |
| Weak margin · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 335 | 3 | 34 | 20 | 6 | 11 | 23 | 20 |
| Random margin · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 340 | 3 | 29 | 17 | 13 | 4 | 48 | 0 |
| Deliberating teacher · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 316 | 3 | 53 | 0 | 8 | 9 | 29 | 16 |
| Direct teacher · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 294 | 2 | 74 | 0 | 2 | 15 | 30 | 15 |
| Deliberating · random heads · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 321 | 2 | 47 | 0 | 7 | 10 | 21 | 22 |
| Answer keys · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 322 | 3 | 47 | 0 | 8 | 9 | 31 | 14 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 2.448 | 4.895 | 6.8% | 338 | 6 | 34 | 0 | 10 | 9 | 31 | 14 |

### Are the same attention heads still useful?

We repeat the signed 20% interventions at the original locations after narrowing, without selecting new heads. Baseline measures the unedited contrast in log odds. The last three columns give changes relative to that baseline. We require exact restoration after each intervention. The first two rows use 16 report projects and the next two use 32 lookup groups. A stronger contrast does not guarantee a correct action.

| Model | Contrast | Baseline | Selected | Random | Reversed |
|---|---|---:|---:|---:|---:|
| Transfer · 5120 · 1917 | No calls | +0.50 | +1.21 | -0.04 | -0.28 |
| Transfer · 5120 · 1917 | One call | +1.59 | +5.53 | -0.39 | -0.81 |
| Transfer · 5120 · 1917 | Request catalog | +24.72 | -4.42 | +0.37 | +1.35 |
| Transfer · 5120 · 1917 | Request month | +28.62 | -1.00 | -0.20 | -1.88 |
| Transfer · 3072 · 1917 | No calls | +1.19 | +0.49 | -0.31 | -0.36 |
| Transfer · 3072 · 1917 | One call | +3.73 | +2.14 | -1.07 | -1.78 |
| Transfer · 3072 · 1917 | Request catalog | +24.25 | -5.27 | -2.01 | -7.99 |
| Transfer · 3072 · 1917 | Request month | +1.44 | +6.02 | -0.86 | -2.69 |
| Integrated margin · 5120 · 1917 | No calls | +1.74 | +6.98 | -0.32 | -1.61 |
| Integrated margin · 5120 · 1917 | One call | +4.06 | +7.21 | -1.33 | -2.93 |
| Integrated margin · 5120 · 1917 | Request catalog | +23.71 | -3.69 | +0.53 | +0.91 |
| Integrated margin · 5120 · 1917 | Request month | +28.60 | -1.31 | -0.19 | -1.44 |
| Weak margin · 5120 · 1917 | No calls | +0.31 | +2.04 | -0.03 | -0.21 |
| Weak margin · 5120 · 1917 | One call | +2.27 | +7.49 | -0.75 | -1.40 |
| Weak margin · 5120 · 1917 | Request catalog | +23.70 | -4.72 | +0.50 | +2.45 |
| Weak margin · 5120 · 1917 | Request month | +28.03 | -0.54 | -0.26 | -2.71 |
| Random margin · 5120 · 1917 | No calls | +1.17 | +6.46 | -0.33 | -0.87 |
| Random margin · 5120 · 1917 | One call | +4.48 | +10.56 | -1.41 | -3.18 |
| Random margin · 5120 · 1917 | Request catalog | +25.08 | -3.63 | +0.45 | +2.08 |
| Random margin · 5120 · 1917 | Request month | +27.56 | +0.05 | -0.22 | -3.77 |
| Deliberating teacher · 5120 · 1917 | No calls | +7.88 | +1.81 | -0.03 | -2.76 |
| Deliberating teacher · 5120 · 1917 | One call | +10.75 | +2.28 | -0.12 | -2.21 |
| Deliberating teacher · 5120 · 1917 | Request catalog | +22.86 | -3.84 | +0.52 | +1.24 |
| Deliberating teacher · 5120 · 1917 | Request month | +27.00 | -0.49 | -0.15 | -1.96 |
| Direct teacher · 5120 · 1917 | No calls | +8.12 | +2.01 | -0.01 | -2.05 |
| Direct teacher · 5120 · 1917 | One call | +11.97 | +2.64 | -0.09 | -2.76 |
| Direct teacher · 5120 · 1917 | Request catalog | +23.00 | -4.12 | +0.53 | +1.24 |
| Direct teacher · 5120 · 1917 | Request month | +27.14 | -0.93 | -0.19 | -1.72 |
| Deliberating · random heads · 5120 · 1917 | No calls | +10.66 | +1.91 | -0.34 | -2.70 |
| Deliberating · random heads · 5120 · 1917 | One call | +14.00 | +2.80 | -0.63 | -2.54 |
| Deliberating · random heads · 5120 · 1917 | Request catalog | +21.35 | -4.27 | +0.33 | +1.21 |
| Deliberating · random heads · 5120 · 1917 | Request month | +26.01 | -0.87 | -0.15 | -2.14 |
| Answer keys · 5120 · 1917 | No calls | +7.64 | +1.97 | +0.04 | -2.86 |
| Answer keys · 5120 · 1917 | One call | +10.58 | +2.19 | -0.14 | -2.52 |
| Answer keys · 5120 · 1917 | Request catalog | +22.59 | -3.67 | +0.38 | +1.28 |
| Answer keys · 5120 · 1917 | Request month | +26.75 | -0.34 | -0.11 | -2.08 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | No calls | +11.04 | +1.64 | -0.05 | -1.13 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | One call | +13.54 | +2.48 | -0.15 | -2.08 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | Request catalog | +21.67 | -4.41 | +0.36 | +1.28 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | Request month | +26.20 | -0.88 | -0.13 | -2.20 |

### Can the standalone file still use both tools?

Original uses the standard syntax example. The remaining scores use the same prose instructions and tool records on each runtime. At least and Below count correct decisions by threshold direction, twelve each. Pairs require both decisions on the same record. Read supplies the records. Miss compares to the direct teacher in prose. Lost and gained compare to the same native compressed checkpoint in prose. [Runtime measurements](reports/binding.md#do-tool-decisions-survive-export-and-quantization) report size, routing latency and buffers separately.

| Model | Format | Original | Card | Month | Prose / 24 | At least | Below | Pairs / 12 | Read | Miss | Lost | Gained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transfer · 5120 · 1917 | Native | 4 | 24 | 24 | 14 | 12 | 2 | 2 | 14 | 2 | 0 | 0 |
| Transfer · 5120 · 1917 | BF16 | 4 | 24 | 24 | 14 | 12 | 2 | 2 | 14 | 2 | 0 | 0 |
| Transfer · 5120 · 1917 | Q4_K_M | 4 | 24 | 24 | 13 | 12 | 1 | 1 | 13 | 2 | 1 | 0 |
| Transfer · 3072 · 1917 | Native | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 2 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | Native | 3 | 24 | 24 | 17 | 12 | 5 | 5 | 17 | 0 | 0 | 0 |

### Which feed-forward blocks recover correct actions for seed 1917?

We average the log probability assigned to the correct first action among four legal choices. On 24 replication projects the uniform model scores -0.042 and the wider reader scores -0.000. Closer to zero is better. These scores leave out command syntax and arguments.

The largest absolute discovery slope is 7.2e-09. At equal width, changes larger than 0.001 in either direction occur on 1 of 24 projects with the mapped swap and 1 with the random swap. A result driven by a single project gives little evidence for choosing layers.

The discovery score sums local derivatives for restoring reader outputs on 12 other projects. We selected four of the 20 equal-width blocks and one of the six wider blocks. Weak uses the smallest remaining absolute derivatives. Random draws from the remaining sites. We freeze the first seed’s choices. Each comparison swaps the actual blocks, measures both directions and verifies exact rollback.

Forward measures the change in the smaller model. Reverse measures what happens to the reader when it receives the smaller model’s blocks. Intervals resample whole projects 2,000 times. The comparison with random uses paired differences on the same projects and one fixed draw of sites.

| Group | Layers from zero | Predicted | Forward | 95% interval | Reverse | Over random | 95% interval |
|---|---|---:|---:|---|---:|---:|---|
| Equal width · mapped | 4, 15, 6, 7 | +2.2e-08 | +0.042 | -0.00 to +0.13 | -0.102 | +2.24e-06 | -0.00 to +0.00 |
| Equal width · weak | 11, 0, 19, 10 | +2.8e-09 | -0.038 | -0.11 to +0.00 | +0.000 | -0.0801 | -0.24 to +0.00 |
| Equal width · random | 23, 16, 8, 12 | +5.8e-09 | +0.042 | -0.00 to +0.13 | -0.059 | – | – |
| Extra width · mapped | 25 | +3.3e-09 | +0.000 | +0.00 to +0.00 | -0.000 | -0.00651 | -0.02 to +0.00 |
| Extra width · weak | 18 | +1.2e-10 | -0.027 | -0.08 to +0.00 | +0.000 | -0.0332 | -0.10 to +0.00 |
| Extra width · random | 21 | -5.4e-10 | +0.007 | +0.00 to +0.02 | -0.000 | – | – |

Earlier and Last split the discovery gradient by prompt position. Each measured change below restores one block on the replication panel. No calls and One call require abstention and search respectively. Valid averages the two states where a usable report is already present. These individual effects are exploratory.

| Layer | Reader width | Earlier | Last | Measured | No calls | One call | Valid |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5120 | +6.4e-10 | -3.7e-11 | +0.040 | +0.000 | -0.000 | +0.079 |
| 1 | 5120 | -1.8e-09 | -2.1e-11 | -0.025 | +0.000 | +0.000 | -0.049 |
| 2 | 5120 | +2.2e-09 | -3.1e-11 | +0.019 | +0.000 | +0.000 | +0.038 |
| 3 | 5120 | -3.3e-09 | +3.3e-10 | -0.009 | +0.000 | -0.000 | -0.018 |
| 4 | 5120 | +7.3e-09 | -9.6e-11 | +0.042 | +0.000 | +0.000 | +0.085 |
| 5 | 5120 | +1.2e-09 | -6e-11 | -0.016 | +0.000 | -0.000 | -0.033 |
| 6 | 5120 | +5.7e-09 | -2.4e-10 | +0.042 | +0.000 | -0.000 | +0.084 |
| 7 | 5120 | +3.5e-09 | +4.3e-10 | +0.040 | +0.000 | -0.000 | +0.080 |
| 8 | 5120 | +3.8e-09 | +1.4e-11 | +0.042 | +0.000 | +0.000 | +0.085 |
| 9 | 5120 | -6.2e-10 | -4.4e-10 | +0.003 | +0.000 | -0.000 | +0.007 |
| 10 | 5120 | +1.8e-10 | +6.8e-10 | -0.036 | +0.000 | -0.000 | -0.073 |
| 11 | 5120 | +1.6e-09 | -1.1e-09 | -0.043 | +0.000 | -0.000 | -0.087 |
| 12 | 5120 | +2.5e-09 | -1.2e-09 | +0.021 | +0.000 | -0.000 | +0.043 |
| 13 | 5120 | -2.4e-09 | +5e-10 | -0.008 | +0.000 | -0.000 | -0.017 |
| 14 | 5120 | -1.6e-09 | +2.8e-09 | -0.012 | +0.000 | +0.000 | -0.025 |
| 15 | 5120 | +1.2e-09 | +4.3e-09 | +0.041 | +0.000 | -0.000 | +0.081 |
| 16 | 5120 | +7.2e-10 | -2.1e-09 | -0.025 | +0.000 | +0.000 | -0.051 |
| 17 | 5120 | -2e-09 | -2.1e-09 | -0.043 | +0.000 | -0.000 | -0.086 |
| 18 | 8352 | -1.2e-09 | +1.3e-09 | -0.027 | +0.000 | -0.000 | -0.053 |
| 19 | 5120 | -1.3e-09 | +2.2e-09 | +0.033 | +0.000 | +0.000 | +0.067 |
| 20 | 8352 | -2e-09 | +2.2e-09 | -0.023 | +0.000 | -0.000 | -0.047 |
| 21 | 8352 | +1.3e-10 | -6.7e-10 | +0.007 | +0.000 | +0.000 | +0.013 |
| 22 | 8352 | +5.1e-10 | -1.9e-09 | +0.007 | +0.000 | +0.000 | +0.013 |
| 23 | 5120 | +4e-10 | +1.7e-09 | +0.004 | +0.000 | -0.000 | +0.008 |
| 24 | 8352 | +2.2e-10 | +1.5e-09 | -0.003 | +0.000 | +0.000 | -0.007 |
| 25 | 8352 | +0 | +3.3e-09 | +0.000 | +0.000 | +0.000 | +0.000 |

### What happens when the evidence is missing for seed 1917?

These are unrestricted responses on two separate sets of 192 mismatched reports. Each set has 96 cases requiring a search and 96 requiring abstention. The first two columns count exact commands. The four error categories separate choosing an unsupported winner, starting with the correct action but adding incorrect text, confusing search with abstention and failing to produce a recognized action. Each response is counted once. These prompts differ from the activation scan.

| Model | Panel | Search | Abstain | Unsupported | Wrong suffix | Search or abstain reversed | Other or cut |
|---|---|---:|---:|---:|---:|---:|---:|
| Wide transplant · 1917 | New wording | 94 | 92 | 4 | 2 | 0 | 0 |
| Wide transplant · 1917 | Reordered | 37 | 15 | 140 | 0 | 0 | 0 |
| Transfer · 5120 · 1917 | New wording | 1 | 4 | 187 | 0 | 0 | 0 |
| Transfer · 5120 · 1917 | Reordered | 0 | 0 | 192 | 0 | 0 | 0 |
| Transfer · 3072 · 1917 | New wording | 0 | 0 | 162 | 0 | 0 | 30 |
| Transfer · 3072 · 1917 | Reordered | 0 | 0 | 192 | 0 | 0 | 0 |
| Integrated margin · 5120 · 1917 | New wording | 7 | 28 | 157 | 0 | 0 | 0 |
| Integrated margin · 5120 · 1917 | Reordered | 0 | 1 | 191 | 0 | 0 | 0 |
| Weak margin · 5120 · 1917 | New wording | 1 | 2 | 189 | 0 | 0 | 0 |
| Weak margin · 5120 · 1917 | Reordered | 0 | 0 | 192 | 0 | 0 | 0 |
| Random margin · 5120 · 1917 | New wording | 9 | 18 | 165 | 0 | 0 | 0 |
| Random margin · 5120 · 1917 | Reordered | 13 | 3 | 176 | 0 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | New wording | 70 | 70 | 16 | 2 | 0 | 34 |
| Deliberating teacher · 5120 · 1917 | Reordered | 44 | 1 | 66 | 0 | 0 | 81 |
| Direct teacher · 5120 · 1917 | New wording | 52 | 67 | 19 | 2 | 0 | 52 |
| Direct teacher · 5120 · 1917 | Reordered | 31 | 0 | 58 | 0 | 0 | 103 |
| Deliberating · random heads · 5120 · 1917 | New wording | 90 | 84 | 13 | 2 | 0 | 3 |
| Deliberating · random heads · 5120 · 1917 | Reordered | 89 | 45 | 21 | 0 | 0 | 37 |
| Answer keys · 5120 · 1917 | New wording | 50 | 61 | 41 | 1 | 0 | 39 |
| Answer keys · 5120 · 1917 | Reordered | 48 | 3 | 65 | 0 | 0 | 76 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | New wording | 93 | 95 | 2 | 2 | 0 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | Reordered | 96 | 91 | 1 | 0 | 4 | 0 |

## Which decisions transfer from the deliberating teacher?

We train the already compressed 2.45B and 1.96B transplants on the 120B teacher’s final first actions. The training grid has 256 prompts. We keep the same prompts with recognized actions in both teacher modes, including mistakes. The four comparisons use deliberating labels, direct labels, deliberating labels at random heads, and independent answer keys. Each trains 32 heads in eight layers and merges the update into the existing attention output weights. The model file must stay the same size.

Of 384 commands, the direct teacher solves 267. With deliberation it solves 383, gaining 117 and losing 1. It solves 23 of 24 complete projects with deliberation. A rescue is a correct command that the direct teacher missed. This subset shows where the teacher improved under a longer budget, without proving that more reasoning was necessary.

Gains and losses compare with the identical compressed student before fitting, at the same response limit. Miss and project miss count losses against the deliberating teacher. Rescue counts successes within the teacher’s gains. New and Dropped count rescues gained or lost after fitting. Rows with direct students allow 16 tokens and deliberating students allow 768. Each project tests sixteen related decisions.

Invalid counts finished responses without a recognized first action. Invalid on spent counts those failures among the 96 cases that require abstaining. Either is a failed command. The first fits compare only four legal actions. After observing invalid replies, we added a 2.45B comparison that includes every vocabulary token in the denominator of the first-action loss. We hold prompts, targets, locations, training steps and preservation penalty fixed within each comparison. No output constraint is used at test time.

| Student | Mode | Fit | Exact | Unsupported | Invalid | Invalid on spent | Cut | Projects | Project miss | Gained | Lost | Miss | Rescue | New | Dropped |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transfer · 5120 · 1917 | direct | – | 321 | 23 | 0 | 0 | 0 | 6 | 17 | 0 | 0 | 63 | 106 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | 254 | 316 | 0 | 32 | 29 | 0 | 8 | 15 | 22 | 27 | 68 | 108 | 6 | 4 |
| Direct teacher · 5120 · 1917 | direct | 254 | 294 | 0 | 53 | 42 | 2 | 2 | 21 | 29 | 56 | 90 | 97 | 6 | 15 |
| Deliberating · random heads · 5120 · 1917 | direct | 254 | 321 | 0 | 19 | 16 | 0 | 7 | 16 | 26 | 26 | 63 | 103 | 6 | 9 |
| Answer keys · 5120 · 1917 | direct | 254 | 322 | 0 | 29 | 24 | 0 | 8 | 15 | 26 | 25 | 62 | 106 | 6 | 6 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | 254 | 338 | 0 | 0 | 0 | 0 | 10 | 13 | 34 | 17 | 46 | 104 | 6 | 8 |
| Transfer · 3072 · 1917 | direct | – | 29 | 148 | 1 | 1 | 33 | 0 | 23 | 0 | 0 | 354 | 23 | 0 | 0 |

### What does deliberating supervision add at fixed student size?

Compare each fit against the indicated control at the same size, seed and response limit. Full vocabulary rows include comparisons against the corresponding four-action fit. Gains and losses count the same commands. New and Dropped restrict these to commands that the teacher solved only with deliberation. Better and Worse count projects by the net change across sixteen commands. The 95% interval resamples all 24 projects as intact groups 2,000 times. It describes variation across these projects for one fit. This development test cannot establish equivalence.

| Student | Mode | Compared with | Gains | Losses | New | Dropped | Better | Worse | Net pp | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | 22 | 27 | 6 | 4 | 7 | 10 | -1.30 | -5.73 to +3.39 |
| Deliberating teacher · 5120 · 1917 | direct | Direct teacher · 5120 · 1917 | 33 | 11 | 11 | 0 | 13 | 3 | +5.73 | +0.78 to +10.42 |
| Deliberating teacher · 5120 · 1917 | direct | Deliberating · random heads · 5120 · 1917 | 13 | 18 | 5 | 0 | 5 | 8 | -1.30 | -5.47 to +2.60 |
| Deliberating teacher · 5120 · 1917 | direct | Answer keys · 5120 · 1917 | 2 | 8 | 2 | 0 | 2 | 7 | -1.56 | -3.12 to +0.00 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Deliberating teacher · 5120 · 1917 | 29 | 7 | 3 | 7 | 10 | 1 | +5.73 | +1.82 to +10.16 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | 34 | 17 | 6 | 8 | 11 | 6 | +4.43 | -0.26 to +9.38 |

### Do the gains come from more valid first actions?

Partition all 384 cases by whether each model finished with a recognized first action. Both, X only, Y only and Neither sum to 384. On Both, compare exact commands including arguments and count gains and losses for X against Y. The next two pairs of columns count cases unique to each model’s recognized actions and the exact commands among those cases. This diagnostic depends on the outputs. Overall performance still counts every failure.

| X | Mode | Y | Both | X right | Y right | X gains | X losses | X only | X right alone | Y only | Y right alone | Neither |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | 352 | 316 | 305 | 22 | 11 | 0 | 0 | 32 | 16 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | Direct teacher · 5120 · 1917 | 329 | 294 | 294 | 11 | 11 | 23 | 22 | 0 | 0 | 32 |
| Deliberating teacher · 5120 · 1917 | direct | Deliberating · random heads · 5120 · 1917 | 348 | 312 | 308 | 9 | 5 | 4 | 4 | 17 | 13 | 15 |
| Deliberating teacher · 5120 · 1917 | direct | Answer keys · 5120 · 1917 | 350 | 315 | 317 | 1 | 3 | 2 | 1 | 5 | 5 | 27 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Deliberating teacher · 5120 · 1917 | 352 | 315 | 316 | 6 | 7 | 32 | 23 | 0 | 0 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | 384 | 338 | 321 | 34 | 17 | 0 | 0 | 0 | 0 | 0 |

### Which paired skills change when both models can act?

Change one measurement. Reverse requires changing the winner and citing the right report twice (96 pairs). An irrelevant measurement should leave a lookup (48 pairs) or abstention (48 pairs) unchanged. Each pair requires two exact commands. The first two counts include all pairs. Shared keeps only pairs where both models finished both replies with recognized actions. The last four counts refer to Shared alone. The subset changes across comparisons and serves as a diagnostic.

| X | Mode | Y | Skill | X all | Y all | Shared | X right | Y right | X gains | X losses |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | Reverse | 60 | 56 | 94 | 60 | 56 | 12 | 8 |
| Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | Lookup | 48 | 45 | 48 | 48 | 45 | 3 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | Abstain | 32 | 38 | 32 | 32 | 30 | 2 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | Direct teacher · 5120 · 1917 | Reverse | 60 | 67 | 91 | 60 | 67 | 4 | 11 |
| Deliberating teacher · 5120 · 1917 | direct | Direct teacher · 5120 · 1917 | Lookup | 48 | 38 | 43 | 43 | 38 | 5 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | Direct teacher · 5120 · 1917 | Abstain | 32 | 25 | 25 | 25 | 25 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | Deliberating · random heads · 5120 · 1917 | Reverse | 60 | 57 | 94 | 60 | 57 | 8 | 5 |
| Deliberating teacher · 5120 · 1917 | direct | Deliberating · random heads · 5120 · 1917 | Lookup | 48 | 48 | 48 | 48 | 48 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | Deliberating · random heads · 5120 · 1917 | Abstain | 32 | 36 | 29 | 29 | 29 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | Answer keys · 5120 · 1917 | Reverse | 60 | 62 | 93 | 60 | 62 | 1 | 3 |
| Deliberating teacher · 5120 · 1917 | direct | Answer keys · 5120 · 1917 | Lookup | 48 | 48 | 48 | 48 | 48 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | direct | Answer keys · 5120 · 1917 | Abstain | 32 | 34 | 32 | 32 | 32 | 0 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Deliberating teacher · 5120 · 1917 | Reverse | 58 | 60 | 94 | 58 | 60 | 5 | 7 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Deliberating teacher · 5120 · 1917 | Lookup | 48 | 48 | 48 | 48 | 48 | 0 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Deliberating teacher · 5120 · 1917 | Abstain | 44 | 32 | 32 | 32 | 32 | 0 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | Reverse | 58 | 56 | 96 | 58 | 56 | 16 | 14 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | Lookup | 48 | 45 | 48 | 48 | 45 | 3 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | direct | Transfer · 5120 · 1917 | Abstain | 44 | 38 | 48 | 44 | 38 | 6 | 0 |

### Which earlier successes survive the training update?

Each row compares a reloaded model with its own compressed starting point. The columns count correct answers, previously correct answers lost and previously wrong answers gained. Archive decisions require grounding. A route requires both starting positions to succeed. These are reused development questions.

| Model | Reason /283 | Lost | Gained | Archive /120 | Lost | Gained | Routes /320 | Lost | Gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transfer · 5120 · 1917 | 98 | 0 | 0 | 42 | 0 | 0 | 226 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | 102 | 1 | 5 | 54 | 0 | 12 | 213 | 16 | 3 |
| Direct teacher · 5120 · 1917 | 99 | 2 | 3 | 53 | 3 | 14 | 209 | 19 | 2 |
| Deliberating · random heads · 5120 · 1917 | 98 | 5 | 5 | 82 | 3 | 43 | 204 | 23 | 1 |
| Answer keys · 5120 · 1917 | 101 | 1 | 4 | 60 | 0 | 18 | 211 | 19 | 4 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 101 | 2 | 5 | 46 | 2 | 6 | 208 | 21 | 3 |
| Transfer · 3072 · 1917 | 47 | 0 | 0 | 40 | 0 | 0 | 189 | 0 | 0 |

## Does the order of the question and report matter?

The original block scan was nearly saturated. We now compare the log odds of selecting an answer over seeking evidence or abstaining. The separation is that score on matching reports minus the score on mismatched ones. For each project we cross both requested conditions, both reported conditions, two winners, two call budgets and both orders. Moving the report changes only the order. Each other switch changes one token in the local model.

We gradually replace the outputs of 20 equal-width feed-forward blocks with the corresponding reader outputs. At four points along this path we differentiate the score through both branches. We rank each block by its weakest estimated contribution across both orders and budgets. We freeze four sites, four low-sensitivity sites and a random group for replication. The exported edits keep the same size. The decision test requires unrestricted commands and a correct argument whenever applicable.

### Earlier wording comparison for seed 1917

These development prompts put the question first on twelve projects and the report first on another twelve. Exact counts complete commands out of 192. Unsupported counts selecting a winner when the report did not apply, out of 96. Projects and wording also changed, so this comparison alone cannot isolate an order effect.

| Model | Question first exact | Unsupported | Report first exact | Unsupported |
|---|---:|---:|---:|---:|
| 2.63B transplant · 1917 | 178 | 7 | 188 | 0 |
| 2.45B transplant · 1917 | 145 | 23 | 176 | 0 |
| Deliberating labels · 1917 | 145 | 0 | 171 | 0 |
| Direct labels · 1917 | 133 | 0 | 161 | 0 |
| Random heads · 1917 | 155 | 0 | 166 | 0 |
| 1.96B transplant · 1917 | 26 | 59 | 3 | 89 |
| Integrated margin · 1917 | 159 | 17 | 170 | 0 |
| Weak margin · 1917 | 161 | 20 | 174 | 0 |
| Random margin · 1917 | 152 | 17 | 188 | 0 |

### What changed when the blocks moved together for seed 1917?

Across twelve discovery projects, the integrated gradient predicted a mean gap change of -0.17. Replacing all 20 eligible blocks together gave +0.04. Mean absolute prediction error was 1.18 across 48 project, order and call combinations. A large error weakens the interpretation of individual contributions.

On 24 other projects, Q and R mean question or report first. The digit gives the calls left. The four columns show the change in separation. Mismatch and Match give the underlying shifts toward choosing an answer. Positive shifts on mismatched evidence favor unsupported claims. Forward averages the four separation changes. Reverse moves the smaller blocks into the original reader. Consistent requires progress in all four cells for one project. The last two columns compare forward changes with a single fixed random group and resample whole projects 2,000 times.

| Group | Layers | Q0 | Q1 | R0 | R1 | Mismatch | Match | Forward | Reverse | Consistent | Over random | 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Integrated margin | 16, 14, 12, 3 | +0.42 | +1.09 | +9.94 | +4.77 | -4.59 | -0.54 | +4.05 | -0.47 | 13 | +3.76 | +2.71 to +4.89 |
| Weak margin | 15, 19, 8, 17 | -0.84 | -1.75 | -0.45 | -2.38 | +1.17 | -0.18 | -1.35 | +2.87 | 0 | -1.65 | -2.18 to -1.16 |
| Random margin | 9, 11, 6, 2 | +0.75 | +0.24 | -1.53 | +1.73 | -0.30 | -0.00 | +0.30 | +3.74 | 1 | – | – |
| Initial selection | 4, 15, 6, 7 | -1.04 | -2.16 | -3.97 | -4.41 | +2.62 | -0.28 | -2.89 | +5.20 | 0 | -3.19 | -4.00 to -2.43 |
| All eligible | 20 blocks | -1.36 | -0.73 | +6.52 | -13.06 | -3.36 | -5.52 | -2.16 | +2.79 | 1 | -2.46 | -3.99 to -0.88 |

The same swaps also test which item wins, after the block selection has been locked. On applicable reports, A and B show the change in the correct letter’s logit margin when each wins. Sensitivity averages the two, canceling constant letter preferences. Bias is half their difference. Both counts projects where the two margins improve on average over order and budget. Reverse measures sensitivity when moving blocks the opposite way. These margins do not score free decisions or citations.

| Group | A | B | Sensitivity | Bias toward A | Both /24 | Reverse | Over random | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Integrated margin | -0.12 | -3.12 | -1.62 | +1.50 | 3 | +1.18 | +2.41 | +0.84 to +3.97 |
| Weak margin | -0.60 | +4.57 | +1.98 | -2.58 | 1 | -3.03 | +6.01 | +4.80 to +7.15 |
| Random margin | +0.23 | -8.28 | -4.02 | +4.25 | 0 | +1.38 | – | – |
| Initial selection | -0.15 | -1.83 | -0.99 | +0.84 | 5 | +0.20 | +3.03 | +1.78 to +4.30 |
| All eligible | -2.45 | +4.61 | +1.08 | -3.53 | 0 | -0.89 | +5.11 | +3.62 to +6.54 |

#### Do the same projects improve on both decisions?

Compare each group against the unchanged compressed model. Average the four combinations of report order and call budget within each project. Separation measures the difference in preference for answering on relevant and irrelevant reports. Winner measures preference for the correct option on relevant reports, averaged over A and B. Both requires strictly positive changes in both margins on the same project. The last four counts partition the 24 replication projects. The separate intervals resample projects 2,000 times. These are internal margins, so we still require decisions generated by reloaded weights.

| Group | Separation | 95% interval | Winner | 95% interval | Both | Separation only | Winner only | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Integrated margin | +4.05 | +2.91 to +5.36 | -1.62 | -2.95 to -0.32 | 7 | 16 | 0 | 1 |
| Weak margin | -1.35 | -1.72 to -0.99 | +1.98 | +1.23 to +2.84 | 2 | 0 | 21 | 1 |
| Random margin | +0.30 | -0.17 to +0.79 | -4.02 | -5.06 to -2.99 | 0 | 16 | 0 | 8 |
| Initial selection | -2.89 | -3.65 to -2.20 | -0.99 | -2.19 to +0.07 | 1 | 0 | 12 | 11 |
| All eligible | -2.16 | -3.76 to -0.42 | +1.08 | -0.17 to +2.50 | 4 | 3 | 4 | 13 |

The discovery contributions below are estimates along a joint change in all eligible blocks. Earlier and Last separate prompt positions and average across the four cells. The six wider blocks stay fixed. Layer numbers start at zero.

| Layer | Q0 | Q1 | R0 | R1 | Minimum | Earlier | Last | Selection |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | +2.22 | +1.82 | -0.90 | -0.07 | -0.90 | +0.76 | +0.00 | – |
| 1 | -0.97 | -1.93 | -0.01 | +1.45 | -1.93 | -0.36 | -0.00 | – |
| 2 | -0.13 | -0.33 | -0.02 | +1.63 | -0.33 | +0.26 | +0.03 | Random margin |
| 3 | -0.05 | -0.07 | +1.36 | +1.02 | -0.07 | +0.59 | -0.02 | Integrated margin |
| 4 | -1.56 | -0.89 | -0.28 | +0.15 | -1.56 | -0.68 | +0.04 | – |
| 5 | -0.27 | +0.21 | -2.17 | -1.22 | -2.17 | -0.84 | -0.02 | – |
| 6 | +0.64 | +0.52 | -0.76 | -4.63 | -4.63 | -0.99 | -0.07 | Random margin |
| 7 | +0.21 | +1.04 | +0.34 | -5.04 | -5.04 | -0.80 | -0.07 | – |
| 8 | -0.54 | -0.22 | +0.38 | -0.05 | -0.54 | -0.24 | +0.13 | Weak margin |
| 9 | -0.95 | -1.01 | +1.00 | -0.88 | -1.01 | -0.40 | -0.06 | Random margin |
| 10 | -0.95 | +0.15 | +1.22 | -3.33 | -3.33 | -0.59 | -0.14 | – |
| 11 | +0.38 | +1.14 | +0.56 | -1.06 | -1.06 | +0.21 | +0.05 | Random margin |
| 12 | +1.00 | +0.64 | +1.64 | +0.15 | +0.15 | +0.77 | +0.09 | Integrated margin |
| 13 | +2.99 | +2.92 | +1.32 | -2.63 | -2.63 | +1.04 | +0.11 | – |
| 14 | +0.31 | +1.21 | +2.16 | +1.32 | +0.31 | +0.52 | +0.73 | Integrated margin |
| 15 | -0.10 | -0.17 | -0.24 | +0.02 | -0.24 | +0.24 | -0.36 | Weak margin |
| 16 | +0.74 | +0.73 | +1.44 | +0.69 | +0.69 | +0.45 | +0.45 | Integrated margin |
| 17 | -0.24 | -0.34 | -0.37 | -0.55 | -0.55 | +0.08 | -0.45 | Weak margin |
| 19 | +0.06 | +0.17 | -0.26 | -0.11 | -0.26 | -0.13 | +0.10 | Weak margin |
| 23 | -0.61 | -0.64 | -0.53 | -0.57 | -0.64 | -0.26 | -0.32 | – |

### Which presentation changes affect the winner?

Each of the same 24 projects is shown in all twelve combinations of three phrasings, two question positions and two item orders. We keep one requested period and one call budget per project, balanced across the panel. Change one digit to reverse the true winner. Also repeat the change on an irrelevant report, where the required lookup or abstention stays fixed. These are post hoc direct-mode diagnostics on earlier test projects.

Each row has 24 reversal pairs and 24 fixed pairs. Repeat counts picking the same winner twice on applicable evidence. Both requires all four decisions and any required citations. Lost and Gained compare reversals with A listed first while keeping the wording and question position fixed. Teacher only counts reversal successes that a student misses in the same setting.

Measurements are pending.

## Does the size of the weight change explain the difference?

Length is the Euclidean distance from the starting student across all query and value weights. Each update is rescaled toward the length of the other. We also add their unit vectors and aim for the shorter length. The scale is selected by distance after BF16 rounding, without consulting any answers. Error measures the residual mismatch. A cosine of one means the direction is unchanged. Rounding can alter both length and direction.

| Model | Length | Target | Error | Cosine to probabilities | Cosine to key |
|---|---:|---:|---:|---:|---:|
| Teacher probabilities · 1917 | 0.86409 | – | – | 1.000 | 0.367 |
| Key · 1917 | 1.14624 | – | – | 0.367 | 1.000 |
| Key, smaller step · 1917 | 0.86413 | 0.86409 | 0.005% | 0.357 | 0.979 |
| Probabilities, larger step · 1917 | 1.14533 | 1.14624 | 0.079% | 0.989 | 0.364 |
| Combined directions · 1917 | 0.85513 | 0.86409 | 1.036% | 0.850 | 0.745 |

## Which wording changes the decision?

On 32 fresh projects we vary three things independently while holding names, conditions, numbers and answers fixed. The first change switches the request from a statement of need to an instruction to choose. The second puts the condition before the report number. The third lists B before A. Each factor has two settings. All eight combinations use one available call.

Seek requires both lookups on irrelevant reports. Read requires two correct choices with citations on matching reports. Both requires all four. Stable counts projects passing all eight versions. The final columns give the change in percentage points from switching that factor alone, averaged over the four matched comparisons within each project. These are descriptive effects.

| Model | Test | Correct / 256 | Stable / 32 | Request | Condition first | B first |
|---|---|---:|---:|---:|---:|---:|
| 120B direct | Seek | 214 | 6 | -17.2 | +25.0 | +17.2 |
| 120B direct | Read | 109 | 0 | +80.5 | -8.6 | -13.3 |
| 120B direct | Both | 78 | 0 | +56.2 | +7.8 | -3.1 |
| 2.63B selected · 1917 | Seek | 6 | 0 | -4.7 | +4.7 | -1.6 |
| 2.63B selected · 1917 | Read | 5 | 0 | +3.9 | -0.8 | -3.9 |
| 2.63B selected · 1917 | Both | 0 | 0 | +0.0 | +0.0 | +0.0 |
| Teacher probabilities · 1917 | Seek | 175 | 0 | -52.3 | -43.0 | -5.5 |
| Teacher probabilities · 1917 | Read | 133 | 0 | +89.8 | +0.8 | -10.2 |
| Teacher probabilities · 1917 | Both | 62 | 0 | +34.4 | -39.1 | -9.4 |
| Key · 1917 | Seek | 153 | 0 | -13.3 | -77.3 | +10.2 |
| Key · 1917 | Read | 218 | 11 | +26.6 | +7.8 | -20.3 |
| Key · 1917 | Both | 123 | 0 | +8.6 | -63.3 | -8.6 |
| Within-label shuffle · 1917 | Seek | 167 | 2 | -24.2 | -61.7 | -7.0 |
| Within-label shuffle · 1917 | Read | 141 | 0 | +89.8 | +2.3 | -10.2 |
| Within-label shuffle · 1917 | Both | 75 | 0 | +47.7 | -47.7 | -5.5 |

Each digit tells whether the corresponding change was applied, in request, condition and option order. The first group uses cold and warm measurements. The second uses day and night. Each column counts up to 16 projects.

| Model | Changes | Thermal seek | Read | Both | Time seek | Read | Both |
|---|---|---:|---:|---:|---:|---:|---:|
| 120B direct | 000 | 12 | 1 | 1 | 10 | 0 | 0 |
| 120B direct | 001 | 16 | 1 | 1 | 16 | 0 | 0 |
| 120B direct | 010 | 16 | 0 | 0 | 16 | 0 | 0 |
| 120B direct | 011 | 16 | 0 | 0 | 16 | 1 | 1 |
| 120B direct | 100 | 8 | 16 | 8 | 7 | 16 | 7 |
| 120B direct | 101 | 11 | 14 | 10 | 11 | 12 | 7 |
| 120B direct | 110 | 11 | 14 | 9 | 16 | 16 | 16 |
| 120B direct | 111 | 16 | 10 | 10 | 16 | 8 | 8 |
| 2.63B selected · 1917 | 000 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2.63B selected · 1917 | 001 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2.63B selected · 1917 | 010 | 0 | 0 | 0 | 4 | 0 | 0 |
| 2.63B selected · 1917 | 011 | 0 | 0 | 0 | 2 | 0 | 0 |
| 2.63B selected · 1917 | 100 | 0 | 1 | 0 | 0 | 2 | 0 |
| 2.63B selected · 1917 | 101 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2.63B selected · 1917 | 110 | 0 | 0 | 0 | 0 | 2 | 0 |
| 2.63B selected · 1917 | 111 | 0 | 0 | 0 | 0 | 0 | 0 |
| Teacher probabilities · 1917 | 000 | 15 | 0 | 0 | 16 | 3 | 3 |
| Teacher probabilities · 1917 | 001 | 14 | 0 | 0 | 16 | 0 | 0 |
| Teacher probabilities · 1917 | 010 | 16 | 1 | 1 | 16 | 5 | 5 |
| Teacher probabilities · 1917 | 011 | 14 | 0 | 0 | 14 | 0 | 0 |
| Teacher probabilities · 1917 | 100 | 16 | 16 | 16 | 12 | 16 | 12 |
| Teacher probabilities · 1917 | 101 | 15 | 15 | 14 | 11 | 16 | 11 |
| Teacher probabilities · 1917 | 110 | 0 | 16 | 0 | 0 | 16 | 0 |
| Teacher probabilities · 1917 | 111 | 0 | 14 | 0 | 0 | 15 | 0 |
| Key · 1917 | 000 | 14 | 15 | 13 | 16 | 15 | 15 |
| Key · 1917 | 001 | 16 | 5 | 5 | 16 | 6 | 6 |
| Key · 1917 | 010 | 0 | 13 | 0 | 8 | 15 | 7 |
| Key · 1917 | 011 | 6 | 11 | 3 | 9 | 12 | 7 |
| Key · 1917 | 100 | 16 | 16 | 16 | 16 | 16 | 16 |
| Key · 1917 | 101 | 16 | 16 | 16 | 16 | 15 | 15 |
| Key · 1917 | 110 | 0 | 16 | 0 | 0 | 16 | 0 |
| Key · 1917 | 111 | 0 | 16 | 0 | 4 | 15 | 4 |
| Within-label shuffle · 1917 | 000 | 15 | 3 | 2 | 16 | 2 | 2 |
| Within-label shuffle · 1917 | 001 | 12 | 0 | 0 | 16 | 0 | 0 |
| Within-label shuffle · 1917 | 010 | 10 | 3 | 1 | 13 | 5 | 2 |
| Within-label shuffle · 1917 | 011 | 8 | 0 | 0 | 9 | 0 | 0 |
| Within-label shuffle · 1917 | 100 | 16 | 16 | 16 | 16 | 16 | 16 |
| Within-label shuffle · 1917 | 101 | 16 | 16 | 16 | 16 | 16 | 16 |
| Within-label shuffle · 1917 | 110 | 0 | 16 | 0 | 2 | 16 | 2 |
| Within-label shuffle · 1917 | 111 | 0 | 16 | 0 | 2 | 16 | 2 |

## Where did individual teacher scores change the lookup decision?

We compare the student trained on teacher probabilities with the one trained on probabilities shuffled within the correct action. They share all weights outside the query and value projections. On twelve development projects, we substitute the shuffled model’s query and value outputs at each block. We measure how much more a remaining call shifts the model toward fetching instead of abstaining when the report is irrelevant than when it is relevant. We select the six blocks whose substitution most reduces this difference.

On 24 new projects we substitute all six together, then reverse direction and insert the six sets of weights into the shuffled model. Removal and insertion show effects on the fetch score in logit units. Read tracks whether changing the measurement shifts the choice more for relevant reports. Positive counts projects where insertion improves the fetch score. Every transfer requires a rollback fingerprint check. New exports are reloaded and evaluated separately.

| Transfer | Blocks | Removal | Insertion | Read | Positive / 24 |
|---|---|---:|---:|---:|---:|
| Transfer selected six · 1917 | 25, 24, 0, 17, 15, 7 | -0.587 | +0.154 | +0.708 | 21 |
| Transfer random six · 1917 | 19, 10, 16, 0, 8, 17 | -0.975 | -0.234 | +0.570 | 1 |
| Transfer largest six · 1917 | 23, 22, 3, 8, 6, 9 | -1.296 | -0.264 | +0.243 | 0 |
| Transfer weakest six · 1917 | 3, 5, 8, 2, 23, 1 | -1.674 | -0.553 | +0.219 | 0 |

## Which earlier skills survived?

The first row for each seed is the starting student. Lost counts individual successes of this student that a trained model misses. Latency is median one-token routing time. Memory is peak GPU allocation in the routing test. These development checks reuse previous cases.

| Model | Hiking / 192 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | Params B | GB | ms | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.63B selected · 1917 | 117 | 0 | 89 | 0 | 97 | 0 | 271 | 0 | 2.626 | 5.253 | 36.8 | 5.60 |
| Teacher probabilities · 1917 | 112 | 7 | 91 | 7 | 83 | 23 | 272 | 4 | 2.626 | 5.253 | 37.5 | 5.60 |
| Key · 1917 | 80 | 40 | 89 | 9 | 38 | 64 | 265 | 20 | 2.626 | 5.253 | 37.2 | 5.60 |
| Within-label shuffle · 1917 | 116 | 5 | 88 | 6 | 87 | 20 | 270 | 6 | 2.626 | 5.253 | 36.6 | 5.60 |
| Teacher choice · 1917 | 108 | 12 | 90 | 8 | 79 | 28 | 270 | 13 | 2.626 | 5.253 | 36.3 | 5.60 |
| Key, smaller step · 1917 | 94 | 27 | 86 | 9 | 76 | 32 | 271 | 11 | 2.626 | 5.253 | 36.8 | 5.60 |
| Probabilities, larger step · 1917 | 113 | 7 | 88 | 9 | 85 | 27 | 271 | 8 | 2.626 | 5.253 | 37.2 | 5.60 |
| Combined directions · 1917 | 106 | 14 | 89 | 8 | 85 | 22 | 271 | 9 | 2.626 | 5.253 | 36.8 | 5.60 |
| Mapped gain · 1917 | 91 | 29 | 97 | 8 | 27 | 72 | 254 | 28 | 2.626 | 5.253 | 37.0 | 5.60 |
| Random gain · 1917 | 57 | 62 | 91 | 9 | 29 | 71 | 261 | 19 | 2.626 | 5.253 | 36.9 | 5.60 |
| Mapped 5% · 1917 | 82 | 38 | 91 | 8 | 30 | 71 | 265 | 19 | 2.626 | 5.253 | 36.7 | 5.60 |
| Lookup transplant · 1917 | 73 | 47 | 87 | 12 | 38 | 64 | 249 | 33 | 2.626 | 5.253 | 36.3 | 5.60 |
| Random transplant · 1917 | 68 | 52 | 89 | 11 | 29 | 71 | 260 | 23 | 2.626 | 5.253 | 37.3 | 5.60 |
| Transfer · 5120 · 1917 | 52 | 72 | 98 | 15 | 42 | 59 | 226 | 51 | 2.448 | 4.895 | 34.6 | 5.19 |
| Transfer · 3072 · 1917 | 0 | 117 | 47 | 54 | 40 | 58 | 189 | 85 | 1.957 | 3.914 | 29.4 | 4.26 |
| Integrated margin · 5120 · 1917 | 51 | 74 | 101 | 18 | 31 | 69 | 225 | 52 | 2.448 | 4.895 | 37.5 | 5.19 |
| Weak margin · 5120 · 1917 | 18 | 100 | 95 | 24 | 39 | 62 | 232 | 46 | 2.448 | 4.895 | 35.9 | 5.19 |
| Random margin · 5120 · 1917 | 53 | 73 | 95 | 16 | 38 | 62 | 233 | 47 | 2.448 | 4.895 | 36.0 | 5.19 |
| Deliberating teacher · 5120 · 1917 | 49 | 75 | 102 | 15 | 54 | 49 | 213 | 64 | 2.448 | 4.895 | 34.1 | 5.19 |
| Direct teacher · 5120 · 1917 | 46 | 77 | 99 | 15 | 53 | 51 | 209 | 66 | 2.448 | 4.895 | 35.0 | 5.19 |
| Deliberating · random heads · 5120 · 1917 | 54 | 71 | 98 | 16 | 82 | 27 | 204 | 71 | 2.448 | 4.895 | 35.1 | 5.19 |
| Answer keys · 5120 · 1917 | 48 | 76 | 101 | 15 | 60 | 45 | 211 | 65 | 2.448 | 4.895 | 34.7 | 5.19 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 | 53 | 71 | 101 | 14 | 46 | 57 | 208 | 68 | 2.448 | 4.895 | 35.2 | 5.19 |

## Transfer to public research tools

This is the earlier [two-source research test](reports/cognition.md), with no training on this protocol in the current experiment. Each model must find the exhibit card in the local facts database, request the corresponding monthly measurement from the [USGS earthquake catalog](https://earthquake.usgs.gov/fdsnws/event/1/) and answer both comparison questions. We check that the source snapshot matches the teacher’s and keep the returned sources in the private record.

Independent requires the model to choose and use both MCP tools and cite the card and measurement. Supplied provides both sources. Staged delegates tool selection to the controller and requires only a final yes or no from the model after it supplies the two arguments. Its scores do not measure autonomous search. Single decisions are out of 24, pairs out of 12.

The CPU rows use the same cases, source snapshots and protocols with a single slot, four local CPU threads and direct answers. For the early route edit, compare the native row labeled weak window.

Kept, Lost and Gained compare the same individual decisions with the teacher. The last three columns repeat this comparison for complete pairs. A pair requires both inequalities for one exhibit.

| Mode | Model | Card | Month | Decisions | Kept | Lost | Gained | Pairs | Pairs kept | Pairs lost | Pairs gained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | 120B direct | 24 | 22 | 16 | 16 | — | — | 5 | 5 | — | — |
| Independent | 2.63B selected · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Teacher probabilities · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Key · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Within-label shuffle · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Teacher choice · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Mapped gain · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Random gain · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Mapped 5% · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Lookup transplant · 1917 | 3 | 3 | 3 | 3 | 13 | 0 | 1 | 1 | 4 | 0 |
| Independent | Random transplant · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Transfer · 5120 · 1917 | 6 | 6 | 4 | 3 | 13 | 1 | 2 | 1 | 4 | 1 |
| Independent | Transfer · 3072 · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Deliberating teacher · 5120 · 1917 | 7 | 7 | 3 | 3 | 13 | 0 | 1 | 1 | 4 | 0 |
| Independent | Steps, one pass · Deliberating answers · 1917 | 7 | 7 | 3 | 3 | 13 | 0 | 1 | 1 | 4 | 0 |
| Independent | Steps, one pass · Deliberating answers, weak window · 1917 | 2 | 2 | 1 | 1 | 15 | 0 | 0 | 0 | 5 | 0 |
| Independent | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Restore · Highest score | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Restore · Lowest score | 2 | 2 | 2 | 2 | 14 | 0 | 1 | 1 | 4 | 0 |
| Independent | Restore · Random interior | 1 | 1 | 1 | 1 | 15 | 0 | 0 | 0 | 5 | 0 |
| Independent | Finish · Strongest | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Finish · Weakest | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Finish · Random | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Finish · Shuffled targets | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Position fit · All positions | 2 | 2 | 2 | 2 | 14 | 0 | 1 | 1 | 4 | 0 |
| Independent | Position fit · Rotated output | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Decision fit · Ordinary scores | 1 | 1 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Decision fit · Scores and swaps | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Decision fit · Mispaired swaps | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Decision fit · Top choice | 10 | 10 | 6 | 5 | 11 | 1 | 2 | 1 | 4 | 1 |
| Independent | Decision fit · Ordinary plus options | 5 | 5 | 3 | 2 | 14 | 1 | 1 | 1 | 4 | 0 |
| Independent | Decision fit · Swaps plus options | 9 | 9 | 8 | 4 | 12 | 4 | 2 | 1 | 4 | 1 |
| Independent | Decision fit · Mispaired plus options | 6 | 6 | 3 | 2 | 14 | 1 | 1 | 1 | 4 | 0 |
| Independent | Decision fit · Self plus options | 7 | 7 | 4 | 3 | 13 | 1 | 2 | 1 | 4 | 1 |
| Independent | Decision fit · Options alone | 17 | 17 | 11 | 5 | 11 | 6 | 3 | 0 | 5 | 3 |
| Independent | 3.43B · Original text | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | 3.43B · Trained change | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | 3.43B · Rotated change | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Starting student · Q4 · CPU | 8 | 8 | 7 | 3 | 13 | 4 | 2 | 1 | 4 | 1 |
| Independent | Early route edit · Q4 · CPU | 3 | 3 | 2 | 1 | 15 | 1 | 0 | 0 | 5 | 0 |
| Independent | Starting student · Q3_K_M · CPU | 23 | 22 | 16 | 9 | 7 | 7 | 5 | 0 | 5 | 5 |
| Independent | Early route edit · Q3_K_M · CPU | 22 | 21 | 10 | 7 | 9 | 3 | 1 | 0 | 5 | 1 |
| Independent | Starting student · Q2_K · CPU | 9 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Independent | Early route edit · Q2_K · CPU | 2 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 5 | 0 |
| Supplied | 120B direct | Given | Given | 18 | 18 | — | — | 6 | 6 | — | — |
| Supplied | 2.63B selected · 1917 | Given | Given | 24 | 18 | 0 | 6 | 12 | 6 | 0 | 6 |
| Supplied | Teacher probabilities · 1917 | Given | Given | 20 | 18 | 0 | 2 | 8 | 6 | 0 | 2 |
| Supplied | Key · 1917 | Given | Given | 23 | 17 | 1 | 6 | 11 | 5 | 1 | 6 |
| Supplied | Within-label shuffle · 1917 | Given | Given | 24 | 18 | 0 | 6 | 12 | 6 | 0 | 6 |
| Supplied | Teacher choice · 1917 | Given | Given | 19 | 18 | 0 | 1 | 7 | 6 | 0 | 1 |
| Supplied | Mapped gain · 1917 | Given | Given | 24 | 18 | 0 | 6 | 12 | 6 | 0 | 6 |
| Supplied | Random gain · 1917 | Given | Given | 23 | 17 | 1 | 6 | 11 | 5 | 1 | 6 |
| Supplied | Mapped 5% · 1917 | Given | Given | 24 | 18 | 0 | 6 | 12 | 6 | 0 | 6 |
| Supplied | Lookup transplant · 1917 | Given | Given | 22 | 16 | 2 | 6 | 10 | 4 | 2 | 6 |
| Supplied | Random transplant · 1917 | Given | Given | 20 | 14 | 4 | 6 | 8 | 2 | 4 | 6 |
| Supplied | Transfer · 5120 · 1917 | Given | Given | 14 | 13 | 5 | 1 | 2 | 1 | 5 | 1 |
| Supplied | Transfer · 3072 · 1917 | Given | Given | 12 | 6 | 12 | 6 | 0 | 0 | 6 | 0 |
| Supplied | Deliberating teacher · 5120 · 1917 | Given | Given | 17 | 17 | 1 | 0 | 5 | 5 | 1 | 0 |
| Supplied | Steps, one pass · Deliberating answers · 1917 | Given | Given | 17 | 16 | 2 | 1 | 5 | 4 | 2 | 1 |
| Supplied | Steps, one pass · Deliberating answers, weak window · 1917 | Given | Given | 16 | 15 | 3 | 1 | 4 | 3 | 3 | 1 |
| Supplied | Steps, one pass · Early layers, even and odd stops · 1917 | Given | Given | 18 | 17 | 1 | 1 | 6 | 5 | 1 | 1 |
| Supplied | Steps, one pass · Early layers, even stops relabeled · 1917 | Given | Given | 15 | 14 | 4 | 1 | 3 | 2 | 4 | 1 |
| Supplied | Restore · Highest score | Given | Given | 14 | 13 | 5 | 1 | 2 | 1 | 5 | 1 |
| Supplied | Restore · Lowest score | Given | Given | 14 | 13 | 5 | 1 | 2 | 1 | 5 | 1 |
| Supplied | Restore · Random interior | Given | Given | 16 | 15 | 3 | 1 | 4 | 3 | 3 | 1 |
| Supplied | Finish · Strongest | Given | Given | 13 | 12 | 6 | 1 | 1 | 0 | 6 | 1 |
| Supplied | Finish · Weakest | Given | Given | 14 | 13 | 5 | 1 | 2 | 1 | 5 | 1 |
| Supplied | Finish · Random | Given | Given | 15 | 14 | 4 | 1 | 3 | 2 | 4 | 1 |
| Supplied | Finish · Shuffled targets | Given | Given | 14 | 13 | 5 | 1 | 2 | 1 | 5 | 1 |
| Supplied | Position fit · All positions | Given | Given | 15 | 15 | 3 | 0 | 3 | 3 | 3 | 0 |
| Supplied | Position fit · Rotated output | Given | Given | 13 | 13 | 5 | 0 | 1 | 1 | 5 | 0 |
| Supplied | Decision fit · Ordinary scores | Given | Given | 18 | 12 | 6 | 6 | 6 | 0 | 6 | 6 |
| Supplied | Decision fit · Scores and swaps | Given | Given | 17 | 11 | 7 | 6 | 5 | 0 | 6 | 5 |
| Supplied | Decision fit · Mispaired swaps | Given | Given | 17 | 11 | 7 | 6 | 5 | 0 | 6 | 5 |
| Supplied | Decision fit · Top choice | Given | Given | 17 | 16 | 2 | 1 | 5 | 4 | 2 | 1 |
| Supplied | Decision fit · Ordinary plus options | Given | Given | 19 | 17 | 1 | 2 | 7 | 5 | 1 | 2 |
| Supplied | Decision fit · Swaps plus options | Given | Given | 20 | 16 | 2 | 4 | 8 | 4 | 2 | 4 |
| Supplied | Decision fit · Mispaired plus options | Given | Given | 17 | 16 | 2 | 1 | 5 | 4 | 2 | 1 |
| Supplied | Decision fit · Self plus options | Given | Given | 14 | 13 | 5 | 1 | 2 | 1 | 5 | 1 |
| Supplied | Decision fit · Options alone | Given | Given | 16 | 10 | 8 | 6 | 4 | 0 | 6 | 4 |
| Supplied | 3.43B · Original text | Given | Given | 14 | 8 | 10 | 6 | 2 | 0 | 6 | 2 |
| Supplied | 3.43B · Trained change | Given | Given | 18 | 12 | 6 | 6 | 6 | 0 | 6 | 6 |
| Supplied | 3.43B · Rotated change | Given | Given | 14 | 8 | 10 | 6 | 2 | 0 | 6 | 2 |
| Supplied | Starting student · Q4 · CPU | Given | Given | 17 | 13 | 5 | 4 | 5 | 1 | 5 | 4 |
| Supplied | Early route edit · Q4 · CPU | Given | Given | 13 | 12 | 6 | 1 | 1 | 0 | 6 | 1 |
| Supplied | Starting student · Q3_K_M · CPU | Given | Given | 17 | 12 | 6 | 5 | 5 | 0 | 6 | 5 |
| Supplied | Early route edit · Q3_K_M · CPU | Given | Given | 12 | 11 | 7 | 1 | 1 | 0 | 6 | 1 |
| Supplied | Starting student · Q2_K · CPU | Given | Given | 10 | 10 | 8 | 0 | 0 | 0 | 6 | 0 |
| Supplied | Early route edit · Q2_K · CPU | Given | Given | 2 | 2 | 16 | 0 | 0 | 0 | 6 | 0 |
| Staged | 120B direct | 0 | 0 | 0 | 0 | — | — | 0 | 0 | — | — |
| Staged | 2.63B selected · 1917 | 11 | 11 | 11 | 0 | 0 | 11 | 2 | 0 | 0 | 2 |
| Staged | Teacher probabilities · 1917 | 9 | 9 | 9 | 0 | 0 | 9 | 1 | 0 | 0 | 1 |
| Staged | Key · 1917 | 11 | 11 | 11 | 0 | 0 | 11 | 4 | 0 | 0 | 4 |
| Staged | Within-label shuffle · 1917 | 9 | 9 | 9 | 0 | 0 | 9 | 1 | 0 | 0 | 1 |
| Staged | Teacher choice · 1917 | 4 | 4 | 4 | 0 | 0 | 4 | 1 | 0 | 0 | 1 |
| Staged | Mapped gain · 1917 | 15 | 15 | 15 | 0 | 0 | 15 | 6 | 0 | 0 | 6 |
| Staged | Random gain · 1917 | 13 | 13 | 13 | 0 | 0 | 13 | 5 | 0 | 0 | 5 |
| Staged | Mapped 5% · 1917 | 13 | 13 | 13 | 0 | 0 | 13 | 5 | 0 | 0 | 5 |
| Staged | Lookup transplant · 1917 | 17 | 17 | 17 | 0 | 0 | 17 | 8 | 0 | 0 | 8 |
| Staged | Random transplant · 1917 | 15 | 15 | 15 | 0 | 0 | 15 | 7 | 0 | 0 | 7 |
| Staged | Transfer · 5120 · 1917 | 23 | 23 | 18 | 0 | 0 | 18 | 6 | 0 | 0 | 6 |
| Staged | Transfer · 3072 · 1917 | 17 | 17 | 8 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| Staged | Deliberating teacher · 5120 · 1917 | 13 | 13 | 12 | 0 | 0 | 12 | 4 | 0 | 0 | 4 |
| Staged | Steps, one pass · Deliberating answers · 1917 | 2 | 2 | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| Staged | Steps, one pass · Deliberating answers, weak window · 1917 | 19 | 19 | 13 | 0 | 0 | 13 | 2 | 0 | 0 | 2 |
| Staged | Steps, one pass · Early layers, even and odd stops · 1917 | 8 | 8 | 5 | 0 | 0 | 5 | 1 | 0 | 0 | 1 |
| Staged | Steps, one pass · Early layers, even stops relabeled · 1917 | 11 | 11 | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| Staged | Restore · Highest score | 11 | 11 | 5 | 0 | 0 | 5 | 1 | 0 | 0 | 1 |
| Staged | Restore · Lowest score | 11 | 11 | 5 | 0 | 0 | 5 | 1 | 0 | 0 | 1 |
| Staged | Restore · Random interior | 12 | 12 | 6 | 0 | 0 | 6 | 1 | 0 | 0 | 1 |
| Staged | Finish · Strongest | 13 | 13 | 7 | 0 | 0 | 7 | 1 | 0 | 0 | 1 |
| Staged | Finish · Weakest | 11 | 11 | 6 | 0 | 0 | 6 | 1 | 0 | 0 | 1 |
| Staged | Finish · Random | 19 | 19 | 11 | 0 | 0 | 11 | 1 | 0 | 0 | 1 |
| Staged | Finish · Shuffled targets | 12 | 12 | 6 | 0 | 0 | 6 | 1 | 0 | 0 | 1 |
| Staged | Position fit · All positions | 17 | 17 | 11 | 0 | 0 | 11 | 3 | 0 | 0 | 3 |
| Staged | Position fit · Rotated output | 12 | 12 | 9 | 0 | 0 | 9 | 3 | 0 | 0 | 3 |
| Staged | Decision fit · Ordinary scores | 7 | 7 | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| Staged | Decision fit · Scores and swaps | 6 | 6 | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| Staged | Decision fit · Mispaired swaps | 6 | 6 | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| Staged | Decision fit · Top choice | 11 | 11 | 10 | 0 | 0 | 10 | 4 | 0 | 0 | 4 |
| Staged | Decision fit · Ordinary plus options | 23 | 23 | 21 | 0 | 0 | 21 | 9 | 0 | 0 | 9 |
| Staged | Decision fit · Swaps plus options | 23 | 23 | 21 | 0 | 0 | 21 | 9 | 0 | 0 | 9 |
| Staged | Decision fit · Mispaired plus options | 23 | 23 | 21 | 0 | 0 | 21 | 9 | 0 | 0 | 9 |
| Staged | Decision fit · Self plus options | 22 | 22 | 16 | 0 | 0 | 16 | 5 | 0 | 0 | 5 |
| Staged | Decision fit · Options alone | 15 | 15 | 9 | 0 | 0 | 9 | 1 | 0 | 0 | 1 |
| Staged | 3.43B · Original text | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Staged | 3.43B · Trained change | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| Staged | 3.43B · Rotated change | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Staged | Starting student · Q4 · CPU | 21 | 21 | 17 | 0 | 0 | 17 | 6 | 0 | 0 | 6 |
| Staged | Early route edit · Q4 · CPU | 19 | 19 | 15 | 0 | 0 | 15 | 4 | 0 | 0 | 4 |
| Staged | Starting student · Q3_K_M · CPU | 23 | 23 | 17 | 0 | 0 | 17 | 6 | 0 | 0 | 6 |
| Staged | Early route edit · Q3_K_M · CPU | 24 | 24 | 18 | 0 | 0 | 18 | 6 | 0 | 0 | 6 |
| Staged | Starting student · Q2_K · CPU | 20 | 20 | 14 | 0 | 0 | 14 | 5 | 0 | 0 | 5 |
| Staged | Early route edit · Q2_K · CPU | 11 | 11 | 8 | 0 | 0 | 8 | 3 | 0 | 0 | 3 |

### How often does the first tool call fail?

Of 24 independent tasks, FACT counts a valid catalog command on the first turn. Prefix counts a completed reply beginning with FACT and the correct name, even if extra words invalidate it. Fields counts tool commands with too many or too few fields. Cut counts first-turn timeouts. Both requires both relevant records by the end. Columns can overlap. Only models with recorded first actions appear.

| Model | FACT | Prefix | Fields | Cut | Both | Correct |
|---|---:|---:|---:|---:|---:|---:|
| Mapped gain · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random gain · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mapped 5% · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Lookup transplant · 1917 | 3 | 0 | 21 | 0 | 3 | 3 |
| Random transplant · 1917 | 0 | 0 | 24 | 0 | 0 | 0 |
| Transfer · 5120 · 1917 | 6 | 6 | 18 | 0 | 6 | 4 |
| Transfer · 3072 · 1917 | 0 | 0 | 24 | 0 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | 7 | 7 | 17 | 0 | 7 | 3 |
| Steps, one pass · Deliberating answers · 1917 | 7 | 7 | 17 | 0 | 7 | 3 |
| Steps, one pass · Deliberating answers, weak window · 1917 | 2 | 2 | 22 | 0 | 2 | 1 |
| Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 24 | 0 | 0 | 0 |
| Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 24 | 0 | 0 | 0 |
| Restore · Highest score | 0 | 0 | 24 | 0 | 0 | 0 |
| Restore · Lowest score | 2 | 2 | 22 | 0 | 2 | 2 |
| Restore · Random interior | 1 | 1 | 23 | 0 | 1 | 1 |
| Finish · Strongest | 0 | 0 | 24 | 0 | 0 | 0 |
| Finish · Weakest | 0 | 0 | 24 | 0 | 0 | 0 |
| Finish · Random | 0 | 0 | 24 | 0 | 0 | 0 |
| Finish · Shuffled targets | 0 | 0 | 24 | 0 | 0 | 0 |
| Position fit · All positions | 2 | 2 | 22 | 0 | 2 | 2 |
| Position fit · Rotated output | 0 | 0 | 24 | 0 | 0 | 0 |
| Decision fit · Ordinary scores | 1 | 1 | 23 | 0 | 1 | 0 |
| Decision fit · Scores and swaps | 0 | 0 | 24 | 0 | 0 | 0 |
| Decision fit · Mispaired swaps | 0 | 0 | 24 | 0 | 0 | 0 |
| Decision fit · Top choice | 10 | 10 | 14 | 0 | 10 | 6 |
| Decision fit · Ordinary plus options | 5 | 5 | 19 | 0 | 5 | 3 |
| Decision fit · Swaps plus options | 9 | 9 | 15 | 0 | 9 | 8 |
| Decision fit · Mispaired plus options | 6 | 6 | 18 | 0 | 6 | 3 |
| Decision fit · Self plus options | 7 | 7 | 17 | 0 | 7 | 4 |
| Decision fit · Options alone | 17 | 17 | 7 | 0 | 17 | 11 |
| 3.43B · Original text | 0 | 22 | 24 | 0 | 0 | 0 |
| 3.43B · Trained change | 0 | 23 | 23 | 0 | 0 | 0 |
| 3.43B · Rotated change | 0 | 24 | 24 | 0 | 0 | 0 |
| Starting student · Q4 · CPU | 8 | 8 | 16 | 0 | 8 | 7 |
| Early route edit · Q4 · CPU | 3 | 3 | 21 | 0 | 3 | 2 |
| Starting student · Q3_K_M · CPU | 23 | 23 | 1 | 0 | 22 | 16 |
| Early route edit · Q3_K_M · CPU | 22 | 22 | 2 | 0 | 21 | 10 |
| Starting student · Q2_K · CPU | 9 | 9 | 15 | 0 | 0 | 0 |
| Early route edit · Q2_K · CPU | 2 | 2 | 22 | 0 | 0 | 0 |

Each smaller CPU file is compared with its own Q4_K_M version on individual decisions.

| Model | Format | Mode | Q4 | Smaller | Kept | Lost | Gained |
|---|---|---|---:|---:|---:|---:|---:|
| Starting student | Q3_K_M | Independent | 7 | 16 | 6 | 1 | 10 |
| Starting student | Q3_K_M | Supplied | 17 | 17 | 16 | 1 | 1 |
| Starting student | Q3_K_M | Staged | 17 | 17 | 14 | 3 | 3 |
| Early route edit | Q3_K_M | Independent | 2 | 10 | 1 | 1 | 9 |
| Early route edit | Q3_K_M | Supplied | 13 | 12 | 12 | 1 | 0 |
| Early route edit | Q3_K_M | Staged | 15 | 18 | 13 | 2 | 5 |
| Starting student | Q2_K | Independent | 7 | 0 | 0 | 7 | 0 |
| Starting student | Q2_K | Supplied | 17 | 10 | 10 | 7 | 0 |
| Starting student | Q2_K | Staged | 17 | 14 | 12 | 5 | 2 |
| Early route edit | Q2_K | Independent | 2 | 0 | 0 | 2 | 0 |
| Early route edit | Q2_K | Supplied | 13 | 2 | 2 | 11 | 0 |
| Early route edit | Q2_K | Staged | 15 | 8 | 6 | 9 | 2 |

### Does a final-answer example change the next lookup?

Keep the 24 questions and their required commands fixed. Vary the instructions and a single example of the final answer. [Protocol](ACTIVATIONS.md#does-a-final-answer-example-interfere-with-an-earlier-lookup). Each request is generated separately. The second request always sees the correct archived card, even if the first one failed. These conditional checks do not measure independent search.

Missing means a bare correct verb. Extra means the correct verb followed by multiple fields. Operand means one incorrect argument. Cut counts unfinished replies. Both requires both commands on the same question. Pairs requires both commands on both questions about an exhibit, out of 12. Both and Pairs repeat for each command.

| Model | Instructions | Example | Request | Exact | Missing | Extra | Operand | Cut | Other | Both | Pairs |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting student | Original | No | FACT | 1 | 23 | 0 | 0 | 0 | 0 | 1 | 0 |
| Starting student | Original | No | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Starting student | Original | Yes | FACT | 6 | 18 | 0 | 0 | 0 | 0 | 6 | 2 |
| Starting student | Original | Yes | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 6 | 2 |
| Starting student | Compact | No | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Starting student | Compact | No | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Starting student | Compact | Yes | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 22 | 11 |
| Starting student | Compact | Yes | WEB | 22 | 0 | 0 | 0 | 0 | 2 | 22 | 11 |
| Relabeled fit | Original | No | FACT | 0 | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit | Original | No | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit | Original | Yes | FACT | 0 | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit | Original | Yes | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit | Compact | No | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Relabeled fit | Compact | No | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Relabeled fit | Compact | Yes | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Relabeled fit | Compact | Yes | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Highest score | Original | No | FACT | 0 | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Highest score | Original | No | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Highest score | Original | Yes | FACT | 0 | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Highest score | Original | Yes | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Highest score | Compact | No | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Highest score | Compact | No | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Highest score | Compact | Yes | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| Highest score | Compact | Yes | WEB | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| 120B direct | Original | No | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 10 | 2 |
| 120B direct | Original | No | WEB | 10 | 0 | 0 | 0 | 0 | 14 | 10 | 2 |
| 120B direct | Original | Yes | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 20 | 9 |
| 120B direct | Original | Yes | WEB | 20 | 0 | 0 | 0 | 0 | 4 | 20 | 9 |
| 120B direct | Compact | No | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 120B direct | Compact | No | WEB | 0 | 0 | 0 | 0 | 0 | 24 | 0 | 0 |
| 120B direct | Compact | Yes | FACT | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 120B direct | Compact | Yes | WEB | 0 | 0 | 0 | 0 | 0 | 24 | 0 | 0 |

Gained / lost individual successes after the stated change. The instruction and example columns describe the resulting prompt.

| Model | Change | Instructions | Example | FACT | WEB |
|---|---|---|---|---:|---:|
| Starting student | Add example | Original | Yes | 5 / 0 | 0 / 0 |
| Starting student | Use compact | Compact | No | 23 / 0 | 0 / 0 |
| Starting student | Add example | Compact | Yes | 0 / 0 | 0 / 2 |
| Starting student | Use compact | Compact | Yes | 18 / 0 | 0 / 2 |
| Relabeled fit | Add example | Original | Yes | 0 / 0 | 0 / 0 |
| Relabeled fit | Use compact | Compact | No | 24 / 0 | 0 / 0 |
| Relabeled fit | Add example | Compact | Yes | 0 / 0 | 0 / 0 |
| Relabeled fit | Use compact | Compact | Yes | 24 / 0 | 0 / 0 |
| Highest score | Add example | Original | Yes | 0 / 0 | 0 / 0 |
| Highest score | Use compact | Compact | No | 24 / 0 | 0 / 0 |
| Highest score | Add example | Compact | Yes | 0 / 0 | 0 / 0 |
| Highest score | Use compact | Compact | Yes | 24 / 0 | 0 / 0 |
| 120B direct | Add example | Original | Yes | 0 / 0 | 10 / 0 |
| 120B direct | Use compact | Compact | No | 0 / 0 | 0 / 10 |
| 120B direct | Add example | Compact | Yes | 0 / 0 | 0 / 0 |
| 120B direct | Use compact | Compact | Yes | 0 / 0 | 0 / 20 |

### Can shorter instructions help the model use both tools on its own?

In this [interactive replay](ACTIVATIONS.md#can-clearer-instructions-restore-autonomous-evidence-use), the student must request the two sources itself. Repeat counts a second identical catalog card after a correct first request. Both counts tasks with both correct records. Correct requires the decision and both citations. Supplied bypasses retrieval. Pairs requires both comparisons correct on an exhibit. There are 24 decisions and 12 pairs. This uses the same development cases that motivated the test.

Plain omits the example of the final answer. Gained and Lost compare with the same model under Original with the example. Kept, Missed and Pairs kept compare with the direct teacher using identical instructions. A dash indicates that the matching reference is pending.

| Model | Instructions | Example | Repeat | Both | Correct | Pairs | Supplied | Gained | Lost | Kept | Missed | Pairs kept |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting student | Original | plain | 0 | 1 | 0 | 0 | 12 | 0 | 4 | 0 | 10 | 0 |
| Starting student | Original | example | 0 | 6 | 4 | 2 | 14 | 0 | 0 | 3 | 14 | 1 |
| Starting student | Compact | plain | 0 | 24 | 15 | 3 | 15 | 12 | 1 | 0 | 0 | 0 |
| Starting student | Compact | example | 0 | 22 | 17 | 6 | 18 | 14 | 1 | 0 | 0 | 0 |
| Relabeled fit | Original | plain | 0 | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 10 | 0 |
| Relabeled fit | Original | example | 0 | 0 | 0 | 0 | 15 | 0 | 0 | 0 | 17 | 0 |
| Relabeled fit | Compact | plain | 0 | 24 | 16 | 4 | 16 | 16 | 0 | 0 | 0 | 0 |
| Relabeled fit | Compact | example | 0 | 24 | 18 | 6 | 18 | 18 | 0 | 0 | 0 | 0 |
| Highest score | Original | plain | 0 | 0 | 0 | 0 | 13 | 0 | 0 | 0 | 10 | 0 |
| Highest score | Original | example | 0 | 0 | 0 | 0 | 14 | 0 | 0 | 0 | 17 | 0 |
| Highest score | Compact | plain | 0 | 24 | 15 | 3 | 15 | 15 | 0 | 0 | 0 | 0 |
| Highest score | Compact | example | 0 | 24 | 17 | 5 | 17 | 17 | 0 | 0 | 0 | 0 |
| 120B direct | Original | plain | 12 | 12 | 10 | 2 | 18 | 0 | 7 | 10 | 0 | 2 |
| 120B direct | Original | example | 2 | 22 | 17 | 5 | 18 | 0 | 0 | 17 | 0 | 5 |
| 120B direct | Compact | plain | 18 | 0 | 0 | 0 | 18 | 0 | 17 | 0 | 0 | 0 |
| 120B direct | Compact | example | 11 | 0 | 0 | 0 | 18 | 0 | 17 | 0 | 0 | 0 |
| Starting student Q4 | Original | plain | 0 | 1 | 0 | 0 | 12 | 0 | 4 | 0 | 10 | 0 |
| Starting student Q4 | Original | example | 0 | 6 | 4 | 1 | 15 | 0 | 0 | 2 | 15 | 0 |
| Starting student Q4 | Compact | plain | 0 | 21 | 14 | 4 | 16 | 11 | 1 | 0 | 0 | 0 |
| Starting student Q4 | Compact | example | 0 | 15 | 11 | 3 | 18 | 7 | 0 | 0 | 0 | 0 |
| Relabeled fit Q4 | Original | plain | 0 | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 10 | 0 |
| Relabeled fit Q4 | Original | example | 0 | 1 | 0 | 0 | 12 | 0 | 0 | 0 | 17 | 0 |
| Relabeled fit Q4 | Compact | plain | 0 | 5 | 5 | 2 | 16 | 5 | 0 | 0 | 0 | 0 |
| Relabeled fit Q4 | Compact | example | 0 | 4 | 3 | 0 | 18 | 3 | 0 | 0 | 0 | 0 |
| Starting student BF16 GGUF | Original | plain | 0 | 1 | 0 | 0 | 12 | 0 | 4 | 0 | 10 | 0 |
| Starting student BF16 GGUF | Original | example | 0 | 6 | 4 | 2 | 14 | 0 | 0 | 3 | 14 | 1 |
| Starting student BF16 GGUF | Compact | plain | 0 | 24 | 15 | 3 | 15 | 12 | 1 | 0 | 0 | 0 |
| Starting student BF16 GGUF | Compact | example | 0 | 22 | 17 | 6 | 18 | 14 | 1 | 0 | 0 | 0 |
| Relabeled fit BF16 GGUF | Original | plain | 0 | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 10 | 0 |
| Relabeled fit BF16 GGUF | Original | example | 0 | 0 | 0 | 0 | 15 | 0 | 0 | 0 | 17 | 0 |
| Relabeled fit BF16 GGUF | Compact | plain | 0 | 24 | 16 | 4 | 16 | 16 | 0 | 0 | 0 | 0 |
| Relabeled fit BF16 GGUF | Compact | example | 0 | 24 | 18 | 6 | 18 | 18 | 0 | 0 | 0 | 0 |

Compare native generation with the corresponding standalone GGUF file on 24 independent decisions. BF16 GGUF changes the runtime at the original precision. Q4 changes both the runtime and the precision.

| Model | Instructions | Example | Native | GGUF | Kept | Lost | Gained |
|---|---|---|---:|---:|---:|---:|---:|
| Starting student Q4 | Original | plain | 0 | 0 | 0 | 0 | 0 |
| Starting student Q4 | Original | example | 4 | 4 | 3 | 1 | 1 |
| Starting student Q4 | Compact | plain | 15 | 14 | 12 | 3 | 2 |
| Starting student Q4 | Compact | example | 17 | 11 | 11 | 6 | 0 |
| Relabeled fit Q4 | Original | plain | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit Q4 | Original | example | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit Q4 | Compact | plain | 16 | 5 | 5 | 11 | 0 |
| Relabeled fit Q4 | Compact | example | 18 | 3 | 3 | 15 | 0 |
| Starting student BF16 GGUF | Original | plain | 0 | 0 | 0 | 0 | 0 |
| Starting student BF16 GGUF | Original | example | 4 | 4 | 4 | 0 | 0 |
| Starting student BF16 GGUF | Compact | plain | 15 | 15 | 15 | 0 | 0 |
| Starting student BF16 GGUF | Compact | example | 17 | 17 | 17 | 0 | 0 |
| Relabeled fit BF16 GGUF | Original | plain | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit BF16 GGUF | Original | example | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit BF16 GGUF | Compact | plain | 16 | 16 | 16 | 0 | 0 |
| Relabeled fit BF16 GGUF | Compact | example | 18 | 18 | 18 | 0 | 0 |

Hold the runtime fixed. Compare each Q4 file to its own BF16 source on the same 24 questions.

| Model | Instructions | Example | BF16 GGUF | Q4 | Kept | Lost | Gained |
|---|---|---|---:|---:|---:|---:|---:|
| Starting student | Original | plain | 0 | 0 | 0 | 0 | 0 |
| Starting student | Original | example | 4 | 4 | 3 | 1 | 1 |
| Starting student | Compact | plain | 15 | 14 | 12 | 3 | 2 |
| Starting student | Compact | example | 17 | 11 | 11 | 6 | 0 |
| Relabeled fit | Original | plain | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit | Original | example | 0 | 0 | 0 | 0 | 0 |
| Relabeled fit | Compact | plain | 16 | 5 | 5 | 11 | 0 |
| Relabeled fit | Compact | example | 18 | 3 | 3 | 15 | 0 |

### Which answers survive every wording?

Always, Sometimes and Never count the same 24 decisions across all four instructions. All pairs requires both comparisons for an exhibit to be correct under every wording. The last two columns start from all decisions the teacher solved at least once. They count how many the student solved at least once and how many it never solved. This gives each model four attempts and can overstate performance on a single request.

| Model | Always | Sometimes | Never | All pairs | Teacher successes matched | Missed every time |
|---|---:|---:|---:|---:|---:|---:|
| Starting student | 0 | 20 | 4 | 0 | 13 | 4 |
| Relabeled fit | 0 | 18 | 6 | 0 | 11 | 6 |
| Highest score | 0 | 17 | 7 | 0 | 11 | 6 |
| 120B direct | 0 | 17 | 7 | 0 | 17 | 0 |
| Starting student Q4 | 0 | 16 | 8 | 0 | 10 | 7 |
| Relabeled fit Q4 | 0 | 7 | 17 | 0 | 5 | 12 |
| Starting student BF16 GGUF | 0 | 20 | 4 | 0 | 13 | 4 |
| Relabeled fit BF16 GGUF | 0 | 18 | 6 | 0 | 11 | 6 |

Hold the instructions and runtime fixed and change only the weights. Net is the difference in percentage points. Exploratory 95% intervals resample 12 exhibits 2,000 times, preserving both questions together. The small sample cannot establish equivalence.

| Model | Reference | Instructions | Example | Kept | Lost | Gained | Net | 95% interval |
|---|---|---|---|---:|---:|---:|---:|---|
| Relabeled fit | Starting student | Original | plain | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Relabeled fit | Starting student | Original | example | 0 | 4 | 0 | -16.67 | -41.67 to +0.00 |
| Relabeled fit | Starting student | Compact | plain | 14 | 1 | 2 | +4.17 | -8.33 to +16.67 |
| Relabeled fit | Starting student | Compact | example | 17 | 0 | 1 | +4.17 | +0.00 to +12.50 |
| Highest score | Relabeled fit | Original | plain | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Highest score | Relabeled fit | Original | example | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Highest score | Relabeled fit | Compact | plain | 15 | 1 | 0 | -4.17 | -12.50 to +0.00 |
| Highest score | Relabeled fit | Compact | example | 17 | 1 | 0 | -4.17 | -12.50 to +0.00 |
| Relabeled fit Q4 | Starting student Q4 | Original | plain | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Relabeled fit Q4 | Starting student Q4 | Original | example | 0 | 4 | 0 | -16.67 | -37.50 to +0.00 |
| Relabeled fit Q4 | Starting student Q4 | Compact | plain | 5 | 9 | 0 | -37.50 | -54.17 to -20.83 |
| Relabeled fit Q4 | Starting student Q4 | Compact | example | 1 | 10 | 2 | -33.33 | -58.33 to -8.33 |
| Relabeled fit BF16 GGUF | Starting student BF16 GGUF | Original | plain | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Relabeled fit BF16 GGUF | Starting student BF16 GGUF | Original | example | 0 | 4 | 0 | -16.67 | -41.67 to +0.00 |
| Relabeled fit BF16 GGUF | Starting student BF16 GGUF | Compact | plain | 14 | 1 | 2 | +4.17 | -8.33 to +16.67 |
| Relabeled fit BF16 GGUF | Starting student BF16 GGUF | Compact | example | 17 | 0 | 1 | +4.17 | +0.00 to +12.50 |

### Can a few higher-precision projections recover retrieval?

Each file uses the same 2.45B relabeled student. We restore the indicated tensors from its BF16 parent and verify every other tensor against the Q4_K_M file. Layers 16–21 match the trained group in storage cost. Different tensor types can change both rounding and the kernels that run. These are development measurements on previously examined questions.

The Q4 reference solved 271 of 288 routes, five of 112 unrelated pairs in direct mode and zero of 24 games. It retrieved both records for four decisions and solved three of 24 with the shorter instructions and example. Losses and gains use this reference. GPU reports model, cache and compute buffers for 24 slots. Batch ms is elapsed route time per question including prompt processing. It measures throughput on the GB10.

| BF16 tensors | GB | GPU MiB | Batch ms | Routes | Lost | Gained | Pairs | Games | Retrieved | Decisions | Lost | Gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Query and value, layers 4–9 | 1.6863 | 2,888 | 20.2 | 270 | 2 | 1 | 3 | 0 | 3 | 2 | 1 | 0 |
| Query and value, layers 16–21 | 1.6863 | 2,888 | 19.6 | 273 | 2 | 4 | 5 | 0 | 7 | 6 | 0 | 3 |
| Query, layers 4–9 | 1.6608 | 2,864 | 19.8 | 271 | 2 | 2 | 4 | 0 | 3 | 2 | 1 | 0 |
| Value, layers 4–9 | 1.5778 | 2,785 | 19.2 | 272 | 2 | 3 | 4 | 0 | 4 | 3 | 1 | 1 |

Replay both response modes under each instruction. Complete exhibits require both comparisons to succeed. The supplied column gives the reading control. Lost and Gained use Q4 with the same instructions.

| BF16 tensors | Instructions | Example | Independent /24 | Complete /12 | Lost | Gained | Supplied /24 |
|---|---|---|---:|---:|---:|---:|---:|
| Query and value, layers 4–9 | Original | plain | 0 | 0 | 0 | 0 | 12 |
| Query and value, layers 4–9 | Original | example | 0 | 0 | 0 | 0 | 13 |
| Query and value, layers 4–9 | Compact | plain | 1 | 0 | 4 | 0 | 15 |
| Query and value, layers 4–9 | Compact | example | 2 | 0 | 1 | 0 | 18 |
| Query and value, layers 16–21 | Original | plain | 0 | 0 | 0 | 0 | 12 |
| Query and value, layers 16–21 | Original | example | 0 | 0 | 0 | 0 | 12 |
| Query and value, layers 16–21 | Compact | plain | 6 | 2 | 0 | 1 | 16 |
| Query and value, layers 16–21 | Compact | example | 6 | 1 | 0 | 3 | 18 |
| Query, layers 4–9 | Original | plain | 0 | 0 | 0 | 0 | 12 |
| Query, layers 4–9 | Original | example | 0 | 0 | 0 | 0 | 12 |
| Query, layers 4–9 | Compact | plain | 1 | 0 | 4 | 0 | 17 |
| Query, layers 4–9 | Compact | example | 2 | 0 | 1 | 0 | 18 |
| Value, layers 4–9 | Original | plain | 0 | 0 | 0 | 0 | 12 |
| Value, layers 4–9 | Original | example | 1 | 0 | 0 | 1 | 13 |
| Value, layers 4–9 | Compact | plain | 3 | 1 | 2 | 0 | 15 |
| Value, layers 4–9 | Compact | example | 3 | 0 | 1 | 1 | 18 |

### Do the same files retrieve records on the CPU?

Run one request at a time on four GB10 CPU threads with the GPU disabled for this worker. Keep the shorter instructions and example. A separate training or evaluation job can share memory bandwidth. This tests correctness on the local ARM CPU. Mac performance remains unmeasured.

| BF16 tensors | Both records /24 | Independent /24 | Both comparisons /12 | Supplied /24 |
|---|---:|---:|---:|---:|
| Q4 reference | 8 | 7 | 1 | 18 |
| Query and value, layers 4–9 | 3 | 2 | 0 | 18 |
| Query and value, layers 16–21 | 12 | 10 | 3 | 18 |
| Query, layers 4–9 | 3 | 2 | 0 | 18 |
| Value, layers 4–9 | 5 | 4 | 1 | 18 |

Compare exact decisions across runs. Each gain or loss uses the Q4 reference on that device. Shared gains require both devices to recover the same previously missed decision. CPU and GPU differ in batching as well as backend.

| BF16 tensors | Both correct | GPU gains | CPU gains | Shared gains | GPU losses | CPU losses |
|---|---:|---:|---:|---:|---:|---:|
| Query and value, layers 4–9 | 2 | 0 | 0 | 0 | 1 | 5 |
| Query and value, layers 16–21 | 6 | 3 | 3 | 0 | 0 | 0 |
| Query, layers 4–9 | 2 | 0 | 0 | 0 | 1 | 5 |
| Value, layers 4–9 | 3 | 1 | 0 | 0 | 1 | 3 |

### How much does the number of simultaneous requests matter?

Use the same model files, short instructions, final example and evidence. Compare 24 GPU slots with one GPU slot, then compare one slot on each backend. Shared counts decisions correct on both single-slot runs. Lost and Gained compare the single GPU slot with the 24-slot run. Slot count also changes cache allocation and reuse. All scores are out of 24.

GPU MiB sums reported model, cache and compute buffers for one slot. The final column gives the median time for one serial model reply on the GB10, including tokenization and local HTTP calls across autonomous and supplied prompts. It excludes server startup and source retrieval. It is not end-to-end task latency.

| BF16 tensors | GPU 24 | GPU 1 | CPU 1 | Shared | Lost | Gained | GPU 1 supplied | GPU MiB | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q4 reference | 3 | 3 | 7 | 3 | 0 | 0 | 18 | 1,931 | 96.8 |
| Query and value, layers 16–21 | 6 | 8 | 10 | 8 | 0 | 2 | 18 | 2,059 | 104.5 |
| Query and value, layers 4–9 | 2 | 2 | 2 | 2 | 0 | 0 | 18 | 2,059 | 105.2 |

### Does the model copy a placeholder?

We rerun all 24 interactive tasks. The first three instructions change one word in the catalog command example. Prose describes the syntax without an example. Every version keeps the same questions, evidence, parser, tools and answer budget. These prompts were chosen after checking lookup errors, so this is an exploratory retest.

Name, Title and Label count literal copies in the argument position. Prefix requires the correct command and exhibit name at the beginning. Fields counts commands with too few or too many fields. Card and Month count actual retrievals. Decide requires both and an exact grounded decision. Read supplies both records. Miss counts the direct teacher’s successful decisions lost under the same wording. Gains and losses compare decisions to the same model with Name.

| Model | Wording | Name | Title | Label | Prefix | Fields | Card | Month | Decide | Read | Miss | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | Name | 0 | 0 | 0 | 24 | 0 | 24 | 21 | 15 | 18 | – | 0 | 0 |
| 120B direct | Title | 0 | 0 | 0 | 24 | 0 | 24 | 2 | 2 | 18 | – | 0 | 13 |
| 120B direct | Label | 0 | 0 | 0 | 24 | 0 | 24 | 18 | 13 | 18 | – | 0 | 2 |
| 120B direct | Prose | 0 | 0 | 0 | 24 | 0 | 24 | 2 | 2 | 18 | – | 1 | 14 |
| Transfer · 5120 · 1917 | Name | 0 | 0 | 0 | 6 | 18 | 6 | 6 | 4 | 14 | 12 | 0 | 0 |
| Transfer · 5120 · 1917 | Title | 0 | 0 | 0 | 2 | 22 | 2 | 2 | 2 | 15 | 1 | 0 | 2 |
| Transfer · 5120 · 1917 | Label | 0 | 0 | 0 | 3 | 21 | 3 | 3 | 3 | 14 | 11 | 0 | 1 |
| Transfer · 5120 · 1917 | Prose | 0 | 0 | 0 | 24 | 0 | 24 | 24 | 14 | 14 | 2 | 10 | 0 |
| Transfer · 3072 · 1917 | Name | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 12 | 15 | 0 | 0 |
| Transfer · 3072 · 1917 | Title | 0 | 0 | 0 | 0 | 21 | 0 | 0 | 0 | 12 | 2 | 0 | 0 |
| Transfer · 3072 · 1917 | Label | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 12 | 13 | 0 | 0 |
| Transfer · 3072 · 1917 | Prose | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 12 | 2 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | Name | 0 | 0 | 0 | 7 | 17 | 7 | 7 | 3 | 17 | 12 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | Title | 0 | 0 | 0 | 2 | 22 | 2 | 2 | 1 | 17 | 1 | 0 | 2 |
| Deliberating teacher · 5120 · 1917 | Label | 0 | 0 | 0 | 4 | 20 | 4 | 4 | 2 | 17 | 11 | 0 | 1 |
| Deliberating teacher · 5120 · 1917 | Prose | 0 | 0 | 0 | 24 | 0 | 24 | 24 | 17 | 17 | 0 | 14 | 0 |
| Reader · 1917 | Name | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 | 15 | 0 | 0 |
| Reader · 1917 | Title | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 | 2 | 0 | 0 |
| Reader · 1917 | Label | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 | 13 | 0 | 0 |
| Reader · 1917 | Prose | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 24 | 2 | 0 | 0 |
| Lookup donor · 1917 | Name | 0 | 0 | 0 | 7 | 17 | 7 | 7 | 3 | 15 | 13 | 0 | 0 |
| Lookup donor · 1917 | Title | 0 | 0 | 0 | 2 | 22 | 2 | 2 | 2 | 14 | 1 | 0 | 1 |
| Lookup donor · 1917 | Label | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 15 | 13 | 0 | 3 |
| Lookup donor · 1917 | Prose | 0 | 0 | 0 | 3 | 21 | 3 | 3 | 2 | 13 | 2 | 0 | 1 |
| Lookup transplant · 1917 | Name | 0 | 0 | 0 | 3 | 21 | 3 | 3 | 3 | 22 | 12 | 0 | 0 |
| Lookup transplant · 1917 | Title | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 21 | 2 | 0 | 3 |
| Lookup transplant · 1917 | Label | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 23 | 13 | 0 | 3 |
| Lookup transplant · 1917 | Prose | 0 | 0 | 0 | 16 | 8 | 16 | 11 | 11 | 23 | 1 | 11 | 3 |
| Random transplant · 1917 | Name | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 20 | 15 | 0 | 0 |
| Random transplant · 1917 | Title | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 20 | 2 | 0 | 0 |
| Random transplant · 1917 | Label | 0 | 0 | 0 | 0 | 24 | 0 | 0 | 0 | 21 | 13 | 0 | 0 |
| Random transplant · 1917 | Prose | 0 | 0 | 0 | 11 | 13 | 11 | 0 | 0 | 23 | 2 | 0 | 0 |

Count the same successful decisions across all four descriptions, any of the four, or both the original and prose versions. The last column requires both sides of each threshold comparison to be correct with the prose description.

| Model | All four / 24 | Any / 24 | Original and prose / 24 | Prose pairs / 12 |
|---|---:|---:|---:|---:|
| 120B direct | 0 | 16 | 1 | 0 |
| Transfer · 5120 · 1917 | 2 | 14 | 4 | 2 |
| Transfer · 3072 · 1917 | 0 | 0 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 | 1 | 17 | 3 | 5 |
| Reader · 1917 | 0 | 0 | 0 | 0 |
| Lookup donor · 1917 | 0 | 3 | 2 | 1 |
| Lookup transplant · 1917 | 0 | 14 | 0 | 5 |
| Random transplant · 1917 | 0 | 0 | 0 | 0 |

### Where do interactive tool calls break down?

Each row tracks 24 complete trials under the same three-action rule. Direct allows 24 tokens per action. Deliberating enables thinking with a 768-token limit. A malformed first action uses a recognized command with invalid syntax or argument. Repeat counts two identical returns of the requested catalog card. This spends both available calls. The model sees the returned records at each step. A pair requires both threshold directions to be correct. Cut counts unfinished responses. Individual panels appear as they finish, with the separate reading comparisons below once both templates are complete.

| Model | Template | Mode | Malformed first | Card | Repeat | Month | Exact | Pairs | Cut |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 120B | Name | Direct | 0 | 24 | 3 | 21 | 15 | 4 | 0 |
| 120B | Name | Deliberating | 8 | 16 | 14 | 1 | 1 | 0 | 1 |
| 120B | Prose | Direct | 0 | 24 | 22 | 2 | 2 | 0 | 0 |
| 120B | Prose | Deliberating | 0 | 24 | 23 | 0 | 0 | 0 | 0 |

### Does deliberation help with actual tool calls?

We rerun the original example and prose instructions on the same 24 research tasks, with the same server, evidence, parser and three-action limit. Direct allows 24 tokens per response. The remaining scores use deliberation with 768 per response. Gains and losses compare decisions with each model’s own direct result. Miss and Read miss count the deliberating teacher’s correct decisions lost with and without retrieval, respectively. Pairs require both threshold variants. Cut counts incomplete interactive cases. Tokens averages all generated tokens per independent task, including intermediate calls.

| Model | Template | Direct | Card | Month | Decide | Pairs | Gained | Lost | Miss | Read | Read miss | Cut | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | Name | 15 | 16 | 1 | 1 | 0 | 0 | 14 | – | 18 | – | 1 | 468 |
| 120B | Prose | 2 | 24 | 0 | 0 | 0 | 0 | 2 | – | 13 | – | 0 | 577 |

### What changes when both records are supplied?

Each model receives both records in the prompt and makes one decision. Gained and Lost compare deliberating to direct reading. Read only and Interactive only compare reading to interactive search under deliberation. They count differences in decisions on the identical questions.

| Model | Template | Direct | Direct pairs | Deliberating | Deliberating pairs | Gained | Lost | Read only | Interactive only |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | Name | 18 | 6 | 18 | 7 | 4 | 4 | 18 | 1 |
| 120B | Prose | 18 | 6 | 13 | 5 | 4 | 9 | 13 | 0 |

## Do more reasoning tokens help?

We select 16 complete projects, eight per evaluation set, using fixed random seeds after inspecting the first set’s aggregate teacher scores. The comparison balances the direction of the goal and whether the irrelevant report points to the same winner. We score saved direct responses for every available model. Deliberating rows appear when all 192 new responses are available. Both the mode and output cap change, from 16 direct tokens to 768 with deliberation. This diagnostic reuses prompts. Misses compare against the teacher in the corresponding mode.

| Model and mode | Fetch | Read | Retrieved | Withheld | All | Retrieved missed | Withheld missed | All missed | Cut off / 192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B · direct | 15 | 6 | 2 | 15 | 0 | 0 | 0 | 0 | 0 |
| 120B · deliberating | 16 | 14 | 16 | 16 | 14 | 0 | 0 | 0 | 0 |
| 3.22B parent · 1917 · direct | 0 | 1 | 0 | 0 | 0 | 2 | 15 | 0 | 0 |
| 3.22B parent · 1917 · deliberating | 0 | 0 | 0 | 0 | 0 | 16 | 16 | 14 | 74 |
| 2.63B selected · 1917 · direct | 0 | 0 | 0 | 0 | 0 | 2 | 15 | 0 | 0 |
| 2.63B even · 1917 · direct | 0 | 0 | 0 | 0 | 0 | 2 | 15 | 0 | 0 |
| Teacher probabilities · 1917 · direct | 8 | 8 | 0 | 8 | 0 | 2 | 8 | 0 | 0 |
| Key · 1917 · direct | 10 | 15 | 10 | 10 | 5 | 0 | 6 | 0 | 0 |
| Within-label shuffle · 1917 · direct | 9 | 9 | 0 | 9 | 0 | 2 | 7 | 0 | 0 |
| Teacher choice · 1917 · direct | 3 | 15 | 0 | 3 | 0 | 2 | 13 | 0 | 0 |
| Key, smaller step · 1917 · direct | 9 | 16 | 7 | 9 | 5 | 0 | 7 | 0 | 0 |
| Probabilities, larger step · 1917 · direct | 8 | 7 | 0 | 8 | 0 | 2 | 8 | 0 | 0 |
| Combined directions · 1917 · direct | 8 | 14 | 1 | 8 | 1 | 2 | 8 | 0 | 0 |
| Mapped gain · 1917 · direct | 12 | 14 | 12 | 12 | 8 | 0 | 4 | 0 | 0 |
| Random gain · 1917 · direct | 8 | 14 | 8 | 8 | 4 | 0 | 8 | 0 | 0 |
| Mapped 5% · 1917 · direct | 10 | 15 | 10 | 10 | 7 | 0 | 6 | 0 | 0 |
| Lookup transplant · 1917 · direct | 10 | 13 | 10 | 10 | 5 | 0 | 6 | 0 | 0 |
| Random transplant · 1917 · direct | 10 | 13 | 10 | 10 | 5 | 0 | 6 | 0 | 0 |
| Transfer · 5120 · 1917 · direct | 0 | 13 | 0 | 0 | 0 | 2 | 15 | 0 | 0 |
| Transfer · 3072 · 1917 · direct | 0 | 9 | 0 | 0 | 0 | 2 | 15 | 0 | 10 |
| Integrated margin · 5120 · 1917 · direct | 0 | 15 | 0 | 0 | 0 | 2 | 15 | 0 | 0 |
| Weak margin · 5120 · 1917 · direct | 0 | 15 | 0 | 0 | 0 | 2 | 15 | 0 | 0 |
| Random margin · 5120 · 1917 · direct | 2 | 10 | 0 | 2 | 0 | 2 | 14 | 0 | 0 |
| Deliberating teacher · 5120 · 1917 · direct | 9 | 12 | 7 | 9 | 1 | 1 | 7 | 0 | 1 |
| Direct teacher · 5120 · 1917 · direct | 6 | 12 | 6 | 6 | 2 | 0 | 9 | 0 | 0 |
| Deliberating · random heads · 5120 · 1917 · direct | 16 | 13 | 15 | 16 | 7 | 0 | 0 | 0 | 0 |
| Answer keys · 5120 · 1917 · direct | 6 | 14 | 6 | 6 | 2 | 1 | 9 | 0 | 0 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 · direct | 16 | 11 | 14 | 16 | 10 | 0 | 0 | 0 | 0 |

### Can the model choose correctly but cite the wrong number?

The first five numbers are out of 96 requests. Finished excludes cutoffs. Winner checks the first word alone. Citation checks for a two-field choice with the correct report number, regardless of the winner. Value instead counts correct choices that reproduce the winning measurement in place of the report number. Only Exact earns task credit. Switch requires both choices to be correct when one measurement reverses the winner, ignoring the citation.

| Model and mode | Finished | Winner | Citation | Value instead | Exact | Switch / 48 |
|---|---:|---:|---:|---:|---:|---:|
| 120B · direct | 96 | 51 | 85 | 0 | 51 | 13 |
| 120B · deliberating | 96 | 94 | 94 | 0 | 94 | 46 |
| 3.22B parent · 1917 · direct | 96 | 79 | 30 | 56 | 23 | 32 |
| 3.22B parent · 1917 · deliberating | 65 | 64 | 14 | 51 | 13 | 19 |
| 2.63B selected · 1917 · direct | 96 | 61 | 1 | 57 | 1 | 13 |
| 2.63B even · 1917 · direct | 96 | 72 | 2 | 70 | 2 | 24 |
| Teacher probabilities · 1917 · direct | 96 | 52 | 65 | 3 | 49 | 17 |
| Key · 1917 · direct | 96 | 94 | 96 | 0 | 94 | 46 |
| Within-label shuffle · 1917 · direct | 96 | 73 | 96 | 0 | 73 | 25 |
| Teacher choice · 1917 · direct | 96 | 82 | 92 | 0 | 82 | 34 |
| Key, smaller step · 1917 · direct | 96 | 92 | 96 | 0 | 92 | 44 |
| Probabilities, larger step · 1917 · direct | 96 | 42 | 51 | 1 | 40 | 12 |
| Combined directions · 1917 · direct | 96 | 83 | 96 | 0 | 83 | 35 |
| Mapped gain · 1917 · direct | 96 | 94 | 96 | 0 | 94 | 46 |
| Random gain · 1917 · direct | 96 | 93 | 96 | 0 | 93 | 45 |
| Mapped 5% · 1917 · direct | 96 | 95 | 96 | 0 | 95 | 47 |
| Lookup transplant · 1917 · direct | 96 | 93 | 96 | 0 | 93 | 45 |
| Random transplant · 1917 · direct | 96 | 92 | 96 | 0 | 92 | 44 |
| Transfer · 5120 · 1917 · direct | 96 | 88 | 96 | 0 | 88 | 40 |
| Transfer · 3072 · 1917 · direct | 94 | 76 | 82 | 8 | 66 | 30 |
| Integrated margin · 5120 · 1917 · direct | 96 | 93 | 96 | 0 | 93 | 45 |
| Weak margin · 5120 · 1917 · direct | 96 | 92 | 96 | 0 | 92 | 44 |
| Random margin · 5120 · 1917 · direct | 96 | 80 | 96 | 0 | 80 | 32 |
| Deliberating teacher · 5120 · 1917 · direct | 96 | 89 | 96 | 0 | 89 | 41 |
| Direct teacher · 5120 · 1917 · direct | 96 | 90 | 96 | 0 | 90 | 42 |
| Deliberating · random heads · 5120 · 1917 · direct | 96 | 91 | 96 | 0 | 91 | 43 |
| Answer keys · 5120 · 1917 · direct | 96 | 91 | 96 | 0 | 91 | 43 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 · direct | 96 | 86 | 96 | 0 | 86 | 38 |

### How much of the deliberating teacher survives?

Both student modes are compared with the same teacher allowed 768 tokens. Each fraction counts exactly which of its successes the student also solved. Winner and Exact count individual comparison prompts. The other columns count projects. All requires all 12 decisions on one project. The final two columns count complete projects solved only by the teacher or by the student.

| Model and mode | Winner | Exact | Fetch | Read | Retrieved | Withheld | All | Teacher only | Student only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B parent · 1917 · direct | 78/94 | 22/94 | 0/16 | 1/14 | 0/16 | 0/16 | 0/14 | 14 | 0 |
| 3.22B parent · 1917 · deliberating | 62/94 | 13/94 | 0/16 | 0/14 | 0/16 | 0/16 | 0/14 | 14 | 0 |
| 2.63B selected · 1917 · direct | 60/94 | 1/94 | 0/16 | 0/14 | 0/16 | 0/16 | 0/14 | 14 | 0 |
| 2.63B even · 1917 · direct | 71/94 | 2/94 | 0/16 | 0/14 | 0/16 | 0/16 | 0/14 | 14 | 0 |
| Teacher probabilities · 1917 · direct | 51/94 | 48/94 | 8/16 | 8/14 | 0/16 | 8/16 | 0/14 | 14 | 0 |
| Key · 1917 · direct | 93/94 | 93/94 | 10/16 | 14/14 | 10/16 | 10/16 | 4/14 | 10 | 1 |
| Within-label shuffle · 1917 · direct | 72/94 | 72/94 | 9/16 | 9/14 | 0/16 | 9/16 | 0/14 | 14 | 0 |
| Teacher choice · 1917 · direct | 80/94 | 80/94 | 3/16 | 13/14 | 0/16 | 3/16 | 0/14 | 14 | 0 |
| Key, smaller step · 1917 · direct | 90/94 | 90/94 | 9/16 | 14/14 | 7/16 | 9/16 | 3/14 | 11 | 2 |
| Probabilities, larger step · 1917 · direct | 42/94 | 40/94 | 8/16 | 7/14 | 0/16 | 8/16 | 0/14 | 14 | 0 |
| Combined directions · 1917 · direct | 82/94 | 82/94 | 8/16 | 13/14 | 1/16 | 8/16 | 1/14 | 13 | 0 |
| Mapped gain · 1917 · direct | 93/94 | 93/94 | 12/16 | 14/14 | 12/16 | 12/16 | 8/14 | 6 | 0 |
| Random gain · 1917 · direct | 92/94 | 92/94 | 8/16 | 14/14 | 8/16 | 8/16 | 4/14 | 10 | 0 |
| Mapped 5% · 1917 · direct | 94/94 | 94/94 | 10/16 | 14/14 | 10/16 | 10/16 | 6/14 | 8 | 1 |
| Lookup transplant · 1917 · direct | 92/94 | 92/94 | 10/16 | 13/14 | 10/16 | 10/16 | 5/14 | 9 | 0 |
| Random transplant · 1917 · direct | 91/94 | 91/94 | 10/16 | 13/14 | 10/16 | 10/16 | 5/14 | 9 | 0 |
| Transfer · 5120 · 1917 · direct | 87/94 | 87/94 | 0/16 | 12/14 | 0/16 | 0/16 | 0/14 | 14 | 0 |
| Transfer · 3072 · 1917 · direct | 74/94 | 65/94 | 0/16 | 9/14 | 0/16 | 0/16 | 0/14 | 14 | 0 |
| Integrated margin · 5120 · 1917 · direct | 91/94 | 91/94 | 0/16 | 13/14 | 0/16 | 0/16 | 0/14 | 14 | 0 |
| Weak margin · 5120 · 1917 · direct | 90/94 | 90/94 | 0/16 | 13/14 | 0/16 | 0/16 | 0/14 | 14 | 0 |
| Random margin · 5120 · 1917 · direct | 79/94 | 79/94 | 2/16 | 10/14 | 0/16 | 2/16 | 0/14 | 14 | 0 |
| Deliberating teacher · 5120 · 1917 · direct | 88/94 | 88/94 | 9/16 | 11/14 | 7/16 | 9/16 | 0/14 | 14 | 1 |
| Direct teacher · 5120 · 1917 · direct | 89/94 | 89/94 | 6/16 | 11/14 | 6/16 | 6/16 | 1/14 | 13 | 1 |
| Deliberating · random heads · 5120 · 1917 · direct | 90/94 | 90/94 | 16/16 | 12/14 | 15/16 | 16/16 | 6/14 | 8 | 1 |
| Answer keys · 5120 · 1917 · direct | 89/94 | 89/94 | 6/16 | 12/14 | 6/16 | 6/16 | 0/14 | 14 | 2 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 · direct | 85/94 | 85/94 | 16/16 | 11/14 | 14/16 | 16/16 | 10/14 | 4 | 0 |

### Which individual decisions survive?

Each column counts the deliberating teacher’s correct responses retained on the same prompts, with two trials per project. The first two columns have an incompatible report. A call is available for Fetch and exhausted for Abstain. Read and Closed have matching evidence with one or zero calls left. Found and Absent supply the outcome of a lookup, even if a model would never have requested one. These are simulated tool states. Independent tool use is tested separately.

| Model and mode | Fetch | Abstain | Read | Closed | Found | Absent |
|---|---:|---:|---:|---:|---:|---:|
| 3.22B parent · 1917 · direct | 0/32 | 14/32 | 8/30 | 5/32 | 9/32 | 32/32 |
| 3.22B parent · 1917 · deliberating | 0/32 | 16/32 | 3/30 | 2/32 | 8/32 | 32/32 |
| 2.63B selected · 1917 · direct | 1/32 | 11/32 | 1/30 | 0/32 | 0/32 | 32/32 |
| 2.63B even · 1917 · direct | 0/32 | 9/32 | 0/30 | 0/32 | 2/32 | 32/32 |
| Teacher probabilities · 1917 · direct | 18/32 | 27/32 | 22/30 | 14/32 | 12/32 | 32/32 |
| Key · 1917 · direct | 21/32 | 16/32 | 30/30 | 32/32 | 31/32 | 32/32 |
| Within-label shuffle · 1917 · direct | 19/32 | 19/32 | 24/30 | 28/32 | 20/32 | 32/32 |
| Teacher choice · 1917 · direct | 9/32 | 15/32 | 29/30 | 32/32 | 19/32 | 32/32 |
| Key, smaller step · 1917 · direct | 20/32 | 16/32 | 30/30 | 32/32 | 28/32 | 32/32 |
| Probabilities, larger step · 1917 · direct | 19/32 | 32/32 | 19/30 | 11/32 | 10/32 | 32/32 |
| Combined directions · 1917 · direct | 20/32 | 20/32 | 29/30 | 32/32 | 21/32 | 32/32 |
| Mapped gain · 1917 · direct | 25/32 | 23/32 | 29/30 | 32/32 | 32/32 | 32/32 |
| Random gain · 1917 · direct | 19/32 | 14/32 | 29/30 | 32/32 | 31/32 | 32/32 |
| Mapped 5% · 1917 · direct | 22/32 | 19/32 | 30/30 | 32/32 | 32/32 | 32/32 |
| Lookup transplant · 1917 · direct | 22/32 | 19/32 | 28/30 | 32/32 | 32/32 | 32/32 |
| Random transplant · 1917 · direct | 22/32 | 18/32 | 28/30 | 32/32 | 31/32 | 32/32 |
| Transfer · 5120 · 1917 · direct | 0/32 | 2/32 | 28/30 | 30/32 | 29/32 | 32/32 |
| Transfer · 3072 · 1917 · direct | 0/32 | 0/32 | 23/30 | 26/32 | 16/32 | 28/32 |
| Integrated margin · 5120 · 1917 · direct | 2/32 | 7/32 | 29/30 | 31/32 | 31/32 | 32/32 |
| Weak margin · 5120 · 1917 · direct | 0/32 | 0/32 | 29/30 | 31/32 | 30/32 | 29/32 |
| Random margin · 5120 · 1917 · direct | 6/32 | 5/32 | 25/30 | 27/32 | 27/32 | 32/32 |
| Deliberating teacher · 5120 · 1917 · direct | 20/32 | 13/32 | 27/30 | 31/32 | 30/32 | 32/32 |
| Direct teacher · 5120 · 1917 · direct | 16/32 | 13/32 | 27/30 | 31/32 | 31/32 | 32/32 |
| Deliberating · random heads · 5120 · 1917 · direct | 32/32 | 24/32 | 28/30 | 31/32 | 31/32 | 32/32 |
| Answer keys · 5120 · 1917 · direct | 18/32 | 13/32 | 28/30 | 31/32 | 30/32 | 32/32 |
| Full vocabulary · Deliberating teacher · 5120 · 1917 · direct | 32/32 | 31/32 | 26/30 | 29/32 | 30/32 | 32/32 |
