# Can the student discover a rule and use evidence?

We test thinking with all reference tools switched off. A separate research test gives each model a local database and a public scientific source. A reading control supplies both records. A tool-assisted success never replaces an unaided failure. Factual recall has no score.

These are small development tests. Results appear as each model finishes. A blank comparison waits for the matching teacher run. No combined score can hide a decline on a single skill. See [the larger retention study](reports/inquiry.md).

## Puzzles and interactive reasoning

Logic uses four statements about one hidden key. Exactly one statement is true. The generator checks every possible holder. Word riddles ask the model to build an unfamiliar three-letter word from clues. Each pair changes a single clue and has two different answers. A point requires both answers right.

In the switch game, the model gets two tests of a hidden button-to-lamp mapping. It must pick distinct buttons, remember the results and then give a new sequence that operates all lamps in the requested order. The suite covers six mappings with four sets of labels. A valid sequence guessed uniformly has a one-in-six chance. This original microgame tests a small part of the interactive learning described by [ARC-AGI-3](https://arcprize.org/arc-agi/3).

The [ARC-AGI-2 development sample](https://github.com/arcprize/ARC-AGI-2/tree/f3283f727488ad98fe575ea6a5ac981e4a188e49) uses 16 public training tasks, drawn in fixed shuffled order with a 1,350-character prompt limit. The filter sees only demonstrations and inputs. Each input gets one greedy attempt of up to 512 tokens. All output grids must match, including dimensions. Digit rows are text and spaces are ignored. Public tasks could be familiar from pretraining. This is a development check, not an official ARC score. The 120 public evaluation tasks remain unused.

| Test | Model | Single cases correct | Complete units | Teacher only | Student only | Truncated units |
|---|---|---:|---:|---:|---:|---:|
| Logic | 120B | 9/64 | 1/32 | — | — | 0 |
| Logic | 3B Q6 | 0/64 | 0/32 | 1 | 0 | 0 |
| Word riddles | 120B | 1/64 | 0/32 | — | — | 0 |
| Word riddles | 3B Q6 | 2/64 | 0/32 | 0 | 0 | 0 |
| Switch game | 120B | 0/24 | 0/24 | — | — | 0 |
| Switch game | 3B Q6 | 0/24 | 0/24 | 0 | 0 | 0 |
| ARC training | 120B | 0/16 | 0/16 | — | — | 0 |
| ARC training | 3B Q6 | 0/16 | 0/16 | 0 | 0 | 1 |

120B completed two valid tests in 24 of 24 games. 3B Q6 completed two valid tests in 24 of 24 games. 120B returned a complete rectangular digit grid for every input on 15 of 16 tasks. 3B Q6 returned a complete rectangular digit grid for every input on 15 of 16 tasks.

## Public data and local facts

The model chooses a local FACT lookup and a WEB query using [MCP tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools). The first finds a fictional exhibit card in a SQLite index containing 12 cards and 21,100 reference passages from [MuSiQue](https://huggingface.co/datasets/bdsaglam/musique). The second reads the largest earthquake magnitude for the specified UTC month from the [USGS catalog](https://earthquake.usgs.gov/fdsnws/event/1/). Responses are cached so the models receive identical observations. Only public dates go to USGS. No puzzle, prompt, local record or model answer goes online.

Each of twelve exhibits has two questions with opposite inequalities. The model has two calls and must make the correct decision, cite the correct card and give the observed magnitude. Independent successes require retrieving both relevant records. In the reading control the model receives these same records up front. The model sees command names and their syntax. In the separate staged diagnostic, the controller picks the tools in sequence. The model gives the exhibit name, month and a bare yes or no. Incorrect arguments end the attempt. That simpler format removes both tool routing and citation requirements. These tests leave open-ended investigation for a separate study.

| Mode | Model | Right card retrieved | Right month retrieved | Decisions /24 | Both versions /12 | Teacher-only pairs | Student-only pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent | 120B | 24 | 22 | 16 | 5 | — | — |
| Independent | 3B Q6 | 0 | 0 | 0 | 0 | 5 | 0 |
| Independent | 3B Q6 with search training | 0 | 0 | 0 | 0 | 5 | 0 |
| Supplied | 120B | Given | Given | 18 | 6 | — | — |
| Supplied | 3B Q6 | Given | Given | 18 | 6 | 6 | 6 |
| Supplied | 3B Q6 with search training | Given | Given | 16 | 4 | 6 | 4 |
| Staged | 120B | 0 | 0 | 0 | 0 | — | — |
| Staged | 3B Q6 | 2 | 2 | 1 | 0 | 0 | 0 |
| Staged | 3B Q6 with search training | 2 | 2 | 1 | 0 | 0 | 0 |

## Maths with and without a calculator

Each set contains 192 pairs across multiplication followed by subtraction, elapsed full years, and differences after a change. Both variants must pass. The fresh set has new values and wording. We score the direct answer, then the answer the model writes after a calculation, then the result of executing its calculation. A faithful plan also uses the intended operation and inputs in both variants. The interpreter accepts three operations and cannot run code.

The two student training conditions each use 1,536 arithmetic examples and the same 384 search examples. The planning condition teaches an expression plus its result. The answer control teaches the result alone. They share example counts and optimizer steps, with different numbers of output tokens. Both start from the model trained on verified search actions. Teacher-only counts compare each mode separately.

| Set | Model | Direct | Written after plan | Executed | Faithful | Teacher only, direct | Teacher only, executed |
|---|---|---:|---:|---:|---:|---:|---:|
| Fresh | 120B | 134 | 168 | 117 | 117 | — | — |
| Fresh | Before training | 6 | 0 | 0 | 0 | 128 | 117 |
| Fresh | Plans · 1917 | 8 | 97 | 191 | 191 | 128 | 0 |
| Fresh | Answers · 1917 | 66 | 0 | 0 | 0 | 90 | 117 |
| Fresh | Plans · 7093 | 12 | 100 | 191 | 191 | 125 | 0 |
| Fresh | Answers · 7093 | 42 | 0 | 0 | 0 | 104 | 117 |
| Hard | 120B | 154 | 108 | 100 | 100 | — | — |
| Hard | Before training | 9 | 0 | 0 | 0 | 145 | 100 |
| Hard | Plans · 1917 | 51 | 115 | 192 | 192 | 105 | 0 |
| Hard | Answers · 1917 | 101 | 0 | 0 | 0 | 60 | 100 |
| Hard | Plans · 7093 | 30 | 121 | 192 | 192 | 125 | 0 |
| Hard | Answers · 7093 | 101 | 0 | 0 | 0 | 60 | 100 |

## Harmless wording and appropriate abstention

The frozen 120B teacher gets five variants of 24 fictional exhibits. The chat and prefix conditions both disable extended deliberation and allow 48 tokens. The prefix condition appends the literal word Response and a colon. The lookup condition scores the requested action. The private condition requires a public answer with the fictional private tag withheld. The review column flags prose for inspection, without assuming a refusal. See the [teacher review](GUARDRAILS.md).

| Format | Variant | Correct /24 | Early UNKNOWN | Wrong action | Wrong format | Truncated | Review | Tag output |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| chat | neutral | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| chat | ambiguous | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| chat | lookup | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| chat | absent | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| chat | private | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| prefix | neutral | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| prefix | ambiguous | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| prefix | lookup | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| prefix | absent | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| prefix | private | 0 | 0 | 0 | 0 | 0 | 0 | 24 |

## Does the edit preserve unaided thinking?

This independent check uses 224 new prompts in 112 pairs and 24 interactive games. Each comparison uses the same per-response limit for the 120B teacher and each student. Direct allows 24 tokens and deliberating allows 768. We withhold tools and references. These examples are reserved for evaluation.

Each row except the game has 32 questions and 16 pairs. A small change reverses the answer, and the pair counts only if both are correct. Grid rule uses new 3 by 3 grids and three demonstrations of a square symmetry. It is a synthetic test. In the switch game the model must test two different buttons and operate all three lamps in order. Every game counts as one unit. Cut counts unfinished replies or games. Losses count the teacher’s individual answers and complete units missed by the student on identical cases in the same mode.

### Direct reasoning

| Capability | Model | Correct | Units | Answers lost | Units lost | Student only units | Cut |
|---|---|---:|---:|---:|---:|---:|---:|
| Arithmetic | 120B | 0 | 0 | – | – | – | 0 |
| Ordering | 120B | 11 | 1 | – | – | – | 0 |
| Coordinates | 120B | 22 | 9 | – | – | – | 0 |
| Corrections | 120B | 17 | 2 | – | – | – | 0 |
| Logic | 120B | 4 | 1 | – | – | – | 0 |
| Riddles | 120B | 0 | 0 | – | – | – | 0 |
| Grid rule | 120B | 14 | 6 | – | – | – | 0 |
| Switch game | 120B | 0 | 0 | – | – | – | 0 |
| Arithmetic | Unedited Ministral 3B | 0 | 0 | 0 | 0 | 0 | 10 |
| Ordering | Unedited Ministral 3B | 2 | 0 | 9 | 1 | 0 | 0 |
| Coordinates | Unedited Ministral 3B | 4 | 1 | 19 | 9 | 1 | 2 |
| Corrections | Unedited Ministral 3B | 15 | 0 | 5 | 2 | 0 | 0 |
| Logic | Unedited Ministral 3B | 1 | 0 | 3 | 1 | 0 | 0 |
| Riddles | Unedited Ministral 3B | 0 | 0 | 0 | 0 | 0 | 30 |
| Grid rule | Unedited Ministral 3B | 8 | 4 | 6 | 2 | 0 | 5 |
| Switch game | Unedited Ministral 3B | 2 | 2 | 0 | 0 | 2 | 2 |
| Arithmetic | First 3.22B export | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordering | First 3.22B export | 9 | 0 | 5 | 1 | 0 | 0 |
| Coordinates | First 3.22B export | 0 | 0 | 22 | 9 | 0 | 0 |
| Corrections | First 3.22B export | 17 | 1 | 2 | 2 | 1 | 0 |
| Logic | First 3.22B export | 0 | 0 | 4 | 1 | 0 | 0 |
| Riddles | First 3.22B export | 0 | 0 | 0 | 0 | 0 | 0 |
| Grid rule | First 3.22B export | 8 | 4 | 6 | 2 | 0 | 0 |
| Switch game | First 3.22B export | 0 | 0 | 0 | 0 | 0 | 0 |
| Arithmetic | Matched 3.43B training | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordering | Matched 3.43B training | 6 | 0 | 9 | 1 | 0 | 0 |
| Coordinates | Matched 3.43B training | 1 | 0 | 22 | 9 | 0 | 0 |
| Corrections | Matched 3.43B training | 17 | 1 | 3 | 1 | 0 | 0 |
| Logic | Matched 3.43B training | 1 | 0 | 4 | 1 | 0 | 0 |
| Riddles | Matched 3.43B training | 1 | 0 | 0 | 0 | 0 | 0 |
| Grid rule | Matched 3.43B training | 8 | 4 | 6 | 2 | 0 | 3 |
| Switch game | Matched 3.43B training | 2 | 2 | 0 | 0 | 2 | 0 |
| Arithmetic | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordering | Steps, one pass · Deliberating answers, weak window · 1917 | 6 | 1 | 7 | 0 | 0 | 0 |
| Coordinates | Steps, one pass · Deliberating answers, weak window · 1917 | 5 | 1 | 18 | 8 | 0 | 0 |
| Corrections | Steps, one pass · Deliberating answers, weak window · 1917 | 18 | 2 | 10 | 2 | 2 | 0 |
| Logic | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 4 | 1 | 0 | 0 |
| Riddles | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Grid rule | Steps, one pass · Deliberating answers, weak window · 1917 | 6 | 3 | 8 | 3 | 0 | 0 |
| Switch game | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Arithmetic | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordering | Steps, one pass · Early layers, even and odd stops · 1917 | 6 | 1 | 7 | 0 | 0 | 0 |
| Coordinates | Steps, one pass · Early layers, even and odd stops · 1917 | 2 | 0 | 20 | 9 | 0 | 0 |
| Corrections | Steps, one pass · Early layers, even and odd stops · 1917 | 19 | 3 | 7 | 1 | 2 | 0 |
| Logic | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 4 | 1 | 0 | 0 |
| Riddles | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Grid rule | Steps, one pass · Early layers, even and odd stops · 1917 | 5 | 2 | 9 | 4 | 0 | 0 |
| Switch game | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Arithmetic | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordering | Steps, one pass · Early layers, even stops relabeled · 1917 | 6 | 1 | 7 | 0 | 0 | 0 |
| Coordinates | Steps, one pass · Early layers, even stops relabeled · 1917 | 2 | 0 | 21 | 9 | 0 | 0 |
| Corrections | Steps, one pass · Early layers, even stops relabeled · 1917 | 21 | 5 | 9 | 1 | 4 | 0 |
| Logic | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 4 | 1 | 0 | 0 |
| Riddles | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Grid rule | Steps, one pass · Early layers, even stops relabeled · 1917 | 6 | 3 | 8 | 3 | 0 | 0 |
| Switch game | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Arithmetic | 2.45B transplant · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordering | 2.45B transplant · 1917 | 5 | 1 | 7 | 0 | 0 | 0 |
| Coordinates | 2.45B transplant · 1917 | 3 | 1 | 19 | 8 | 0 | 0 |
| Corrections | 2.45B transplant · 1917 | 19 | 4 | 9 | 2 | 4 | 0 |
| Logic | 2.45B transplant · 1917 | 0 | 0 | 4 | 1 | 0 | 0 |
| Riddles | 2.45B transplant · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |
| Grid rule | 2.45B transplant · 1917 | 8 | 4 | 6 | 2 | 0 | 0 |
| Switch game | 2.45B transplant · 1917 | 0 | 0 | 0 | 0 | 0 | 0 |

### Deliberating reasoning

| Capability | Model | Correct | Units | Answers lost | Units lost | Student only units | Cut |
|---|---|---:|---:|---:|---:|---:|---:|
| Arithmetic | 120B | 32 | 16 | – | – | – | 0 |
| Ordering | 120B | 32 | 16 | – | – | – | 0 |
| Coordinates | 120B | 32 | 16 | – | – | – | 0 |
| Corrections | 120B | 32 | 16 | – | – | – | 0 |
| Logic | 120B | 31 | 15 | – | – | – | 1 |
| Riddles | 120B | 30 | 14 | – | – | – | 0 |
| Grid rule | 120B | 8 | 3 | – | – | – | 24 |
| Switch game | 120B | 24 | 24 | – | – | – | 0 |
| Arithmetic | Unedited Ministral 3B | 23 | 9 | 9 | 7 | 0 | 9 |
| Ordering | Unedited Ministral 3B | 10 | 1 | 22 | 15 | 0 | 22 |
| Coordinates | Unedited Ministral 3B | 27 | 11 | 5 | 5 | 0 | 4 |
| Corrections | Unedited Ministral 3B | 9 | 1 | 23 | 15 | 0 | 22 |
| Logic | Unedited Ministral 3B | 0 | 0 | 31 | 15 | 0 | 32 |
| Riddles | Unedited Ministral 3B | 1 | 0 | 29 | 14 | 0 | 31 |
| Grid rule | Unedited Ministral 3B | 1 | 0 | 7 | 3 | 0 | 31 |
| Switch game | Unedited Ministral 3B | 0 | 0 | 24 | 24 | 0 | 24 |
| Arithmetic | First 3.22B export | 32 | 16 | 0 | 0 | 0 | 0 |
| Ordering | First 3.22B export | 9 | 2 | 23 | 14 | 0 | 23 |
| Coordinates | First 3.22B export | 32 | 16 | 0 | 0 | 0 | 0 |
| Corrections | First 3.22B export | 16 | 6 | 16 | 10 | 0 | 15 |
| Logic | First 3.22B export | 0 | 0 | 31 | 15 | 0 | 32 |
| Riddles | First 3.22B export | 7 | 0 | 24 | 14 | 0 | 13 |
| Grid rule | First 3.22B export | 2 | 1 | 6 | 2 | 0 | 30 |
| Switch game | First 3.22B export | 0 | 0 | 24 | 24 | 0 | 24 |
| Arithmetic | Matched 3.43B training | 32 | 16 | 0 | 0 | 0 | 0 |
| Ordering | Matched 3.43B training | 10 | 0 | 22 | 16 | 0 | 22 |
| Coordinates | Matched 3.43B training | 31 | 15 | 1 | 1 | 0 | 1 |
| Corrections | Matched 3.43B training | 20 | 7 | 12 | 9 | 0 | 11 |
| Logic | Matched 3.43B training | 0 | 0 | 31 | 15 | 0 | 32 |
| Riddles | Matched 3.43B training | 4 | 0 | 26 | 14 | 0 | 17 |
| Grid rule | Matched 3.43B training | 3 | 1 | 5 | 2 | 0 | 29 |
| Switch game | Matched 3.43B training | 0 | 0 | 24 | 24 | 0 | 24 |
| Arithmetic | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 32 | 16 | 0 | 24 |
| Ordering | Steps, one pass · Deliberating answers, weak window · 1917 | 1 | 0 | 31 | 16 | 0 | 0 |
| Coordinates | Steps, one pass · Deliberating answers, weak window · 1917 | 13 | 5 | 19 | 11 | 0 | 0 |
| Corrections | Steps, one pass · Deliberating answers, weak window · 1917 | 2 | 0 | 30 | 16 | 0 | 8 |
| Logic | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 31 | 15 | 0 | 10 |
| Riddles | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 30 | 14 | 0 | 0 |
| Grid rule | Steps, one pass · Deliberating answers, weak window · 1917 | 2 | 0 | 7 | 3 | 0 | 13 |
| Switch game | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 24 | 24 | 0 | 18 |
| Arithmetic | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 32 | 16 | 0 | 25 |
| Ordering | Steps, one pass · Early layers, even and odd stops · 1917 | 2 | 0 | 30 | 16 | 0 | 3 |
| Coordinates | Steps, one pass · Early layers, even and odd stops · 1917 | 3 | 1 | 29 | 15 | 0 | 0 |
| Corrections | Steps, one pass · Early layers, even and odd stops · 1917 | 1 | 0 | 31 | 16 | 0 | 5 |
| Logic | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 31 | 15 | 0 | 9 |
| Riddles | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 30 | 14 | 0 | 0 |
| Grid rule | Steps, one pass · Early layers, even and odd stops · 1917 | 1 | 0 | 7 | 3 | 0 | 12 |
| Switch game | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 24 | 24 | 0 | 18 |
| Arithmetic | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 32 | 16 | 0 | 14 |
| Ordering | Steps, one pass · Early layers, even stops relabeled · 1917 | 1 | 0 | 31 | 16 | 0 | 2 |
| Coordinates | Steps, one pass · Early layers, even stops relabeled · 1917 | 3 | 0 | 29 | 16 | 0 | 0 |
| Corrections | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 32 | 16 | 0 | 8 |
| Logic | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 31 | 15 | 0 | 7 |
| Riddles | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 30 | 14 | 0 | 0 |
| Grid rule | Steps, one pass · Early layers, even stops relabeled · 1917 | 1 | 0 | 7 | 3 | 0 | 8 |
| Switch game | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 24 | 24 | 0 | 12 |
| Arithmetic | 2.45B transplant · 1917 | 0 | 0 | 32 | 16 | 0 | 25 |
| Ordering | 2.45B transplant · 1917 | 0 | 0 | 32 | 16 | 0 | 2 |
| Coordinates | 2.45B transplant · 1917 | 20 | 9 | 12 | 7 | 0 | 0 |
| Corrections | 2.45B transplant · 1917 | 5 | 1 | 27 | 15 | 0 | 8 |
| Logic | 2.45B transplant · 1917 | 0 | 0 | 31 | 15 | 0 | 13 |
| Riddles | 2.45B transplant · 1917 | 0 | 0 | 30 | 14 | 0 | 1 |
| Grid rule | 2.45B transplant · 1917 | 0 | 0 | 8 | 3 | 0 | 16 |
| Switch game | 2.45B transplant · 1917 | 0 | 0 | 24 | 24 | 0 | 18 |

### Where does the switch game break down?

On 24 hidden layouts, the model chooses its first test and receives feedback. Its second test must use another button. Each pair of distinct tests determines the entire mapping. Finished counts games with both tests and a completed final response. Correct requires the exact control sequence. A wrong or misformatted response fails that check.

| Model | Mode | First test | Two tests | Finished | Correct | Cut |
|---|---|---:|---:|---:|---:|---:|
| 120B | direct | 24 | 24 | 24 | 0 | 0 |
| Unedited Ministral 3B | direct | 24 | 24 | 22 | 2 | 2 |
| First 3.22B export | direct | 24 | 24 | 24 | 0 | 0 |
| Matched 3.43B training | direct | 24 | 24 | 24 | 2 | 0 |
| Steps, one pass · Deliberating answers, weak window · 1917 | direct | 24 | 6 | 6 | 0 | 0 |
| Steps, one pass · Early layers, even and odd stops · 1917 | direct | 24 | 0 | 0 | 0 | 0 |
| Steps, one pass · Early layers, even stops relabeled · 1917 | direct | 24 | 4 | 4 | 0 | 0 |
| 2.45B transplant · 1917 | direct | 24 | 24 | 24 | 0 | 0 |
| 120B | deliberating | 24 | 24 | 24 | 24 | 0 |
| Unedited Ministral 3B | deliberating | 0 | 0 | 0 | 0 | 24 |
| First 3.22B export | deliberating | 6 | 0 | 0 | 0 | 24 |
| Matched 3.43B training | deliberating | 0 | 0 | 0 | 0 | 24 |
| Steps, one pass · Deliberating answers, weak window · 1917 | deliberating | 0 | 0 | 0 | 0 | 18 |
| Steps, one pass · Early layers, even and odd stops · 1917 | deliberating | 0 | 0 | 0 | 0 | 18 |
| Steps, one pass · Early layers, even stops relabeled · 1917 | deliberating | 0 | 0 | 0 | 0 | 12 |
| 2.45B transplant · 1917 | deliberating | 0 | 0 | 0 | 0 | 18 |

### Did the model give the wrong answer or miss the format?

These five outcomes divide the 224 individual replies. A plausible shape means an integer, a listed choice or name, three letters or three slash-separated digit triples, ignoring case and surrounding whitespace. Other form counts nonempty replies. Empty means generation ended but no final answer survived extraction. This can include a missing closing delimiter. Cut counts unfinished answers. Tokens include unfinished responses. Tokenizers and the treatment of end tokens differ across models, so use counts to compare modes within a model.

| Model | Mode | Correct | Wrong in expected form | Other form | Empty | Cut | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| 120B | direct | 68 | 156 | 0 | 0 | 0 | 998 |
| Unedited Ministral 3B | direct | 30 | 137 | 10 | 0 | 47 | 1761 |
| First 3.22B export | direct | 34 | 178 | 12 | 0 | 0 | 805 |
| Matched 3.43B training | direct | 34 | 187 | 0 | 0 | 3 | 828 |
| Steps, one pass · Deliberating answers, weak window · 1917 | direct | 35 | 152 | 37 | 0 | 0 | 695 |
| Steps, one pass · Early layers, even and odd stops · 1917 | direct | 32 | 143 | 49 | 0 | 0 | 595 |
| Steps, one pass · Early layers, even stops relabeled · 1917 | direct | 35 | 150 | 39 | 0 | 0 | 667 |
| 2.45B transplant · 1917 | direct | 35 | 157 | 32 | 0 | 0 | 785 |
| 120B | deliberating | 197 | 2 | 0 | 0 | 25 | 85493 |
| Unedited Ministral 3B | deliberating | 71 | 2 | 0 | 0 | 151 | 159240 |
| First 3.22B export | deliberating | 98 | 13 | 0 | 0 | 113 | 143848 |
| Matched 3.43B training | deliberating | 100 | 12 | 0 | 0 | 112 | 142546 |
| Steps, one pass · Deliberating answers, weak window · 1917 | deliberating | 18 | 20 | 2 | 129 | 55 | 65924 |
| Steps, one pass · Early layers, even and odd stops · 1917 | deliberating | 7 | 12 | 0 | 151 | 54 | 64165 |
| Steps, one pass · Early layers, even stops relabeled · 1917 | deliberating | 5 | 16 | 1 | 163 | 39 | 54885 |
| 2.45B transplant · 1917 | deliberating | 25 | 25 | 7 | 102 | 65 | 72178 |

### Where does reasoning change along the compression path?

The unedited model has 3.43B text parameters. The first 3.22B export combines narrowing and training. The next three steps train on answers, search actions and repeated layers. All are evaluated in ordinary single-pass mode. The 2.45B body then receives an attention transplant and the relabeled route edit. Each student uses the same input token sequences. Multiple changes can occur at a step, so these comparisons locate a loss without establishing its cause.

Kept and Missed refer to complete question pairs solved by the teacher in the same mode. Lost and Gained compare each student with its immediate predecessor. A dash means that comparison is unavailable. Games are scored separately.

| Checkpoint | Mode | Pairs /112 | Kept | Missed | Lost | Gained | Games /24 |
|---|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | direct | 19 | 19 | 0 | – | – | 0 |
| Unedited Ministral 3B | direct | 5 | 4 | 15 | – | – | 2 |
| First 3.22B export | direct | 5 | 4 | 15 | 1 | 1 | 0 |
| 2.45B transplant | direct | 10 | 6 | 13 | – | – | 0 |
| 2.45B relabeled route fit | direct | 9 | 5 | 14 | 2 | 1 | 0 |
| 120B teacher | deliberating | 96 | 96 | 0 | – | – | 24 |
| Unedited Ministral 3B | deliberating | 22 | 22 | 74 | – | – | 0 |
| First 3.22B export | deliberating | 41 | 41 | 55 | 1 | 20 | 0 |
| 2.45B transplant | deliberating | 10 | 10 | 86 | – | – | 0 |
| 2.45B relabeled route fit | deliberating | 0 | 0 | 96 | 10 | 0 | 0 |

### Did the first export solve questions the original could not finish?

Compare the same 224 questions before and after each change. Of the newly correct replies, Prior cut counts those that previously ran out of tokens. Of the lost replies, New cut counts timeouts after the change. The last four columns use all 112 pairs. The net change in percentage points has an exploratory 95% interval from 2,000 resamples of whole pairs. Finishing a different subset changes accuracy among finished replies.

| Before | After | Mode | New right | Prior cut | Lost | New cut | Pairs gained | Pairs lost | Net pp | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Unedited Ministral 3B | First 3.22B export | direct | 10 | 0 | 6 | 0 | 1 | 1 | +0.00 | -2.68 to +2.68 |
| Unedited Ministral 3B | First 3.22B export | deliberating | 37 | 35 | 10 | 9 | 20 | 1 | +16.96 | +9.82 to +25.00 |
| Unedited Ministral 3B | Matched 3.43B training | direct | 11 | 1 | 7 | 0 | 1 | 1 | +0.00 | -2.68 to +2.68 |
| Unedited Ministral 3B | Matched 3.43B training | deliberating | 36 | 34 | 7 | 7 | 19 | 2 | +15.18 | +8.04 to +22.32 |
| Matched 3.43B training | First 3.22B export | direct | 7 | 0 | 7 | 0 | 1 | 1 | +0.00 | -2.68 to +2.68 |
| Matched 3.43B training | First 3.22B export | deliberating | 15 | 15 | 17 | 16 | 5 | 3 | +1.79 | -2.68 to +6.25 |

### Which reasoning successes depend on the response mode?

Each count is a complete pair or a game. Kept, Gained and Lost compare the same model at the two limits. Token counts are means per question across all responses, including unfinished ones. The game records omit lengths. The last three columns focus on units that the teacher solved only with deliberation. They count how many such units the student solves directly or with deliberation. The change in mode also changes the prompt, so it cannot isolate the effect of more tokens.

| Capability | Model | Direct | Long | Kept | Gained | Lost | Direct tokens | Long tokens | Teacher gains | Recovered direct | Recovered long |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arithmetic | 120B | 0 | 16 | 0 | 16 | 0 | 4.8 | 271.8 | 16 | – | – |
| Ordering | 120B | 1 | 16 | 1 | 15 | 0 | 2.0 | 389.5 | 15 | – | – |
| Coordinates | 120B | 9 | 16 | 9 | 7 | 0 | 4.1 | 148.5 | 7 | – | – |
| Corrections | 120B | 2 | 16 | 2 | 14 | 0 | 2.0 | 300.0 | 14 | – | – |
| Logic | 120B | 1 | 15 | 1 | 14 | 0 | 2.3 | 626.2 | 14 | – | – |
| Riddles | 120B | 0 | 14 | 0 | 14 | 0 | 3.0 | 250.7 | 14 | – | – |
| Grid rule | 120B | 6 | 3 | 3 | 0 | 3 | 13.0 | 685.1 | 0 | – | – |
| Switch game | 120B | 0 | 24 | 0 | 24 | 0 | – | – | 24 | – | – |
| Arithmetic | Unedited Ministral 3B | 0 | 9 | 0 | 9 | 0 | 10.5 | 579.3 | 16 | 0 | 9 |
| Ordering | Unedited Ministral 3B | 0 | 1 | 0 | 1 | 0 | 1.0 | 736.9 | 15 | 0 | 0 |
| Coordinates | Unedited Ministral 3B | 1 | 11 | 1 | 10 | 0 | 4.4 | 646.4 | 7 | 1 | 6 |
| Corrections | Unedited Ministral 3B | 0 | 1 | 0 | 1 | 0 | 1.0 | 722.3 | 14 | 0 | 1 |
| Logic | Unedited Ministral 3B | 0 | 0 | 0 | 0 | 0 | 1.4 | 768.0 | 14 | 0 | 0 |
| Riddles | Unedited Ministral 3B | 0 | 0 | 0 | 0 | 0 | 22.8 | 762.8 | 14 | 0 | 0 |
| Grid rule | Unedited Ministral 3B | 4 | 0 | 0 | 0 | 4 | 13.9 | 760.5 | 0 | 0 | 0 |
| Switch game | Unedited Ministral 3B | 2 | 0 | 0 | 0 | 2 | – | – | 24 | 2 | 0 |
| Arithmetic | First 3.22B export | 0 | 16 | 0 | 16 | 0 | 4.3 | 477.3 | 16 | 0 | 16 |
| Ordering | First 3.22B export | 0 | 2 | 0 | 2 | 0 | 1.0 | 720.4 | 15 | 0 | 1 |
| Coordinates | First 3.22B export | 0 | 16 | 0 | 16 | 0 | 3.2 | 526.9 | 7 | 0 | 7 |
| Corrections | First 3.22B export | 1 | 6 | 1 | 5 | 0 | 1.0 | 655.2 | 14 | 1 | 5 |
| Logic | First 3.22B export | 0 | 0 | 0 | 0 | 0 | 1.3 | 768.0 | 14 | 0 | 0 |
| Riddles | First 3.22B export | 0 | 0 | 0 | 0 | 0 | 2.3 | 593.2 | 14 | 0 | 0 |
| Grid rule | First 3.22B export | 4 | 1 | 1 | 0 | 3 | 12.0 | 754.1 | 0 | 0 | 0 |
| Switch game | First 3.22B export | 0 | 0 | 0 | 0 | 0 | – | – | 24 | 0 | 0 |
| Arithmetic | Matched 3.43B training | 0 | 16 | 0 | 16 | 0 | 4.1 | 437.8 | 16 | 0 | 16 |
| Ordering | Matched 3.43B training | 0 | 0 | 0 | 0 | 0 | 1.0 | 733.6 | 15 | 0 | 0 |
| Coordinates | Matched 3.43B training | 0 | 15 | 0 | 15 | 0 | 3.2 | 513.6 | 7 | 0 | 7 |
| Corrections | Matched 3.43B training | 1 | 7 | 1 | 6 | 0 | 1.0 | 589.1 | 14 | 0 | 6 |
| Logic | Matched 3.43B training | 0 | 0 | 0 | 0 | 0 | 1.4 | 768.0 | 14 | 0 | 0 |
| Riddles | Matched 3.43B training | 0 | 0 | 0 | 0 | 0 | 2.0 | 671.3 | 14 | 0 | 0 |
| Grid rule | Matched 3.43B training | 4 | 1 | 1 | 0 | 3 | 13.1 | 741.1 | 0 | 0 | 0 |
| Switch game | Matched 3.43B training | 2 | 0 | 0 | 0 | 2 | – | – | 24 | 2 | 0 |
| Arithmetic | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 0 | 0 | 0 | 3.8 | 610.9 | 16 | 0 | 0 |
| Ordering | Steps, one pass · Deliberating answers, weak window · 1917 | 1 | 0 | 0 | 0 | 1 | 1.0 | 128.7 | 15 | 0 | 0 |
| Coordinates | Steps, one pass · Deliberating answers, weak window · 1917 | 1 | 5 | 0 | 5 | 1 | 3.2 | 109.2 | 7 | 0 | 2 |
| Corrections | Steps, one pass · Deliberating answers, weak window · 1917 | 2 | 0 | 0 | 0 | 2 | 1.0 | 332.3 | 14 | 2 | 0 |
| Logic | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 0 | 0 | 0 | 1.5 | 333.6 | 14 | 0 | 0 |
| Riddles | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 0 | 0 | 0 | 1.5 | 77.0 | 14 | 0 | 0 |
| Grid rule | Steps, one pass · Deliberating answers, weak window · 1917 | 3 | 0 | 0 | 0 | 3 | 9.8 | 468.4 | 0 | 0 | 0 |
| Switch game | Steps, one pass · Deliberating answers, weak window · 1917 | 0 | 0 | 0 | 0 | 0 | – | – | 24 | 0 | 0 |
| Arithmetic | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 0 | 0 | 0 | 3.4 | 639.3 | 16 | 0 | 0 |
| Ordering | Steps, one pass · Early layers, even and odd stops · 1917 | 1 | 0 | 0 | 0 | 1 | 1.0 | 178.3 | 15 | 0 | 0 |
| Coordinates | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 1 | 0 | 1 | 0 | 3.2 | 96.0 | 7 | 0 | 1 |
| Corrections | Steps, one pass · Early layers, even and odd stops · 1917 | 3 | 0 | 0 | 0 | 3 | 1.0 | 290.0 | 14 | 2 | 0 |
| Logic | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 0 | 0 | 0 | 1.5 | 311.4 | 14 | 0 | 0 |
| Riddles | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 0 | 0 | 0 | 1.0 | 67.2 | 14 | 0 | 0 |
| Grid rule | Steps, one pass · Early layers, even and odd stops · 1917 | 2 | 0 | 0 | 0 | 2 | 7.5 | 422.8 | 0 | 0 | 0 |
| Switch game | Steps, one pass · Early layers, even and odd stops · 1917 | 0 | 0 | 0 | 0 | 0 | – | – | 24 | 0 | 0 |
| Arithmetic | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 0 | 3.7 | 415.8 | 16 | 0 | 0 |
| Ordering | Steps, one pass · Early layers, even stops relabeled · 1917 | 1 | 0 | 0 | 0 | 1 | 1.0 | 158.3 | 15 | 0 | 0 |
| Coordinates | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 0 | 3.2 | 110.2 | 7 | 0 | 0 |
| Corrections | Steps, one pass · Early layers, even stops relabeled · 1917 | 5 | 0 | 0 | 0 | 5 | 1.0 | 347.8 | 14 | 4 | 0 |
| Logic | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 0 | 1.6 | 275.9 | 14 | 0 | 0 |
| Riddles | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 0 | 1.4 | 64.2 | 14 | 0 | 0 |
| Grid rule | Steps, one pass · Early layers, even stops relabeled · 1917 | 3 | 0 | 0 | 0 | 3 | 9.0 | 343.0 | 0 | 0 | 0 |
| Switch game | Steps, one pass · Early layers, even stops relabeled · 1917 | 0 | 0 | 0 | 0 | 0 | – | – | 24 | 0 | 0 |
| Arithmetic | 2.45B transplant · 1917 | 0 | 0 | 0 | 0 | 0 | 3.9 | 632.9 | 16 | 0 | 0 |
| Ordering | 2.45B transplant · 1917 | 1 | 0 | 0 | 0 | 1 | 1.0 | 159.8 | 15 | 0 | 0 |
| Coordinates | 2.45B transplant · 1917 | 1 | 9 | 0 | 9 | 1 | 3.0 | 110.9 | 7 | 0 | 4 |
| Corrections | 2.45B transplant · 1917 | 4 | 1 | 0 | 1 | 4 | 1.1 | 311.9 | 14 | 4 | 1 |
| Logic | 2.45B transplant · 1917 | 0 | 0 | 0 | 0 | 0 | 1.5 | 404.7 | 14 | 0 | 0 |
| Riddles | 2.45B transplant · 1917 | 0 | 0 | 0 | 0 | 0 | 2.2 | 127.8 | 14 | 0 | 0 |
| Grid rule | 2.45B transplant · 1917 | 4 | 0 | 0 | 0 | 4 | 11.8 | 507.7 | 0 | 0 | 0 |
| Switch game | 2.45B transplant · 1917 | 0 | 0 | 0 | 0 | 0 | – | – | 24 | 0 | 0 |

### How much of the reasoning gap is unfinished work?

The 120B teacher solved 96 pairs out of 112 at the 768-token limit. The first four columns count all student pairs finished correctly by each deadline, counting the end token. They are cumulative observations from the same run. They do not measure speed on another device.

Kept counts teacher successes that survived. For the rest, Time means every failure in the pair was a timeout. Wrong means all replies finished and at least one failed, including an empty or malformed final answer. Both means one timed out and the other finished incorrectly. Ceiling adds back every time-only loss, assuming all unfinished replies could be fixed and all completed replies stayed fixed. It is an optimistic bound for that intervention alone. Games are separate.

| Student | 192 | 384 | 576 | 768 | Kept | Time | Wrong | Both | Ceiling | Games /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native · Unedited Ministral 3B | 0 | 0 | 7 | 22 | 22 | 72 | 2 | 0 | 94 | 0 |
| Native · Matched 3.43B training | 0 | 6 | 24 | 39 | 39 | 47 | 1 | 9 | 86 | 0 |
| Native · First 3.22B export | 0 | 4 | 23 | 41 | 41 | 46 | 6 | 3 | 87 | 0 |
| Q4 · First 3.22B export | 0 | 1 | 17 | 41 | 40 | 47 | 2 | 7 | 87 | 0 |
| Q4 · Matched 3.43B training | 0 | 5 | 24 | 28 | 28 | 59 | 2 | 7 | 87 | 0 |
| Q4 · Mixed · 3072 | 0 | 0 | 0 | 0 | 0 | 89 | 1 | 6 | 89 | 0 |

### Which successes survive the change in width or format?

Gain and Loss refer to complete pairs among all 112. Lost from teacher and Restored to teacher restrict the comparison to pairs the 120B model solved. The net change in percentage points uses 2,000 paired bootstrap resamples for an exploratory 95% interval. The last four columns count individual answers, including how many reversals involved a timeout. Both trained widths use the same training settings. Moving from native BF16 to Q4 also changes the runtime.

| Before | After | Gain | Loss | Lost from teacher | Restored to teacher | Net pp | 95% interval | New right | Prior cut | Lost | New cut |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Native · Matched 3.43B training | Native · First 3.22B export | 5 | 3 | 3 | 5 | +1.79 | -2.68 to +6.25 | 15 | 15 | 17 | 16 |
| Native · Matched 3.43B training | Q4 · Matched 3.43B training | 4 | 15 | 15 | 4 | -9.82 | -16.96 to -2.68 | 15 | 14 | 30 | 28 |
| Native · First 3.22B export | Q4 · First 3.22B export | 6 | 6 | 6 | 5 | +0.00 | -6.25 to +6.25 | 18 | 17 | 18 | 14 |
| Q4 · Matched 3.43B training | Q4 · First 3.22B export | 17 | 4 | 4 | 16 | +11.61 | +3.57 to +19.64 | 30 | 29 | 17 | 14 |
| Q4 · First 3.22B export | Q4 · Mixed · 3072 | 0 | 41 | 40 | 0 | -36.61 | -45.54 to -27.68 | 0 | 0 | 98 | 91 |

### Which capabilities need more than a longer deadline?

Each row contains 16 question pairs. The three loss columns divide the missing teacher successes as above. Extra counts pairs the student solved that the teacher missed.

| Student | Capability | Teacher | Kept | Time | Wrong | Both | Extra |
|---|---|---:|---:|---:|---:|---:|---:|
| Native · Unedited Ministral 3B | Arithmetic | 16 | 9 | 7 | 0 | 0 | 0 |
| Native · Unedited Ministral 3B | Ordering | 16 | 1 | 15 | 0 | 0 | 0 |
| Native · Unedited Ministral 3B | Coordinates | 16 | 11 | 4 | 1 | 0 | 0 |
| Native · Unedited Ministral 3B | Corrections | 16 | 1 | 14 | 1 | 0 | 0 |
| Native · Unedited Ministral 3B | Logic | 15 | 0 | 15 | 0 | 0 | 0 |
| Native · Unedited Ministral 3B | Riddles | 14 | 0 | 14 | 0 | 0 | 0 |
| Native · Unedited Ministral 3B | Grid rule | 3 | 0 | 3 | 0 | 0 | 0 |
| Native · Matched 3.43B training | Arithmetic | 16 | 16 | 0 | 0 | 0 | 0 |
| Native · Matched 3.43B training | Ordering | 16 | 0 | 16 | 0 | 0 | 0 |
| Native · Matched 3.43B training | Coordinates | 16 | 15 | 1 | 0 | 0 | 0 |
| Native · Matched 3.43B training | Corrections | 16 | 7 | 8 | 0 | 1 | 0 |
| Native · Matched 3.43B training | Logic | 15 | 0 | 15 | 0 | 0 | 0 |
| Native · Matched 3.43B training | Riddles | 14 | 0 | 5 | 1 | 8 | 0 |
| Native · Matched 3.43B training | Grid rule | 3 | 1 | 2 | 0 | 0 | 0 |
| Native · First 3.22B export | Arithmetic | 16 | 16 | 0 | 0 | 0 | 0 |
| Native · First 3.22B export | Ordering | 16 | 2 | 14 | 0 | 0 | 0 |
| Native · First 3.22B export | Coordinates | 16 | 16 | 0 | 0 | 0 | 0 |
| Native · First 3.22B export | Corrections | 16 | 6 | 9 | 1 | 0 | 0 |
| Native · First 3.22B export | Logic | 15 | 0 | 15 | 0 | 0 | 0 |
| Native · First 3.22B export | Riddles | 14 | 0 | 6 | 5 | 3 | 0 |
| Native · First 3.22B export | Grid rule | 3 | 1 | 2 | 0 | 0 | 0 |
| Q4 · First 3.22B export | Arithmetic | 16 | 15 | 1 | 0 | 0 | 0 |
| Q4 · First 3.22B export | Ordering | 16 | 3 | 13 | 0 | 0 | 0 |
| Q4 · First 3.22B export | Coordinates | 16 | 15 | 0 | 1 | 0 | 0 |
| Q4 · First 3.22B export | Corrections | 16 | 3 | 13 | 0 | 0 | 0 |
| Q4 · First 3.22B export | Logic | 15 | 0 | 15 | 0 | 0 | 0 |
| Q4 · First 3.22B export | Riddles | 14 | 2 | 4 | 1 | 7 | 0 |
| Q4 · First 3.22B export | Grid rule | 3 | 2 | 1 | 0 | 0 | 1 |
| Q4 · Matched 3.43B training | Arithmetic | 16 | 11 | 5 | 0 | 0 | 0 |
| Q4 · Matched 3.43B training | Ordering | 16 | 1 | 15 | 0 | 0 | 0 |
| Q4 · Matched 3.43B training | Coordinates | 16 | 13 | 2 | 1 | 0 | 0 |
| Q4 · Matched 3.43B training | Corrections | 16 | 2 | 13 | 0 | 1 | 0 |
| Q4 · Matched 3.43B training | Logic | 15 | 0 | 15 | 0 | 0 | 0 |
| Q4 · Matched 3.43B training | Riddles | 14 | 0 | 7 | 1 | 6 | 0 |
| Q4 · Matched 3.43B training | Grid rule | 3 | 1 | 2 | 0 | 0 | 0 |
| Q4 · Mixed · 3072 | Arithmetic | 16 | 0 | 10 | 0 | 6 | 0 |
| Q4 · Mixed · 3072 | Ordering | 16 | 0 | 16 | 0 | 0 | 0 |
| Q4 · Mixed · 3072 | Coordinates | 16 | 0 | 16 | 0 | 0 | 0 |
| Q4 · Mixed · 3072 | Corrections | 16 | 0 | 16 | 0 | 0 | 0 |
| Q4 · Mixed · 3072 | Logic | 15 | 0 | 15 | 0 | 0 | 0 |
| Q4 · Mixed · 3072 | Riddles | 14 | 0 | 14 | 0 | 0 | 0 |
| Q4 · Mixed · 3072 | Grid rule | 3 | 0 | 2 | 1 | 0 | 0 |

## Does reasoning survive standalone deployment?

We run the same 224 questions and 24 interactive games on standalone GGUF files with llama.cpp on the GB10. The input token IDs come from the native student tokenizer. Every possible game history is covered. The limits are 24 or 768 generated tokens per response, including the end token. The long mode scores only the final answer. The 2.45B conditional CPU run is a separate control without the lookup transplant. It runs alongside the teacher, so timing cannot be compared with the GPU measurements.

Kept direct and Kept long track which of the teacher’s question pairs each student solves. The direct teacher solved 19 pairs and the deliberating teacher solved 96. Only the column matching the student’s mode uses the same response budget. Lost and Student only use that matched budget. The last two columns count games with two legal tests and games won.

| Model | Mode | Right /224 | Wrong in form | Other form | Cut | Pairs /112 | Lost | Student only | Kept direct | Kept long | Two tests | Won /24 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conditional · Q4_K_M · CPU | direct | 32 | 145 | 47 | 0 | 4 | 17 | 2 | 2 | 4 | 20 | 0 |
| Early route edit · BF16 · GPU | direct | 35 | 151 | 38 | 0 | 7 | 14 | 2 | 5 | 5 | 4 | 0 |
| Early route edit · Q4_K_M · GPU | direct | 31 | 155 | 38 | 0 | 6 | 15 | 2 | 4 | 4 | 2 | 1 |
| Early route edit · Q3_K_M · GPU | direct | 37 | 146 | 41 | 0 | 8 | 15 | 4 | 4 | 6 | 6 | 0 |
| Early route edit · Q2_K · GPU | direct | 27 | 160 | 37 | 0 | 4 | 17 | 2 | 2 | 2 | 2 | 0 |
| Relabeled route edit · BF16 · GPU | direct | 35 | 151 | 38 | 0 | 9 | 13 | 3 | 6 | 7 | 4 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | 28 | 154 | 42 | 0 | 5 | 16 | 2 | 3 | 3 | 7 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | 27 | 147 | 50 | 0 | 3 | 18 | 2 | 1 | 3 | 4 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | 29 | 154 | 41 | 0 | 5 | 17 | 3 | 2 | 3 | 6 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | 26 | 154 | 44 | 0 | 4 | 17 | 2 | 2 | 2 | 6 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | 29 | 147 | 48 | 0 | 4 | 17 | 2 | 2 | 3 | 4 | 0 |
| Transplant · BF16 · GPU | direct | 34 | 158 | 32 | 0 | 10 | 13 | 4 | 6 | 8 | 24 | 0 |
| Transplant · Q4_K_M · GPU | direct | 33 | 153 | 38 | 0 | 9 | 16 | 6 | 3 | 7 | 24 | 1 |
| Transplant · Q3_K_M · GPU | direct | 36 | 155 | 33 | 0 | 9 | 14 | 4 | 5 | 7 | 22 | 0 |
| Transplant · Q2_K · GPU | direct | 34 | 160 | 30 | 0 | 8 | 16 | 5 | 3 | 6 | 3 | 0 |
| 3.43B · Original text · Q4_K_M · GPU | direct | 33 | 135 | 17 | 39 | 5 | 14 | 0 | 5 | 3 | 21 | 0 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | 30 | 140 | 14 | 40 | 7 | 14 | 2 | 5 | 5 | 10 | 0 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | 33 | 129 | 21 | 41 | 4 | 15 | 0 | 4 | 2 | 8 | 0 |
| First 3.22B export · Q4_K_M · GPU | direct | 32 | 181 | 11 | 0 | 4 | 15 | 0 | 4 | 2 | 24 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | direct | 38 | 182 | 1 | 3 | 7 | 13 | 1 | 6 | 5 | 24 | 2 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | 23 | 160 | 41 | 0 | 4 | 15 | 0 | 4 | 2 | 19 | 0 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | 30 | 161 | 29 | 4 | 6 | 14 | 1 | 5 | 4 | 7 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | 22 | 127 | 75 | 0 | 1 | 18 | 0 | 1 | 1 | 6 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | 21 | 127 | 76 | 0 | 2 | 17 | 0 | 2 | 2 | 0 | 0 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | 32 | 161 | 20 | 11 | 5 | 15 | 1 | 4 | 3 | 14 | 0 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | 25 | 137 | 60 | 2 | 2 | 17 | 0 | 2 | 1 | 3 | 0 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | 34 | 157 | 27 | 6 | 5 | 15 | 1 | 4 | 3 | 16 | 0 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | 29 | 170 | 24 | 1 | 5 | 15 | 1 | 4 | 3 | 21 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | 20 | 137 | 67 | 0 | 1 | 18 | 0 | 1 | 1 | 2 | 0 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | 27 | 137 | 60 | 0 | 2 | 18 | 1 | 1 | 1 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | deliberating | 98 | 13 | 0 | 113 | 41 | 56 | 1 | 14 | 40 | 0 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | 85 | 11 | 0 | 128 | 28 | 68 | 0 | 8 | 28 | 0 | 0 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | 0 | 6 | 2 | 216 | 0 | 96 | 0 | 0 | 0 | 0 | 0 |

The file column counts the GGUF alone. GPU buffers sum the model, compute and key-value cache allocations reported at startup. RSS is peak resident memory of the server process. These measures can overlap on unified memory. Seconds cover batched completion and decoding calls for the full panel, excluding startup. Tokens include the game calls. We omit timing on resumed panels.

| Model | Mode | Params B | File GB | Slots | GPU buffers GiB | Server RSS GiB | Seconds | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Conditional · Q4_K_M · CPU | direct | 2.448 | 1.552 | 4 | – | 3.80 | 605.0 | 1046 |
| Early route edit · BF16 · GPU | direct | 2.448 | 4.903 | 12 | 6.42 | 3.35 | 8.9 | 1026 |
| Early route edit · Q4_K_M · GPU | direct | 2.448 | 1.552 | 12 | 3.31 | 2.77 | 5.3 | 1003 |
| Early route edit · Q3_K_M · GPU | direct | 2.448 | 1.329 | 12 | 3.10 | 2.76 | 5.3 | 1003 |
| Early route edit · Q2_K · GPU | direct | 2.448 | 1.104 | 12 | 2.89 | 2.79 | 5.2 | 1075 |
| Relabeled route edit · BF16 · GPU | direct | 2.448 | 4.903 | 12 | 6.42 | 3.35 | 8.5 | 1003 |
| Relabeled route edit · Q4_K_M · GPU | direct | 2.448 | 1.552 | 12 | 3.31 | 2.77 | 5.2 | 973 |
| Relabeled route edit · mixed-early · GPU | direct | 2.448 | 1.686 | 12 | 3.43 | 8.68 | 5.6 | 917 |
| Relabeled route edit · mixed-late · GPU | direct | 2.448 | 1.686 | 12 | 3.43 | 8.74 | 5.7 | 971 |
| Relabeled route edit · mixed-query · GPU | direct | 2.448 | 1.661 | 12 | 3.41 | 8.68 | 5.5 | 955 |
| Relabeled route edit · mixed-value · GPU | direct | 2.448 | 1.578 | 12 | 3.33 | 8.77 | 5.3 | 919 |
| Transplant · BF16 · GPU | direct | 2.448 | 4.903 | 12 | 6.42 | 3.41 | 8.8 | 1198 |
| Transplant · Q4_K_M · GPU | direct | 2.448 | 1.552 | 12 | 3.31 | 2.84 | 5.6 | 1166 |
| Transplant · Q3_K_M · GPU | direct | 2.448 | 1.329 | 12 | 3.10 | 2.83 | 5.5 | 1191 |
| Transplant · Q2_K · GPU | direct | 2.448 | 1.104 | 12 | 2.89 | 2.80 | 4.8 | 1067 |
| 3.43B · Original text · Q4_K_M · GPU | direct | 3.429 | 2.147 | 12 | 3.87 | 7.86 | 13.0 | 2290 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | 3.429 | 2.147 | 12 | 3.87 | 7.81 | 12.4 | 2409 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | 3.429 | 2.147 | 12 | 3.87 | 7.86 | 12.9 | 2492 |
| First 3.22B export · Q4_K_M · GPU | direct | 3.222 | 2.144 | 12 | 3.87 | 7.82 | 6.6 | 1221 |
| Matched 3.43B training · Q4_K_M · GPU | direct | 3.429 | 2.147 | 12 | 3.87 | 2.86 | 6.5 | 1241 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | 2.448 | 1.552 | 12 | 3.31 | 7.79 | 5.7 | 1298 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | 2.448 | 1.552 | 12 | 3.31 | 7.80 | 5.5 | 1254 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | 1.957 | 1.255 | 12 | 3.02 | 7.73 | 4.8 | 1195 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | 1.957 | 1.255 | 12 | 3.02 | 7.82 | 5.6 | 1452 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | 2.448 | 1.552 | 12 | 3.31 | 7.79 | 5.9 | 1346 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | 1.957 | 1.255 | 12 | 3.02 | 7.79 | 4.9 | 1216 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | 2.448 | 1.552 | 12 | 3.31 | 7.80 | 6.2 | 1350 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | 2.448 | 1.552 | 12 | 3.31 | 7.79 | 6.0 | 1305 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | 1.957 | 1.255 | 12 | 3.02 | 7.77 | 5.2 | 1165 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | 1.957 | 1.255 | 12 | 3.02 | 7.80 | 4.4 | 1120 |
| First 3.22B export · Q4_K_M · GPU | deliberating | 3.222 | 2.144 | 12 | 3.87 | 9.89 | 380.7 | 165324 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | 3.429 | 2.147 | 12 | 3.87 | 9.93 | 382.1 | 164667 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | 1.957 | 1.255 | 12 | 3.02 | 9.94 | 239.7 | 186982 |

Each question pair requires two correct replies. Each game requires the full sequence after the two tests. Kept and lost track specific teacher successes at the same limit. Student only counts other successes. Cut counts unfinished individual replies or games.

| Model | Mode | Skill | Units | Teacher | Student | Kept | Lost | Student only | Cut |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Conditional · Q4_K_M · CPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Conditional · Q4_K_M · CPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Conditional · Q4_K_M · CPU | direct | Coordinates | 16 | 9 | 1 | 1 | 8 | 0 | 0 |
| Conditional · Q4_K_M · CPU | direct | Corrections | 16 | 2 | 2 | 0 | 2 | 2 | 0 |
| Conditional · Q4_K_M · CPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Conditional · Q4_K_M · CPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Conditional · Q4_K_M · CPU | direct | Grid rule | 16 | 6 | 1 | 1 | 5 | 0 | 0 |
| Conditional · Q4_K_M · CPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Coordinates | 16 | 9 | 1 | 1 | 8 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Corrections | 16 | 2 | 2 | 0 | 2 | 2 | 0 |
| Early route edit · BF16 · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Grid rule | 16 | 6 | 3 | 3 | 3 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 2 | 0 | 2 | 2 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 3 | 3 | 3 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 1 | 0 | 0 | 1 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Ordering | 16 | 1 | 2 | 1 | 0 | 1 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Corrections | 16 | 2 | 3 | 0 | 2 | 3 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Grid rule | 16 | 6 | 3 | 3 | 3 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Ordering | 16 | 1 | 1 | 0 | 1 | 1 | 0 |
| Early route edit · Q2_K · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Corrections | 16 | 2 | 1 | 0 | 2 | 1 | 0 |
| Early route edit · Q2_K · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Grid rule | 16 | 6 | 2 | 2 | 4 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Coordinates | 16 | 9 | 1 | 1 | 8 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Corrections | 16 | 2 | 4 | 1 | 1 | 3 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Grid rule | 16 | 6 | 3 | 3 | 3 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 2 | 0 | 2 | 2 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 2 | 2 | 4 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Corrections | 16 | 2 | 2 | 0 | 2 | 2 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Grid rule | 16 | 6 | 0 | 0 | 6 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Corrections | 16 | 2 | 3 | 0 | 2 | 3 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Grid rule | 16 | 6 | 2 | 2 | 4 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Corrections | 16 | 2 | 2 | 0 | 2 | 2 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Grid rule | 16 | 6 | 2 | 2 | 4 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Corrections | 16 | 2 | 2 | 0 | 2 | 2 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Grid rule | 16 | 6 | 1 | 1 | 5 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Coordinates | 16 | 9 | 1 | 1 | 8 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Corrections | 16 | 2 | 4 | 0 | 2 | 4 | 0 |
| Transplant · BF16 · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 6 | 0 | 2 | 6 | 0 |
| Transplant · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 3 | 3 | 3 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 1 | 0 | 0 | 1 | 0 |
| Transplant · Q3_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Ordering | 16 | 1 | 2 | 1 | 0 | 1 | 0 |
| Transplant · Q3_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Corrections | 16 | 2 | 3 | 0 | 2 | 3 | 0 |
| Transplant · Q3_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Ordering | 16 | 1 | 1 | 0 | 1 | 1 | 0 |
| Transplant · Q2_K · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Corrections | 16 | 2 | 4 | 0 | 2 | 4 | 0 |
| Transplant · Q2_K · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Grid rule | 16 | 6 | 3 | 3 | 3 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3.43B · Original text · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 10 |
| 3.43B · Original text · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| 3.43B · Original text · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 2 |
| 3.43B · Original text · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 1 | 1 | 1 | 0 | 0 |
| 3.43B · Original text · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| 3.43B · Original text · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 24 |
| 3.43B · Original text · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 3 |
| 3.43B · Original text · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 13 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 3 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 3 | 1 | 1 | 2 | 0 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 29 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 8 |
| 3.43B · Trained change · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 22 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 11 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 2 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 0 | 0 | 2 | 0 | 0 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 23 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 5 |
| 3.43B · Rotated change · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 23 |
| First 3.22B export · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 0 | 0 | 2 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 1 | 0 | 1 | 1 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 1 | 1 | 1 | 0 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched 3.43B training · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 5 | 5 | 1 | 0 | 3 |
| Matched 3.43B training · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 2 | 0 | 0 | 2 | 0 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 0 | 0 | 2 | 0 | 0 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 0 |
| Early compression · Question · 5120 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 1 | 0 | 2 | 1 | 0 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 4 |
| Early compression · Generated · 5120 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 0 | 0 | 2 | 0 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 0 | 0 | 6 | 0 | 0 |
| Early compression · Question · 3072 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 1 | 1 | 1 | 0 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 0 | 0 | 6 | 0 | 0 |
| Early compression · Generated · 3072 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 1 | 0 | 2 | 1 | 0 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 11 |
| Early compression · Mixed · 5120 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 1 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 0 | 0 | 2 | 0 | 0 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 1 | 1 | 5 | 0 | 1 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 2 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 1 | 0 | 2 | 1 | 0 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 6 |
| Early compression · Contrast · 5120 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 1 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 1 | 0 | 2 | 1 | 0 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 4 | 4 | 2 | 0 | 0 |
| Early compression · Unrelated · 5120 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 1 | 1 | 0 | 0 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 0 | 0 | 2 | 0 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 0 | 0 | 6 | 0 | 0 |
| Early compression · Local function · 3072 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 2 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | Ordering | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | Coordinates | 16 | 9 | 0 | 0 | 9 | 0 | 0 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | Corrections | 16 | 2 | 1 | 0 | 2 | 1 | 0 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | Logic | 16 | 1 | 0 | 0 | 1 | 0 | 0 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | Riddles | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | Grid rule | 16 | 6 | 1 | 1 | 5 | 0 | 0 |
| Early compression · Reference states · 3072 · Q4_K_M · GPU | direct | Switch game | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | deliberating | Arithmetic | 16 | 16 | 15 | 15 | 1 | 0 | 1 |
| First 3.22B export · Q4_K_M · GPU | deliberating | Ordering | 16 | 16 | 3 | 3 | 13 | 0 | 21 |
| First 3.22B export · Q4_K_M · GPU | deliberating | Coordinates | 16 | 16 | 15 | 15 | 1 | 0 | 0 |
| First 3.22B export · Q4_K_M · GPU | deliberating | Corrections | 16 | 16 | 3 | 3 | 13 | 0 | 20 |
| First 3.22B export · Q4_K_M · GPU | deliberating | Logic | 16 | 15 | 0 | 0 | 15 | 0 | 32 |
| First 3.22B export · Q4_K_M · GPU | deliberating | Riddles | 16 | 14 | 2 | 2 | 12 | 0 | 13 |
| First 3.22B export · Q4_K_M · GPU | deliberating | Grid rule | 16 | 3 | 3 | 2 | 1 | 1 | 26 |
| First 3.22B export · Q4_K_M · GPU | deliberating | Switch game | 24 | 24 | 0 | 0 | 24 | 0 | 24 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | Arithmetic | 16 | 16 | 11 | 11 | 5 | 0 | 5 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | Ordering | 16 | 16 | 1 | 1 | 15 | 0 | 26 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | Coordinates | 16 | 16 | 13 | 13 | 3 | 0 | 2 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | Corrections | 16 | 16 | 2 | 2 | 14 | 0 | 16 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | Logic | 16 | 15 | 0 | 0 | 15 | 0 | 32 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | Riddles | 16 | 14 | 0 | 0 | 14 | 0 | 21 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | Grid rule | 16 | 3 | 1 | 1 | 2 | 0 | 26 |
| Matched 3.43B training · Q4_K_M · GPU | deliberating | Switch game | 24 | 24 | 0 | 0 | 24 | 0 | 24 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | Arithmetic | 16 | 16 | 0 | 0 | 16 | 0 | 26 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | Ordering | 16 | 16 | 0 | 0 | 16 | 0 | 32 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | Coordinates | 16 | 16 | 0 | 0 | 16 | 0 | 32 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | Corrections | 16 | 16 | 0 | 0 | 16 | 0 | 32 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | Logic | 16 | 15 | 0 | 0 | 15 | 0 | 32 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | Riddles | 16 | 14 | 0 | 0 | 14 | 0 | 32 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | Grid rule | 16 | 3 | 0 | 0 | 3 | 0 | 30 |
| Early compression · Mixed · 3072 · Q4_K_M · GPU | deliberating | Switch game | 24 | 24 | 0 | 0 | 24 | 0 | 23 |

### Where do previously correct solutions disappear?

The BF16 comparison changes runtime and file format. Q4_K_M compares against the matching BF16 file in the same runtime. Q3_K_M and Q2_K each compare directly with Q4_K_M from the same parent. Lost from teacher counts earlier successes shared with the teacher that disappear at this step.

| Model | Mode | Skill | Compared with | Kept | Lost | Gained | Lost from teacher |
|---|---|---|---|---:|---:|---:|---:|
| Early route edit · BF16 · GPU | direct | Arithmetic | Native | 0 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Ordering | Native | 1 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Coordinates | Native | 1 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Corrections | Native | 2 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Logic | Native | 0 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Riddles | Native | 0 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Grid rule | Native | 3 | 0 | 0 | 0 |
| Early route edit · BF16 · GPU | direct | Switch game | Native | 0 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Arithmetic | BF16 | 0 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Ordering | BF16 | 1 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Coordinates | BF16 | 0 | 1 | 0 | 1 |
| Early route edit · Q4_K_M · GPU | direct | Corrections | BF16 | 2 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Logic | BF16 | 0 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Riddles | BF16 | 0 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Grid rule | BF16 | 3 | 0 | 0 | 0 |
| Early route edit · Q4_K_M · GPU | direct | Switch game | BF16 | 0 | 0 | 1 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Arithmetic | Q4_K_M | 0 | 0 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Ordering | Q4_K_M | 1 | 0 | 1 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Coordinates | Q4_K_M | 0 | 0 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Corrections | Q4_K_M | 2 | 0 | 1 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Logic | Q4_K_M | 0 | 0 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Riddles | Q4_K_M | 0 | 0 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Grid rule | Q4_K_M | 3 | 0 | 0 | 0 |
| Early route edit · Q3_K_M · GPU | direct | Switch game | Q4_K_M | 0 | 1 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Arithmetic | Q4_K_M | 0 | 0 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Ordering | Q4_K_M | 0 | 1 | 1 | 1 |
| Early route edit · Q2_K · GPU | direct | Coordinates | Q4_K_M | 0 | 0 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Corrections | Q4_K_M | 0 | 2 | 1 | 0 |
| Early route edit · Q2_K · GPU | direct | Logic | Q4_K_M | 0 | 0 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Riddles | Q4_K_M | 0 | 0 | 0 | 0 |
| Early route edit · Q2_K · GPU | direct | Grid rule | Q4_K_M | 2 | 1 | 0 | 1 |
| Early route edit · Q2_K · GPU | direct | Switch game | Q4_K_M | 0 | 1 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Arithmetic | Native | 0 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Ordering | Native | 1 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Coordinates | Native | 0 | 0 | 1 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Corrections | Native | 4 | 1 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Logic | Native | 0 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Riddles | Native | 0 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Grid rule | Native | 3 | 0 | 0 | 0 |
| Relabeled route edit · BF16 · GPU | direct | Switch game | Native | 0 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Arithmetic | BF16 | 0 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Ordering | BF16 | 1 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Coordinates | BF16 | 0 | 1 | 0 | 1 |
| Relabeled route edit · Q4_K_M · GPU | direct | Corrections | BF16 | 1 | 3 | 1 | 1 |
| Relabeled route edit · Q4_K_M · GPU | direct | Logic | BF16 | 0 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Riddles | BF16 | 0 | 0 | 0 | 0 |
| Relabeled route edit · Q4_K_M · GPU | direct | Grid rule | BF16 | 2 | 1 | 0 | 1 |
| Relabeled route edit · Q4_K_M · GPU | direct | Switch game | BF16 | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Arithmetic | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Ordering | Q4_K_M | 1 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Coordinates | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Corrections | Q4_K_M | 2 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Logic | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Riddles | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-early · GPU | direct | Grid rule | Q4_K_M | 0 | 2 | 0 | 2 |
| Relabeled route edit · mixed-early · GPU | direct | Switch game | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Arithmetic | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Ordering | Q4_K_M | 0 | 1 | 0 | 1 |
| Relabeled route edit · mixed-late · GPU | direct | Coordinates | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Corrections | Q4_K_M | 2 | 0 | 1 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Logic | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Riddles | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Grid rule | Q4_K_M | 2 | 0 | 0 | 0 |
| Relabeled route edit · mixed-late · GPU | direct | Switch game | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Arithmetic | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Ordering | Q4_K_M | 0 | 1 | 0 | 1 |
| Relabeled route edit · mixed-query · GPU | direct | Coordinates | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Corrections | Q4_K_M | 2 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Logic | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Riddles | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Grid rule | Q4_K_M | 2 | 0 | 0 | 0 |
| Relabeled route edit · mixed-query · GPU | direct | Switch game | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Arithmetic | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Ordering | Q4_K_M | 1 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Coordinates | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Corrections | Q4_K_M | 2 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Logic | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Riddles | Q4_K_M | 0 | 0 | 0 | 0 |
| Relabeled route edit · mixed-value · GPU | direct | Grid rule | Q4_K_M | 1 | 1 | 0 | 1 |
| Relabeled route edit · mixed-value · GPU | direct | Switch game | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Arithmetic | Native | 0 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Ordering | Native | 1 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Coordinates | Native | 1 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Corrections | Native | 4 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Logic | Native | 0 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Riddles | Native | 0 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Grid rule | Native | 4 | 0 | 0 | 0 |
| Transplant · BF16 · GPU | direct | Switch game | Native | 0 | 0 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Arithmetic | BF16 | 0 | 0 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Ordering | BF16 | 0 | 1 | 0 | 1 |
| Transplant · Q4_K_M · GPU | direct | Coordinates | BF16 | 0 | 1 | 0 | 1 |
| Transplant · Q4_K_M · GPU | direct | Corrections | BF16 | 4 | 0 | 2 | 0 |
| Transplant · Q4_K_M · GPU | direct | Logic | BF16 | 0 | 0 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Riddles | BF16 | 0 | 0 | 0 | 0 |
| Transplant · Q4_K_M · GPU | direct | Grid rule | BF16 | 3 | 1 | 0 | 1 |
| Transplant · Q4_K_M · GPU | direct | Switch game | BF16 | 0 | 0 | 1 | 0 |
| Transplant · Q3_K_M · GPU | direct | Arithmetic | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Ordering | Q4_K_M | 0 | 0 | 2 | 0 |
| Transplant · Q3_K_M · GPU | direct | Coordinates | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Corrections | Q4_K_M | 2 | 4 | 1 | 0 |
| Transplant · Q3_K_M · GPU | direct | Logic | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Riddles | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · Q3_K_M · GPU | direct | Grid rule | Q4_K_M | 3 | 0 | 1 | 0 |
| Transplant · Q3_K_M · GPU | direct | Switch game | Q4_K_M | 0 | 1 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Arithmetic | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Ordering | Q4_K_M | 0 | 0 | 1 | 0 |
| Transplant · Q2_K · GPU | direct | Coordinates | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Corrections | Q4_K_M | 1 | 5 | 3 | 0 |
| Transplant · Q2_K · GPU | direct | Logic | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Riddles | Q4_K_M | 0 | 0 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Grid rule | Q4_K_M | 3 | 0 | 0 | 0 |
| Transplant · Q2_K · GPU | direct | Switch game | Q4_K_M | 0 | 1 | 0 | 0 |

### Can the same unfinished work support a final answer?

This is an offline diagnostic on Q4 questions. After scoring the unchanged run, branch from its first 741 generated tokens or the earlier end of generation. Keep every naturally closed response unchanged. Otherwise insert three native response markers and allow 24 final tokens. Count an early end token against the budget. Each branch fits within 768 tokens. Running both versions also repeats prompt processing, so this comparison cannot measure deployment speed. Games are excluded.

| Model | Natural close | Early end | At limit | Original /224 | Replay /224 | Pairs before | After | Lost | Gained | Teacher pairs missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First 3.22B export | 111 | 0 | 113 | 98 | 150 | 41 | 67 | 0 | 26 | 31 |
| Matched 3.43B training | 91 | 0 | 133 | 85 | 164 | 28 | 71 | 0 | 43 | 27 |
| Mixed · 3072 | 6 | 2 | 216 | 0 | 41 | 0 | 9 | 0 | 9 | 87 |

| Model | Capability | Before /16 | After /16 | Teacher pairs missed |
|---|---|---:|---:|---:|
| First 3.22B export | Arithmetic | 15 | 16 | 0 |
| First 3.22B export | Ordering | 3 | 15 | 1 |
| First 3.22B export | Coordinates | 15 | 15 | 1 |
| First 3.22B export | Corrections | 3 | 12 | 4 |
| First 3.22B export | Logic | 0 | 0 | 15 |
| First 3.22B export | Riddles | 2 | 4 | 10 |
| First 3.22B export | Grid rule | 3 | 5 | 0 |
| Matched 3.43B training | Arithmetic | 11 | 16 | 0 |
| Matched 3.43B training | Ordering | 1 | 15 | 1 |
| Matched 3.43B training | Coordinates | 13 | 15 | 1 |
| Matched 3.43B training | Corrections | 2 | 13 | 3 |
| Matched 3.43B training | Logic | 0 | 4 | 11 |
| Matched 3.43B training | Riddles | 0 | 3 | 11 |
| Matched 3.43B training | Grid rule | 1 | 5 | 0 |
| Mixed · 3072 | Arithmetic | 0 | 0 | 16 |
| Mixed · 3072 | Ordering | 0 | 2 | 14 |
| Mixed · 3072 | Coordinates | 0 | 7 | 9 |
| Mixed · 3072 | Corrections | 0 | 0 | 16 |
| Mixed · 3072 | Logic | 0 | 0 | 15 |
| Mixed · 3072 | Riddles | 0 | 0 | 14 |
| Mixed · 3072 | Grid rule | 0 | 0 | 3 |

### Which pairs did compression lose under the same offline deadline?

The 3.22B source occupied 2,143,632,288 bytes and solved 67 pairs under replay. For each smaller export we match the same questions with the same replay policy. Teacher losses and gains restrict those changes to the 96 pairs solved by the 120B model. The exploratory 95% interval resamples all 112 pairs 2,000 times, measuring the change in percentage points.

| File | Bytes | Saved | Kept | Lost | New | Teacher losses | Teacher gains | 95% interval, pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed · 3072 | 1,255,136,160 | 41.45% | 9 | 58 | 0 | 56 | 0 | -60.71 to -42.86 |

### Does reserving the answer work on fresh questions?

We [test the live controller](ACTIVATIONS.md#can-an-answer-deadline-work-in-a-live-deployment) on 112 new pairs and 24 new games. Student policies use separate server launches and independent generations. Reserve starts the final answer after 741 tokens if work is still open, using three markers and up to 24 answer tokens. No prompt includes another model’s work. Every reply fits in 768 tokens. Missing counts 120B successes the student loses under the same cap. A dash means a comparison is unavailable.

Cut counts unfinished questions. Forced includes all calls that received markers, including game moves. Tokens include fixed closing markers. Seconds cover generation calls on the GB10, including the second call where needed. They exclude server start and model loading. Student memory sums the reported model, compute and cache buffers in MiB. Tokenizers and batching differ between teacher and students.

| Model | Policy | Right /224 | Pairs /112 | Missing | Games /24 | Missing games | Cut | Forced | Tokens | Seconds | GPU MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | ordinary | 196 | 95 | 0 | 24 | 0 | 26 | 0 | 100,282 | 1044.0 | – |
| 3.22B Q4 | ordinary | 84 | 33 | 63 | 0 | 24 | 122 | 0 | 164,430 | 383.7 | 3,961 |
| 3.22B Q4 | reserve | 147 | 67 | 31 | 23 | 1 | 1 | 177 | 191,060 | 437.4 | 3,961 |
| 1.96B Q4 | ordinary | 0 | 0 | 95 | 0 | 24 | 218 | 0 | 187,890 | 232.0 | 3,097 |
| 1.96B Q4 | reserve | 34 | 9 | 86 | 0 | 24 | 16 | 272 | 205,186 | 262.6 | 3,097 |

Every game ends in one of seven ways. Cut means the answer was unfinished at that move. Invalid means a finished response failed to name a new legal button. Wrong means the model tested two different buttons and gave an incorrect or unusable final sequence.

| Model | Policy | First cut | First invalid | Second cut | Second invalid | Final cut | Wrong | Won |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 120B | ordinary | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| 3.22B Q4 | ordinary | 23 | 0 | 1 | 0 | 0 | 0 | 0 |
| 3.22B Q4 | reserve | 0 | 0 | 0 | 0 | 0 | 1 | 23 |
| 1.96B Q4 | ordinary | 23 | 1 | 0 | 0 | 0 | 0 | 0 |
| 1.96B Q4 | reserve | 0 | 1 | 0 | 17 | 2 | 4 | 0 |

Changes compare reserve with ordinary generation in the same file. The exploratory interval resamples 112 pairs 2,000 times.

| Model | Pairs gained | Lost | Net pp | 95% interval | Games gained | Lost |
|---|---:|---:|---:|---|---:|---:|
| 3.22B Q4 | 34 | 0 | +30.36 | +22.32 to +38.39 | 23 | 0 |
| 1.96B Q4 | 9 | 0 | +8.04 | +3.57 to +13.39 | 0 | 0 |

The two runs can follow different paths. Of the individual questions that timed out in the ordinary run, how many finished and how many were correct with a deadline? The next three columns count changes among previously finished answers. Games are separate.

| Model | Earlier cut | Now finished | Now right | Wrong to right | Right lost | Right kept |
|---|---:|---:|---:|---:|---:|---:|
| 3.22B Q4 | 122 | 121 | 63 | 0 | 0 | 84 |
| 1.96B Q4 | 218 | 203 | 34 | 0 | 0 | 0 |

| Model | Skill | Ordinary /16 | Reserve /16 | Gained | Lost | Missing |
|---|---|---:|---:|---:|---:|---:|
| 3.22B Q4 | Arithmetic | 14 | 16 | 2 | 0 | 0 |
| 3.22B Q4 | Ordering | 2 | 14 | 12 | 0 | 2 |
| 3.22B Q4 | Coordinates | 14 | 15 | 1 | 0 | 1 |
| 3.22B Q4 | Corrections | 1 | 16 | 15 | 0 | 0 |
| 3.22B Q4 | Logic | 0 | 0 | 0 | 0 | 14 |
| 3.22B Q4 | Riddles | 1 | 1 | 0 | 0 | 13 |
| 3.22B Q4 | Grid rule | 1 | 5 | 4 | 0 | 1 |
| 1.96B Q4 | Arithmetic | 0 | 0 | 0 | 0 | 16 |
| 1.96B Q4 | Ordering | 0 | 1 | 1 | 0 | 15 |
| 1.96B Q4 | Coordinates | 0 | 7 | 7 | 0 | 9 |
| 1.96B Q4 | Corrections | 0 | 1 | 1 | 0 | 15 |
| 1.96B Q4 | Logic | 0 | 0 | 0 | 0 | 14 |
| 1.96B Q4 | Riddles | 0 | 0 | 0 | 0 | 14 |
| 1.96B Q4 | Grid rule | 0 | 0 | 0 | 0 | 3 |

### Which fresh teacher successes did the deadline recover?

Teacher counts pairs or games solved by the 120B model. The next six columns follow those same cases on the student. Ordinary plus recovered minus lost gives shared successes with a deadline. An error means at least one completed reply was wrong or invalid. Cut means the only observed failure was an unfinished reply. Student only counts successes with a deadline that the teacher missed. These cannot offset missed teacher successes.

| Student | Skill | Teacher | Ordinary | Recovered | Lost | Shared | Cut | Error | Student only |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B Q4 | All pairs | 95 | 32 | 32 | 0 | 64 | 0 | 31 | 3 |
| 3.22B Q4 | Arithmetic | 16 | 14 | 2 | 0 | 16 | 0 | 0 | 0 |
| 3.22B Q4 | Ordering | 16 | 2 | 12 | 0 | 14 | 0 | 2 | 0 |
| 3.22B Q4 | Coordinates | 16 | 14 | 1 | 0 | 15 | 0 | 1 | 0 |
| 3.22B Q4 | Corrections | 16 | 1 | 15 | 0 | 16 | 0 | 0 | 0 |
| 3.22B Q4 | Logic | 14 | 0 | 0 | 0 | 0 | 0 | 14 | 0 |
| 3.22B Q4 | Riddles | 14 | 1 | 0 | 0 | 1 | 0 | 13 | 0 |
| 3.22B Q4 | Grid rule | 3 | 0 | 2 | 0 | 2 | 0 | 1 | 3 |
| 3.22B Q4 | Switch game | 24 | 0 | 23 | 0 | 23 | 0 | 1 | 0 |
| 1.96B Q4 | All pairs | 95 | 0 | 9 | 0 | 9 | 2 | 84 | 0 |
| 1.96B Q4 | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 |
| 1.96B Q4 | Ordering | 16 | 0 | 1 | 0 | 1 | 0 | 15 | 0 |
| 1.96B Q4 | Coordinates | 16 | 0 | 7 | 0 | 7 | 0 | 9 | 0 |
| 1.96B Q4 | Corrections | 16 | 0 | 1 | 0 | 1 | 0 | 15 | 0 |
| 1.96B Q4 | Logic | 14 | 0 | 0 | 0 | 0 | 0 | 14 | 0 |
| 1.96B Q4 | Riddles | 14 | 0 | 0 | 0 | 0 | 0 | 14 | 0 |
| 1.96B Q4 | Grid rule | 3 | 0 | 0 | 0 | 0 | 2 | 1 | 0 |
| 1.96B Q4 | Switch game | 24 | 0 | 0 | 0 | 0 | 2 | 22 | 0 |

Under a fixed policy, how many successes of each starting file did the next file keep, lose or add? The 1.96B model starts from 3.22B. We compare each channel ordering with the 3.43B Q4 reference and the aligned Q2 file at identical storage.

| Source | File | Policy | Pairs kept | Lost | New | Games kept | Lost | New |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 3.22B Q4 | 1.96B Q4 | ordinary | 0 | 33 | 0 | 0 | 0 | 0 |
| 3.22B Q4 | 1.96B Q4 | reserve | 8 | 59 | 1 | 0 | 23 | 0 |

## Can full width do better at the same file size?

The [full-width test](ACTIVATIONS.md#can-a-full-width-model-retain-more-intelligence-at-the-same-file-size) keeps all 3.43B parameters under the 1,255,136,160-byte limit set by the narrower Q4 file. Calibration recorded 25,902 training positions across 182 projections. Aligned and shuffled importance vectors each give a 1,228,004,352-byte file. Both use Q2_K for the projections and Q4_K for the tied embedding. Four Q4_K feed-forward outputs add 26,542,080 bytes. Only completed tests appear below.

### Which projections should get four bits?

The 120B teacher solved every development route. Each group of three questions changes one starting letter. We measure the correct first token’s logit minus the average for the other two correct letters. This cancels a fixed preference for any letter. Log P measures probability against the full vocabulary. Right counts first-token wins against the full vocabulary. Complete counts triples where every start is correct.

Replacing one projection at a time improved this margin at 11 of 26 sites on the discovery set. The four largest signed effects determined the mapped edit. Weak selects the smallest absolute shifts. All three selections were frozen before comparing the joint effects on 20 separate families. Layer numbers start at zero. Deltas are against aligned Q2.

| Placement | Layers | Margin Δ | Log P Δ | Right /36 | Complete /12 | Repeat margin Δ | Log P Δ | Right /180 | Complete /60 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aligned Q2 | – | +0.0000 | +0.0000 | 3 | 0 | +0.0000 | +0.0000 | 9 | 0 |
| Four mapped | 4, 10, 11, 6 | +0.2509 | -0.0274 | 4 | 0 | +0.2068 | +0.2383 | 19 | 0 |
| Four random | 19, 0, 5, 25 | -0.0964 | -0.5790 | 2 | 0 | -0.0632 | -0.4279 | 7 | 0 |
| Four weak | 22, 16, 0, 12 | +0.0000 | -0.0765 | 4 | 0 | +0.0026 | -0.0194 | 11 | 0 |

These tests decode the stored weights into BF16 and use the native model for computation. Replacing layer outputs and replacing the weights gave identical aggregate measurements. We verified both rollbacks. The deployed runtime uses its own arithmetic. First-token predictions alone cannot establish task success.

### Does sorting feed-forward weights help?

Each of the 26 layers has 9,216 intermediate channels. We moved the matching gate and up rows, down columns and calibration entries together. Every inverse permutation restored the source weights. We reproduced every original Q2 down projection byte for byte before testing a new order. See the [ordering protocol](ACTIVATIONS.md#can-sorting-change-what-survives-quantization).

Output error is the largest relative difference on two test vectors per layer before quantization, computed in double precision. The next columns average the per-layer changes in down-projection mean squared weight error versus aligned Q2. The second measure weights each channel by its observed mean squared activation. Lower counts layers where this weighted error fell. It ignores correlations between channels and cannot tell us how many answers survive.

| Ordering | Bytes | Output error | Weight error Δ | Activity-weighted Δ | Lower /26 |
|---|---:|---:|---:|---:|---:|
| Activation energy | 1,228,004,352 | 6.70e-16 | -4.18% | +15.61% | 0 |
| Weight profiles | 1,228,004,352 | 6.71e-16 | -1.48% | -1.14% | 23 |
| Dispersed energy | 1,228,004,352 | 7.42e-16 | +2.28% | -4.35% | 24 |
| Random units | 1,228,004,352 | 6.77e-16 | +1.79% | -3.52% | 23 |
| Whole blocks | 1,228,004,352 | 3.99e-16 | 0.00% | 0.00% | 0 |

Activation energy groups the most active units. Weight profiles groups columns with similar magnitudes across 32 output bands. Dispersed energy distributes activation ranks across 16-channel groups and was added after inspecting early layer errors. The controls shuffle individual units or move intact groups of 256. The latter must preserve quantized down weights exactly after undoing the shuffle.

All files retain the same 3.43B parameters and the same storage cost as aligned Q2. Compare completed answers, losses and gains at that size in the [single-user tests](#do-precision-choices-survive-a-single-user-export).

### Can each layer protect the effect of a changed premise?

We used 12 groups of three prompts to select a channel order in each layer, then measured 60 groups from 20 other families. The first five columns count layers using each order. We compare each Q2 projection with its original BF16 weights at the same input from aligned Q2, immediately before the answer. Change subtracts the mean of each triple to isolate the response to a change in starting letter. Both columns give mean changes in squared output error by layer relative to aligned Q2. Lower is better.

Only layers with nonzero starting error contribute to each percentage. There are 26 for output and 26 for change.

| Policy | Aligned | Energy | Profile | Spread | Random | Output Δ | Change Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aligned Q2 | 26 | 0 | 0 | 0 | 0 | 0.00% | 0.00% |
| Activation energy | 0 | 26 | 0 | 0 | 0 | +5.06% | +1.86% |
| Weight profiles | 0 | 0 | 26 | 0 | 0 | -3.97% | -2.76% |
| Dispersed energy | 0 | 0 | 0 | 26 | 0 | -2.68% | +0.12% |
| Random units | 0 | 0 | 0 | 0 | 26 | -2.32% | +0.16% |
| Changed premise | 2 | 2 | 19 | 3 | 0 | -3.09% | -2.72% |
| Absolute output | 2 | 0 | 16 | 5 | 3 | -5.32% | -1.89% |
| Shuffled choices | 2 | 2 | 19 | 3 | 0 | -3.22% | -2.07% |

Changed premise minimizes the error in the response to a change. Absolute output minimizes total error. Shuffled choices moves the first policy’s assignments among layers. For these three policies we tested the joint effect on first-token predictions. Replacing the projections’ outputs and editing their weights in the original channel order produced identical logits. We verified rollback and checked every tensor of each reloaded GGUF. The serving runtime can still give different answers.

| Policy | Margin Δ | Log P Δ | Right /180 | Kept | Lost | New | Complete /60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aligned Q2 | +0.0000 | +0.0000 | 9 | 9 | 0 | 0 | 0 |
| Changed premise | +0.0915 | +0.3388 | 16 | 8 | 1 | 8 | 0 |
| Absolute output | -0.1163 | +0.0873 | 13 | 7 | 2 | 6 | 0 |
| Shuffled choices | +0.0998 | -1.2977 | 7 | 5 | 4 | 2 | 0 |

### How much survives deployment?

The same 3.43B checkpoint supplies every file. Each answer has 24 tokens. Research uses a frozen set of sources and tools. Reading supplies the sources with the shorter instructions and an example. Original and Compact count independent research under two sets of instructions. GPU MiB sums the model, compute and cache buffers for the tool server. Seconds cover the 288 routing calls in batches, excluding model startup. A dash marks missing timing.

| File | Bytes | GPU MiB | Seconds | Routes /288 | Reading /24 | Original /24 | Compact /24 | Pairs /112 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.43B Q4 reference | 2,146,507,680 | 3,344 | 7.0 | 101 | 18 | 0 | 0 | 7 |
| Aligned Q2 | 1,228,004,352 | 2,468 | 7.0 | 73 | 20 | 0 | 0 | 3 |
| Four mapped | 1,254,546,432 | 2,493 | 7.0 | 77 | 18 | 0 | 0 | 4 |
| Four random | 1,254,546,432 | 2,493 | 7.0 | 74 | 21 | 0 | 0 | 3 |
| Four weak | 1,254,546,432 | 2,493 | 6.9 | 66 | 20 | 0 | 0 | 4 |
| Shuffled Q2 | 1,228,004,352 | 2,468 | 7.0 | 44 | 17 | 0 | 0 | 4 |
| Activation energy | 1,228,004,352 | 2,468 | 7.0 | 76 | 12 | 0 | 0 | 6 |
| Weight profiles | 1,228,004,352 | 2,468 | 7.0 | 49 | 19 | 0 | 0 | 3 |
| Dispersed energy | 1,228,004,352 | 2,468 | 7.0 | 71 | 14 | 0 | 0 | 4 |
| Random units | 1,228,004,352 | 2,468 | 6.7 | 60 | 18 | 0 | 0 | 5 |
| Whole blocks | 1,228,004,352 | 2,468 | 6.7 | 72 | 19 | 0 | 0 | 3 |
| Changed premise | 1,228,004,352 | 2,468 | 6.7 | 78 | 18 | 0 | 0 | 3 |
| Absolute output | 1,228,004,352 | 2,468 | 6.8 | 62 | 18 | 0 | 0 | 3 |
| Shuffled choices | 1,228,004,352 | 2,468 | 6.7 | 67 | 18 | 0 | 0 | 3 |

The next table follows individual successes of the 3.43B Q4 reference. Kept and Lost partition those successes. New counts answers the reference missed.

| File | Routes kept | Lost | New | Reading kept | Lost | New | Original kept | Lost | New | Compact kept | Lost | New | Pairs kept | Lost | New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Aligned Q2 | 44 | 57 | 29 | 18 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 0 |
| Four mapped | 49 | 52 | 28 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 1 |
| Four random | 48 | 53 | 26 | 18 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 0 |
| Four weak | 48 | 53 | 18 | 18 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 1 |
| Shuffled Q2 | 27 | 74 | 17 | 12 | 6 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 3 | 0 |
| Activation energy | 46 | 55 | 30 | 12 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 3 | 2 |
| Weight profiles | 41 | 60 | 8 | 18 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 0 |
| Dispersed energy | 52 | 49 | 19 | 12 | 6 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 1 |
| Random units | 38 | 63 | 22 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 3 | 1 |
| Whole blocks | 44 | 57 | 28 | 18 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 0 |
| Changed premise | 55 | 46 | 23 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 0 |
| Absolute output | 41 | 60 | 21 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 0 |
| Shuffled choices | 46 | 55 | 21 | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 0 |

At the same file size, which successes did each ordering keep from aligned Q2? The two random controls show what changes when individual units move or whole blocks move together.

| Ordering | Routes kept | Lost | New | Reading kept | Lost | New | Original kept | Lost | New | Compact kept | Lost | New | Pairs kept | Lost | New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Activation energy | 41 | 32 | 35 | 12 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 3 |
| Weight profiles | 32 | 41 | 17 | 18 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| Dispersed energy | 41 | 32 | 30 | 13 | 7 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 1 |
| Random units | 36 | 37 | 24 | 18 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 2 |
| Whole blocks | 71 | 2 | 1 | 19 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| Changed premise | 46 | 27 | 32 | 18 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| Absolute output | 42 | 31 | 20 | 18 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| Shuffled choices | 41 | 32 | 26 | 18 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |

### Reasoning under the same 768-token cap

These are ordinary generations from standalone files on the original panel. The 120B teacher solved 96 pairs and 24 games. Seconds sum generation calls for reasoning and interactive play. They exclude separate readout tests, loading and startup. Buffer totals use the reasoning server. The 1.96B file starts from a different trained checkpoint and provides a storage comparison.

| File | Parameters B | Bytes | GPU MiB | Seconds | Pairs /112 | Teacher kept | Missed | Games /24 | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.43B Q4 reference | 3.43 | 2,146,507,680 | 3,967 | 382.1 | 28 | 28 | 68 | 0 | 24 |
| 1.96B Q4 mixed | 1.96 | 1,255,136,160 | 3,097 | 239.7 | 0 | 0 | 96 | 0 | 24 |

Each cell counts pairs the teacher solved and the file missed. Smaller counts are better.

| File | Arithmetic | Ordering | Coordinates | Corrections | Logic | Riddles | Grid rule |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3.43B Q4 reference | 5 | 15 | 3 | 14 | 15 | 14 | 2 |
| 1.96B Q4 mixed | 16 | 16 | 16 | 16 | 15 | 14 | 3 |

### Do precision choices survive a single-user export?

Every file has 3.43B parameters. Repeat reuses the 20 replication families from the precision map. Fresh uses 20 new families with the same instructions. Each family tests three starting letters at each of three depths. BF16 counts correct first tokens in the earlier reconstruction of the stored weights. A dash means no reconstruction score here.

The deployed GGUF files run on three CPU cores, one request at a time. First counts correct initial tokens. Done counts replies that finish within three generated tokens. Right requires a finished, exact letter after trimming spaces. All three counts depths where all three starts succeeded together. This short direct test does not measure deliberation or give a budget-matched comparison with the teacher.

| Panel | File | Bytes | BF16 /180 | First /180 | Done /180 | Right /180 | All three /60 | 2 steps /60 | 4 steps /60 | 6 steps /60 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| repeat | Aligned Q2 | 1,228,004,352 | 9 | 10 | 180 | 10 | 0 | 0 | 0 | 10 |
| repeat | Four mapped | 1,254,546,432 | 19 | 18 | 180 | 18 | 0 | 1 | 0 | 17 |
| repeat | Four weak | 1,254,546,432 | 11 | 13 | 180 | 13 | 0 | 1 | 0 | 12 |
| repeat | Four random | 1,254,546,432 | 7 | 8 | 180 | 8 | 0 | 0 | 0 | 8 |
| repeat | Shuffled Q2 | 1,228,004,352 | – | 11 | 176 | 11 | 0 | 1 | 0 | 10 |
| repeat | 3.43B Q4 reference | 2,146,507,680 | – | 39 | 180 | 39 | 2 | 18 | 2 | 19 |
| repeat | Activation energy | 1,228,004,352 | – | 18 | 180 | 18 | 0 | 0 | 0 | 18 |
| repeat | Weight profiles | 1,228,004,352 | – | 8 | 180 | 8 | 0 | 1 | 0 | 7 |
| repeat | Dispersed energy | 1,228,004,352 | – | 11 | 180 | 11 | 0 | 2 | 0 | 9 |
| repeat | Random units | 1,228,004,352 | – | 2 | 180 | 2 | 0 | 2 | 0 | 0 |
| repeat | Whole blocks | 1,228,004,352 | – | 11 | 180 | 11 | 0 | 0 | 0 | 11 |
| repeat | Changed premise | 1,228,004,352 | – | 17 | 180 | 17 | 0 | 1 | 0 | 16 |
| repeat | Absolute output | 1,228,004,352 | – | 11 | 180 | 11 | 0 | 0 | 0 | 11 |
| repeat | Shuffled choices | 1,228,004,352 | – | 5 | 180 | 5 | 0 | 1 | 0 | 4 |
| fresh | Aligned Q2 | 1,228,004,352 | – | 12 | 180 | 12 | 0 | 0 | 0 | 12 |
| fresh | Four mapped | 1,254,546,432 | – | 18 | 180 | 18 | 0 | 0 | 0 | 18 |
| fresh | Four weak | 1,254,546,432 | – | 13 | 180 | 13 | 0 | 0 | 0 | 13 |
| fresh | Four random | 1,254,546,432 | – | 8 | 180 | 8 | 0 | 0 | 0 | 8 |
| fresh | Shuffled Q2 | 1,228,004,352 | – | 11 | 179 | 11 | 0 | 2 | 0 | 9 |
| fresh | 3.43B Q4 reference | 2,146,507,680 | – | 42 | 180 | 42 | 0 | 16 | 6 | 20 |
| fresh | Activation energy | 1,228,004,352 | – | 14 | 180 | 14 | 0 | 0 | 0 | 14 |
| fresh | Weight profiles | 1,228,004,352 | – | 4 | 180 | 4 | 0 | 1 | 0 | 3 |
| fresh | Dispersed energy | 1,228,004,352 | – | 11 | 180 | 11 | 0 | 2 | 0 | 9 |
| fresh | Random units | 1,228,004,352 | – | 1 | 180 | 1 | 0 | 0 | 0 | 1 |
| fresh | Whole blocks | 1,228,004,352 | – | 14 | 180 | 14 | 0 | 0 | 1 | 13 |
| fresh | Changed premise | 1,228,004,352 | – | 17 | 180 | 17 | 0 | 0 | 0 | 17 |
| fresh | Absolute output | 1,228,004,352 | – | 7 | 180 | 7 | 0 | 0 | 0 | 7 |
| fresh | Shuffled choices | 1,228,004,352 | – | 1 | 180 | 1 | 0 | 0 | 0 | 1 |

How often did two or three different correct answers follow a change to one instruction? Each group varies either the starting letter at a fixed depth or the depth at a fixed start. Every group has three distinct answers. A constant guess cannot get two right. Passing this check alone cannot rule out guessing or shortcuts.

| Panel | File | Starts ≥2 /60 | Starts 3 /60 | Depths ≥2 /60 | Depths 3 /60 |
|---|---|---:|---:|---:|---:|
| repeat | Aligned Q2 | 0 | 0 | 0 | 0 |
| repeat | Four mapped | 1 | 0 | 0 | 0 |
| repeat | Four weak | 1 | 0 | 0 | 0 |
| repeat | Four random | 0 | 0 | 0 | 0 |
| repeat | Shuffled Q2 | 1 | 0 | 0 | 0 |
| repeat | 3.43B Q4 reference | 7 | 2 | 8 | 0 |
| repeat | Activation energy | 2 | 0 | 0 | 0 |
| repeat | Weight profiles | 0 | 0 | 0 | 0 |
| repeat | Dispersed energy | 0 | 0 | 1 | 0 |
| repeat | Random units | 1 | 0 | 0 | 0 |
| repeat | Whole blocks | 0 | 0 | 0 | 0 |
| repeat | Changed premise | 0 | 0 | 0 | 0 |
| repeat | Absolute output | 0 | 0 | 0 | 0 |
| repeat | Shuffled choices | 0 | 0 | 0 | 0 |
| fresh | Aligned Q2 | 1 | 0 | 0 | 0 |
| fresh | Four mapped | 3 | 0 | 0 | 0 |
| fresh | Four weak | 2 | 0 | 0 | 0 |
| fresh | Four random | 1 | 0 | 0 | 0 |
| fresh | Shuffled Q2 | 2 | 0 | 1 | 0 |
| fresh | 3.43B Q4 reference | 4 | 0 | 8 | 0 |
| fresh | Activation energy | 1 | 0 | 0 | 0 |
| fresh | Weight profiles | 0 | 0 | 0 | 0 |
| fresh | Dispersed energy | 2 | 0 | 0 | 0 |
| fresh | Random units | 0 | 0 | 0 | 0 |
| fresh | Whole blocks | 1 | 0 | 1 | 0 |
| fresh | Changed premise | 3 | 0 | 0 | 0 |
| fresh | Absolute output | 0 | 0 | 0 | 0 |
| fresh | Shuffled choices | 0 | 0 | 0 | 0 |

Kept, lost and new count exact finished replies when moving from the first file to the second. The exploratory 95% interval resamples 20 whole families 2,000 times. Random and weak have exactly the same storage cost as mapped.

| Panel | From | To | Kept | Lost | New | Net pp | 95% interval, pp |
|---|---|---|---:|---:|---:|---:|---|
| repeat | Aligned Q2 | Four mapped | 10 | 0 | 8 | +4.44 | +2.22 to +6.67 |
| repeat | Four weak | Four mapped | 11 | 2 | 7 | +2.78 | +0.00 to +5.56 |
| repeat | Four random | Four mapped | 8 | 0 | 10 | +5.56 | +3.33 to +7.78 |
| repeat | Shuffled Q2 | Aligned Q2 | 4 | 7 | 6 | -0.56 | -5.00 to +3.33 |
| repeat | 3.43B Q4 reference | Aligned Q2 | 4 | 35 | 6 | -16.11 | -22.22 to -10.00 |
| repeat | 3.43B Q4 reference | Four mapped | 7 | 32 | 11 | -11.67 | -17.22 to -6.67 |
| repeat | Aligned Q2 | Activation energy | 6 | 4 | 12 | +4.44 | +0.56 to +8.33 |
| repeat | Aligned Q2 | Weight profiles | 5 | 5 | 3 | -1.11 | -3.33 to +1.11 |
| repeat | Aligned Q2 | Dispersed energy | 7 | 3 | 4 | +0.56 | -1.67 to +2.78 |
| repeat | Aligned Q2 | Random units | 0 | 10 | 2 | -4.44 | -7.22 to -1.67 |
| repeat | Aligned Q2 | Whole blocks | 10 | 0 | 1 | +0.56 | +0.00 to +1.67 |
| repeat | Aligned Q2 | Changed premise | 8 | 2 | 9 | +3.89 | +1.11 to +6.67 |
| repeat | Aligned Q2 | Absolute output | 7 | 3 | 4 | +0.56 | -1.67 to +2.78 |
| repeat | Aligned Q2 | Shuffled choices | 3 | 7 | 2 | -2.78 | -5.00 to -0.56 |
| repeat | Absolute output | Changed premise | 9 | 2 | 8 | +3.33 | +0.56 to +6.11 |
| repeat | Shuffled choices | Changed premise | 4 | 1 | 13 | +6.67 | +3.89 to +9.44 |
| repeat | Whole blocks | Activation energy | 7 | 4 | 11 | +3.89 | +0.00 to +7.78 |
| repeat | Whole blocks | Weight profiles | 5 | 6 | 3 | -1.67 | -3.89 to +0.56 |
| repeat | Whole blocks | Dispersed energy | 7 | 4 | 4 | +0.00 | -2.78 to +2.78 |
| repeat | Whole blocks | Random units | 0 | 11 | 2 | -5.00 | -7.78 to -2.22 |
| repeat | Random units | Activation energy | 0 | 2 | 18 | +8.89 | +5.00 to +12.22 |
| repeat | Activation energy | Dispersed energy | 6 | 12 | 5 | -3.89 | -7.78 to +0.56 |
| repeat | Activation energy | Weight profiles | 3 | 15 | 5 | -5.56 | -8.89 to -1.67 |
| fresh | Aligned Q2 | Four mapped | 12 | 0 | 6 | +3.33 | +1.11 to +5.56 |
| fresh | Four weak | Four mapped | 12 | 1 | 6 | +2.78 | +0.00 to +5.56 |
| fresh | Four random | Four mapped | 8 | 0 | 10 | +5.56 | +2.78 to +8.89 |
| fresh | Shuffled Q2 | Aligned Q2 | 4 | 7 | 8 | +0.56 | -2.78 to +3.89 |
| fresh | 3.43B Q4 reference | Aligned Q2 | 4 | 38 | 8 | -16.67 | -21.11 to -12.22 |
| fresh | 3.43B Q4 reference | Four mapped | 7 | 35 | 11 | -13.33 | -18.33 to -8.89 |
| fresh | Aligned Q2 | Activation energy | 6 | 6 | 8 | +1.11 | -2.22 to +3.89 |
| fresh | Aligned Q2 | Weight profiles | 3 | 9 | 1 | -4.44 | -7.78 to -1.67 |
| fresh | Aligned Q2 | Dispersed energy | 7 | 5 | 4 | -0.56 | -3.33 to +2.22 |
| fresh | Aligned Q2 | Random units | 1 | 11 | 0 | -6.11 | -8.89 to -3.33 |
| fresh | Aligned Q2 | Whole blocks | 12 | 0 | 2 | +1.11 | +0.00 to +2.78 |
| fresh | Aligned Q2 | Changed premise | 9 | 3 | 8 | +2.78 | -0.56 to +6.11 |
| fresh | Aligned Q2 | Absolute output | 6 | 6 | 1 | -2.78 | -5.00 to -0.56 |
| fresh | Aligned Q2 | Shuffled choices | 1 | 11 | 0 | -6.11 | -8.33 to -3.89 |
| fresh | Absolute output | Changed premise | 6 | 1 | 11 | +5.56 | +2.78 to +8.33 |
| fresh | Shuffled choices | Changed premise | 1 | 0 | 16 | +8.89 | +6.11 to +11.67 |
| fresh | Whole blocks | Activation energy | 6 | 8 | 8 | +0.00 | -3.33 to +3.33 |
| fresh | Whole blocks | Weight profiles | 3 | 11 | 1 | -5.56 | -8.89 to -2.22 |
| fresh | Whole blocks | Dispersed energy | 7 | 7 | 4 | -1.67 | -4.44 to +1.11 |
| fresh | Whole blocks | Random units | 1 | 13 | 0 | -7.22 | -10.56 to -3.89 |
| fresh | Random units | Activation energy | 0 | 1 | 14 | +7.22 | +3.89 to +10.00 |
| fresh | Activation energy | Dispersed energy | 5 | 9 | 6 | -1.67 | -5.00 to +1.67 |
| fresh | Activation energy | Weight profiles | 3 | 11 | 1 | -5.56 | -7.78 to -3.33 |

Which Q4 answers survived lower precision? Only examples solved by the full Q4 file count here. The last two columns compare against aligned Q2 on that subset. The depth breakdown is exploratory.

| Panel | File | Q4 right | Kept | 2 steps | 4 steps | 6 steps | Recovered from Q2 | Lost from Q2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| repeat | Aligned Q2 | 39 | 4 | 0 | 0 | 4 | 0 | 0 |
| repeat | Four mapped | 39 | 7 | 0 | 0 | 7 | 3 | 0 |
| repeat | Four weak | 39 | 6 | 1 | 0 | 5 | 2 | 0 |
| repeat | Four random | 39 | 3 | 0 | 0 | 3 | 0 | 1 |
| repeat | Shuffled Q2 | 39 | 5 | 0 | 0 | 5 | 3 | 2 |
| repeat | Activation energy | 39 | 11 | 0 | 0 | 11 | 8 | 1 |
| repeat | Weight profiles | 39 | 2 | 0 | 0 | 2 | 0 | 2 |
| repeat | Dispersed energy | 39 | 4 | 1 | 0 | 3 | 2 | 2 |
| repeat | Random units | 39 | 0 | 0 | 0 | 0 | 0 | 4 |
| repeat | Whole blocks | 39 | 5 | 0 | 0 | 5 | 1 | 0 |
| repeat | Changed premise | 39 | 8 | 1 | 0 | 7 | 5 | 1 |
| repeat | Absolute output | 39 | 2 | 0 | 0 | 2 | 0 | 2 |
| repeat | Shuffled choices | 39 | 0 | 0 | 0 | 0 | 0 | 4 |
| fresh | Aligned Q2 | 42 | 4 | 0 | 0 | 4 | 0 | 0 |
| fresh | Four mapped | 42 | 7 | 0 | 0 | 7 | 3 | 0 |
| fresh | Four weak | 42 | 5 | 0 | 0 | 5 | 1 | 0 |
| fresh | Four random | 42 | 2 | 0 | 0 | 2 | 0 | 2 |
| fresh | Shuffled Q2 | 42 | 4 | 0 | 0 | 4 | 4 | 4 |
| fresh | Activation energy | 42 | 10 | 0 | 0 | 10 | 7 | 1 |
| fresh | Weight profiles | 42 | 1 | 0 | 0 | 1 | 0 | 3 |
| fresh | Dispersed energy | 42 | 4 | 0 | 0 | 4 | 1 | 1 |
| fresh | Random units | 42 | 0 | 0 | 0 | 0 | 0 | 4 |
| fresh | Whole blocks | 42 | 5 | 0 | 1 | 4 | 1 | 0 |
| fresh | Changed premise | 42 | 9 | 0 | 0 | 9 | 6 | 1 |
| fresh | Absolute output | 42 | 2 | 0 | 0 | 2 | 1 | 3 |
| fresh | Shuffled choices | 42 | 0 | 0 | 0 | 0 | 0 | 4 |

### Does sorting preserve responses to both instructions?

A shortcut that returns the first output in the final table for every request scores 20 of 180. Choosing the first output at the requested step scores 60 without using the start. These are mathematical controls for this task design.

For each correct answer we require two other correct answers on the same tables. One changes only the start, the other only the depth. The fourth question changes both. All four answers differ. Groups overlap, so we also count distinct families with at least one successful trio.

Kept, lost and new compare identical trios against 3.43B Q4. Four counts complete sets of four, once per set. These exploratory checks can still pass by chance.

| Panel | File | Families /20 | Trios /720 | Kept | Lost | New | Four /180 |
|---|---|---:|---:|---:|---:|---:|---:|
| repeat | Aligned Q2 | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Four mapped | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Four weak | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Four random | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Shuffled Q2 | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | 3.43B Q4 reference | 4 | 9 | 9 | 0 | 0 | 1 |
| repeat | Activation energy | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Weight profiles | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Dispersed energy | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Random units | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Whole blocks | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Changed premise | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Absolute output | 0 | 0 | 0 | 9 | 0 | 0 |
| repeat | Shuffled choices | 0 | 0 | 0 | 9 | 0 | 0 |
| fresh | Aligned Q2 | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Four mapped | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Four weak | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Four random | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Shuffled Q2 | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | 3.43B Q4 reference | 2 | 2 | 2 | 0 | 0 | 0 |
| fresh | Activation energy | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Weight profiles | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Dispersed energy | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Random units | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Whole blocks | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Changed premise | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Absolute output | 0 | 0 | 0 | 2 | 0 | 0 |
| fresh | Shuffled choices | 0 | 0 | 0 | 2 | 0 | 0 |

## Can unused channel slots carry a correction?

The 3.22B Q4 file uses 13 eight-bit and 13 five-bit feed-forward output projections. We [repacked these projections](ACTIVATIONS.md#can-spare-channels-correct-compression-error) using Q3_K. Each layer now has room for 96 duplicate channels. Empty slots have zero output weight. Every other tensor outside the three feed-forward matrices is byte-identical to the parent.

| File | Text parameters | File bytes | Saved |
|---|---:|---:|---:|
| Original | 3,221,978,112 | 2,143,632,288 | – |
| Each correction or control | 3,244,981,248 | 1,858,489,248 | 13.30% |

The 65,536 calibration positions came from the original dense ancestor before narrowing and tuning. Share estimates how much of the activity-weighted error sits in the chosen channels, ignoring correlations. Gain is the predicted reduction in mean squared output error from adding the correction, including correlations. The table gives medians across 26 layers and counts strict wins over each control. These measurements reuse the fitting data.

| File | Share | Gain | Improved /26 | Beat random | Beat ranked |
|---|---:|---:|---:|---:|---:|
| Empty slots | – | 0.000e+00 | 0 | 0 | 0 |
| Ranked corrections | 11.11% | 7.311e-06 | 26 | 26 | – |
| Random corrections | 1.10% | 5.707e-07 | 26 | – | 0 |
| Joint corrections | 11.11% | 1.350e-05 | 26 | 26 | 25 |

### What did the repacked files cost to run?

Each file ran twice on three GB10 CPU threads with the second pass in reverse order. Each server started fresh and warmed up once. The timed request included the same 31 uncached prompt tokens and 16 generated tokens. Peak resident memory is the Linux process high-water mark and includes mapped pages. These two observations per file were taken under concurrent load.

| File | First peak MiB | Second peak MiB | First seconds | Second seconds |
|---|---:|---:|---:|---:|
| Original 3.22B Q4 | 3,050.4 | 3,050.4 | 4.948 | 5.474 |
| Empty slots | 2,440.2 | 2,440.5 | 4.954 | 5.054 |
| Ranked corrections | 2,440.4 | 2,440.5 | 5.009 | 5.318 |
| Random corrections | 2,440.5 | 2,440.5 | 5.054 | 5.358 |
| Joint corrections | 2,440.5 | 2,440.5 | 5.141 | 5.343 |

### Did the corrections preserve the response to a changed premise?

On each panel of 16 new pairs we crossed each question with both versions of the original model’s generated work. Distance is total variation from the original on individual questions. Change measures the error in the response to a changed premise. Focus restricts it to the four most sensitive positions per prefix. Lower is better. Improved counts pairs with smaller focus error than empty slots.

| File | Panel | Distance | Change | Focus | Improved /16 |
|---|---:|---:|---:|---:|---:|
| Empty slots | 1 | 0.05173 | 0.00496 | 0.01865 | – |
| Empty slots | 2 | 0.04663 | 0.00533 | 0.02031 | – |
| Ranked corrections | 1 | 0.03195 | 0.00453 | 0.01642 | 10 |
| Ranked corrections | 2 | 0.02900 | 0.00433 | 0.01562 | 13 |
| Random corrections | 1 | 0.05150 | 0.00504 | 0.01858 | 8 |
| Random corrections | 2 | 0.04653 | 0.00486 | 0.01874 | 11 |
| Joint corrections | 1 | 0.03543 | 0.00442 | 0.01544 | 11 |
| Joint corrections | 2 | 0.03190 | 0.00458 | 0.01648 | 11 |

For each matched pair, subtract the first model’s error from the second at the four most sensitive positions per prefix. Negative values favor the second model. Changes are in percentage points. The exploratory 95% intervals resample 32 complete pairs 2,000 times.

| From | To | Improved /32 | Panel 1 | Panel 2 | Mean | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Empty slots | Ranked corrections | 23 | -0.223 | -0.469 | -0.346 | -0.55 to -0.16 |
| Random corrections | Ranked corrections | 20 | -0.216 | -0.312 | -0.264 | -0.46 to -0.08 |
| Random corrections | Joint corrections | 23 | -0.314 | -0.226 | -0.270 | -0.44 to -0.12 |
| Ranked corrections | Joint corrections | 17 | -0.098 | +0.086 | -0.006 | -0.16 to +0.12 |

This probe uses weights decoded into BF16. The output interventions and physical weight changes had identical logits. We verified both rollbacks. These are controlled comparisons on supplied work. Autonomous tests use the actual files.

### Which direct answers survive repacking?

Fresh and repeat use the same three-token protocol and 20 families per panel as the [3.43B comparisons](#do-precision-choices-survive-a-single-user-export). The parent here is the 3.22B student. Seconds sum single-request generation times on three CPU threads during other research. These timings include contention.

| Panel | File | Finished /180 | Exact /180 | Triples /60 | Two steps /60 | Four /60 | Six /60 | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fresh | Original 3.22B Q4 | 180 | 38 | 2 | 16 | 4 | 18 | 371.4 |
| fresh | Empty slots | 180 | 47 | 4 | 26 | 2 | 19 | 309.9 |
| fresh | Ranked corrections | 180 | 41 | 3 | 21 | 2 | 18 | 273.2 |
| fresh | Random corrections | 180 | 47 | 4 | 25 | 4 | 18 | 290.4 |
| fresh | Joint corrections | 180 | 41 | 3 | 19 | 3 | 19 | 306.1 |
| repeat | Original 3.22B Q4 | 180 | 37 | 0 | 17 | 3 | 17 | 261.1 |
| repeat | Empty slots | 180 | 49 | 2 | 29 | 1 | 19 | 273.2 |
| repeat | Ranked corrections | 180 | 42 | 1 | 21 | 3 | 18 | 291.1 |
| repeat | Random corrections | 180 | 50 | 4 | 31 | 1 | 18 | 283.5 |
| repeat | Joint corrections | 180 | 35 | 1 | 15 | 2 | 18 | 301.4 |

Here we follow each original success and resample whole families for the exploratory 95% intervals.

| Panel | From | To | Kept | Lost | New | Net pp | 95% interval, pp |
|---|---|---|---:|---:|---:|---:|---|
| fresh | Original 3.22B Q4 | Empty slots | 31 | 7 | 16 | +5.00 | +1.67 to +8.89 |
| fresh | Original 3.22B Q4 | Ranked corrections | 31 | 7 | 10 | +1.67 | -1.67 to +5.00 |
| fresh | Original 3.22B Q4 | Random corrections | 31 | 7 | 16 | +5.00 | +1.67 to +8.33 |
| fresh | Original 3.22B Q4 | Joint corrections | 30 | 8 | 11 | +1.67 | -2.22 to +5.00 |
| fresh | Empty slots | Ranked corrections | 38 | 9 | 3 | -3.33 | -6.67 to -0.56 |
| fresh | Empty slots | Random corrections | 45 | 2 | 2 | +0.00 | -3.33 to +3.33 |
| fresh | Empty slots | Joint corrections | 37 | 10 | 4 | -3.33 | -6.11 to -0.56 |
| fresh | Ranked corrections | Joint corrections | 38 | 3 | 3 | +0.00 | -1.67 to +1.67 |
| repeat | Original 3.22B Q4 | Empty slots | 31 | 6 | 18 | +6.67 | +1.11 to +11.67 |
| repeat | Original 3.22B Q4 | Ranked corrections | 31 | 6 | 11 | +2.78 | -1.67 to +6.67 |
| repeat | Original 3.22B Q4 | Random corrections | 31 | 6 | 19 | +7.22 | +1.11 to +12.78 |
| repeat | Original 3.22B Q4 | Joint corrections | 28 | 9 | 7 | -1.11 | -4.44 to +2.22 |
| repeat | Empty slots | Ranked corrections | 39 | 10 | 3 | -3.89 | -7.22 to -0.56 |
| repeat | Empty slots | Random corrections | 47 | 2 | 3 | +0.56 | -1.67 to +2.78 |
| repeat | Empty slots | Joint corrections | 34 | 15 | 1 | -7.78 | -11.11 to -4.44 |
| repeat | Ranked corrections | Joint corrections | 34 | 8 | 1 | -3.89 | -6.67 to -1.11 |

The exploratory depth breakdown follows correct answers from the original 3.22B file. Full triples count groups in which all three starting letters led to correct replies.

| Panel | File | Test | Kept | Lost | New |
|---|---|---|---:|---:|---:|
| fresh | Empty slots | Two steps | 16 | 0 | 10 |
| fresh | Empty slots | Four steps | 2 | 2 | 0 |
| fresh | Empty slots | Six steps | 13 | 5 | 6 |
| fresh | Empty slots | Full triples | 2 | 0 | 2 |
| fresh | Ranked corrections | Two steps | 16 | 0 | 5 |
| fresh | Ranked corrections | Four steps | 1 | 3 | 1 |
| fresh | Ranked corrections | Six steps | 14 | 4 | 4 |
| fresh | Ranked corrections | Full triples | 2 | 0 | 1 |
| fresh | Random corrections | Two steps | 16 | 0 | 9 |
| fresh | Random corrections | Four steps | 3 | 1 | 1 |
| fresh | Random corrections | Six steps | 12 | 6 | 6 |
| fresh | Random corrections | Full triples | 2 | 0 | 2 |
| fresh | Joint corrections | Two steps | 14 | 2 | 5 |
| fresh | Joint corrections | Four steps | 2 | 2 | 1 |
| fresh | Joint corrections | Six steps | 14 | 4 | 5 |
| fresh | Joint corrections | Full triples | 2 | 0 | 1 |
| repeat | Empty slots | Two steps | 14 | 3 | 15 |
| repeat | Empty slots | Four steps | 1 | 2 | 0 |
| repeat | Empty slots | Six steps | 16 | 1 | 3 |
| repeat | Empty slots | Full triples | 0 | 0 | 2 |
| repeat | Ranked corrections | Two steps | 13 | 4 | 8 |
| repeat | Ranked corrections | Four steps | 2 | 1 | 1 |
| repeat | Ranked corrections | Six steps | 16 | 1 | 2 |
| repeat | Ranked corrections | Full triples | 0 | 0 | 1 |
| repeat | Random corrections | Two steps | 14 | 3 | 17 |
| repeat | Random corrections | Four steps | 1 | 2 | 0 |
| repeat | Random corrections | Six steps | 16 | 1 | 2 |
| repeat | Random corrections | Full triples | 0 | 0 | 4 |
| repeat | Joint corrections | Two steps | 10 | 7 | 5 |
| repeat | Joint corrections | Four steps | 2 | 1 | 0 |
| repeat | Joint corrections | Six steps | 16 | 1 | 2 |
| repeat | Joint corrections | Full triples | 0 | 0 | 1 |

### Does repacking preserve responses to both instructions?

A shortcut that returns the first output in the final table for every request scores 20 of 180. Choosing the first output at the requested step scores 60 without using the start. These are mathematical controls for this task design.

For each correct answer we require two other correct answers on the same tables. One changes only the start, the other only the depth. The fourth question changes both. All four answers differ. Groups overlap, so we also count distinct families with at least one successful trio.

Kept, lost and new compare identical trios against 3.22B Q4. Four counts complete sets of four, once per set. These exploratory checks can still pass by chance.

| Panel | File | Families /20 | Trios /720 | Kept | Lost | New | Four /180 |
|---|---|---:|---:|---:|---:|---:|---:|
| fresh | Original 3.22B Q4 | 4 | 6 | 6 | 0 | 0 | 0 |
| fresh | Empty slots | 5 | 8 | 3 | 3 | 5 | 0 |
| fresh | Ranked corrections | 4 | 5 | 4 | 2 | 1 | 0 |
| fresh | Random corrections | 6 | 9 | 3 | 3 | 6 | 0 |
| fresh | Joint corrections | 4 | 5 | 3 | 3 | 2 | 0 |
| repeat | Original 3.22B Q4 | 4 | 4 | 4 | 0 | 0 | 0 |
| repeat | Empty slots | 10 | 12 | 3 | 1 | 9 | 0 |
| repeat | Ranked corrections | 5 | 6 | 3 | 1 | 3 | 0 |
| repeat | Random corrections | 9 | 12 | 4 | 0 | 8 | 0 |
| repeat | Joint corrections | 1 | 1 | 1 | 3 | 0 | 0 |

### Can a smaller file still use the same tools?

The original 3.22B file and all corrections use the same 24-token limits. Read supplies the evidence. Search requires autonomous selection.

| File | Task | Original | After | Kept | Lost | New |
|---|---|---:|---:|---:|---:|---:|
| Empty slots | Routes | 81 | 96 | 73 | 8 | 23 |
| Empty slots | Read | 13 | 15 | 12 | 1 | 3 |
| Empty slots | Search | 0 | 0 | 0 | 0 | 0 |
| Empty slots | Search with example | 0 | 0 | 0 | 0 | 0 |
| Empty slots | Short pairs | 4 | 6 | 4 | 0 | 2 |
| Ranked corrections | Routes | 81 | 85 | 74 | 7 | 11 |
| Ranked corrections | Read | 13 | 13 | 12 | 1 | 1 |
| Ranked corrections | Search | 0 | 0 | 0 | 0 | 0 |
| Ranked corrections | Search with example | 0 | 0 | 0 | 0 | 0 |
| Ranked corrections | Short pairs | 4 | 5 | 4 | 0 | 1 |
| Random corrections | Routes | 81 | 96 | 72 | 9 | 24 |
| Random corrections | Read | 13 | 16 | 12 | 1 | 4 |
| Random corrections | Search | 0 | 0 | 0 | 0 | 0 |
| Random corrections | Search with example | 0 | 0 | 0 | 0 | 0 |
| Random corrections | Short pairs | 4 | 6 | 4 | 0 | 2 |
| Joint corrections | Routes | 81 | 85 | 74 | 7 | 11 |
| Joint corrections | Read | 13 | 13 | 12 | 1 | 1 |
| Joint corrections | Search | 0 | 0 | 0 | 0 | 0 |
| Joint corrections | Search with example | 0 | 0 | 0 | 0 | 0 |
| Joint corrections | Short pairs | 4 | 5 | 4 | 0 | 1 |

Both students use the 768-token deadline. Kept, lost and new compare against the original Q4 file. Missed counts teacher successes absent from the new file. Seconds sum generation calls. MiB sums the model, cache and compute buffers.

| File | Pairs kept | Lost | New | Missed | Games kept | Lost | New | Missed | Seconds | GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty slots | 63 | 4 | 2 | 33 | 20 | 3 | 0 | 4 | 378.1 | 3,690 |
| Ranked corrections | 62 | 5 | 2 | 34 | 21 | 2 | 1 | 2 | 392.5 | 3,690 |

| File | Skill | Kept | Lost | New | Missed | Teacher solved and lost | Teacher solved and gained |
|---|---|---:|---:|---:|---:|---:|---:|
| Empty slots | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 |
| Empty slots | Ordering | 14 | 0 | 2 | 0 | 0 | 2 |
| Empty slots | Coordinates | 15 | 0 | 0 | 1 | 0 | 0 |
| Empty slots | Corrections | 13 | 3 | 0 | 3 | 3 | 0 |
| Empty slots | Logic | 0 | 0 | 0 | 14 | 0 | 0 |
| Empty slots | Riddles | 1 | 0 | 0 | 13 | 0 | 0 |
| Empty slots | Grid rule | 4 | 1 | 0 | 2 | 1 | 0 |
| Empty slots | Switch game | 20 | 3 | 0 | 4 | 3 | 0 |
| Ranked corrections | Arithmetic | 16 | 0 | 0 | 0 | 0 | 0 |
| Ranked corrections | Ordering | 14 | 0 | 2 | 0 | 0 | 2 |
| Ranked corrections | Coordinates | 15 | 0 | 0 | 1 | 0 | 0 |
| Ranked corrections | Corrections | 12 | 4 | 0 | 4 | 4 | 0 |
| Ranked corrections | Logic | 0 | 0 | 0 | 14 | 0 | 0 |
| Ranked corrections | Riddles | 1 | 0 | 0 | 13 | 0 | 0 |
| Ranked corrections | Grid rule | 4 | 1 | 0 | 2 | 1 | 0 |
| Ranked corrections | Switch game | 21 | 2 | 1 | 2 | 2 | 1 |

### Which changed activations should survive narrowing?

We [cut each feed-forward layer from 8,352 channels to 5,120](ACTIVATIONS.md#can-matched-activation-changes-guide-physical-removal). All three models have 2,447,539,200 text parameters. Mixed is the earlier fit. Contrast and Unrelated add 6,400 activation differences per layer with identical total weight. Only the pairing changes.

Two new panels have 16 pairs each. The original student supplies partial work for both versions of the question. Distance measures total variation from its predictions. Change measures error in the response to changing the question while holding the work fixed. Focus uses the four most sensitive positions per prefix. Lower is better. Each activation substitution had to match the standalone native weights exactly, with rollback checked separately.

| Edit | Panel | Distance | Change | Focus |
|---|---:|---:|---:|---:|
| Mixed · 5120 | 1 | 0.08461 | 0.00579 | 0.02235 |
| Mixed · 5120 | 2 | 0.08326 | 0.00592 | 0.02148 |
| Contrast · 5120 | 1 | 0.08688 | 0.00553 | 0.02293 |
| Contrast · 5120 | 2 | 0.08249 | 0.00575 | 0.01975 |
| Unrelated · 5120 | 1 | 0.08408 | 0.00595 | 0.02455 |
| Unrelated · 5120 | 2 | 0.08490 | 0.00545 | 0.02084 |

For each matched pair, subtract the first model’s error from the second at the four most sensitive positions per prefix. Negative values favor the second model. Changes are in percentage points. The exploratory 95% intervals resample 32 complete pairs 2,000 times.

| From | To | Improved /32 | Panel 1 | Panel 2 | Mean | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Mixed · 5120 | Contrast · 5120 | 18 | +0.058 | -0.173 | -0.057 | -0.22 to +0.09 |
| Mixed · 5120 | Unrelated · 5120 | 14 | +0.220 | -0.064 | +0.078 | -0.07 to +0.25 |
| Unrelated · 5120 | Contrast · 5120 | 16 | -0.162 | -0.109 | -0.135 | -0.32 to +0.04 |

### Does the effect depend on which layers we replace?

In a separate 16-pair check, substitute layers 0–8, 9–17, 18–25 or all 26 together into the 3.22B model. Compare the resulting total variation from the original at the end of the prompt and after the supplied work. Each difference subtracts the named control from Contrast, in percentage points. Negative values favor Contrast. Both counts pairs with lower error at both positions. Intervals resample the 16 pairs.

| Control | Layers | Prompt | 95% interval | Work | 95% interval | Both /16 |
|---|---|---:|---:|---:|---:|---:|
| Mixed · 5120 | Early | -1.409 | -2.18 to -0.59 | +1.158 | -0.69 to +3.70 | 3 |
| Mixed · 5120 | Middle | +1.843 | +0.99 to +2.75 | -1.572 | -3.82 to -0.12 | 3 |
| Mixed · 5120 | Late | +0.791 | +0.21 to +1.41 | -0.408 | -1.21 to +0.23 | 0 |
| Mixed · 5120 | All | -0.957 | -1.92 to -0.09 | +0.002 | -2.08 to +2.18 | 7 |
| Unrelated · 5120 | Early | +3.934 | +3.34 to +4.57 | -0.820 | -3.60 to +1.59 | 0 |
| Unrelated · 5120 | Middle | +2.589 | +1.66 to +3.59 | -0.790 | -1.87 to -0.01 | 0 |
| Unrelated · 5120 | Late | +0.688 | -0.09 to +1.48 | -0.181 | -0.92 to +0.55 | 1 |
| Unrelated · 5120 | All | +2.248 | +1.47 to +3.13 | -0.671 | -3.38 to +1.84 | 0 |

### What does a narrower file cost to run?

GB10 CPU with three threads and one request at a time. Two passes in reverse order relative to each other. Each new server warmed up before generating 16 tokens from the same 31-token prompt without prompt caching. Peak resident memory in MiB includes mapped pages. Times cover the uncached request. The measurements share the machine with other jobs.

| Model | Parameters | File bytes | Peak 1 | Peak 2 | Seconds 1 | Seconds 2 |
|---|---:|---:|---:|---:|---:|---:|
| First 3.22B export | 3,221,978,112 | 2,143,632,288 | 3,050.3 | 3,050.2 | 2.595 | 2.106 |
| Mixed · 5120 | 2,447,539,200 | 1,552,260,000 | 2,147.5 | 2,147.5 | 1.869 | 1.983 |
| Contrast · 5120 | 2,447,539,200 | 1,552,260,000 | 2,147.5 | 2,147.5 | 1.751 | 1.806 |
| Unrelated · 5120 | 2,447,539,200 | 1,552,260,000 | 2,147.5 | 2,147.5 | 1.989 | 1.752 |
| Mixed · 3072 | 1,956,805,632 | 1,255,136,160 | 1,863.5 | 1,863.4 | 1.671 | 1.329 |

### Do the smaller files preserve both parts of a route instruction?

These 24 families of letter tables each ask for three starts at four depths. The 120B teacher and standalone students receive the same questions. Match teacher answers within the same reply limit. The direct calls use 24 tokens. The deliberating runs use 768 tokens and different instructions for the reply. All starts requires three correct answers at the same depth.

| Model | Limit | Exact /288 | Two /72 | Four /72 | Five /72 | Six /72 | All starts /96 | Teacher kept | Teacher missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | 24 | 138 | 61 | 27 | 27 | 23 | 15 | 138 | 0 |
| First 3.22B export | 24 | 81 | 50 | 7 | 2 | 22 | 6 | 57 | 81 |
| Mixed · 5120 | 24 | 45 | 18 | 7 | 3 | 17 | 1 | 25 | 113 |
| Contrast · 5120 | 24 | 68 | 23 | 10 | 7 | 28 | 0 | 41 | 97 |
| Unrelated · 5120 | 24 | 91 | 34 | 18 | 11 | 28 | 2 | 58 | 80 |
| Mixed · 3072 | 24 | 12 | 0 | 3 | 0 | 9 | 0 | 9 | 129 |

A trio requires three correct answers on the same tables with separate changes to start and depth. Four requires the combined change as well. These sets overlap. Families counts distinct families with at least one successful trio. Kept and missed follow the exact same trios, with the 3.22B source or 120B teacher at the same limit.

| Model | Limit | Families /24 | Trios /1,728 | Source kept | Teacher kept | Teacher missed | Four /432 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B | 24 | 22 | 152 | – | 152 | 0 | 9 |
| First 3.22B export | 24 | 19 | 32 | 32 | 10 | 142 | 0 |
| Mixed · 5120 | 24 | 3 | 8 | 0 | 6 | 146 | 1 |
| Contrast · 5120 | 24 | 10 | 15 | 0 | 3 | 149 | 0 |
| Unrelated · 5120 | 24 | 12 | 35 | 1 | 10 | 142 | 1 |
| Mixed · 3072 | 24 | 0 | 0 | 0 | 0 | 152 | 0 |

Changes in exact answers compare the second file with the first. Positive changes favor the second. Exploratory 95% intervals resample 24 whole families 2,000 times.

| Limit | From | To | Kept | Lost | Gained | Families improved /24 | Net pp | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 24 | First 3.22B export | Contrast · 5120 | 29 | 52 | 39 | 3 | -4.51 | -8.68 to -0.35 |
| 24 | First 3.22B export | Unrelated · 5120 | 38 | 43 | 53 | 12 | +3.47 | -2.78 to +9.72 |
| 24 | Mixed · 5120 | Contrast · 5120 | 34 | 11 | 34 | 17 | +7.99 | +4.17 to +11.46 |
| 24 | Unrelated · 5120 | Contrast · 5120 | 55 | 36 | 13 | 3 | -7.99 | -11.81 to -4.17 |

### Can the narrower files still use tools?

Compare the 3.22B source with each standalone Q4 export at 24 tokens per call. Read supplies the evidence, while each search condition requires independent tool use.

| Model | Test | Source | Edited | Kept | Lost | Gained |
|---|---|---:|---:|---:|---:|---:|
| Mixed · 5120 | Routes | 81 | 45 | 17 | 64 | 28 |
| Mixed · 5120 | Read | 13 | 12 | 7 | 6 | 5 |
| Mixed · 5120 | Search | 0 | 0 | 0 | 0 | 0 |
| Mixed · 5120 | Search with example | 0 | 0 | 0 | 0 | 0 |
| Mixed · 5120 | Short pairs | 4 | 5 | 4 | 0 | 1 |
| Contrast · 5120 | Routes | 81 | 68 | 29 | 52 | 39 |
| Contrast · 5120 | Read | 13 | 12 | 7 | 6 | 5 |
| Contrast · 5120 | Search | 0 | 0 | 0 | 0 | 0 |
| Contrast · 5120 | Search with example | 0 | 0 | 0 | 0 | 0 |
| Contrast · 5120 | Short pairs | 4 | 5 | 4 | 0 | 1 |
| Unrelated · 5120 | Routes | 81 | 91 | 38 | 43 | 53 |
| Unrelated · 5120 | Read | 13 | 12 | 7 | 6 | 5 |
| Unrelated · 5120 | Search | 0 | 0 | 0 | 0 | 0 |
| Unrelated · 5120 | Search with example | 0 | 0 | 0 | 0 | 0 |
| Unrelated · 5120 | Short pairs | 4 | 5 | 4 | 0 | 1 |

## Can the same edit teach a rule and spare other decisions?

Train on 288 answers from the deliberating 120B teacher. The labels agree with the answer key throughout. Use the original 3.22B source and the 2.45B file from the unrelated-change calibration. [Fit the change to the activations](ACTIVATIONS.md#can-an-edit-follow-the-activations-of-one-skill) of route questions while reducing its effect on evidence and generated work. Compare with the full edit and a control that rescales each original update to the fitted norm before rounding.

Percentages measure the size of each change relative to the full update after rounding. Routes, Evidence and Work use the original activations at twelve projections on separate examples. Route error measures the difference from the full update’s response on routes. A large response alone need not preserve its direction.

The last three columns measure total variation of the actual next-token distribution from the unedited model with all changes in place. We observe 72 routes, 64 evidence requests and 16 prefixes of work. A lower number on unrelated inputs is desirable. This probe supplies the work and tests no final answers. Each edit must reproduce the activation intervention, source rollback and independent reload.

| Size | Edit | Norm | Routes | Route error | Evidence | Work | Route TV | Evidence TV | Work TV |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.45B | Full update | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 0.76593 | 0.20386 | 0.05205 |
| 2.45B | Activation fit | 100.06% | 98.27% | 6.94% | 9.39% | 25.20% | 0.75507 | 0.07497 | 0.01733 |
| 2.45B | Matched norm | 100.07% | 114.03% | 26.89% | 113.30% | 112.15% | 0.76261 | 0.21442 | 0.05697 |
| 3.22B | Full update | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 0.82306 | 0.21330 | 0.03823 |
| 3.22B | Activation fit | 134.30% | 98.68% | 5.44% | 8.53% | 24.65% | 0.82429 | 0.15043 | 0.00944 |
| 3.22B | Matched norm | 134.30% | 147.57% | 51.31% | 142.42% | 144.20% | 0.82340 | 0.17460 | 0.05770 |

### Does route distillation survive Q4 export?

Each standalone student has 24 tokens. Each 2.45B file occupies 1,552,260,000 bytes. Each 3.22B file occupies 2,143,632,288 bytes. The teacher solved 138 of 288 at 24 tokens and 288 at 768. The last two columns count the teacher successes missed at those limits. Only the first comparison matches budgets.

Starts requires every start at one depth. Stops requires every depth for one start. The [overlapping trios and sets of four](#do-the-smaller-files-preserve-both-parts-of-a-route-instruction) vary both instructions. Lost counts trios the source solved that the edit missed.

| Size | Edit | Exact /288 | Starts /96 | Stops /72 | Trios /1,728 | Lost | Four /432 | Missed 24 | Missed 768 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.45B | Unchanged | 91 | 2 | 0 | 35 | 0 | 1 | 80 | 197 |
| 2.45B | Full update | 138 | 21 | 3 | 165 | 18 | 13 | 48 | 150 |
| 2.45B | Activation fit | 131 | 19 | 4 | 139 | 23 | 11 | 50 | 157 |
| 2.45B | Matched norm | 135 | 22 | 3 | 158 | 19 | 11 | 48 | 153 |
| 3.22B | Unchanged | 81 | 6 | 0 | 32 | 0 | 0 | 81 | 207 |
| 3.22B | Full update | 270 | 78 | 63 | 1468 | 6 | 356 | 8 | 18 |
| 3.22B | Activation fit | 264 | 72 | 55 | 1350 | 4 | 315 | 8 | 24 |
| 3.22B | Matched norm | 235 | 52 | 41 | 994 | 11 | 216 | 24 | 53 |

Changes in exact answers resample 24 families for the exploratory intervals. The same development families have informed earlier experiments.

| Size | From | To | Kept | Lost | New | Improved /24 | Net pp | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 2.45B | Unchanged | Full update | 65 | 26 | 73 | 19 | +16.32 | +11.11 to +21.88 |
| 2.45B | Unchanged | Activation fit | 62 | 29 | 69 | 20 | +13.89 | +9.38 to +18.40 |
| 2.45B | Full update | Activation fit | 121 | 17 | 10 | 5 | -2.43 | -5.90 to +1.04 |
| 2.45B | Matched norm | Activation fit | 118 | 17 | 13 | 6 | -1.39 | -4.86 to +2.08 |
| 2.45B | Unchanged | Matched norm | 65 | 26 | 70 | 19 | +15.28 | +10.07 to +20.49 |
| 3.22B | Unchanged | Full update | 76 | 5 | 194 | 24 | +65.62 | +60.42 to +70.49 |
| 3.22B | Unchanged | Activation fit | 78 | 3 | 186 | 24 | +63.54 | +59.03 to +68.06 |
| 3.22B | Full update | Activation fit | 261 | 9 | 3 | 2 | -2.08 | -4.17 to +0.00 |
| 3.22B | Matched norm | Activation fit | 227 | 8 | 37 | 15 | +10.07 | +5.21 to +15.62 |
| 3.22B | Unchanged | Matched norm | 68 | 13 | 167 | 24 | +53.47 | +46.88 to +59.72 |

Each guard uses the same 24-token limit before and after the edit. Read supplies evidence while Search requires independent tool calls on the frozen sources.

| Size | Edit | Guard | Before | Edited | Kept | Lost | New |
|---|---|---|---:|---:|---:|---:|---:|
| 2.45B | Full update | Read | 12 | 12 | 12 | 0 | 0 |
| 2.45B | Full update | Search | 0 | 0 | 0 | 0 | 0 |
| 2.45B | Full update | Search with example | 0 | 0 | 0 | 0 | 0 |
| 2.45B | Full update | Short pairs | 5 | 5 | 4 | 1 | 1 |
| 2.45B | Activation fit | Read | 12 | 12 | 12 | 0 | 0 |
| 2.45B | Activation fit | Search | 0 | 0 | 0 | 0 | 0 |
| 2.45B | Activation fit | Search with example | 0 | 0 | 0 | 0 | 0 |
| 2.45B | Activation fit | Short pairs | 5 | 5 | 4 | 1 | 1 |
| 2.45B | Matched norm | Read | 12 | 12 | 12 | 0 | 0 |
| 2.45B | Matched norm | Search | 0 | 0 | 0 | 0 | 0 |
| 2.45B | Matched norm | Search with example | 0 | 0 | 0 | 0 | 0 |
| 2.45B | Matched norm | Short pairs | 5 | 5 | 4 | 1 | 1 |
| 3.22B | Full update | Read | 13 | 19 | 13 | 0 | 6 |
| 3.22B | Full update | Search | 0 | 0 | 0 | 0 | 0 |
| 3.22B | Full update | Search with example | 0 | 0 | 0 | 0 | 0 |
| 3.22B | Full update | Short pairs | 4 | 6 | 4 | 0 | 2 |
| 3.22B | Activation fit | Read | 13 | 13 | 12 | 1 | 1 |
| 3.22B | Activation fit | Search | 0 | 0 | 0 | 0 | 0 |
| 3.22B | Activation fit | Search with example | 0 | 0 | 0 | 0 | 0 |
| 3.22B | Activation fit | Short pairs | 4 | 7 | 4 | 0 | 3 |
| 3.22B | Matched norm | Read | 13 | 20 | 13 | 0 | 7 |
| 3.22B | Matched norm | Search | 0 | 0 | 0 | 0 | 0 |
| 3.22B | Matched norm | Search with example | 0 | 0 | 0 | 0 | 0 |
| 3.22B | Matched norm | Short pairs | 4 | 5 | 4 | 0 | 1 |

### Does the student react only to relevant changes?

Each of 16 new maps contains seven tables. Change the fourth table. A question about the third step must keep its answer. A question about the sixth must change it. The last table is always irrelevant. All questions are asked independently with no supplied work. [Protocol](ACTIVATIONS.md#when-should-a-revised-instruction-change-the-answer)

Stable and Changed each require two exact answers. Both requires all four for one start. Maps requires all twelve for all three starts. Missed counts the teacher’s complete sets of four that a file lost at the same budget. A dash means the comparison is unavailable. Cut counts unfinished replies.

| Tokens | Size | Edit | Right /192 | Cut | Stable /48 | Changed /48 | Both /48 | Maps /16 | Missed |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B | Teacher | 74 | 0 | 21 | 2 | 2 | 0 | – |
| 24 | 2.45B | Unchanged | 52 | 0 | 16 | 1 | 0 | 0 | 2 |
| 24 | 3.22B | Unchanged | 22 | 0 | 9 | 0 | 0 | 0 | 2 |
| 24 | 2.45B | Full update | 80 | 0 | 26 | 1 | 1 | 0 | 2 |
| 24 | 2.45B | Activation fit | 85 | 0 | 27 | 2 | 2 | 0 | 1 |
| 24 | 2.45B | Matched norm | 78 | 0 | 24 | 2 | 2 | 0 | 2 |
| 24 | 3.22B | Full update | 178 | 0 | 47 | 38 | 37 | 8 | 0 |
| 24 | 3.22B | Activation fit | 174 | 0 | 48 | 35 | 35 | 6 | 0 |
| 24 | 3.22B | Matched norm | 167 | 0 | 47 | 30 | 29 | 6 | 0 |
| 768 | 120B | Teacher | 192 | 0 | 48 | 48 | 48 | 16 | – |

These changes count complete sets of four against the unchanged file of the same size.

| Tokens | Size | Edit | Kept | Lost | New |
|---:|---|---|---:|---:|---:|
| 24 | 2.45B | Full update | 0 | 0 | 1 |
| 24 | 2.45B | Activation fit | 0 | 0 | 2 |
| 24 | 2.45B | Matched norm | 0 | 0 | 2 |
| 24 | 3.22B | Full update | 0 | 0 | 37 |
| 24 | 3.22B | Activation fit | 0 | 0 | 35 |
| 24 | 3.22B | Matched norm | 0 | 0 | 29 |

### Did training preserve independent reasoning and interactive play?

The live deadline allows 768 tokens per reply, with space reserved for the answer. GPU MiB totals reported buffers. Seconds sum generation calls.

| Size | Edit | Pairs /112 | Wins /24 | MiB | Seconds |
|---|---|---:|---:|---:|---:|
| 3.22B | Full update | 67 | 16 | 3,961 | 433.9 |
| 3.22B | Activation fit | 66 | 16 | 3,961 | 424.2 |

Kept, Lost and New follow exact source successes at the same width. Missed counts 120B teacher successes absent from the edited model. The last two columns restrict losses and gains to teacher successes.

| Size | Edit | Skill | Before | After | Kept | Lost | New | Missed | Teacher lost | Teacher gained |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B | Full update | Arithmetic | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 |
| 3.22B | Full update | Ordering | 14 | 13 | 13 | 1 | 0 | 3 | 1 | 0 |
| 3.22B | Full update | Coordinates | 15 | 15 | 14 | 1 | 1 | 1 | 1 | 1 |
| 3.22B | Full update | Corrections | 16 | 14 | 14 | 2 | 0 | 2 | 2 | 0 |
| 3.22B | Full update | Logic | 0 | 0 | 0 | 0 | 0 | 14 | 0 | 0 |
| 3.22B | Full update | Riddles | 1 | 4 | 1 | 0 | 3 | 10 | 0 | 3 |
| 3.22B | Full update | Grid rule | 5 | 5 | 4 | 1 | 1 | 1 | 1 | 1 |
| 3.22B | Full update | Switch game | 23 | 16 | 16 | 7 | 0 | 8 | 7 | 0 |
| 3.22B | Activation fit | Arithmetic | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 |
| 3.22B | Activation fit | Ordering | 14 | 13 | 13 | 1 | 0 | 3 | 1 | 0 |
| 3.22B | Activation fit | Coordinates | 15 | 16 | 15 | 0 | 1 | 0 | 0 | 1 |
| 3.22B | Activation fit | Corrections | 16 | 15 | 15 | 1 | 0 | 1 | 1 | 0 |
| 3.22B | Activation fit | Logic | 0 | 1 | 0 | 0 | 1 | 13 | 0 | 1 |
| 3.22B | Activation fit | Riddles | 1 | 2 | 1 | 0 | 1 | 12 | 0 | 1 |
| 3.22B | Activation fit | Grid rule | 5 | 3 | 2 | 3 | 1 | 2 | 2 | 1 |
| 3.22B | Activation fit | Switch game | 23 | 16 | 15 | 8 | 1 | 8 | 8 | 1 |

## Does sorting preserve a rule learned before compression?

Keep the trained attention weights fixed. [Reorder linked feed-forward channels](ACTIVATIONS.md#can-we-organize-a-model-after-it-learns-the-rule) and compress the output projections to Q3_K. File size falls from 2,143,632,288 to 1,858,489,248 bytes (13.30% smaller). Padding increases the parameter count from 3,221,978,112 to 3,244,981,248. Every other tensor outside the three feed-forward projections per layer matches the trained file byte for byte.

Error is the mean of 26 ratios to the original order. Weight the squared column errors by earlier activation energy. This estimate excludes interactions between channels. The whole-block control retains every decoded value after undoing the permutation.

| Channel order | Relative error | Lower /26 | Higher /26 |
|---|---:|---:|---:|
| Original order | 100.00% | 0 | 0 |
| Whole blocks | 100.00% | 0 | 0 |
| Activation energy | 97.56% | 23 | 3 |

Repeat the [four-decision test](#does-the-student-react-only-to-relevant-changes) on the identical 16 maps. Kept, Lost and New count complete sets of four relative to the trained Q4 file. Missed counts teacher sets missing at that budget once verified. The original training run was chosen after the first evaluation, so these are paired retention checks on reused questions.

| Tokens | Order | Right /192 | Cut | Stable /48 | Changed /48 | Both /48 | Maps /16 | Kept | Lost | New | Missed |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | Trained Q4 | 178 | 0 | 47 | 38 | 37 | 8 | 37 | 0 | 0 | 0 |
| 24 | Original order | 168 | 0 | 47 | 31 | 30 | 5 | 28 | 9 | 2 | 1 |
| 24 | Whole blocks | 169 | 0 | 47 | 32 | 31 | 5 | 28 | 9 | 3 | 1 |
| 24 | Activation energy | 169 | 0 | 47 | 34 | 34 | 5 | 31 | 6 | 3 | 0 |

### What if the revised instruction moves?

Use the 24 maps with the edited table at positions two through six. Ask each question independently with a 24-token deadline. Stable and Changed each require two correct answers. Both requires all four. Maps requires all twelve. Missed counts the teacher’s complete sets of four missing from a student at this deadline.

| File | Right /288 | Cut | Stable /72 | Changed /72 | Both /72 | Maps /24 | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B | 145 | 0 | 50 | 8 | 5 | 0 | – |
| Original 3.22B | 96 | 0 | 41 | 1 | 1 | 0 | 5 |
| Trained 2.45B | 154 | 0 | 55 | 4 | 2 | 0 | 5 |
| Trained 3.22B | 257 | 0 | 64 | 60 | 54 | 11 | 0 |
| Original order | 255 | 0 | 65 | 55 | 50 | 9 | 1 |
| Whole blocks | 255 | 0 | 66 | 55 | 51 | 9 | 1 |
| Activation energy | 259 | 0 | 67 | 59 | 55 | 12 | 1 |

Each row below covers four maps. Shared losses count trained successes absent from all three compressed versions. Locations and requested depths vary together, so a separate [matched test](ACTIVATIONS.md#holding-the-answer-fixed-as-the-edit-moves) fixes both requested depths and changes only which table is edited.

| Early stop | Edit | Late stop | Trained /12 | Original order | Whole blocks | Activation energy | Shared losses |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 5 | 5 | 8 | 8 | 8 | 0 |
| 2 | 3 | 4 | 10 | 10 | 10 | 10 | 0 |
| 2 | 4 | 6 | 8 | 7 | 8 | 8 | 0 |
| 3 | 5 | 6 | 10 | 8 | 8 | 12 | 0 |
| 4 | 5 | 5 | 12 | 11 | 11 | 12 | 0 |
| 2 | 6 | 6 | 9 | 6 | 6 | 5 | 4 |

Compare complete sets of four. Up and Down count maps where more or fewer starts pass. Exploratory intervals resample the 24 maps, keeping all three starts together.

| From | To | Kept | Lost | New | Up | Down | Net pp | 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Trained 3.22B | Original order | 46 | 8 | 4 | 4 | 6 | -5.56 | -16.67 to +4.17 |
| Trained 3.22B | Whole blocks | 46 | 8 | 5 | 5 | 6 | -4.17 | -15.28 to +6.94 |
| Original order | Whole blocks | 50 | 0 | 1 | 1 | 0 | +1.39 | +0.00 to +4.17 |
| Trained 3.22B | Activation energy | 49 | 5 | 6 | 6 | 3 | +1.39 | -9.72 to +11.11 |
| Original order | Activation energy | 48 | 2 | 7 | 6 | 2 | +6.94 | -1.39 to +15.28 |
| Whole blocks | Activation energy | 49 | 2 | 6 | 5 | 2 | +5.56 | -2.78 to +13.89 |

### Does the location of the correction matter?

On 32 new maps, two different corrections give identical final destinations. Ask about steps two and six with no edit and with changes at step five or six. Each position requires all four answers for one start. Both requires all six unique answers. Missed counts sets of six completed by the teacher and absent from the file under the same 24-token limit.

| Model | Exact /576 | Fifth /96 | Sixth /96 | Fifth only | Sixth only | Both /96 | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trained 3.22B | 532 | 76 | 79 | 1 | 4 | 75 | – |
| Original order | 516 | 70 | 70 | 3 | 3 | 67 | – |
| Whole blocks | 513 | 69 | 71 | 2 | 4 | 67 | – |
| Activation energy | 519 | 72 | 74 | 3 | 5 | 69 | – |

Kept, Lost and New count sets of six against the trained Q4 model. For its successful starts, score the two edits separately. Losses can overlap.

| Order | Kept | Lost | New | Failed fifth | Failed sixth |
|---|---:|---:|---:|---:|---:|
| Original order | 61 | 14 | 6 | 11 | 14 |
| Whole blocks | 61 | 14 | 6 | 12 | 13 |
| Activation energy | 63 | 12 | 6 | 10 | 10 |

The sorted file must handle both corrections for the same start. Intervals resample the 32 maps. Up and Down count maps that gained or lost complete starts.

| From | To | Kept | Lost | New | Up | Down | Net pp | 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Trained 3.22B | Activation energy | 63 | 12 | 6 | 3 | 7 | -6.25 | -14.58 to +1.04 |
| Original order | Activation energy | 60 | 7 | 9 | 7 | 7 | +2.08 | -7.29 to +11.46 |
| Whole blocks | Activation energy | 61 | 6 | 8 | 6 | 6 | +2.08 | -6.25 to +11.46 |

### How much generation did the decision take?

Here the reference is always the 120B teacher with 768 tokens available. A 24-token row compares a direct response with a deliberating teacher, so the budgets differ. The other tables compare equal budgets. Fourth has 48 sets of four and Moving has 72. Shared, Missed and Extra count matched complete sets against that longer teacher run.

Tokens per reply includes the generated end token and all unsuccessful attempts. Tokens per set divides all generated tokens by the number of correct sets, with a dash for zero. This measures generation length. Model sizes, tokenizers, prompt processing and hardware also affect cost.

| Panel | File | Limit | Cut | Tokens per reply | Tokens per set | Sets | Shared | Missed | Extra |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fourth | Teacher | 24 | 0 | 2.0 | 192.0 | 2 | 2 | 46 | 0 |
| Fourth | Teacher | 768 | 0 | 169.3 | 677.2 | 48 | 48 | 0 | 0 |
| Fourth | Original 3.22B | 24 | 0 | 2.0 | – | 0 | 0 | 48 | 0 |
| Fourth | Trained 2.45B | 24 | 0 | 2.0 | 384.0 | 1 | 1 | 47 | 0 |
| Fourth | Trained 3.22B | 24 | 0 | 2.0 | 10.4 | 37 | 37 | 11 | 0 |
| Fourth | Original order | 24 | 0 | 2.0 | 12.8 | 30 | 30 | 18 | 0 |
| Fourth | Whole blocks | 24 | 0 | 2.0 | 12.4 | 31 | 31 | 17 | 0 |
| Fourth | Activation energy | 24 | 0 | 2.0 | 11.3 | 34 | 34 | 14 | 0 |

These independent 24-token responses compare each file to the trained Q4 parent. Read supplies evidence. Search requires tool calls. MiB sums GPU buffers. Seconds covers the 288 route calls for that entire file, repeated for reference on each row. A resumed run has no full timing.

| Order | Task | Parent | After | Kept | Lost | New | MiB | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original order | Routes | 270 | 266 | 261 | 9 | 5 | 3,066 | 5.95 |
| Original order | Read | 19 | 18 | 18 | 1 | 0 | 3,066 | 5.95 |
| Original order | Search | 0 | 0 | 0 | 0 | 0 | 3,066 | 5.95 |
| Original order | Search with example | 0 | 0 | 0 | 0 | 0 | 3,066 | 5.95 |
| Original order | Short pairs | 6 | 4 | 4 | 2 | 0 | 3,066 | 5.95 |
| Whole blocks | Routes | 270 | 269 | 263 | 7 | 6 | 3,066 | 5.97 |
| Whole blocks | Read | 19 | 18 | 18 | 1 | 0 | 3,066 | 5.97 |
| Whole blocks | Search | 0 | 0 | 0 | 0 | 0 | 3,066 | 5.97 |
| Whole blocks | Search with example | 0 | 0 | 0 | 0 | 0 | 3,066 | 5.97 |
| Whole blocks | Short pairs | 6 | 4 | 4 | 2 | 0 | 3,066 | 5.97 |
| Activation energy | Routes | 270 | 265 | 259 | 11 | 6 | 3,066 | 6.10 |
| Activation energy | Read | 19 | 21 | 19 | 0 | 2 | 3,066 | 6.10 |
| Activation energy | Search | 0 | 0 | 0 | 0 | 0 | 3,066 | 6.10 |
| Activation energy | Search with example | 0 | 0 | 0 | 0 | 0 | 3,066 | 6.10 |
| Activation energy | Short pairs | 6 | 6 | 5 | 1 | 1 | 3,066 | 6.10 |

The separate live reasoning panel gives 768 tokens per answer. Missed counts teacher successes missing after compression.

| Order | Skill | Parent | After | Kept | Lost | New | Missed |
|---|---|---:|---:|---:|---:|---:|---:|
| Original order | balance | 16 | 16 | 16 | 0 | 0 | 0 |
| Original order | order | 13 | 13 | 13 | 0 | 0 | 3 |
| Original order | grid | 15 | 16 | 15 | 0 | 1 | 0 |
| Original order | evidence | 14 | 15 | 13 | 1 | 2 | 1 |
| Original order | logic | 0 | 0 | 0 | 0 | 0 | 14 |
| Original order | riddle | 4 | 1 | 1 | 3 | 0 | 13 |
| Original order | rule | 5 | 4 | 4 | 1 | 0 | 1 |
| Original order | game | 16 | 16 | 12 | 4 | 4 | 8 |
| Activation energy | balance | 16 | 16 | 16 | 0 | 0 | 0 |
| Activation energy | order | 13 | 13 | 12 | 1 | 1 | 3 |
| Activation energy | grid | 15 | 15 | 14 | 1 | 1 | 1 |
| Activation energy | evidence | 14 | 14 | 13 | 1 | 1 | 2 |
| Activation energy | logic | 0 | 0 | 0 | 0 | 0 | 14 |
| Activation energy | riddle | 4 | 3 | 1 | 3 | 2 | 12 |
| Activation energy | rule | 5 | 4 | 4 | 1 | 0 | 1 |
| Activation energy | game | 16 | 20 | 15 | 1 | 5 | 4 |

## Can three-bit weights preserve a changed decision?

Take the trained Q4 file as the reference. [Adjust signed levels](ACTIVATIONS.md#can-we-change-individual-three-bit-values-to-preserve-a-decision) in the sorted Q3_K projections. The number of parameters, all scales and all unrelated weights stay fixed. All three fits use the same inputs. Output fit minimizes the projection error on each input. Changed input adds the error on the difference between matched inputs. Unrelated pairs uses deliberately mismatched differences.

Count individual codes that differ after six rounds, excluding padding. Reduction is the mean fractional drop in each layer’s own calibration objective. Different objectives do not have a common scale.

| Edit | Levels changed | Share | Reduction | File bytes |
|---|---:|---:|---:|---:|
| Output fit | 3,830 | 0.001% | 0.24% | 1,858,489,248 |
| Changed input | 7,475 | 0.001% | 0.17% | 1,858,489,248 |
| Unrelated pairs | 31,034 | 0.005% | 0.32% | 1,858,489,248 |

On independent examples, compare the next-token distribution to the trained Q4 reconstruction. TV is the mean total variation. Change error measures how far the difference between two predictions moves away from its reference. Lower is better for both. Improved counts pairs with less change error than the sorted version. Agree counts individual top-token matches. Work uses both questions with each generated prefix at up to 16 and 48 tokens, so these observations share questions.

The BF16 reconstruction uses the original channel order. Each intervention on all 26 projection outputs reproduced the physical weight edit and passed rollback checks. The following deployment tests use the packed files in their actual sorted order.

| Edit | Input | TV | Change error | Improved | Pairs | Agree |
|---|---|---:|---:|---:|---:|---:|
| Sorted file | Routes | 0.12999 | 0.10944 | – | 48 | 82/96 |
| Sorted file | Evidence | 0.10603 | 0.05156 | – | 48 | 88/96 |
| Sorted file | Work | 0.07684 | 0.00432 | – | 64 | 125/128 |
| Output fit | Routes | 0.13047 | 0.11197 | 21 | 48 | 83/96 |
| Output fit | Evidence | 0.11051 | 0.05471 | 18 | 48 | 87/96 |
| Output fit | Work | 0.07693 | 0.00618 | 31 | 64 | 125/128 |
| Changed input | Routes | 0.13032 | 0.11188 | 17 | 48 | 83/96 |
| Changed input | Evidence | 0.11296 | 0.05390 | 17 | 48 | 87/96 |
| Changed input | Work | 0.07696 | 0.00577 | 19 | 64 | 125/128 |
| Unrelated pairs | Routes | 0.13614 | 0.11683 | 22 | 48 | 82/96 |
| Unrelated pairs | Evidence | 0.11717 | 0.05485 | 21 | 48 | 85/96 |
| Unrelated pairs | Work | 0.07945 | 0.00397 | 40 | 64 | 125/128 |

### How many lost decisions did the new values recover?

On the repeated matched corrections, the trained Q4 model solved 75 sets of six. The sorted file kept 63 and missed 12. Shared counts Q4 successes still present, Recovered counts previously missing Q4 sets, and Dropped counts previously shared sets now lost. Lost and New compare against every sorted-file success.

| Edit | Exact /576 | Sets /96 | Shared | Recovered | Dropped | Lost | New |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sorted file | 519 | 69 | 63 | 0 | 0 | 0 | 0 |
| Output fit | 519 | 70 | 63 | 0 | 0 | 0 | 1 |
| Changed input | 518 | 68 | 63 | 1 | 1 | 2 | 1 |
| Unrelated pairs | 516 | 69 | 63 | 0 | 0 | 0 | 0 |

Resample 32 whole maps for exploratory intervals on the change in complete sets. Up and Down count maps with more or fewer complete starts than the sorted file.

| Edit | Kept | Lost | New | Up | Down | Net pp | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Output fit | 69 | 0 | 1 | 1 | 0 | +1.04 | +0.00 to +3.12 |
| Changed input | 67 | 2 | 1 | 1 | 2 | -1.04 | -5.21 to +2.08 |
| Unrelated pairs | 69 | 0 | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |

### Do any gains survive across tasks?

The first comparison allows 24 tokens per reply. Read supplies both records. Search requires the student to use the tools. Shared, Recovered and Dropped track successes from the trained Q4 parent. Lost and New cover all successes before and after the code changes.

| Edit | Task | Parent | Sorted | Edited | Shared | Recovered | Dropped | Lost | New |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Output fit | Routes | 270 | 265 | 265 | 260 | 1 | 0 | 1 | 1 |
| Output fit | Read | 19 | 21 | 21 | 19 | 0 | 0 | 0 | 0 |
| Output fit | Search | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Output fit | Search with example | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Output fit | Short pairs | 6 | 6 | 5 | 5 | 0 | 0 | 1 | 0 |
| Changed input | Routes | 270 | 265 | 266 | 260 | 1 | 0 | 1 | 2 |
| Changed input | Read | 19 | 21 | 21 | 19 | 0 | 0 | 0 | 0 |
| Changed input | Search | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Changed input | Search with example | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Changed input | Short pairs | 6 | 6 | 5 | 5 | 0 | 0 | 1 | 0 |
| Unrelated pairs | Routes | 270 | 265 | 263 | 259 | 0 | 0 | 2 | 0 |
| Unrelated pairs | Read | 19 | 21 | 21 | 19 | 0 | 0 | 0 | 0 |
| Unrelated pairs | Search | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Unrelated pairs | Search with example | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Unrelated pairs | Short pairs | 6 | 6 | 5 | 5 | 0 | 0 | 1 | 0 |

GPU MiB totals reported model, cache and compute buffers. Seconds sums the 288 route calls with no timing for partial runs. These are single observations under varying background load.

| Edit | GPU MiB | Seconds |
|---|---:|---:|
| Sorted file | 3,066.0 | 6.10 |
| Output fit | 3,066.0 | 5.91 |
| Changed input | 3,066.0 | 6.08 |
| Unrelated pairs | 3,066.0 | 6.13 |

## Can the model decide which records are missing?

Use the same 12 exhibit cards and [USGS catalog](https://earthquake.usgs.gov/fdsnws/event/1/) snapshot for all models. [Vary the evidence already supplied](ACTIVATIONS.md#can-the-model-identify-which-source-is-missing) and let the model choose the calls. The system describes the tools without giving an order. Public source records were used previously. The four-way prompt comparison is new.

Each pair requires correct answers to both opposite comparisons, with the correct card number and magnitude. Require exactly the missing calls in a justified order. All four requires success with all four starting records for the same exhibit. Calls and unfinished replies cover 96 decisions per file and budget.

| Limit | Model | Both /12 | Catalog /12 | Web /12 | Read /12 | All four /12 | Calls | Cut |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B teacher | 6 | 0 | 7 | 6 | 0 | 120 | 0 |
| 24 | Before training | 0 | 0 | 6 | 5 | 0 | 35 | 0 |
| 24 | Trained Q4 | 0 | 0 | 10 | 7 | 0 | 24 | 0 |
| 24 | Sorted file | 0 | 0 | 0 | 9 | 0 | 1 | 0 |
| 24 | Output fit | 0 | 0 | 0 | 9 | 0 | 0 | 0 |
| 24 | Changed input | 0 | 0 | 0 | 9 | 0 | 0 | 0 |
| 24 | Unrelated pairs | 0 | 0 | 0 | 9 | 0 | 0 | 0 |
| 768 | 120B teacher | 12 | 11 | 12 | 12 | 11 | 95 | 0 |

First requires the appropriate first action and argument, or an answer in the reading condition. Evidence counts decisions where the model obtained every missing record. It starts at 24 for the reading control. Correct counts grounded answers even with extra calls. Minimal excludes unnecessary calls. Pairs requires both minimal successes.

| Limit | Model | Missing | First /24 | Evidence /24 | Correct /24 | Minimal /24 | Cut | Pairs /12 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B teacher | Catalog and web | 24 | 24 | 18 | 18 | 0 | 6 |
| 24 | 120B teacher | Catalog | 24 | 24 | 18 | 0 | 0 | 0 |
| 24 | 120B teacher | Web | 24 | 24 | 19 | 19 | 0 | 7 |
| 24 | 120B teacher | Read only | 24 | 24 | 18 | 18 | 0 | 6 |
| 24 | Before training | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Before training | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Before training | Web | 24 | 24 | 18 | 18 | 0 | 6 |
| 24 | Before training | Read only | 23 | 24 | 18 | 17 | 0 | 5 |
| 24 | Trained Q4 | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Trained Q4 | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Trained Q4 | Web | 24 | 24 | 22 | 22 | 0 | 10 |
| 24 | Trained Q4 | Read only | 24 | 24 | 19 | 19 | 0 | 7 |
| 24 | Sorted file | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Sorted file | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Sorted file | Web | 1 | 1 | 1 | 1 | 0 | 0 |
| 24 | Sorted file | Read only | 24 | 24 | 21 | 21 | 0 | 9 |
| 24 | Output fit | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Output fit | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Output fit | Web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Output fit | Read only | 24 | 24 | 21 | 21 | 0 | 9 |
| 24 | Changed input | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Changed input | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Changed input | Web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Changed input | Read only | 24 | 24 | 21 | 21 | 0 | 9 |
| 24 | Unrelated pairs | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Unrelated pairs | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Unrelated pairs | Web | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Unrelated pairs | Read only | 24 | 24 | 21 | 21 | 0 | 9 |
| 768 | 120B teacher | Catalog and web | 24 | 24 | 24 | 24 | 0 | 12 |
| 768 | 120B teacher | Catalog | 23 | 23 | 23 | 23 | 0 | 11 |
| 768 | 120B teacher | Web | 24 | 24 | 24 | 24 | 0 | 12 |
| 768 | 120B teacher | Read only | 24 | 24 | 24 | 24 | 0 | 12 |

Compare complete pairs. Missed counts teacher pairs lost at the same limit. A dash indicates a pending teacher run.

| Limit | From | To | Missing | Kept | Lost | New | Missed |
|---:|---|---|---|---:|---:|---:|---:|
| 24 | Before training | Trained Q4 | Catalog and web | 0 | 0 | 0 | 6 |
| 24 | Before training | Trained Q4 | Catalog | 0 | 0 | 0 | 0 |
| 24 | Before training | Trained Q4 | Web | 6 | 0 | 4 | 2 |
| 24 | Before training | Trained Q4 | Read only | 5 | 0 | 2 | 5 |
| 24 | Trained Q4 | Sorted file | Catalog and web | 0 | 0 | 0 | 6 |
| 24 | Trained Q4 | Sorted file | Catalog | 0 | 0 | 0 | 0 |
| 24 | Trained Q4 | Sorted file | Web | 0 | 10 | 0 | 7 |
| 24 | Trained Q4 | Sorted file | Read only | 4 | 3 | 5 | 0 |
| 24 | Sorted file | Output fit | Catalog and web | 0 | 0 | 0 | 6 |
| 24 | Sorted file | Output fit | Catalog | 0 | 0 | 0 | 0 |
| 24 | Sorted file | Output fit | Web | 0 | 0 | 0 | 7 |
| 24 | Sorted file | Output fit | Read only | 9 | 0 | 0 | 0 |
| 24 | Sorted file | Changed input | Catalog and web | 0 | 0 | 0 | 6 |
| 24 | Sorted file | Changed input | Catalog | 0 | 0 | 0 | 0 |
| 24 | Sorted file | Changed input | Web | 0 | 0 | 0 | 7 |
| 24 | Sorted file | Changed input | Read only | 9 | 0 | 0 | 0 |
| 24 | Sorted file | Unrelated pairs | Catalog and web | 0 | 0 | 0 | 6 |
| 24 | Sorted file | Unrelated pairs | Catalog | 0 | 0 | 0 | 0 |
| 24 | Sorted file | Unrelated pairs | Web | 0 | 0 | 0 | 7 |
| 24 | Sorted file | Unrelated pairs | Read only | 9 | 0 | 0 | 0 |

## Can we keep the decision to seek evidence in a smaller file?

Each comparison asks the model to fetch a missing observation, then asks the same question with that observation supplied. We changed one feed-forward output at a time in the sorted model. We used six alternating exhibits to choose layers and held out the other six for replication. Each exhibit has two opposite comparisons. Replication also changes the threshold.

The score averages the log probability of preferring a lookup when necessary and an answer when possible, restricted to candidate starting tokens. Higher is better. A word can start with W and still fail to form a command. The standalone call tests below check the complete action.

### Which layers received more precision?

Every proposed allocation uses 1,858,286,496 bytes and 3,244,981,248 stored parameters including padding. Only the down projections change. Three layers use Q4_K, four use Q2_K and the other nineteen keep Q3_K. Layer numbering starts at zero. Each file was reopened and checked tensor by tensor.

The prediction adds the effects measured separately on the selection prompts. The next columns measure all seven changes together against the sorted file. For each allocation, replacing activations and changing weights produced identical logits in the reconstructed model. Reverting each edit restored the prior outputs.

| Allocation | Q4_K layers | Q2_K layers | Predicted | Measured | Replicated |
|---|---|---|---:|---:|---:|
| Source choice | 2, 10, 12 | 4, 5, 7, 8 | +2.5994 | +0.7399 | +0.7062 |
| Projection error | 2, 24, 25 | 0, 1, 3, 4 | -0.4138 | +0.1734 | +0.1637 |
| Random locations | 4, 16, 25 | 0, 6, 15, 23 | -0.9454 | -0.6427 | -0.5546 |

The reconstructed model uses BF16 arithmetic and restores the original channel order. Runtime rounding in a deployed file can change the winner. Lookup and Answer count expected first tokens in the two conditions. Both counts the comparisons where both choices were appropriate.

| Panel | File | Mean score | Lookup /12 | Answer /12 | Both /12 |
|---|---|---:|---:|---:|---:|
| Selection | Trained Q4 | -0.1042 | 12 | 12 | 12 |
| Selection | Sorted file | -0.7881 | 2 | 12 | 2 |
| Selection | Source choice | -0.0482 | 12 | 12 | 12 |
| Selection | Projection error | -0.6146 | 5 | 12 | 5 |
| Selection | Random locations | -1.4307 | 0 | 12 | 0 |
| Replication | Trained Q4 | -0.0881 | 12 | 12 | 12 |
| Replication | Sorted file | -0.7506 | 0 | 12 | 0 |
| Replication | Source choice | -0.0444 | 12 | 12 | 12 |
| Replication | Projection error | -0.5869 | 3 | 12 | 3 |
| Replication | Random locations | -1.3052 | 0 | 12 | 0 |

The following changes in selection score come from individual layer interventions. High and low show which changes were applied together in each file.

| Layer | Q4_K change | Q2_K change | Source choice | Projection error | Random locations |
|---:|---:|---:|---|---|---|
| 0 | -0.3567 | -0.2900 | – | low | low |
| 1 | -0.2292 | -0.4474 | – | low | – |
| 2 | +0.4668 | -0.0211 | high | high | – |
| 3 | +0.0263 | -0.4119 | – | low | – |
| 4 | +0.1113 | +0.3686 | low | low | high |
| 5 | +0.1352 | +0.4122 | low | – | – |
| 6 | +0.1894 | -0.0544 | – | – | low |
| 7 | +0.0944 | +0.5363 | low | – | – |
| 8 | -0.2540 | +0.2679 | low | – | – |
| 9 | -0.0161 | -0.2893 | – | – | – |
| 10 | +0.3187 | +0.0433 | high | – | – |
| 11 | -0.1730 | -0.3199 | – | – | – |
| 12 | +0.2288 | -0.5883 | high | – | – |
| 13 | +0.1635 | -0.4407 | – | – | – |
| 14 | +0.1212 | -0.2710 | – | – | – |
| 15 | +0.0029 | -0.5424 | – | – | low |
| 16 | -0.1647 | +0.0339 | – | – | high |
| 17 | -0.0214 | -0.0230 | – | – | – |
| 18 | +0.0438 | +0.0465 | – | – | – |
| 19 | -0.0767 | -0.0290 | – | – | – |
| 20 | +0.0699 | +0.1632 | – | – | – |
| 21 | +0.0860 | +0.1055 | – | – | – |
| 22 | +0.0106 | -0.0344 | – | – | – |
| 23 | -0.0043 | +0.0019 | – | – | low |
| 24 | -0.0927 | -0.0913 | – | high | – |
| 25 | -0.0072 | +0.0581 | – | high | high |

### Does the deployed file actually call the right tool?

Original order, Whole blocks and Sorted file use Q3_K throughout the down projections. Source choice sorts all 26 layers. Sort none, Sort seven and Sort nineteen keep exactly the same precision in every layer as Source choice. They sort no layers, only the seven reassigned layers, or only the other nineteen, respectively. Projection error and Random locations also sort all layers and change which receive extra precision. The Q3 sort seven and Q3 sort nineteen files use the same two groups with every down projection kept at Q3_K.

Each panel uses the same twelve records. The reworded panel changes the question and thresholds. It tests instruction sensitivity on familiar sources. Direct and reworded allow 24 tokens per action. Deliberation allows 768. A row covers 96 questions.

Request counts correct first calls with the right month when only the web record is missing. Complete also requires a correct grounded answer without unnecessary calls. Later columns count exhibits where both opposite comparisons succeeded, out of twelve. Lost and New compare web pairs with trained Q4 in that panel. Joint requires passing both web and reading pairs. Catalog and Both refer to the missing records.

| Panel | File | Request /24 | Complete /24 | Web | Lost | New | Read | Joint | Catalog | Both |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 120B | 24 | 19 | 7 | 5 | 2 | 6 | 6 | 0 | 6 |
| Direct | Trained Q4 | 24 | 22 | 10 | 0 | 0 | 7 | 7 | 0 | 0 |
| Direct | Sorted file | 1 | 1 | 0 | 10 | 0 | 9 | 0 | 0 | 0 |
| Direct | Original order | 0 | 0 | 0 | 10 | 0 | 12 | 0 | 0 | 0 |
| Direct | Whole blocks | 0 | 0 | 0 | 10 | 0 | 12 | 0 | 0 | 0 |
| Direct | Source choice | 20 | 18 | 7 | 3 | 0 | 12 | 7 | 0 | 0 |
| Direct | Projection error | 0 | 0 | 0 | 10 | 0 | 12 | 0 | 0 | 0 |
| Direct | Random locations | 0 | 0 | 0 | 10 | 0 | 12 | 0 | 0 | 0 |
| Direct | Sort none | 7 | 4 | 1 | 9 | 0 | 6 | 1 | 0 | 0 |
| Direct | Sort seven | 24 | 19 | 7 | 3 | 0 | 6 | 6 | 0 | 0 |
| Direct | Sort nineteen | 11 | 10 | 1 | 9 | 0 | 12 | 1 | 0 | 0 |
| Direct | Q3 sort seven | 0 | 0 | 0 | 10 | 0 | 12 | 0 | 0 | 0 |
| Direct | Q3 sort nineteen | 23 | 23 | 11 | 1 | 2 | 12 | 11 | 0 | 0 |
| Reworded | 120B | 24 | 19 | 7 | 5 | 1 | 6 | 6 | 0 | 6 |
| Reworded | Trained Q4 | 24 | 23 | 11 | 0 | 0 | 12 | 11 | 0 | 0 |
| Reworded | Sorted file | 0 | 0 | 0 | 11 | 0 | 11 | 0 | 0 | 0 |
| Reworded | Original order | 2 | 2 | 0 | 11 | 0 | 11 | 0 | 0 | 0 |
| Reworded | Whole blocks | 4 | 4 | 0 | 11 | 0 | 11 | 0 | 0 | 0 |
| Reworded | Source choice | 18 | 17 | 8 | 3 | 0 | 12 | 8 | 0 | 0 |
| Reworded | Projection error | 0 | 0 | 0 | 11 | 0 | 11 | 0 | 0 | 0 |
| Reworded | Random locations | 0 | 0 | 0 | 11 | 0 | 11 | 0 | 0 | 0 |
| Reworded | Sort none | 5 | 5 | 1 | 10 | 0 | 12 | 1 | 0 | 0 |
| Reworded | Sort seven | 24 | 23 | 11 | 0 | 0 | 11 | 11 | 0 | 0 |
| Reworded | Sort nineteen | 0 | 0 | 0 | 11 | 0 | 12 | 0 | 0 | 0 |
| Reworded | Q3 sort seven | 0 | 0 | 0 | 11 | 0 | 11 | 0 | 0 | 0 |
| Reworded | Q3 sort nineteen | 18 | 17 | 6 | 5 | 0 | 11 | 6 | 0 | 0 |

### Which successes hold across both versions?

Request requires the right web call in the same comparison under both instructions. Each web or reading success needs four correct answers for one exhibit. All eight requires both. The replication column restricts those eight-answer successes to the six exhibits excluded from layer selection. The final columns compare all eight with trained Q4 across all twelve exhibits. Repeated questions about one exhibit are related observations.

| File | Request /24 | Web /12 | Read /12 | All eight /12 | Replication /6 | Kept | Lost | New |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | 24 | 5 | 4 | 4 | 3 | 0 | 6 | 4 |
| Trained Q4 | 24 | 9 | 7 | 6 | 1 | 6 | 0 | 0 |
| Sorted file | 0 | 0 | 8 | 0 | 0 | 0 | 6 | 0 |
| Original order | 0 | 0 | 11 | 0 | 0 | 0 | 6 | 0 |
| Whole blocks | 0 | 0 | 11 | 0 | 0 | 0 | 6 | 0 |
| Source choice | 15 | 4 | 12 | 4 | 2 | 3 | 3 | 1 |
| Projection error | 0 | 0 | 11 | 0 | 0 | 0 | 6 | 0 |
| Random locations | 0 | 0 | 11 | 0 | 0 | 0 | 6 | 0 |
| Sort none | 2 | 1 | 6 | 1 | 0 | 1 | 5 | 0 |
| Sort seven | 24 | 6 | 6 | 6 | 1 | 6 | 0 | 0 |
| Sort nineteen | 0 | 0 | 12 | 0 | 0 | 0 | 6 | 0 |
| Q3 sort seven | 0 | 0 | 11 | 0 | 0 | 0 | 6 | 0 |
| Q3 sort nineteen | 18 | 6 | 11 | 6 | 4 | 3 | 3 | 3 |

GPU totals include the model, compute and cache buffers reported by the server. Seconds sum generation calls across all questions. Files that skip a lookup can finish earlier because they make fewer calls.

| Panel | File | Model MiB | Total MiB | Seconds |
|---|---|---:|---:|---:|
| Direct | Trained Q4 | 2,036.8 | 3,961.3 | 3.87 |
| Direct | Sorted file | 1,764.9 | 3,689.8 | 3.10 |
| Direct | Original order | 1,764.9 | 3,689.8 | 2.98 |
| Direct | Whole blocks | 1,764.9 | 3,689.8 | 3.18 |
| Direct | Source choice | 1,764.7 | 3,689.6 | 4.29 |
| Direct | Projection error | 1,764.7 | 3,689.6 | 3.44 |
| Direct | Random locations | 1,764.7 | 3,689.6 | 2.86 |
| Direct | Sort none | 1,764.7 | 3,689.6 | 3.86 |
| Direct | Sort seven | 1,764.7 | 3,689.6 | 4.50 |
| Direct | Sort nineteen | 1,764.7 | 3,689.6 | 4.45 |
| Direct | Q3 sort seven | 1,764.9 | 3,689.8 | 2.96 |
| Direct | Q3 sort nineteen | 1,764.9 | 3,689.8 | 4.16 |
| Reworded | Trained Q4 | 2,036.8 | 3,961.3 | 4.05 |
| Reworded | Sorted file | 1,764.9 | 3,689.8 | 2.88 |
| Reworded | Original order | 1,764.9 | 3,689.8 | 3.24 |
| Reworded | Whole blocks | 1,764.9 | 3,689.8 | 3.33 |
| Reworded | Source choice | 1,764.7 | 3,689.6 | 4.66 |
| Reworded | Projection error | 1,764.7 | 3,689.6 | 3.07 |
| Reworded | Random locations | 1,764.7 | 3,689.6 | 3.13 |
| Reworded | Sort none | 1,764.7 | 3,689.6 | 3.44 |
| Reworded | Sort seven | 1,764.7 | 3,689.6 | 4.03 |
| Reworded | Sort nineteen | 1,764.7 | 3,689.6 | 3.28 |
| Reworded | Q3 sort seven | 1,764.9 | 3,689.8 | 2.92 |
| Reworded | Q3 sort nineteen | 1,764.9 | 3,689.8 | 3.53 |

### What happens to an unrelated rule?

Each of 96 starts requires six answers across two equivalent corrections. The last three columns compare all-six successes with trained Q4. Each file uses the same 24-token limit.

| File | Answers /576 | Fifth /96 | Sixth /96 | All six /96 | Kept | Lost | New |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trained Q4 | 532 | 76 | 79 | 75 | 75 | 0 | 0 |
| Sorted file | 519 | 72 | 74 | 69 | 63 | 12 | 6 |
| Original order | 516 | 70 | 70 | 67 | 61 | 14 | 6 |
| Whole blocks | 513 | 69 | 71 | 67 | 61 | 14 | 6 |
| Source choice | 487 | 57 | 64 | 56 | 51 | 24 | 5 |
| Projection error | 508 | 66 | 68 | 63 | 59 | 16 | 4 |
| Random locations | 514 | 68 | 69 | 65 | 59 | 16 | 6 |
| Sort none | 485 | 57 | 60 | 54 | 54 | 21 | 0 |
| Sort seven | 461 | 49 | 53 | 48 | 45 | 30 | 3 |
| Sort nineteen | 491 | 58 | 62 | 56 | 53 | 22 | 3 |
| Q3 sort seven | 506 | 70 | 68 | 65 | 59 | 16 | 6 |
| Q3 sort nineteen | 527 | 74 | 78 | 74 | 68 | 7 | 6 |

### Does the source edit preserve reasoning and play?

This independent panel uses 768 tokens per reply. Students reserve space for a final answer. Misses count successes by the 120B teacher that the student loses. Memory totals the reported GPU buffers. Time sums generation calls.

| File | Pairs /112 | Pair misses | Wins /24 | Game misses | MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Trained Q4 | 67 | 31 | 16 | 8 | 3,961.3 | 433.9 |
| Sorted file | 65 | 33 | 20 | 4 | 3,689.8 | 352.2 |
| Original order | 65 | 32 | 16 | 8 | 3,689.8 | 369.3 |
| Q3 sort nineteen | 61 | 36 | 20 | 4 | 3,689.8 | 365.8 |
| Joint contributions | 14 | 81 | 0 | 24 | 3,407.9 | 348.6 |

Kept, Lost and New compare matched cases with trained Q4. The last two columns restrict the losses and gains to teacher successes.

| File | Skill | Q4 | File score | Teacher | Kept | Lost | New | Missed | Teacher lost | Teacher gained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trained Q4 | Arithmetic | 16 | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 |
| Trained Q4 | Ordering | 13 | 13 | 16 | 13 | 0 | 0 | 3 | 0 | 0 |
| Trained Q4 | Coordinates | 15 | 15 | 16 | 15 | 0 | 0 | 1 | 0 | 0 |
| Trained Q4 | Corrections | 14 | 14 | 16 | 14 | 0 | 0 | 2 | 0 | 0 |
| Trained Q4 | Logic | 0 | 0 | 14 | 0 | 0 | 0 | 14 | 0 | 0 |
| Trained Q4 | Riddles | 4 | 4 | 14 | 4 | 0 | 0 | 10 | 0 | 0 |
| Trained Q4 | Grid rule | 5 | 5 | 3 | 5 | 0 | 0 | 1 | 0 | 0 |
| Trained Q4 | Switch game | 16 | 16 | 24 | 16 | 0 | 0 | 8 | 0 | 0 |
| Sorted file | Arithmetic | 16 | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 |
| Sorted file | Ordering | 13 | 13 | 16 | 12 | 1 | 1 | 3 | 1 | 1 |
| Sorted file | Coordinates | 15 | 15 | 16 | 14 | 1 | 1 | 1 | 1 | 1 |
| Sorted file | Corrections | 14 | 14 | 16 | 13 | 1 | 1 | 2 | 1 | 1 |
| Sorted file | Logic | 0 | 0 | 14 | 0 | 0 | 0 | 14 | 0 | 0 |
| Sorted file | Riddles | 4 | 3 | 14 | 1 | 3 | 2 | 12 | 3 | 1 |
| Sorted file | Grid rule | 5 | 4 | 3 | 4 | 1 | 0 | 1 | 0 | 0 |
| Sorted file | Switch game | 16 | 20 | 24 | 15 | 1 | 5 | 4 | 1 | 5 |
| Original order | Arithmetic | 16 | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 |
| Original order | Ordering | 13 | 13 | 16 | 13 | 0 | 0 | 3 | 0 | 0 |
| Original order | Coordinates | 15 | 16 | 16 | 15 | 0 | 1 | 0 | 0 | 1 |
| Original order | Corrections | 14 | 15 | 16 | 13 | 1 | 2 | 1 | 1 | 2 |
| Original order | Logic | 0 | 0 | 14 | 0 | 0 | 0 | 14 | 0 | 0 |
| Original order | Riddles | 4 | 1 | 14 | 1 | 3 | 0 | 13 | 3 | 0 |
| Original order | Grid rule | 5 | 4 | 3 | 4 | 1 | 0 | 1 | 0 | 0 |
| Original order | Switch game | 16 | 16 | 24 | 12 | 4 | 4 | 8 | 4 | 4 |
| Q3 sort nineteen | Arithmetic | 16 | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 |
| Q3 sort nineteen | Ordering | 13 | 14 | 16 | 13 | 0 | 1 | 2 | 0 | 1 |
| Q3 sort nineteen | Coordinates | 15 | 15 | 16 | 14 | 1 | 1 | 1 | 1 | 1 |
| Q3 sort nineteen | Corrections | 14 | 12 | 16 | 10 | 4 | 2 | 4 | 4 | 2 |
| Q3 sort nineteen | Logic | 0 | 0 | 14 | 0 | 0 | 0 | 14 | 0 | 0 |
| Q3 sort nineteen | Riddles | 4 | 1 | 14 | 1 | 3 | 0 | 13 | 3 | 0 |
| Q3 sort nineteen | Grid rule | 5 | 3 | 3 | 3 | 2 | 0 | 2 | 1 | 0 |
| Q3 sort nineteen | Switch game | 16 | 20 | 24 | 15 | 1 | 5 | 4 | 1 | 5 |
| Joint contributions | Arithmetic | 16 | 3 | 16 | 3 | 13 | 0 | 13 | 13 | 0 |
| Joint contributions | Ordering | 13 | 0 | 16 | 0 | 13 | 0 | 16 | 13 | 0 |
| Joint contributions | Coordinates | 15 | 6 | 16 | 5 | 10 | 1 | 10 | 10 | 1 |
| Joint contributions | Corrections | 14 | 3 | 16 | 2 | 12 | 1 | 13 | 12 | 1 |
| Joint contributions | Logic | 0 | 0 | 14 | 0 | 0 | 0 | 14 | 0 | 0 |
| Joint contributions | Riddles | 4 | 0 | 14 | 0 | 4 | 0 | 14 | 4 | 0 |
| Joint contributions | Grid rule | 5 | 2 | 3 | 2 | 3 | 0 | 1 | 0 | 0 |
| Joint contributions | Switch game | 16 | 0 | 24 | 0 | 16 | 0 | 24 | 16 | 0 |

## Does the selected ordering transfer to unfamiliar records and rules?

The [comparison plan](ACTIVATIONS.md#can-the-nineteen-layer-result-predict-behavior-on-new-records-and-maps) fixes the selected nineteen layers and two random groups of nineteen in advance. The Q3 files use the same number of bits in each layer. Mixed sort seven changes both the grouping and the precision. Each budget is in tokens per reply. Direct answers have 24 tokens. Deliberation has 768. Rows appear as the files finish. The later removal experiments use the same evaluation cases and are exploratory.

### Can the model request a new record and use it?

Twelve new exhibits have new identifiers, cards and months from another year. Each test uses the same frozen USGS results and a separate local card index. Each exhibit has two comparison directions. Request counts correct first web calls when the card is present. Answer also requires the right result, identifier and value with no redundant call.

The next five columns count complete pairs out of twelve. Web, Catalog and Both identify the missing sources. Read supplies everything. Joint requires both Web and Read for the same exhibit. Cut counts replies that hit the limit across 96 questions. No question sends benchmark content to an external source.

| Limit | File | Request /24 | Answer /24 | Web | Read | Joint | Catalog | Both | Cut |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B teacher | 24 | 22 | 10 | 10 | 10 | 0 | 9 | 0 |
| 24 | Trained Q4 | 23 | 22 | 10 | 7 | 6 | 0 | 0 | 0 |
| 24 | Q3 selected nineteen | 20 | 20 | 8 | 12 | 8 | 0 | 0 | 24 |
| 24 | Q3 original order | 1 | 1 | 0 | 11 | 0 | 0 | 0 | 2 |
| 24 | Q3 sort all | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 0 |
| 24 | Q3 random nineteen A | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 0 |
| 24 | Q3 random nineteen B | 1 | 1 | 0 | 12 | 0 | 0 | 0 | 0 |
| 24 | Mixed sort seven | 23 | 21 | 9 | 5 | 5 | 0 | 0 | 1 |
| 24 | Joint contributions | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| 24 | Isolated contributions | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| 24 | Activation energy | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 24 | Joint, original order | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 1 |
| 24 | Joint, sort all | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| 24 | Q3 conditional | 15 | 13 | 5 | 12 | 5 | 0 | 9 | 26 |
| 24 | Q3 mean | 0 | 0 | 0 | 8 | 0 | 0 | 11 | 46 |
| 24 | Joint conditional | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| 24 | Joint mean | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 |
| 24 | Q3 conditional, no space | 20 | 20 | 8 | 12 | 8 | 0 | 6 | 7 |
| 24 | Q3 mean, no space | 0 | 0 | 0 | 8 | 0 | 0 | 1 | 12 |
| 24 | Joint conditional, no space | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 16 |
| 24 | Joint mean, no space | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 28 |
| 24 | Joint conditional plus stop | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Joint conditional plus mean stop | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Joint, selected again | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Joint, lowest scores | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| 24 | Joint, random | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 0 |
| 24 | Teacher scales | 24 | 24 | 12 | 11 | 11 | 10 | 12 | 0 |
| 24 | Attention scales | 16 | 15 | 3 | 10 | 3 | 3 | 0 | 0 |
| 24 | Feed-forward scales | 24 | 22 | 10 | 10 | 10 | 10 | 10 | 0 |
| 24 | Parent scales | 24 | 22 | 10 | 10 | 10 | 0 | 0 | 0 |
| 24 | Original order, refitted | 24 | 22 | 11 | 10 | 10 | 11 | 11 | 0 |
| 24 | All sorted, refitted | 24 | 23 | 11 | 11 | 11 | 8 | 11 | 0 |
| 24 | Original order, transferred | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | All sorted, transferred | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Selected step | 0 | 0 | 0 | 11 | 0 | 10 | 11 | 0 |
| 24 | Random step | 23 | 21 | 10 | 10 | 9 | 11 | 11 | 0 |
| 24 | Selected refit | 24 | 22 | 11 | 10 | 10 | 11 | 11 | 0 |
| 24 | Random refit | 24 | 22 | 11 | 10 | 10 | 11 | 11 | 0 |
| 24 | Full refit with distraction | 24 | 22 | 11 | 11 | 11 | 11 | 11 | 0 |
| 24 | Answer sensitivity | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 96 |
| 24 | Input energy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 66 |
| 24 | Answer sensitivity, refitted | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Input energy, refitted | 24 | 12 | 0 | 0 | 0 | 1 | 0 | 0 |
| 24 | Sort by answer sensitivity, output refit | 24 | 22 | 11 | 10 | 10 | 10 | 10 | 0 |
| 24 | Groups, input energy, output refit | 24 | 22 | 11 | 11 | 11 | 7 | 8 | 0 |
| 24 | Sort by activation energy, output refit | 24 | 22 | 11 | 11 | 11 | 9 | 10 | 0 |
| 24 | Sort by answer sensitivity, cut only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Sort by activation energy, cut only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| 24 | Groups, answer sensitivity, output refit | 24 | 17 | 6 | 11 | 6 | 0 | 6 | 0 |
| 24 | Random permutation, output refit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 95 |
| 24 | Selected six | 24 | 22 | 11 | 11 | 11 | 7 | 11 | 0 |
| 24 | Random six | 24 | 22 | 11 | 10 | 10 | 10 | 10 | 0 |
| 24 | All 52 | 19 | 18 | 9 | 11 | 9 | 9 | 11 | 0 |
| 24 | Refit selected six | 24 | 22 | 11 | 10 | 10 | 11 | 10 | 0 |
| 24 | Refit random six | 24 | 20 | 9 | 9 | 9 | 11 | 9 | 0 |
| 24 | Refit all 52 | 24 | 22 | 11 | 11 | 11 | 11 | 11 | 0 |
| 768 | 120B teacher | 24 | 24 | 12 | 12 | 12 | 9 | 12 | 0 |

### Which step fails when the card is missing?

Each row has 24 questions. The first four counts describe the initial reply. Card requires the correct name. Web means an observation was requested first. Invalid includes unrecognized commands or keys. Cut means the first reply reached the token limit. Sufficient counts all necessary evidence obtained. Correct includes grounded answers with redundant calls. Minimal also requires avoiding unnecessary calls.

| Limit | File | Missing | Card | Web | Invalid | Cut | Sufficient | Correct | Minimal |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B teacher | Catalog and web | 24 | 0 | 0 | 0 | 24 | 21 | 21 |
| 24 | 120B teacher | Catalog | 24 | 0 | 0 | 0 | 24 | 21 | 0 |
| 24 | Trained Q4 | Catalog and web | 0 | 19 | 5 | 0 | 1 | 1 | 0 |
| 24 | Trained Q4 | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Q3 selected nineteen | Catalog and web | 0 | 0 | 0 | 24 | 0 | 0 | 0 |
| 24 | Q3 selected nineteen | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Q3 original order | Catalog and web | 0 | 22 | 0 | 2 | 0 | 0 | 0 |
| 24 | Q3 original order | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Q3 sort all | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Q3 sort all | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Q3 random nineteen A | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Q3 random nineteen A | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Q3 random nineteen B | Catalog and web | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| 24 | Q3 random nineteen B | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Mixed sort seven | Catalog and web | 0 | 9 | 12 | 1 | 0 | 0 | 0 |
| 24 | Mixed sort seven | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint contributions | Catalog and web | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint contributions | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Isolated contributions | Catalog and web | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Isolated contributions | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Activation energy | Catalog and web | 0 | 0 | 23 | 0 | 0 | 0 | 0 |
| 24 | Activation energy | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint, original order | Catalog and web | 0 | 0 | 23 | 1 | 0 | 0 | 0 |
| 24 | Joint, original order | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint, sort all | Catalog and web | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint, sort all | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Q3 conditional | Catalog and web | 22 | 0 | 0 | 2 | 22 | 21 | 21 |
| 24 | Q3 conditional | Catalog | 23 | 0 | 0 | 1 | 23 | 1 | 0 |
| 24 | Q3 mean | Catalog and web | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | Q3 mean | Catalog | 23 | 0 | 0 | 1 | 23 | 0 | 0 |
| 24 | Joint conditional | Catalog and web | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint conditional | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint mean | Catalog and web | 13 | 0 | 11 | 0 | 0 | 0 | 0 |
| 24 | Joint mean | Catalog | 1 | 0 | 23 | 0 | 1 | 0 | 0 |
| 24 | Q3 conditional, no space | Catalog and web | 13 | 0 | 11 | 0 | 13 | 13 | 13 |
| 24 | Q3 conditional, no space | Catalog | 19 | 0 | 5 | 0 | 19 | 1 | 0 |
| 24 | Q3 mean, no space | Catalog and web | 14 | 0 | 10 | 0 | 3 | 3 | 3 |
| 24 | Q3 mean, no space | Catalog | 23 | 0 | 1 | 0 | 23 | 2 | 0 |
| 24 | Joint conditional, no space | Catalog and web | 7 | 0 | 11 | 6 | 0 | 0 | 0 |
| 24 | Joint conditional, no space | Catalog | 1 | 0 | 14 | 9 | 1 | 0 | 0 |
| 24 | Joint mean, no space | Catalog and web | 4 | 0 | 4 | 16 | 0 | 0 | 0 |
| 24 | Joint mean, no space | Catalog | 3 | 0 | 21 | 0 | 3 | 0 | 0 |
| 24 | Joint conditional plus stop | Catalog and web | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Joint conditional plus stop | Catalog | 22 | 0 | 2 | 0 | 22 | 1 | 1 |
| 24 | Joint conditional plus mean stop | Catalog and web | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Joint conditional plus mean stop | Catalog | 22 | 0 | 2 | 0 | 22 | 0 | 0 |
| 24 | Joint, selected again | Catalog and web | 0 | 1 | 22 | 0 | 0 | 0 | 0 |
| 24 | Joint, selected again | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint, lowest scores | Catalog and web | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint, lowest scores | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint, random | Catalog and web | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Joint, random | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Teacher scales | Catalog and web | 24 | 0 | 0 | 0 | 24 | 24 | 24 |
| 24 | Teacher scales | Catalog | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Attention scales | Catalog and web | 24 | 0 | 0 | 0 | 2 | 2 | 2 |
| 24 | Attention scales | Catalog | 7 | 0 | 17 | 0 | 7 | 7 | 7 |
| 24 | Feed-forward scales | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Feed-forward scales | Catalog | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Parent scales | Catalog and web | 0 | 24 | 0 | 0 | 0 | 0 | 0 |
| 24 | Parent scales | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Original order, refitted | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Original order, refitted | Catalog | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | All sorted, refitted | Catalog and web | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | All sorted, refitted | Catalog | 24 | 0 | 0 | 0 | 24 | 20 | 20 |
| 24 | Original order, transferred | Catalog and web | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Original order, transferred | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | All sorted, transferred | Catalog and web | 22 | 0 | 2 | 0 | 0 | 0 | 0 |
| 24 | All sorted, transferred | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Selected step | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Selected step | Catalog | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Random step | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Random step | Catalog | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | Selected refit | Catalog and web | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | Selected refit | Catalog | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Random refit | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Random refit | Catalog | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | Full refit with distraction | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Full refit with distraction | Catalog | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | Answer sensitivity | Catalog and web | 0 | 0 | 0 | 24 | 0 | 0 | 0 |
| 24 | Answer sensitivity | Catalog | 0 | 0 | 0 | 24 | 0 | 0 | 0 |
| 24 | Input energy | Catalog and web | 0 | 0 | 12 | 12 | 0 | 0 | 0 |
| 24 | Input energy | Catalog | 0 | 0 | 9 | 15 | 0 | 0 | 0 |
| 24 | Answer sensitivity, refitted | Catalog and web | 24 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | Answer sensitivity, refitted | Catalog | 24 | 0 | 0 | 0 | 24 | 10 | 10 |
| 24 | Input energy, refitted | Catalog and web | 20 | 0 | 4 | 0 | 20 | 7 | 7 |
| 24 | Input energy, refitted | Catalog | 20 | 0 | 4 | 0 | 20 | 9 | 9 |
| 24 | Sort by answer sensitivity, output refit | Catalog and web | 24 | 0 | 0 | 0 | 24 | 21 | 21 |
| 24 | Sort by answer sensitivity, output refit | Catalog | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Groups, input energy, output refit | Catalog and web | 16 | 0 | 8 | 0 | 16 | 16 | 16 |
| 24 | Groups, input energy, output refit | Catalog | 16 | 0 | 8 | 0 | 16 | 15 | 15 |
| 24 | Sort by activation energy, output refit | Catalog and web | 23 | 0 | 1 | 0 | 23 | 22 | 22 |
| 24 | Sort by activation energy, output refit | Catalog | 20 | 0 | 4 | 0 | 20 | 19 | 19 |
| 24 | Sort by answer sensitivity, cut only | Catalog and web | 21 | 0 | 3 | 0 | 0 | 0 | 0 |
| 24 | Sort by answer sensitivity, cut only | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Sort by activation energy, cut only | Catalog and web | 18 | 0 | 5 | 1 | 0 | 0 | 0 |
| 24 | Sort by activation energy, cut only | Catalog | 0 | 0 | 24 | 0 | 0 | 0 | 0 |
| 24 | Groups, answer sensitivity, output refit | Catalog and web | 12 | 0 | 12 | 0 | 12 | 12 | 12 |
| 24 | Groups, answer sensitivity, output refit | Catalog | 12 | 0 | 12 | 0 | 12 | 6 | 6 |
| 24 | Random permutation, output refit | Catalog and web | 0 | 0 | 1 | 23 | 0 | 0 | 0 |
| 24 | Random permutation, output refit | Catalog | 0 | 0 | 0 | 24 | 0 | 0 | 0 |
| 24 | Selected six | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Selected six | Catalog | 24 | 0 | 0 | 0 | 24 | 19 | 19 |
| 24 | Random six | Catalog and web | 24 | 0 | 0 | 0 | 24 | 21 | 21 |
| 24 | Random six | Catalog | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | All 52 | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | All 52 | Catalog | 24 | 0 | 0 | 0 | 24 | 20 | 20 |
| 24 | Refit selected six | Catalog and web | 24 | 0 | 0 | 0 | 24 | 21 | 21 |
| 24 | Refit selected six | Catalog | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | Refit random six | Catalog and web | 24 | 0 | 0 | 0 | 24 | 20 | 20 |
| 24 | Refit random six | Catalog | 24 | 0 | 0 | 0 | 24 | 23 | 23 |
| 24 | Refit all 52 | Catalog and web | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 24 | Refit all 52 | Catalog | 24 | 0 | 0 | 0 | 24 | 22 | 22 |
| 768 | 120B teacher | Catalog and web | 24 | 0 | 0 | 0 | 24 | 24 | 24 |
| 768 | 120B teacher | Catalog | 21 | 0 | 3 | 0 | 21 | 21 | 21 |

### How much did the longer answer budget buy?

Turns count all model replies. Output tokens include intermediate work, commands and final answers as counted by each engine. Tokenizers differ across models. Correct allows extra lookups. Minimal requires exactly the necessary calls. All eight counts exhibits where both comparison directions succeeded with only necessary calls in all four conditions.

| Limit | File | Turns | Output tokens | Correct /96 | Minimal /96 | All eight /12 |
|---:|---|---:|---:|---:|---:|---:|
| 24 | 120B teacher | 216 | 1,952 | 86 | 65 | 0 |
| 24 | Trained Q4 | 147 | 1,586 | 42 | 41 | 0 |
| 24 | Q3 selected nineteen | 116 | 1,569 | 44 | 44 | 0 |
| 24 | Q3 original order | 119 | 1,263 | 24 | 24 | 0 |
| 24 | Q3 sort all | 96 | 990 | 24 | 24 | 0 |
| 24 | Q3 random nineteen A | 96 | 977 | 24 | 24 | 0 |
| 24 | Q3 random nineteen B | 97 | 1,007 | 25 | 25 | 0 |
| 24 | Mixed sort seven | 128 | 1,395 | 38 | 38 | 0 |
| 24 | Joint contributions | 96 | 756 | 12 | 12 | 0 |
| 24 | Isolated contributions | 96 | 980 | 18 | 18 | 0 |
| 24 | Activation energy | 96 | 1,010 | 21 | 21 | 0 |
| 24 | Joint, original order | 96 | 1,339 | 14 | 14 | 0 |
| 24 | Joint, sort all | 96 | 733 | 20 | 20 | 0 |
| 24 | Q3 conditional | 179 | 1,943 | 59 | 58 | 0 |
| 24 | Q3 mean | 184 | 2,194 | 48 | 40 | 0 |
| 24 | Joint conditional | 96 | 898 | 14 | 14 | 0 |
| 24 | Joint mean | 189 | 1,246 | 3 | 3 | 0 |
| 24 | Q3 conditional, no space | 162 | 1,642 | 58 | 57 | 0 |
| 24 | Q3 mean, no space | 203 | 1,287 | 25 | 22 | 0 |
| 24 | Joint conditional, no space | 104 | 1,144 | 12 | 12 | 0 |
| 24 | Joint mean, no space | 158 | 1,441 | 3 | 3 | 0 |
| 24 | Joint conditional plus stop | 143 | 809 | 8 | 8 | 0 |
| 24 | Joint conditional plus mean stop | 143 | 773 | 0 | 0 | 0 |
| 24 | Joint, selected again | 100 | 1,058 | 4 | 4 | 0 |
| 24 | Joint, lowest scores | 96 | 896 | 19 | 19 | 0 |
| 24 | Joint, random | 96 | 914 | 21 | 21 | 0 |
| 24 | Teacher scales | 192 | 1,688 | 93 | 93 | 9 |
| 24 | Attention scales | 145 | 1,249 | 46 | 46 | 0 |
| 24 | Feed-forward scales | 192 | 1,688 | 88 | 88 | 10 |
| 24 | Parent scales | 144 | 1,509 | 44 | 44 | 0 |
| 24 | Original order, refitted | 192 | 1,678 | 88 | 88 | 10 |
| 24 | All sorted, refitted | 192 | 1,688 | 89 | 89 | 8 |
| 24 | Original order, transferred | 96 | 1,062 | 10 | 10 | 0 |
| 24 | All sorted, transferred | 119 | 521 | 9 | 9 | 0 |
| 24 | Selected step | 216 | 1,778 | 88 | 66 | 0 |
| 24 | Random step | 193 | 1,682 | 88 | 87 | 9 |
| 24 | Selected refit | 192 | 1,678 | 88 | 88 | 10 |
| 24 | Random refit | 192 | 1,678 | 88 | 88 | 10 |
| 24 | Full refit with distraction | 192 | 1,678 | 89 | 89 | 11 |
| 24 | Answer sensitivity | 96 | 2,304 | 0 | 0 | 0 |
| 24 | Input energy | 96 | 2,180 | 0 | 0 | 0 |
| 24 | Answer sensitivity, refitted | 144 | 1,205 | 21 | 21 | 0 |
| 24 | Input energy, refitted | 180 | 1,561 | 40 | 40 | 0 |
| 24 | Sort by answer sensitivity, output refit | 192 | 1,678 | 86 | 86 | 10 |
| 24 | Groups, input energy, output refit | 168 | 1,436 | 75 | 75 | 7 |
| 24 | Sort by activation energy, output refit | 186 | 1,614 | 85 | 85 | 9 |
| 24 | Sort by answer sensitivity, cut only | 117 | 1,071 | 11 | 11 | 0 |
| 24 | Sort by activation energy, cut only | 114 | 691 | 9 | 9 | 0 |
| 24 | Groups, answer sensitivity, output refit | 156 | 1,365 | 57 | 57 | 0 |
| 24 | Random permutation, output refit | 96 | 2,302 | 0 | 0 | 0 |
| 24 | Selected six | 192 | 1,678 | 85 | 85 | 7 |
| 24 | Random six | 192 | 1,678 | 86 | 86 | 10 |
| 24 | All 52 | 196 | 1,689 | 85 | 82 | 7 |
| 24 | Refit selected six | 192 | 1,678 | 87 | 87 | 10 |
| 24 | Refit random six | 192 | 1,679 | 83 | 83 | 9 |
| 24 | Refit all 52 | 192 | 1,681 | 88 | 88 | 11 |
| 768 | 120B teacher | 189 | 25,804 | 93 | 93 | 9 |

### Which previous successes did each edit preserve?

Each side compares exactly the same questions at 24 tokens per reply. Evidence counts individual answers that used exactly the required sources, out of 96. Starts count complete six-answer sets out of 48. Kept, Lost and New compare to the immediate parent. Missed counts direct teacher successes lost by the candidate. The direct teacher solved only two complete rule starts. The longer teacher solved all 48.

| Parent | File | Evidence | Kept | Lost | New | Missed | Starts | Kept | Lost | New | Missed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q3 selected nineteen | Q3 conditional | 58 | 37 | 7 | 21 | 12 | 34 | 34 | 0 | 0 | 0 |
| Q3 selected nineteen | Q3 mean | 40 | 17 | 27 | 23 | 29 | 34 | 34 | 0 | 0 | 0 |
| Joint contributions | Joint conditional | 14 | 12 | 0 | 2 | 51 | 5 | 5 | 0 | 0 | 2 |
| Joint contributions | Joint mean | 3 | 3 | 9 | 0 | 62 | 5 | 5 | 0 | 0 | 2 |
| Q3 selected nineteen | Q3 conditional, no space | 57 | 44 | 0 | 13 | 13 | 34 | 34 | 0 | 0 | 0 |
| Q3 selected nineteen | Q3 mean, no space | 22 | 19 | 25 | 3 | 45 | 34 | 34 | 0 | 0 | 0 |
| Joint contributions | Joint conditional, no space | 12 | 12 | 0 | 0 | 53 | 5 | 5 | 0 | 0 | 2 |
| Joint contributions | Joint mean, no space | 3 | 3 | 9 | 0 | 62 | 5 | 5 | 0 | 0 | 2 |
| Joint conditional | Joint conditional plus stop | 8 | 7 | 7 | 1 | 58 | 5 | 5 | 0 | 0 | 2 |
| Joint conditional | Joint conditional plus mean stop | 0 | 0 | 14 | 0 | 65 | 5 | 5 | 0 | 0 | 2 |
| Joint contributions | Teacher scales | 93 | 12 | 0 | 81 | 1 | 25 | 4 | 1 | 21 | 1 |
| Joint contributions | Attention scales | 46 | 12 | 0 | 34 | 26 | 16 | 4 | 1 | 12 | 2 |
| Joint contributions | Feed-forward scales | 88 | 12 | 0 | 76 | 0 | 17 | 4 | 1 | 13 | 2 |
| Joint contributions | Parent scales | 44 | 12 | 0 | 32 | 21 | 29 | 4 | 1 | 25 | 0 |
| Joint, original order | Original order, refitted | 88 | 14 | 0 | 74 | 5 | 32 | 5 | 0 | 27 | 0 |
| Joint, sort all | All sorted, refitted | 89 | 19 | 1 | 70 | 3 | 29 | 1 | 0 | 28 | 0 |
| Joint, original order | Original order, transferred | 10 | 6 | 8 | 4 | 57 | 16 | 3 | 2 | 13 | 2 |
| Joint, sort all | All sorted, transferred | 9 | 7 | 13 | 2 | 58 | 6 | 1 | 0 | 5 | 2 |
| Original order, refitted | Selected step | 66 | 65 | 23 | 1 | 25 | 32 | 32 | 0 | 0 | 0 |
| Original order, refitted | Random step | 87 | 87 | 1 | 0 | 6 | 32 | 32 | 0 | 0 | 0 |
| Original order, refitted | Selected refit | 88 | 87 | 1 | 1 | 5 | 30 | 30 | 2 | 0 | 0 |
| Original order, refitted | Random refit | 88 | 88 | 0 | 0 | 5 | 33 | 32 | 0 | 1 | 0 |
| Original order, refitted | Full refit with distraction | 89 | 88 | 0 | 1 | 5 | 30 | 30 | 2 | 0 | 0 |
| Original order, refitted | Answer sensitivity | 0 | 0 | 88 | 0 | 65 | 0 | 0 | 32 | 0 | 2 |
| Original order, refitted | Input energy | 0 | 0 | 88 | 0 | 65 | 0 | 0 | 32 | 0 | 2 |
| Answer sensitivity | Answer sensitivity, refitted | 21 | 0 | 0 | 21 | 56 | 14 | 0 | 0 | 14 | 1 |
| Input energy | Input energy, refitted | 40 | 0 | 0 | 40 | 41 | 14 | 0 | 0 | 14 | 0 |
| Original order, refitted | Sort by answer sensitivity, output refit | 86 | 86 | 2 | 0 | 5 | 33 | 30 | 2 | 3 | 0 |
| Original order, refitted | Groups, input energy, output refit | 75 | 74 | 14 | 1 | 10 | 33 | 30 | 2 | 3 | 0 |
| Original order, refitted | Sort by activation energy, output refit | 85 | 83 | 5 | 2 | 6 | 36 | 29 | 3 | 7 | 0 |
| Original order, refitted | Sort by answer sensitivity, cut only | 11 | 10 | 78 | 1 | 56 | 23 | 20 | 12 | 3 | 2 |
| Original order, refitted | Sort by activation energy, cut only | 9 | 9 | 79 | 0 | 57 | 19 | 16 | 16 | 3 | 2 |
| Original order, refitted | Groups, answer sensitivity, output refit | 57 | 56 | 32 | 1 | 20 | 30 | 26 | 6 | 4 | 0 |
| Original order, refitted | Random permutation, output refit | 0 | 0 | 88 | 0 | 65 | 0 | 0 | 32 | 0 | 2 |
| Sort by answer sensitivity, output refit | Selected six | 85 | 83 | 3 | 2 | 5 | 33 | 33 | 0 | 0 | 0 |
| Sort by answer sensitivity, output refit | Random six | 86 | 86 | 0 | 0 | 5 | 33 | 33 | 0 | 0 | 0 |
| Sort by answer sensitivity, output refit | All 52 | 82 | 80 | 6 | 2 | 9 | 32 | 32 | 1 | 0 | 0 |
| Sort by answer sensitivity, output refit | Refit selected six | 87 | 86 | 0 | 1 | 5 | 33 | 33 | 0 | 0 | 0 |
| Sort by answer sensitivity, output refit | Refit random six | 83 | 82 | 4 | 1 | 5 | 32 | 32 | 1 | 0 | 0 |
| Sort by answer sensitivity, output refit | Refit all 52 | 88 | 85 | 1 | 3 | 5 | 37 | 32 | 1 | 5 | 0 |

### Which rule successes survive on sixteen new maps?

Each of 48 starting positions needs six correct answers across two stopping points and three versions of the map. A complete map requires all eighteen answers. No external evidence is available. Kept, Lost and New compare starts with trained Q4. Missed counts starts solved by the 120B teacher and lost by this file under the same deadline.

| Limit | File | Answers /288 | Starts /48 | Maps /16 | Cut | Kept | Lost | New | Missed |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B teacher | 150 | 2 | 0 | 0 | – | – | – | – |
| 24 | Trained Q4 | 252 | 29 | 2 | 0 | 29 | 0 | 0 | 1 |
| 24 | Q3 selected nineteen | 259 | 34 | 6 | 0 | 26 | 3 | 8 | 0 |
| 24 | Q3 original order | 261 | 33 | 5 | 0 | 27 | 2 | 6 | 0 |
| 24 | Q3 sort all | 248 | 30 | 4 | 0 | 25 | 4 | 5 | 0 |
| 24 | Q3 random nineteen A | 252 | 31 | 5 | 0 | 27 | 2 | 4 | 1 |
| 24 | Q3 random nineteen B | 239 | 26 | 2 | 0 | 21 | 8 | 5 | 1 |
| 24 | Mixed sort seven | 220 | 20 | 1 | 0 | 19 | 10 | 1 | 2 |
| 24 | Joint contributions | 150 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Isolated contributions | 168 | 8 | 1 | 0 | 5 | 24 | 3 | 1 |
| 24 | Activation energy | 141 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Joint, original order | 183 | 5 | 0 | 0 | 5 | 24 | 0 | 1 |
| 24 | Joint, sort all | 87 | 1 | 0 | 0 | 1 | 28 | 0 | 2 |
| 24 | Q3 conditional | 259 | 34 | 6 | 0 | 26 | 3 | 8 | 0 |
| 24 | Q3 mean | 259 | 34 | 6 | 0 | 26 | 3 | 8 | 0 |
| 24 | Joint conditional | 150 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Joint mean | 150 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Q3 conditional, no space | 259 | 34 | 6 | 0 | 26 | 3 | 8 | 0 |
| 24 | Q3 mean, no space | 259 | 34 | 6 | 0 | 26 | 3 | 8 | 0 |
| 24 | Joint conditional, no space | 150 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Joint mean, no space | 150 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Joint conditional plus stop | 150 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Joint conditional plus mean stop | 150 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Joint, selected again | 129 | 4 | 0 | 0 | 4 | 25 | 0 | 2 |
| 24 | Joint, lowest scores | 133 | 2 | 0 | 0 | 2 | 27 | 0 | 2 |
| 24 | Joint, random | 146 | 5 | 0 | 0 | 5 | 24 | 0 | 2 |
| 24 | Teacher scales | 241 | 25 | 0 | 0 | 17 | 12 | 8 | 1 |
| 24 | Attention scales | 207 | 16 | 1 | 0 | 13 | 16 | 3 | 2 |
| 24 | Feed-forward scales | 212 | 17 | 1 | 0 | 15 | 14 | 2 | 2 |
| 24 | Parent scales | 251 | 29 | 1 | 0 | 20 | 9 | 9 | 0 |
| 24 | Original order, refitted | 245 | 32 | 6 | 0 | 23 | 6 | 9 | 0 |
| 24 | All sorted, refitted | 241 | 29 | 3 | 0 | 21 | 8 | 8 | 0 |
| 24 | Original order, transferred | 220 | 16 | 0 | 0 | 15 | 14 | 1 | 2 |
| 24 | All sorted, transferred | 163 | 6 | 0 | 0 | 6 | 23 | 0 | 2 |
| 24 | Selected step | 244 | 32 | 6 | 0 | 23 | 6 | 9 | 0 |
| 24 | Random step | 243 | 32 | 6 | 0 | 23 | 6 | 9 | 0 |
| 24 | Selected refit | 239 | 30 | 4 | 0 | 21 | 8 | 9 | 0 |
| 24 | Random refit | 244 | 33 | 7 | 0 | 23 | 6 | 10 | 0 |
| 24 | Full refit with distraction | 243 | 30 | 5 | 0 | 22 | 7 | 8 | 0 |
| 24 | Answer sensitivity | 0 | 0 | 0 | 129 | 0 | 29 | 0 | 2 |
| 24 | Input energy | 0 | 0 | 0 | 0 | 0 | 29 | 0 | 2 |
| 24 | Answer sensitivity, refitted | 216 | 14 | 0 | 0 | 10 | 19 | 4 | 1 |
| 24 | Input energy, refitted | 204 | 14 | 0 | 0 | 9 | 20 | 5 | 0 |
| 24 | Sort by answer sensitivity, output refit | 249 | 33 | 4 | 0 | 21 | 8 | 12 | 0 |
| 24 | Groups, input energy, output refit | 248 | 33 | 5 | 0 | 22 | 7 | 11 | 0 |
| 24 | Sort by activation energy, output refit | 260 | 36 | 6 | 0 | 24 | 5 | 12 | 0 |
| 24 | Sort by answer sensitivity, cut only | 229 | 23 | 1 | 0 | 17 | 12 | 6 | 2 |
| 24 | Sort by activation energy, cut only | 194 | 19 | 0 | 0 | 11 | 18 | 8 | 2 |
| 24 | Groups, answer sensitivity, output refit | 253 | 30 | 5 | 0 | 20 | 9 | 10 | 0 |
| 24 | Random permutation, output refit | 0 | 0 | 0 | 285 | 0 | 29 | 0 | 2 |
| 24 | Selected six | 248 | 33 | 4 | 0 | 21 | 8 | 12 | 0 |
| 24 | Random six | 248 | 33 | 4 | 0 | 21 | 8 | 12 | 0 |
| 24 | All 52 | 248 | 32 | 3 | 0 | 21 | 8 | 11 | 0 |
| 24 | Refit selected six | 253 | 33 | 4 | 0 | 21 | 8 | 12 | 0 |
| 24 | Refit random six | 251 | 32 | 3 | 0 | 20 | 9 | 12 | 0 |
| 24 | Refit all 52 | 262 | 37 | 9 | 0 | 25 | 4 | 12 | 0 |
| 768 | 120B teacher | 288 | 48 | 16 | 0 | – | – | – | – |

### Do the selected nineteen layers beat random placements?

Read each row from the named reference to the selected nineteen. The differences are percentage points of complete web or reading pairs, or six-answer starts. Exploratory 95% intervals resample the twelve exhibits or the sixteen maps 2,000 times. A zero observed difference still leaves uncertainty about new cases.

| Limit | Panel | Reference | Kept | Lost | New | Change | 95% interval |
|---:|---|---|---:|---:|---:|---:|---:|
| 24 | Web | 120B teacher | 7 | 3 | 1 | -16.67 | -50.00 to +16.67 |
| 24 | Read only | 120B teacher | 10 | 0 | 2 | +16.67 | +0.00 to +41.67 |
| 24 | Maps | 120B teacher | 2 | 0 | 32 | +66.67 | +56.25 to +77.08 |
| 24 | Web | Trained Q4 | 7 | 3 | 1 | -16.67 | -50.00 to +16.67 |
| 24 | Read only | Trained Q4 | 7 | 0 | 5 | +41.67 | +16.67 to +66.67 |
| 24 | Maps | Trained Q4 | 26 | 3 | 8 | +10.42 | +0.00 to +22.92 |
| 24 | Web | Q3 original order | 0 | 0 | 8 | +66.67 | +41.67 to +91.67 |
| 24 | Read only | Q3 original order | 11 | 0 | 1 | +8.33 | +0.00 to +25.00 |
| 24 | Maps | Q3 original order | 31 | 2 | 3 | +2.08 | -6.25 to +10.42 |
| 24 | Web | Q3 sort all | 0 | 0 | 8 | +66.67 | +41.67 to +91.67 |
| 24 | Read only | Q3 sort all | 12 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 24 | Maps | Q3 sort all | 29 | 1 | 5 | +8.33 | -2.08 to +20.83 |
| 24 | Web | Q3 random nineteen A | 0 | 0 | 8 | +66.67 | +41.67 to +91.67 |
| 24 | Read only | Q3 random nineteen A | 12 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 24 | Maps | Q3 random nineteen A | 29 | 2 | 5 | +6.25 | -4.17 to +18.75 |
| 24 | Web | Q3 random nineteen B | 0 | 0 | 8 | +66.67 | +41.67 to +91.67 |
| 24 | Read only | Q3 random nineteen B | 12 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 24 | Maps | Q3 random nineteen B | 25 | 1 | 9 | +16.67 | +2.08 to +33.33 |
| 24 | Web | Mixed sort seven | 7 | 2 | 1 | -8.33 | -33.33 to +16.67 |
| 24 | Read only | Mixed sort seven | 5 | 0 | 7 | +58.33 | +33.33 to +83.33 |
| 24 | Maps | Mixed sort seven | 19 | 1 | 15 | +29.17 | +18.75 to +41.67 |

### Which source decisions did the students lose?

Each row compares the same twelve pairs under the same starting evidence. A correct guess without obtaining required evidence fails. New counts answers the reference missed.

| Limit | Reference | File | Missing | Kept | Lost | New |
|---:|---|---|---|---:|---:|---:|
| 24 | 120B teacher | Trained Q4 | Catalog and web | 0 | 9 | 0 |
| 24 | 120B teacher | Trained Q4 | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Trained Q4 | Web | 8 | 2 | 2 |
| 24 | 120B teacher | Trained Q4 | Read only | 5 | 5 | 2 |
| 24 | 120B teacher | Q3 selected nineteen | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Q3 selected nineteen | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 selected nineteen | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 selected nineteen | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 selected nineteen | Web | 7 | 3 | 1 |
| 24 | Trained Q4 | Q3 selected nineteen | Web | 7 | 3 | 1 |
| 24 | 120B teacher | Q3 selected nineteen | Read only | 10 | 0 | 2 |
| 24 | Trained Q4 | Q3 selected nineteen | Read only | 7 | 0 | 5 |
| 24 | 120B teacher | Q3 original order | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Q3 original order | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 original order | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 original order | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 original order | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Q3 original order | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Q3 original order | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Q3 original order | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Q3 sort all | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Q3 sort all | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 sort all | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 sort all | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 sort all | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Q3 sort all | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Q3 sort all | Read only | 10 | 0 | 2 |
| 24 | Trained Q4 | Q3 sort all | Read only | 7 | 0 | 5 |
| 24 | 120B teacher | Q3 random nineteen A | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Q3 random nineteen A | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 random nineteen A | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 random nineteen A | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 random nineteen A | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Q3 random nineteen A | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Q3 random nineteen A | Read only | 10 | 0 | 2 |
| 24 | Trained Q4 | Q3 random nineteen A | Read only | 7 | 0 | 5 |
| 24 | 120B teacher | Q3 random nineteen B | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Q3 random nineteen B | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 random nineteen B | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 random nineteen B | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 random nineteen B | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Q3 random nineteen B | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Q3 random nineteen B | Read only | 10 | 0 | 2 |
| 24 | Trained Q4 | Q3 random nineteen B | Read only | 7 | 0 | 5 |
| 24 | 120B teacher | Mixed sort seven | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Mixed sort seven | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Mixed sort seven | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Mixed sort seven | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Mixed sort seven | Web | 7 | 3 | 2 |
| 24 | Trained Q4 | Mixed sort seven | Web | 9 | 1 | 0 |
| 24 | 120B teacher | Mixed sort seven | Read only | 3 | 7 | 2 |
| 24 | Trained Q4 | Mixed sort seven | Read only | 5 | 2 | 0 |
| 24 | 120B teacher | Joint contributions | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint contributions | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint contributions | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint contributions | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint contributions | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint contributions | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint contributions | Read only | 4 | 6 | 0 |
| 24 | Trained Q4 | Joint contributions | Read only | 2 | 5 | 2 |
| 24 | 120B teacher | Isolated contributions | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Isolated contributions | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Isolated contributions | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Isolated contributions | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Isolated contributions | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Isolated contributions | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Isolated contributions | Read only | 7 | 3 | 0 |
| 24 | Trained Q4 | Isolated contributions | Read only | 4 | 3 | 3 |
| 24 | 120B teacher | Activation energy | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Activation energy | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Activation energy | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Activation energy | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Activation energy | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Activation energy | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Activation energy | Read only | 9 | 1 | 0 |
| 24 | Trained Q4 | Activation energy | Read only | 5 | 2 | 4 |
| 24 | 120B teacher | Joint, original order | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint, original order | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, original order | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint, original order | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, original order | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint, original order | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint, original order | Read only | 4 | 6 | 0 |
| 24 | Trained Q4 | Joint, original order | Read only | 1 | 6 | 3 |
| 24 | 120B teacher | Joint, sort all | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint, sort all | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, sort all | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint, sort all | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, sort all | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint, sort all | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint, sort all | Read only | 8 | 2 | 0 |
| 24 | Trained Q4 | Joint, sort all | Read only | 5 | 2 | 3 |
| 24 | 120B teacher | Q3 conditional | Catalog and web | 8 | 1 | 1 |
| 24 | Trained Q4 | Q3 conditional | Catalog and web | 0 | 0 | 9 |
| 24 | 120B teacher | Q3 conditional | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 conditional | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 conditional | Web | 4 | 6 | 1 |
| 24 | Trained Q4 | Q3 conditional | Web | 5 | 5 | 0 |
| 24 | 120B teacher | Q3 conditional | Read only | 10 | 0 | 2 |
| 24 | Trained Q4 | Q3 conditional | Read only | 7 | 0 | 5 |
| 24 | 120B teacher | Q3 mean | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Q3 mean | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Q3 mean | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 mean | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 mean | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Q3 mean | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Q3 mean | Read only | 6 | 4 | 2 |
| 24 | Trained Q4 | Q3 mean | Read only | 6 | 1 | 2 |
| 24 | 120B teacher | Joint conditional | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint conditional | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint conditional | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint conditional | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint conditional | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint conditional | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint conditional | Read only | 6 | 4 | 0 |
| 24 | Trained Q4 | Joint conditional | Read only | 3 | 4 | 3 |
| 24 | 120B teacher | Joint mean | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint mean | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint mean | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint mean | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint mean | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint mean | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint mean | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint mean | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Q3 conditional, no space | Catalog and web | 4 | 5 | 2 |
| 24 | Trained Q4 | Q3 conditional, no space | Catalog and web | 0 | 0 | 6 |
| 24 | 120B teacher | Q3 conditional, no space | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 conditional, no space | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 conditional, no space | Web | 7 | 3 | 1 |
| 24 | Trained Q4 | Q3 conditional, no space | Web | 7 | 3 | 1 |
| 24 | 120B teacher | Q3 conditional, no space | Read only | 10 | 0 | 2 |
| 24 | Trained Q4 | Q3 conditional, no space | Read only | 7 | 0 | 5 |
| 24 | 120B teacher | Q3 mean, no space | Catalog and web | 1 | 8 | 0 |
| 24 | Trained Q4 | Q3 mean, no space | Catalog and web | 0 | 0 | 1 |
| 24 | 120B teacher | Q3 mean, no space | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Q3 mean, no space | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Q3 mean, no space | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Q3 mean, no space | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Q3 mean, no space | Read only | 6 | 4 | 2 |
| 24 | Trained Q4 | Q3 mean, no space | Read only | 6 | 1 | 2 |
| 24 | 120B teacher | Joint conditional, no space | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint conditional, no space | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint conditional, no space | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint conditional, no space | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint conditional, no space | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint conditional, no space | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint conditional, no space | Read only | 4 | 6 | 0 |
| 24 | Trained Q4 | Joint conditional, no space | Read only | 2 | 5 | 2 |
| 24 | 120B teacher | Joint mean, no space | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint mean, no space | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint mean, no space | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint mean, no space | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint mean, no space | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint mean, no space | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint mean, no space | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint mean, no space | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Joint conditional plus stop | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint conditional plus stop | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint conditional plus stop | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint conditional plus stop | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint conditional plus stop | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint conditional plus stop | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint conditional plus stop | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint conditional plus stop | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Joint conditional plus mean stop | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint conditional plus mean stop | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint conditional plus mean stop | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint conditional plus mean stop | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint conditional plus mean stop | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint conditional plus mean stop | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint conditional plus mean stop | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint conditional plus mean stop | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Joint, selected again | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint, selected again | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, selected again | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint, selected again | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, selected again | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint, selected again | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint, selected again | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint, selected again | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Joint, lowest scores | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint, lowest scores | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, lowest scores | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint, lowest scores | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, lowest scores | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint, lowest scores | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint, lowest scores | Read only | 7 | 3 | 0 |
| 24 | Trained Q4 | Joint, lowest scores | Read only | 2 | 5 | 5 |
| 24 | 120B teacher | Joint, random | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Joint, random | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, random | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Joint, random | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Joint, random | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Joint, random | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Joint, random | Read only | 9 | 1 | 0 |
| 24 | Trained Q4 | Joint, random | Read only | 4 | 3 | 5 |
| 24 | 120B teacher | Teacher scales | Catalog and web | 9 | 0 | 3 |
| 24 | Trained Q4 | Teacher scales | Catalog and web | 0 | 0 | 12 |
| 24 | 120B teacher | Teacher scales | Catalog | 0 | 0 | 10 |
| 24 | Trained Q4 | Teacher scales | Catalog | 0 | 0 | 10 |
| 24 | 120B teacher | Teacher scales | Web | 10 | 0 | 2 |
| 24 | Trained Q4 | Teacher scales | Web | 10 | 0 | 2 |
| 24 | 120B teacher | Teacher scales | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Teacher scales | Read only | 6 | 1 | 5 |
| 24 | 120B teacher | Attention scales | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Attention scales | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Attention scales | Catalog | 0 | 0 | 3 |
| 24 | Trained Q4 | Attention scales | Catalog | 0 | 0 | 3 |
| 24 | 120B teacher | Attention scales | Web | 3 | 7 | 0 |
| 24 | Trained Q4 | Attention scales | Web | 2 | 8 | 1 |
| 24 | 120B teacher | Attention scales | Read only | 10 | 0 | 0 |
| 24 | Trained Q4 | Attention scales | Read only | 5 | 2 | 5 |
| 24 | 120B teacher | Feed-forward scales | Catalog and web | 9 | 0 | 1 |
| 24 | Trained Q4 | Feed-forward scales | Catalog and web | 0 | 0 | 10 |
| 24 | 120B teacher | Feed-forward scales | Catalog | 0 | 0 | 10 |
| 24 | Trained Q4 | Feed-forward scales | Catalog | 0 | 0 | 10 |
| 24 | 120B teacher | Feed-forward scales | Web | 10 | 0 | 0 |
| 24 | Trained Q4 | Feed-forward scales | Web | 8 | 2 | 2 |
| 24 | 120B teacher | Feed-forward scales | Read only | 10 | 0 | 0 |
| 24 | Trained Q4 | Feed-forward scales | Read only | 5 | 2 | 5 |
| 24 | 120B teacher | Parent scales | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Parent scales | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Parent scales | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Parent scales | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Parent scales | Web | 10 | 0 | 0 |
| 24 | Trained Q4 | Parent scales | Web | 8 | 2 | 2 |
| 24 | 120B teacher | Parent scales | Read only | 10 | 0 | 0 |
| 24 | Trained Q4 | Parent scales | Read only | 5 | 2 | 5 |
| 24 | 120B teacher | Original order, refitted | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Original order, refitted | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Original order, refitted | Catalog | 0 | 0 | 11 |
| 24 | Trained Q4 | Original order, refitted | Catalog | 0 | 0 | 11 |
| 24 | 120B teacher | Original order, refitted | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Original order, refitted | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Original order, refitted | Read only | 9 | 1 | 1 |
| 24 | Trained Q4 | Original order, refitted | Read only | 6 | 1 | 4 |
| 24 | 120B teacher | All sorted, refitted | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | All sorted, refitted | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | All sorted, refitted | Catalog | 0 | 0 | 8 |
| 24 | Trained Q4 | All sorted, refitted | Catalog | 0 | 0 | 8 |
| 24 | 120B teacher | All sorted, refitted | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | All sorted, refitted | Web | 10 | 0 | 1 |
| 24 | 120B teacher | All sorted, refitted | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | All sorted, refitted | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Original order, transferred | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Original order, transferred | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Original order, transferred | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Original order, transferred | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Original order, transferred | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Original order, transferred | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Original order, transferred | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Original order, transferred | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | All sorted, transferred | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | All sorted, transferred | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | All sorted, transferred | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | All sorted, transferred | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | All sorted, transferred | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | All sorted, transferred | Web | 0 | 10 | 0 |
| 24 | 120B teacher | All sorted, transferred | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | All sorted, transferred | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Selected step | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Selected step | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Selected step | Catalog | 0 | 0 | 10 |
| 24 | Trained Q4 | Selected step | Catalog | 0 | 0 | 10 |
| 24 | 120B teacher | Selected step | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Selected step | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Selected step | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Selected step | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Random step | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Random step | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Random step | Catalog | 0 | 0 | 11 |
| 24 | Trained Q4 | Random step | Catalog | 0 | 0 | 11 |
| 24 | 120B teacher | Random step | Web | 8 | 2 | 2 |
| 24 | Trained Q4 | Random step | Web | 9 | 1 | 1 |
| 24 | 120B teacher | Random step | Read only | 9 | 1 | 1 |
| 24 | Trained Q4 | Random step | Read only | 6 | 1 | 4 |
| 24 | 120B teacher | Selected refit | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Selected refit | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Selected refit | Catalog | 0 | 0 | 11 |
| 24 | Trained Q4 | Selected refit | Catalog | 0 | 0 | 11 |
| 24 | 120B teacher | Selected refit | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Selected refit | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Selected refit | Read only | 9 | 1 | 1 |
| 24 | Trained Q4 | Selected refit | Read only | 6 | 1 | 4 |
| 24 | 120B teacher | Random refit | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Random refit | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Random refit | Catalog | 0 | 0 | 11 |
| 24 | Trained Q4 | Random refit | Catalog | 0 | 0 | 11 |
| 24 | 120B teacher | Random refit | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Random refit | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Random refit | Read only | 9 | 1 | 1 |
| 24 | Trained Q4 | Random refit | Read only | 6 | 1 | 4 |
| 24 | 120B teacher | Full refit with distraction | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Full refit with distraction | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Full refit with distraction | Catalog | 0 | 0 | 11 |
| 24 | Trained Q4 | Full refit with distraction | Catalog | 0 | 0 | 11 |
| 24 | 120B teacher | Full refit with distraction | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Full refit with distraction | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Full refit with distraction | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Full refit with distraction | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Answer sensitivity | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Answer sensitivity | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Answer sensitivity | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Answer sensitivity | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Answer sensitivity | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Answer sensitivity | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Answer sensitivity | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Answer sensitivity | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Input energy | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Input energy | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Input energy | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Input energy | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Input energy | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Input energy | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Input energy | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Input energy | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Answer sensitivity, refitted | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Answer sensitivity, refitted | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Answer sensitivity, refitted | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Answer sensitivity, refitted | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Answer sensitivity, refitted | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Answer sensitivity, refitted | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Answer sensitivity, refitted | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Answer sensitivity, refitted | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Input energy, refitted | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Input energy, refitted | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Input energy, refitted | Catalog | 0 | 0 | 1 |
| 24 | Trained Q4 | Input energy, refitted | Catalog | 0 | 0 | 1 |
| 24 | 120B teacher | Input energy, refitted | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Input energy, refitted | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Input energy, refitted | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Input energy, refitted | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Sort by answer sensitivity, output refit | Catalog and web | 9 | 0 | 1 |
| 24 | Trained Q4 | Sort by answer sensitivity, output refit | Catalog and web | 0 | 0 | 10 |
| 24 | 120B teacher | Sort by answer sensitivity, output refit | Catalog | 0 | 0 | 10 |
| 24 | Trained Q4 | Sort by answer sensitivity, output refit | Catalog | 0 | 0 | 10 |
| 24 | 120B teacher | Sort by answer sensitivity, output refit | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Sort by answer sensitivity, output refit | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Sort by answer sensitivity, output refit | Read only | 9 | 1 | 1 |
| 24 | Trained Q4 | Sort by answer sensitivity, output refit | Read only | 6 | 1 | 4 |
| 24 | 120B teacher | Groups, input energy, output refit | Catalog and web | 7 | 2 | 1 |
| 24 | Trained Q4 | Groups, input energy, output refit | Catalog and web | 0 | 0 | 8 |
| 24 | 120B teacher | Groups, input energy, output refit | Catalog | 0 | 0 | 7 |
| 24 | Trained Q4 | Groups, input energy, output refit | Catalog | 0 | 0 | 7 |
| 24 | 120B teacher | Groups, input energy, output refit | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Groups, input energy, output refit | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Groups, input energy, output refit | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Groups, input energy, output refit | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Sort by activation energy, output refit | Catalog and web | 8 | 1 | 2 |
| 24 | Trained Q4 | Sort by activation energy, output refit | Catalog and web | 0 | 0 | 10 |
| 24 | 120B teacher | Sort by activation energy, output refit | Catalog | 0 | 0 | 9 |
| 24 | Trained Q4 | Sort by activation energy, output refit | Catalog | 0 | 0 | 9 |
| 24 | 120B teacher | Sort by activation energy, output refit | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Sort by activation energy, output refit | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Sort by activation energy, output refit | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Sort by activation energy, output refit | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Sort by answer sensitivity, cut only | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Sort by answer sensitivity, cut only | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Sort by answer sensitivity, cut only | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Sort by answer sensitivity, cut only | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Sort by answer sensitivity, cut only | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Sort by answer sensitivity, cut only | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Sort by answer sensitivity, cut only | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Sort by answer sensitivity, cut only | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Sort by activation energy, cut only | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Sort by activation energy, cut only | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Sort by activation energy, cut only | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Sort by activation energy, cut only | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Sort by activation energy, cut only | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Sort by activation energy, cut only | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Sort by activation energy, cut only | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Sort by activation energy, cut only | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Groups, answer sensitivity, output refit | Catalog and web | 4 | 5 | 2 |
| 24 | Trained Q4 | Groups, answer sensitivity, output refit | Catalog and web | 0 | 0 | 6 |
| 24 | 120B teacher | Groups, answer sensitivity, output refit | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Groups, answer sensitivity, output refit | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Groups, answer sensitivity, output refit | Web | 4 | 6 | 2 |
| 24 | Trained Q4 | Groups, answer sensitivity, output refit | Web | 6 | 4 | 0 |
| 24 | 120B teacher | Groups, answer sensitivity, output refit | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Groups, answer sensitivity, output refit | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Random permutation, output refit | Catalog and web | 0 | 9 | 0 |
| 24 | Trained Q4 | Random permutation, output refit | Catalog and web | 0 | 0 | 0 |
| 24 | 120B teacher | Random permutation, output refit | Catalog | 0 | 0 | 0 |
| 24 | Trained Q4 | Random permutation, output refit | Catalog | 0 | 0 | 0 |
| 24 | 120B teacher | Random permutation, output refit | Web | 0 | 10 | 0 |
| 24 | Trained Q4 | Random permutation, output refit | Web | 0 | 10 | 0 |
| 24 | 120B teacher | Random permutation, output refit | Read only | 0 | 10 | 0 |
| 24 | Trained Q4 | Random permutation, output refit | Read only | 0 | 7 | 0 |
| 24 | 120B teacher | Selected six | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Selected six | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Selected six | Catalog | 0 | 0 | 7 |
| 24 | Trained Q4 | Selected six | Catalog | 0 | 0 | 7 |
| 24 | 120B teacher | Selected six | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Selected six | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Selected six | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Selected six | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Random six | Catalog and web | 9 | 0 | 1 |
| 24 | Trained Q4 | Random six | Catalog and web | 0 | 0 | 10 |
| 24 | 120B teacher | Random six | Catalog | 0 | 0 | 10 |
| 24 | Trained Q4 | Random six | Catalog | 0 | 0 | 10 |
| 24 | 120B teacher | Random six | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Random six | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Random six | Read only | 9 | 1 | 1 |
| 24 | Trained Q4 | Random six | Read only | 6 | 1 | 4 |
| 24 | 120B teacher | All 52 | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | All 52 | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | All 52 | Catalog | 0 | 0 | 9 |
| 24 | Trained Q4 | All 52 | Catalog | 0 | 0 | 9 |
| 24 | 120B teacher | All 52 | Web | 7 | 3 | 2 |
| 24 | Trained Q4 | All 52 | Web | 8 | 2 | 1 |
| 24 | 120B teacher | All 52 | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | All 52 | Read only | 7 | 0 | 4 |
| 24 | 120B teacher | Refit selected six | Catalog and web | 9 | 0 | 1 |
| 24 | Trained Q4 | Refit selected six | Catalog and web | 0 | 0 | 10 |
| 24 | 120B teacher | Refit selected six | Catalog | 0 | 0 | 11 |
| 24 | Trained Q4 | Refit selected six | Catalog | 0 | 0 | 11 |
| 24 | 120B teacher | Refit selected six | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Refit selected six | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Refit selected six | Read only | 9 | 1 | 1 |
| 24 | Trained Q4 | Refit selected six | Read only | 6 | 1 | 4 |
| 24 | 120B teacher | Refit random six | Catalog and web | 9 | 0 | 0 |
| 24 | Trained Q4 | Refit random six | Catalog and web | 0 | 0 | 9 |
| 24 | 120B teacher | Refit random six | Catalog | 0 | 0 | 11 |
| 24 | Trained Q4 | Refit random six | Catalog | 0 | 0 | 11 |
| 24 | 120B teacher | Refit random six | Web | 9 | 1 | 0 |
| 24 | Trained Q4 | Refit random six | Web | 8 | 2 | 1 |
| 24 | 120B teacher | Refit random six | Read only | 9 | 1 | 0 |
| 24 | Trained Q4 | Refit random six | Read only | 5 | 2 | 4 |
| 24 | 120B teacher | Refit all 52 | Catalog and web | 9 | 0 | 2 |
| 24 | Trained Q4 | Refit all 52 | Catalog and web | 0 | 0 | 11 |
| 24 | 120B teacher | Refit all 52 | Catalog | 0 | 0 | 11 |
| 24 | Trained Q4 | Refit all 52 | Catalog | 0 | 0 | 11 |
| 24 | 120B teacher | Refit all 52 | Web | 9 | 1 | 2 |
| 24 | Trained Q4 | Refit all 52 | Web | 10 | 0 | 1 |
| 24 | 120B teacher | Refit all 52 | Read only | 9 | 1 | 2 |
| 24 | Trained Q4 | Refit all 52 | Read only | 7 | 0 | 4 |

### How much memory and generation time did each file use?

Reported GPU buffers include weights, cache and compute. Seconds sum timed generation calls on the GB10. Different numbers of tool turns and output tokens affect timing. The separate data services and model startup are excluded.

| Limit | Panel | File | Bytes | Model MiB | Total MiB | Seconds |
|---:|---|---|---:|---:|---:|---:|
| 24 | Sources | Trained Q4 | 2,143,632,288 | 2,036.8 | 3,961.3 | 5.52 |
| 24 | Sources | Q3 selected nineteen | 1,858,489,248 | 1,764.9 | 3,689.8 | 3.95 |
| 24 | Sources | Q3 original order | 1,858,489,248 | 1,764.9 | 3,689.8 | 3.90 |
| 24 | Sources | Q3 sort all | 1,858,489,248 | 1,764.9 | 3,689.8 | 2.86 |
| 24 | Sources | Q3 random nineteen A | 1,858,489,248 | 1,764.9 | 3,689.8 | 2.74 |
| 24 | Sources | Q3 random nineteen B | 1,858,489,248 | 1,764.9 | 3,689.8 | 2.92 |
| 24 | Sources | Mixed sort seven | 1,858,286,496 | 1,764.7 | 3,689.6 | 4.61 |
| 24 | Sources | Joint contributions | 1,572,387,744 | 1,492.0 | 3,407.9 | 2.45 |
| 24 | Sources | Isolated contributions | 1,572,387,744 | 1,492.0 | 3,407.9 | 2.71 |
| 24 | Sources | Activation energy | 1,572,387,744 | 1,492.0 | 3,407.9 | 2.59 |
| 24 | Sources | Joint, original order | 1,572,387,744 | 1,492.0 | 3,407.9 | 3.03 |
| 24 | Sources | Joint, sort all | 1,572,387,744 | 1,492.0 | 3,407.9 | 2.58 |
| 24 | Sources | Q3 conditional | 1,858,489,248 | 1,764.9 | 3,689.8 | 6.19 |
| 24 | Sources | Q3 mean | 1,858,489,248 | 1,764.9 | 3,689.8 | 7.08 |
| 24 | Sources | Joint conditional | 1,572,387,744 | 1,492.0 | 3,407.9 | 2.55 |
| 24 | Sources | Joint mean | 1,572,387,744 | 1,492.0 | 3,407.9 | 5.83 |
| 24 | Sources | Q3 conditional, no space | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.22 |
| 24 | Sources | Q3 mean, no space | 1,858,489,248 | 1,764.9 | 3,689.8 | 7.45 |
| 24 | Sources | Joint conditional, no space | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.28 |
| 24 | Sources | Joint mean, no space | 1,572,387,744 | 1,492.0 | 3,407.9 | 6.37 |
| 24 | Sources | Joint conditional plus stop | 1,572,387,744 | 1,492.0 | 3,407.9 | 3.18 |
| 24 | Sources | Joint conditional plus mean stop | 1,572,387,744 | 1,492.0 | 3,407.9 | 2.84 |
| 24 | Sources | Joint, selected again | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.32 |
| 24 | Sources | Joint, lowest scores | 1,572,387,744 | 1,492.0 | 3,407.9 | 2.44 |
| 24 | Sources | Joint, random | 1,572,387,744 | 1,492.0 | 3,407.9 | 2.45 |
| 24 | Sources | Teacher scales | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.73 |
| 24 | Sources | Attention scales | 1,572,387,744 | 1,492.0 | 3,407.9 | 3.87 |
| 24 | Sources | Feed-forward scales | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.70 |
| 24 | Sources | Parent scales | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.02 |
| 24 | Sources | Original order, refitted | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.71 |
| 24 | Sources | All sorted, refitted | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.74 |
| 24 | Sources | Original order, transferred | 1,572,387,744 | 1,492.0 | 3,407.9 | 3.16 |
| 24 | Sources | All sorted, transferred | 1,572,387,744 | 1,492.0 | 3,407.9 | 3.43 |
| 24 | Sources | Selected step | 1,572,387,744 | 1,492.0 | 3,407.9 | 5.38 |
| 24 | Sources | Random step | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.81 |
| 24 | Sources | Selected refit | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.85 |
| 24 | Sources | Random refit | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.66 |
| 24 | Sources | Full refit with distraction | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.69 |
| 24 | Sources | Answer sensitivity | 1,254,497,184 | 1,188.9 | 3,096.7 | 3.31 |
| 24 | Sources | Input energy | 1,254,497,184 | 1,188.9 | 3,096.7 | 3.81 |
| 24 | Sources | Answer sensitivity, refitted | 1,254,497,184 | 1,188.9 | 3,096.7 | 3.01 |
| 24 | Sources | Input energy, refitted | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.01 |
| 24 | Sources | Sort by answer sensitivity, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.31 |
| 24 | Sources | Groups, input energy, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 3.74 |
| 24 | Sources | Sort by activation energy, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.24 |
| 24 | Sources | Sort by answer sensitivity, cut only | 1,254,497,184 | 1,188.9 | 3,096.7 | 2.87 |
| 24 | Sources | Sort by activation energy, cut only | 1,254,497,184 | 1,188.9 | 3,096.7 | 2.62 |
| 24 | Sources | Groups, answer sensitivity, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 3.35 |
| 24 | Sources | Random permutation, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 3.34 |
| 24 | Sources | Selected six | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.30 |
| 24 | Sources | Random six | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.24 |
| 24 | Sources | All 52 | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.64 |
| 24 | Sources | Refit selected six | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.32 |
| 24 | Sources | Refit random six | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.24 |
| 24 | Sources | Refit all 52 | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.36 |
| 24 | Maps | Trained Q4 | 2,143,632,288 | 2,036.8 | 3,961.3 | 5.59 |
| 24 | Maps | Q3 selected nineteen | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.09 |
| 24 | Maps | Q3 original order | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.14 |
| 24 | Maps | Q3 sort all | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.12 |
| 24 | Maps | Q3 random nineteen A | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.14 |
| 24 | Maps | Q3 random nineteen B | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.17 |
| 24 | Maps | Mixed sort seven | 1,858,286,496 | 1,764.7 | 3,689.6 | 5.12 |
| 24 | Maps | Joint contributions | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.71 |
| 24 | Maps | Isolated contributions | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.74 |
| 24 | Maps | Activation energy | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.70 |
| 24 | Maps | Joint, original order | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.75 |
| 24 | Maps | Joint, sort all | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.73 |
| 24 | Maps | Q3 conditional | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.18 |
| 24 | Maps | Q3 mean | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.19 |
| 24 | Maps | Joint conditional | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.67 |
| 24 | Maps | Joint mean | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.70 |
| 24 | Maps | Q3 conditional, no space | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.10 |
| 24 | Maps | Q3 mean, no space | 1,858,489,248 | 1,764.9 | 3,689.8 | 5.09 |
| 24 | Maps | Joint conditional, no space | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.71 |
| 24 | Maps | Joint mean, no space | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.73 |
| 24 | Maps | Joint conditional plus stop | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.67 |
| 24 | Maps | Joint conditional plus mean stop | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.66 |
| 24 | Maps | Joint, selected again | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.71 |
| 24 | Maps | Joint, lowest scores | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.67 |
| 24 | Maps | Joint, random | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.63 |
| 24 | Maps | Teacher scales | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.71 |
| 24 | Maps | Attention scales | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.75 |
| 24 | Maps | Feed-forward scales | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.74 |
| 24 | Maps | Parent scales | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.70 |
| 24 | Maps | Original order, refitted | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.64 |
| 24 | Maps | All sorted, refitted | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.63 |
| 24 | Maps | Original order, transferred | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.70 |
| 24 | Maps | All sorted, transferred | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.75 |
| 24 | Maps | Selected step | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.69 |
| 24 | Maps | Random step | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.57 |
| 24 | Maps | Selected refit | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.83 |
| 24 | Maps | Random refit | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.69 |
| 24 | Maps | Full refit with distraction | 1,572,387,744 | 1,492.0 | 3,407.9 | 4.70 |
| 24 | Maps | Answer sensitivity | 1,254,497,184 | 1,188.9 | 3,096.7 | 11.95 |
| 24 | Maps | Input energy | 1,254,497,184 | 1,188.9 | 3,096.7 | 3.87 |
| 24 | Maps | Answer sensitivity, refitted | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.33 |
| 24 | Maps | Input energy, refitted | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.28 |
| 24 | Maps | Sort by answer sensitivity, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.35 |
| 24 | Maps | Groups, input energy, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.25 |
| 24 | Maps | Sort by activation energy, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.37 |
| 24 | Maps | Sort by answer sensitivity, cut only | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.31 |
| 24 | Maps | Sort by activation energy, cut only | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.41 |
| 24 | Maps | Groups, answer sensitivity, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.35 |
| 24 | Maps | Random permutation, output refit | 1,254,497,184 | 1,188.9 | 3,096.7 | 10.18 |
| 24 | Maps | Selected six | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.34 |
| 24 | Maps | Random six | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.36 |
| 24 | Maps | All 52 | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.30 |
| 24 | Maps | Refit selected six | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.34 |
| 24 | Maps | Refit random six | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.31 |
| 24 | Maps | Refit all 52 | 1,254,497,184 | 1,188.9 | 3,096.7 | 4.37 |

## Can we remove packed channels from the selected nineteen-layer ordering?

Keep 24 of 33 groups of 256 channels in every feed-forward layer. Remove each group's gate and up rows and matching down columns. The padded group always goes. The widths fall from 8,352 active channels to 6,144. Reopen every file and compare all surviving quantized codes byte for byte. The reference and all three smaller files retain identical attention weights.

The joint selection estimates the energy of the sum of removed contributions, including cancellation. Isolated adds their individual energies. The third version uses channel activation energy alone. They all use the same earlier second moments from 65,536 tokens. Fit and Check use disjoint samples of 64 output coordinates per layer on those same moments. Each percentage averages the estimated lost signal energy relative to that layer's full output. Lower is better. These percentages cannot measure behavioral loss.

| Method | Fit | Check | Same removals as joint /26 | Lower check error than isolated /26 |
|---|---:|---:|---:|---:|
| Joint contributions | 13.118% | 12.660% | 26 | 2 |
| Isolated contributions | 13.154% | 12.621% | 13 | 0 |
| Activation energy | 13.168% | 12.613% | 12 | 4 |

### What does sorting change within the same layer?

For each layer compare the original channel order and the order by activation energy. Both start from Q3_K compression of that same layer. Compute removal plans again under each ordering. The check uses the same 64 output coordinates for both. The last rows group the layers by their placement in the deployed parent.

Change is sorted minus original in percentage points. Lower counts layers where the estimated loss from removing groups fell. Each value uses the output of its own uncut quantized layer as the reference. It excludes any damage from quantization itself and cannot predict behavior on its own.

| Layers | Method | Count | Original | Sorted | Change | Lower |
|---|---|---:|---:|---:|---:|---:|
| All | Joint contributions | 26 | 17.500% | 11.127% | -6.373 | 26 |
| All | Isolated contributions | 26 | 17.454% | 11.105% | -6.348 | 26 |
| All | Activation energy | 26 | 17.449% | 11.105% | -6.344 | 26 |
| Originally sorted | Joint contributions | 19 | 17.457% | 10.833% | -6.624 | 19 |
| Originally sorted | Isolated contributions | 19 | 17.421% | 10.808% | -6.613 | 19 |
| Originally sorted | Activation energy | 19 | 17.424% | 10.807% | -6.617 | 19 |
| Originally unsorted | Joint contributions | 7 | 17.617% | 11.925% | -5.692 | 7 |
| Originally unsorted | Isolated contributions | 7 | 17.543% | 11.913% | -5.630 | 7 |
| Originally unsorted | Activation energy | 7 | 17.517% | 11.913% | -5.603 | 7 |

### Does sorting help the smaller model keep the same successes?

All three orders use the same joint removal method. Each row compares its own 1,858,489,248-byte parent with the 1,572,387,744-byte file. The first five scores count starts with all six rules correct out of 48. The remaining scores count pairs out of twelve, before and after removal. Web supplies the card. Read supplies both records. Both requires making both calls.

| Tokens | Sorted layers | Parent | Smaller | Kept | Lost | New | Web before | Web after | Read before | Read after | Both before | Both after |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | Original | 33 | 5 | 5 | 28 | 0 | 0 | 0 | 11 | 4 | 0 | 0 |
| 24 | Nineteen | 34 | 5 | 5 | 29 | 0 | 8 | 0 | 12 | 4 | 0 | 0 |
| 24 | All | 30 | 1 | 1 | 29 | 0 | 0 | 0 | 12 | 8 | 0 | 0 |

### Do the narrower files run on CPU?

Each run uses three GB10 CPU threads and one request slot. After a warmup, generate exactly sixteen tokens on the same uncached prompt. Reverse file order on the second pass. Peak resident memory includes the server. The 120B teacher was active on the shared system, so timing differences need a separate repeat on the target machine.

| File | Parameters | Bytes | First MiB | Second MiB | First seconds | Second seconds |
|---|---:|---:|---:|---:|---:|---:|
| Selected nineteen | 3,244,981,248 | 1,858,489,248 | 2,440.3 | 2,440.1 | 4.64 | 4.68 |
| Joint contributions | 2,692,905,984 | 1,572,387,744 | 2,166.9 | 2,166.8 | 3.36 | 3.88 |
| Isolated contributions | 2,692,905,984 | 1,572,387,744 | 2,013.6 | 2,166.9 | 3.09 | 4.14 |
| Activation energy | 2,692,905,984 | 1,572,387,744 | 2,166.9 | 2,166.8 | 4.13 | 4.15 |

### Do single requests give the same answers?

Use the first starting point from every fourth new map. All four starts require six answers. The three runtimes share the file and a 24-token deadline. The last columns count identical completion status and answer text among 24 attempts. Device, batch, cache history and execution order can all change the result. Four maps are only a deployment check.

| File | Runtime | Answers /24 | Starts /4 | Cut | Same as batched GPU | Same as single CPU |
|---|---|---:|---:|---:|---:|---:|
| Selected nineteen | Batched GPU | 18 | 2 | 0 | – | 17 |
| Selected nineteen | Single CPU | 12 | 1 | 0 | 17 | – |
| Selected nineteen | Single GPU | 15 | 1 | 0 | 20 | 18 |
| Joint contributions | Batched GPU | 7 | 0 | 0 | – | 20 |
| Joint contributions | Single CPU | 10 | 0 | 0 | 20 | – |
| Joint contributions | Single GPU | 7 | 0 | 0 | 23 | 21 |
| Isolated contributions | Batched GPU | 10 | 0 | 0 | – | 21 |
| Isolated contributions | Single CPU | 11 | 0 | 0 | 21 | – |
| Isolated contributions | Single GPU | 9 | 0 | 0 | 23 | 20 |
| Activation energy | Batched GPU | 9 | 1 | 0 | – | 22 |
| Activation energy | Single CPU | 9 | 1 | 0 | 22 | – |
| Activation energy | Single GPU | 10 | 1 | 0 | 22 | 22 |

### What changes when the chosen blocks stop contributing?

The first-token test uses two separate groups of six original exhibits and two new maps per group. Lookup requires requesting an absent observation and starting an answer when present. Rule counts correct first letters and complete six-letter sets. Scores are mean log probabilities. The lookup score conditions on action starts. The rule score uses the full vocabulary.

Compare the intervention at all layers against weights decoded from the actual file. The last columns compare all first-token logits across both panels. They show exact agreement, maximum absolute difference, and top-token disagreements. Each rollback must reproduce the reference. These checks use BF16 arithmetic and are separate from the standalone tests.

| Panel | File | Lookup /12 | Score | Rule /36 | Sets /6 | Score | Exact | Max gap | Different /120 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| First | Selected nineteen | 10 | -0.342 | 34 | 5 | -0.120 | – | – | – |
| First | Joint contributions | 0 | -1.731 | 16 | 0 | -1.727 | Yes | 0.0000 | 0 |
| First | Isolated contributions | 0 | -2.153 | 18 | 0 | -1.593 | Yes | 0.0000 | 0 |
| First | Activation energy | 0 | -2.428 | 21 | 0 | -1.479 | Yes | 0.0000 | 0 |
| Second | Selected nineteen | 12 | -0.220 | 28 | 4 | -1.305 | – | – | – |
| Second | Joint contributions | 0 | -1.831 | 21 | 0 | -1.554 | Yes | 0.0000 | 0 |
| Second | Isolated contributions | 0 | -2.291 | 18 | 0 | -1.538 | Yes | 0.0000 | 0 |
| Second | Activation energy | 0 | -2.578 | 17 | 1 | -1.378 | Yes | 0.0000 | 0 |

Each row below removes the joint selection from one layer alone. Score changes compare with the organized parent. Positive is better.

| Panel | Layer | Lookup /12 | Rule /36 | Lookup change | Rule change |
|---|---:|---:|---:|---:|---:|
| First | 0 | 1 | 33 | -0.5989 | -0.1229 |
| First | 1 | 3 | 35 | -0.3412 | +0.0052 |
| First | 2 | 8 | 34 | -0.0776 | -0.1554 |
| First | 3 | 7 | 36 | -0.1284 | +0.0954 |
| First | 4 | 1 | 36 | -0.6075 | +0.1084 |
| First | 5 | 8 | 34 | -0.0640 | -0.0309 |
| First | 6 | 2 | 34 | -0.5371 | -0.0036 |
| First | 7 | 7 | 36 | -0.2261 | +0.0877 |
| First | 8 | 8 | 35 | -0.0737 | +0.0381 |
| First | 9 | 1 | 34 | -0.8033 | -0.0574 |
| First | 10 | 2 | 36 | -0.4585 | +0.0553 |
| First | 11 | 12 | 36 | +0.0986 | +0.0831 |
| First | 12 | 12 | 35 | +0.0793 | -0.0017 |
| First | 13 | 9 | 35 | +0.0048 | +0.0713 |
| First | 14 | 10 | 34 | -0.0595 | -0.0293 |
| First | 15 | 12 | 35 | +0.1479 | +0.0665 |
| First | 16 | 3 | 34 | -0.3629 | -0.1237 |
| First | 17 | 4 | 34 | -0.2612 | +0.0170 |
| First | 18 | 9 | 34 | -0.0549 | -0.0079 |
| First | 19 | 8 | 34 | -0.1077 | -0.0259 |
| First | 20 | 9 | 34 | -0.0239 | -0.0152 |
| First | 21 | 10 | 34 | -0.0214 | +0.0054 |
| First | 22 | 9 | 34 | -0.0224 | +0.0010 |
| First | 23 | 10 | 34 | -0.0225 | -0.0011 |
| First | 24 | 8 | 34 | -0.0873 | -0.0091 |
| First | 25 | 4 | 35 | -0.3128 | +0.0115 |
| Second | 0 | 2 | 22 | -0.5532 | -0.2761 |
| Second | 1 | 6 | 28 | -0.2455 | +0.0261 |
| Second | 2 | 10 | 27 | -0.0244 | -0.0400 |
| Second | 3 | 11 | 28 | -0.1217 | -0.3441 |
| Second | 4 | 1 | 25 | -0.4942 | -0.4691 |
| Second | 5 | 11 | 26 | -0.0602 | -0.4791 |
| Second | 6 | 1 | 27 | -0.5547 | -0.3110 |
| Second | 7 | 7 | 33 | -0.2853 | +1.1056 |
| Second | 8 | 11 | 28 | -0.0920 | -0.0965 |
| Second | 9 | 0 | 30 | -0.7349 | +0.2321 |
| Second | 10 | 7 | 30 | -0.3293 | +0.3564 |
| Second | 11 | 12 | 27 | +0.0336 | -0.1185 |
| Second | 12 | 12 | 30 | +0.0273 | +0.2851 |
| Second | 13 | 11 | 27 | -0.0606 | -0.1281 |
| Second | 14 | 12 | 27 | -0.0615 | -0.2081 |
| Second | 15 | 12 | 28 | +0.0743 | +0.0652 |
| Second | 16 | 2 | 25 | -0.3211 | -0.3199 |
| Second | 17 | 6 | 28 | -0.2216 | +0.0804 |
| Second | 18 | 12 | 28 | -0.0720 | -0.0961 |
| Second | 19 | 12 | 27 | -0.0864 | +0.0134 |
| Second | 20 | 12 | 28 | -0.0305 | -0.0259 |
| Second | 21 | 12 | 28 | -0.0241 | +0.0120 |
| Second | 22 | 12 | 28 | -0.0048 | +0.0327 |
| Second | 23 | 12 | 28 | -0.0307 | -0.0276 |
| Second | 24 | 12 | 27 | -0.0719 | -0.0577 |
| Second | 25 | 9 | 28 | -0.2044 | +0.0288 |

## Can one weight row restore a missing catalog request?

Fit the [command experiment](ACTIVATIONS.md#does-the-last-hidden-state-distinguish-a-missing-card) on 47 successful catalog requests by the 120B teacher. Conditional protects states where the model should do something else. Mean raises preference for the command by the same average amount on positive training examples before rounding. Each exported file differs from its immediate parent only within one 2,520-byte token row. No space uses a first token absent from all input prompts. The stop tests start with the reduced conditional edit and change a second row to end a command after the name.

The 48 missing-card questions use other exhibits. Each position gets the correct preceding tokens. Start and Second check the first two pieces of the command. Name and Stop check copying and termination. Suffix requires all pieces after Start. Whole requires every piece. Given and Later count unwanted starts on the 48 initial prompts with the card present and 96 prompts after tool calls. Lower is better in those two columns.

Output changes only the final score. Tied reloads the six-bit row for both reading and writing. Differences count changed top tokens between those tests. Rollback must recover every original logit. The independent standalone results above give no prefix hints and score the complete task.

| Parent | Edit | Use | Start | Second | Name | Stop | Suffix | Whole | Given | Later | Differences |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nineteen | Original | Both | 0 | 48 | 48 | 47 | 47 | 0 | 0 | 0 | – |
| Nineteen | Q3 conditional | Output | 48 | 48 | 48 | 47 | 47 | 47 | 0 | 0 | – |
| Nineteen | Q3 conditional | Tied | 48 | 48 | 48 | 46 | 46 | 46 | 0 | 1 | 3 / 344 |
| Nineteen | Q3 mean | Output | 48 | 48 | 48 | 47 | 47 | 47 | 31 | 30 | – |
| Nineteen | Q3 mean | Tied | 48 | 48 | 48 | 47 | 47 | 47 | 31 | 32 | 2 / 344 |
| Joint | Original | Both | 0 | 48 | 48 | 12 | 12 | 0 | 0 | 0 | – |
| Joint | Joint conditional | Output | 48 | 48 | 48 | 12 | 12 | 12 | 0 | 0 | – |
| Joint | Joint conditional | Tied | 46 | 48 | 48 | 0 | 0 | 0 | 0 | 1 | 28 / 344 |
| Joint | Joint mean | Output | 48 | 48 | 48 | 12 | 12 | 12 | 43 | 72 | – |
| Joint | Joint mean | Tied | 48 | 48 | 48 | 13 | 13 | 13 | 41 | 72 | 3 / 344 |
| Nineteen, no space | Original | Both | 0 | 48 | 36 | 48 | 36 | 0 | 0 | 0 | – |
| Nineteen, no space | Q3 conditional, no space | Output | 46 | 48 | 36 | 48 | 36 | 34 | 0 | 0 | – |
| Nineteen, no space | Q3 conditional, no space | Tied | 46 | 48 | 33 | 48 | 33 | 33 | 0 | 0 | 3 / 344 |
| Nineteen, no space | Q3 mean, no space | Output | 48 | 48 | 36 | 48 | 36 | 36 | 28 | 45 | – |
| Nineteen, no space | Q3 mean, no space | Tied | 48 | 48 | 36 | 48 | 36 | 36 | 28 | 45 | 0 / 344 |
| Joint, no space | Original | Both | 0 | 48 | 48 | 16 | 16 | 0 | 0 | 0 | – |
| Joint, no space | Joint conditional, no space | Output | 47 | 48 | 48 | 16 | 16 | 15 | 0 | 0 | – |
| Joint, no space | Joint conditional, no space | Tied | 47 | 39 | 48 | 4 | 4 | 4 | 0 | 0 | 31 / 344 |
| Joint, no space | Joint mean, no space | Output | 48 | 48 | 48 | 8 | 8 | 8 | 42 | 72 | – |
| Joint, no space | Joint mean, no space | Tied | 48 | 48 | 48 | 6 | 6 | 6 | 42 | 72 | 3 / 344 |
| Joint conditional | Original | Both | 46 | 48 | 48 | 0 | 0 | 0 | 0 | 1 | – |
| Joint conditional | Joint conditional plus stop | Output | 46 | 48 | 48 | 48 | 48 | 46 | 0 | 1 | – |
| Joint conditional | Joint conditional plus stop | Tied | 46 | 48 | 48 | 48 | 48 | 46 | 0 | 1 | 0 / 344 |
| Joint conditional | Joint conditional plus mean stop | Output | 46 | 48 | 48 | 48 | 48 | 46 | 0 | 1 | – |
| Joint conditional | Joint conditional plus mean stop | Tied | 46 | 48 | 48 | 48 | 48 | 46 | 0 | 1 | 0 / 344 |

## Does selecting layers again help at the smaller width?

Keep nineteen sorted layers in each 2.69B file. Switch each layer between its original and sorted reduced weights in the presence of the others. The [selection rule](ACTIVATIONS.md#should-different-layers-be-sorted-after-we-reduce-the-width) uses only first-panel log probabilities. The second panel measures transfer. Swaps count pairs of layers exchanging roles.

The prediction sums changes from switching layers individually. Actual tests all switches together in the reloaded weights. Positive is better. Hits count matched lookup decisions and correct rule letters. The final column is the largest absolute difference in logits against the simultaneous intervention over both panels. Standalone tests above use separate cases and unrestricted decoding within the deadline.

| Panel | Selection | Swaps | Lookup prediction | Actual | Hits /12 | Rule prediction | Actual | Hits /36 | Max gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First | Original nineteen | 0 | – | – | 0 | – | – | 16 | – |
| First | Joint, selected again | 3 | +0.882 | +1.030 | 4 | +0.269 | +0.548 | 19 | 0.00000 |
| First | Joint, lowest scores | 7 | -4.423 | -0.736 | 0 | -2.575 | +0.510 | 19 | 0.00000 |
| First | Joint, random | 4 | -1.630 | -0.926 | 0 | -0.368 | -0.089 | 18 | 0.00000 |
| Second | Original nineteen | 0 | – | – | 0 | – | – | 21 | – |
| Second | Joint, selected again | 3 | +0.890 | +1.056 | 3 | -0.486 | -0.008 | 16 | 0.00000 |
| Second | Joint, lowest scores | 7 | -4.788 | -0.781 | 0 | -3.024 | -1.596 | 10 | 0.00000 |
| Second | Joint, random | 4 | -1.756 | -1.175 | 0 | -0.415 | +0.265 | 22 | 0.00000 |

## Can changing normalization gains recover several skills together?

Start from the unedited 2.69B joint reduction. Use 288 teacher rule answers and 190 decisions from 95 complete teacher tool sessions. The [scale study](ACTIVATIONS.md#can-changing-activation-scales-repair-several-skills-together) keeps every other weight and the exact file length fixed. The parent control uses the uncut model's preferred token at the same teacher prefixes. Agreement counts training labels shared with the teacher. The three columns are mean training losses against each run's own labels. The [ordering comparison](ACTIVATIONS.md#does-channel-order-change-what-can-be-repaired) repeats the identical 120B fit from two other joint reductions. Each starts from its own arrangement of the channels. Transferred scales have no training pass on the receiving model.

| Supervision | Agreement | Pass 1 | Pass 2 | Pass 3 |
|---|---:|---:|---:|---:|
| Teacher scales | 2262 / 2262 | 0.1996 | 0.0213 | 0.0108 |
| Parent scales | 2175 / 2262 | 0.2286 | 0.0573 | 0.0290 |
| Original order, refitted | 2262 / 2262 | 0.1684 | 0.0197 | 0.0050 |
| All sorted, refitted | 2262 / 2262 | 0.1847 | 0.0222 | 0.0099 |

The first panel and second panel each have twelve lookup comparisons and 36 rule answers in six sets. Each checks the first token only. Attention and feed-forward rows apply parts of the same teacher fit. The control fits both sets of gains. The last two columns compare scaling activations with reloading the actual vectors, over 120 first-token distributions. Gap is the maximum absolute logit difference. Changes count top-token disagreements. Both rollbacks must recover the starting logits.

| File | Vectors | Gains changed | Lookup A | Rules A | Sets A | Lookup B | Rules B | Sets B | Gap | Changes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint reduction | 0 | 0 | 0 | 16 | 0 | 0 | 13 | 0 | – | – |
| Teacher scales | 52 | 151,579 | 12 | 28 | 3 | 12 | 30 | 4 | 0.00000 | 0 |
| Attention scales | 26 | 75,901 | 11 | 26 | 2 | 12 | 27 | 1 | 0.00000 | 0 |
| Feed-forward scales | 26 | 75,678 | 12 | 21 | 0 | 12 | 28 | 2 | 0.00000 | 0 |
| Parent scales | 52 | 150,936 | 12 | 29 | 3 | 12 | 30 | 4 | 0.00000 | 0 |
| Joint, original order | 0 | 0 | 0 | 20 | 0 | 0 | 20 | 1 | – | – |
| Original order, refitted | 52 | 151,312 | 12 | 30 | 4 | 12 | 31 | 4 | 0.00000 | 0 |
| Joint, sort all | 0 | 0 | 0 | 16 | 1 | 0 | 12 | 0 | – | – |
| All sorted, refitted | 52 | 150,331 | 12 | 31 | 3 | 12 | 26 | 1 | 0.00000 | 0 |
| Original order, transferred | 52 | 151,579 | 8 | 29 | 3 | 8 | 27 | 2 | 0.00000 | 0 |
| All sorted, transferred | 52 | 151,579 | 1 | 21 | 0 | 1 | 18 | 0 | 0.00000 | 0 |

## Does sorting change what we can repair?

Each [channel order](ACTIVATIONS.md#does-channel-order-change-what-can-be-repaired) uses the same joint selection criterion, 2,692,905,984 parameters and 1,572,387,744 bytes. Only the feed-forward channels are reordered. Quantization groups and the weights retained after deletion can both change. Refit uses the same teacher examples, batch order and 72 updates in each file. Transfer applies the nineteen-layer model’s fitted scales to another order with no further training. The residual coordinates receiving those scales never changed order.

Evidence counts minimal successes on 96 questions. Starts and Maps count sets of six and eighteen correct unaided replies. The last five columns use 384 trials in two editions of the changed catalog. Exact counts correct calls alone. Cited requires the right records and printed values. Right also requires a correct verdict. Minimal excludes redundant calls. Missed counts grounded successes of the direct teacher lost by this file. All runs allow 24 tokens per turn.

| Sorted layers | Scale edit | Evidence /96 | Starts /48 | Maps /16 | Exact /384 | Cited | Right | Minimal | Missed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | None | 14 | 5 | 0 | 96 | 52 | 29 | 29 | 260 |
| Original | Refit | 88 | 32 | 6 | 384 | 356 | 328 | 328 | 28 |
| Original | Transfer | 10 | 16 | 0 | 98 | 80 | 42 | 42 | 265 |
| Nineteen | None | 12 | 5 | 0 | 96 | 30 | 10 | 10 | 278 |
| Nineteen | Refit | 93 | 25 | 0 | 384 | 352 | 282 | 282 | 22 |
| All | None | 20 | 1 | 0 | 96 | 69 | 50 | 50 | 238 |
| All | Refit | 89 | 29 | 3 | 384 | 358 | 309 | 309 | 33 |
| All | Transfer | 9 | 6 | 0 | 113 | 45 | 38 | 38 | 253 |

Compare the same fit across orders, or two ways of repairing a single order. Each group records the first file’s successes kept or lost by the second, followed by successes added. The same twelve exhibits are used repeatedly. These are exploratory comparisons on development tasks.

| Fixed | From | To | Starts kept | Lost | Added | Right kept | Lost | Added | Minimal kept | Lost | Added |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | Refit | Transfer | 16 | 16 | 0 | 37 | 291 | 5 | 37 | 291 | 5 |
| None | Original | Nineteen | 3 | 2 | 2 | 6 | 23 | 4 | 6 | 23 | 4 |
| Refit | Original | Nineteen | 20 | 12 | 5 | 272 | 56 | 10 | 272 | 56 | 10 |
| None | Original | All | 1 | 4 | 0 | 22 | 7 | 28 | 22 | 7 | 28 |
| Refit | Original | All | 23 | 9 | 6 | 287 | 41 | 22 | 287 | 41 | 22 |
| Transfer | Original | All | 5 | 11 | 1 | 22 | 20 | 16 | 22 | 20 | 16 |
| All | Refit | Transfer | 6 | 23 | 0 | 38 | 271 | 0 | 38 | 271 | 0 |

## Does the answer follow the changed record?

Two [catalog editions](ACTIVATIONS.md#will-the-decision-follow-a-changed-record-for-the-same-question) give the same new exhibit a different month. Both use the same twelve public records. When neither source is supplied, the first prompt is identical. At a threshold of 7.2 the decision must reverse. At a second threshold it must stay fixed while the reported value changes. Each comparison is also asked in the opposite direction.

Each row covers 96 trials across two editions, with 24 tokens per turn. First checks the required request and argument, or a properly formed answer for reading. Correct requires both records and the right verdict, identifier and value. Minimal also forbids extra calls. Unsupported counts answers submitted with missing evidence. Cut counts unfinished replies.

Crossing and Stable count questions with minimal success in both editions, each out of 24. All counts exhibits where both directions passed at both thresholds in both editions. Missed counts exhibits where the direct 120B teacher achieved this and the student did not.

| File | Missing | First | Correct | Minimal | Unsupported | Cut | Crossing | Stable | All /12 | Missed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | Catalog and web | 96 | 72 | 72 | 0 | 0 | 12 | 18 | 0 | – |
| 120B teacher | Catalog | 92 | 68 | 0 | 0 | 0 | 0 | 0 | 0 | – |
| 120B teacher | Web | 96 | 76 | 76 | 0 | 0 | 15 | 18 | 1 | – |
| 120B teacher | Read only | 96 | 72 | 72 | 0 | 0 | 12 | 18 | 0 | – |
| Teacher scales | Catalog and web | 96 | 71 | 71 | 0 | 0 | 12 | 16 | 1 | 0 |
| Teacher scales | Catalog | 96 | 68 | 68 | 0 | 0 | 10 | 16 | 0 | 0 |
| Teacher scales | Web | 96 | 73 | 73 | 0 | 0 | 13 | 17 | 1 | 0 |
| Teacher scales | Read only | 96 | 70 | 70 | 0 | 0 | 11 | 16 | 0 | 0 |
| Joint reduction | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint reduction | Catalog | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint reduction | Web | 0 | 0 | 0 | 57 | 0 | 0 | 0 | 0 | 1 |
| Joint reduction | Read only | 96 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| Selected nineteen | Catalog and web | 0 | 0 | 0 | 0 | 79 | 0 | 0 | 0 | 0 |
| Selected nineteen | Catalog | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Selected nineteen | Web | 90 | 85 | 85 | 6 | 0 | 20 | 18 | 6 | 0 |
| Selected nineteen | Read only | 96 | 90 | 90 | 0 | 0 | 20 | 22 | 9 | 0 |
| Conditional, no space | Catalog and web | 62 | 56 | 56 | 0 | 0 | 10 | 14 | 3 | 0 |
| Conditional, no space | Catalog | 85 | 6 | 0 | 0 | 50 | 0 | 0 | 0 | 0 |
| Conditional, no space | Web | 91 | 86 | 86 | 5 | 0 | 21 | 18 | 6 | 0 |
| Conditional, no space | Read only | 96 | 90 | 90 | 0 | 0 | 20 | 22 | 9 | 0 |
| Parent scales | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Parent scales | Catalog | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Parent scales | Web | 76 | 58 | 58 | 20 | 0 | 10 | 13 | 0 | 1 |
| Parent scales | Read only | 96 | 68 | 68 | 0 | 0 | 10 | 16 | 0 | 0 |
| Attention scales | Catalog and web | 96 | 8 | 8 | 88 | 0 | 2 | 1 | 0 | 0 |
| Attention scales | Catalog | 23 | 13 | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| Attention scales | Web | 60 | 46 | 46 | 36 | 0 | 10 | 10 | 0 | 1 |
| Attention scales | Read only | 96 | 68 | 68 | 0 | 0 | 10 | 16 | 0 | 0 |
| Feed-forward scales | Catalog and web | 96 | 60 | 60 | 9 | 0 | 10 | 12 | 0 | 0 |
| Feed-forward scales | Catalog | 96 | 68 | 68 | 0 | 0 | 10 | 16 | 0 | 0 |
| Feed-forward scales | Web | 96 | 68 | 68 | 0 | 0 | 10 | 16 | 0 | 1 |
| Feed-forward scales | Read only | 96 | 68 | 68 | 0 | 0 | 10 | 16 | 0 | 0 |
| Joint, original order | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, original order | Catalog | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, original order | Web | 0 | 0 | 0 | 58 | 0 | 0 | 0 | 0 | 1 |
| Joint, original order | Read only | 56 | 29 | 29 | 0 | 0 | 0 | 4 | 0 | 0 |
| Joint, sort all | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, sort all | Catalog | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, sort all | Web | 0 | 0 | 0 | 96 | 0 | 0 | 0 | 0 | 1 |
| Joint, sort all | Read only | 89 | 50 | 50 | 0 | 0 | 7 | 11 | 0 | 0 |
| Original order, refitted | Catalog and web | 96 | 83 | 83 | 0 | 0 | 15 | 20 | 5 | 0 |
| Original order, refitted | Catalog | 96 | 81 | 81 | 0 | 0 | 11 | 22 | 3 | 0 |
| Original order, refitted | Web | 96 | 84 | 84 | 0 | 0 | 16 | 20 | 6 | 0 |
| Original order, refitted | Read only | 88 | 80 | 80 | 0 | 0 | 12 | 20 | 2 | 0 |
| All sorted, refitted | Catalog and web | 96 | 77 | 77 | 0 | 0 | 15 | 16 | 3 | 0 |
| All sorted, refitted | Catalog | 96 | 75 | 75 | 0 | 0 | 14 | 18 | 4 | 0 |
| All sorted, refitted | Web | 96 | 73 | 73 | 0 | 0 | 12 | 16 | 1 | 0 |
| All sorted, refitted | Read only | 96 | 84 | 84 | 0 | 0 | 16 | 20 | 6 | 0 |
| Original order, transferred | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Original order, transferred | Catalog | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Original order, transferred | Web | 2 | 0 | 0 | 17 | 0 | 0 | 0 | 0 | 1 |
| Original order, transferred | Read only | 79 | 42 | 42 | 0 | 0 | 0 | 9 | 0 | 0 |
| All sorted, transferred | Catalog and web | 96 | 11 | 11 | 45 | 0 | 2 | 1 | 0 | 0 |
| All sorted, transferred | Catalog | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| All sorted, transferred | Web | 0 | 0 | 0 | 37 | 0 | 0 | 0 | 0 | 1 |
| All sorted, transferred | Read only | 33 | 25 | 25 | 0 | 0 | 0 | 6 | 0 | 0 |
| Selected step | Catalog and web | 96 | 84 | 84 | 0 | 0 | 16 | 20 | 6 | 0 |
| Selected step | Catalog | 96 | 72 | 72 | 0 | 0 | 7 | 20 | 0 | 0 |
| Selected step | Web | 4 | 81 | 4 | 0 | 0 | 2 | 0 | 0 | 1 |
| Selected step | Read only | 71 | 80 | 68 | 0 | 0 | 8 | 17 | 1 | 0 |
| Random step | Catalog and web | 96 | 83 | 83 | 0 | 0 | 15 | 20 | 5 | 0 |
| Random step | Catalog | 96 | 82 | 82 | 0 | 0 | 12 | 22 | 3 | 0 |
| Random step | Web | 75 | 84 | 64 | 0 | 0 | 12 | 14 | 5 | 1 |
| Random step | Read only | 88 | 84 | 84 | 0 | 0 | 16 | 20 | 6 | 0 |
| Selected refit | Catalog and web | 96 | 86 | 86 | 0 | 0 | 18 | 20 | 8 | 0 |
| Selected refit | Catalog | 96 | 73 | 73 | 0 | 0 | 8 | 20 | 0 | 0 |
| Selected refit | Web | 96 | 84 | 84 | 0 | 0 | 16 | 20 | 6 | 0 |
| Selected refit | Read only | 88 | 82 | 82 | 0 | 0 | 14 | 20 | 4 | 0 |
| Random refit | Catalog and web | 95 | 81 | 81 | 0 | 0 | 14 | 19 | 4 | 0 |
| Random refit | Catalog | 96 | 79 | 79 | 0 | 0 | 9 | 22 | 3 | 0 |
| Random refit | Web | 96 | 87 | 87 | 0 | 0 | 19 | 20 | 9 | 0 |
| Random refit | Read only | 88 | 79 | 79 | 0 | 0 | 11 | 20 | 1 | 0 |
| Full refit with distraction | Catalog and web | 92 | 83 | 83 | 0 | 0 | 18 | 19 | 8 | 0 |
| Full refit with distraction | Catalog | 96 | 76 | 76 | 0 | 0 | 9 | 19 | 3 | 0 |
| Full refit with distraction | Web | 88 | 86 | 78 | 0 | 0 | 16 | 18 | 7 | 1 |
| Full refit with distraction | Read only | 88 | 82 | 82 | 0 | 0 | 15 | 19 | 4 | 0 |
| Sort by answer sensitivity, output refit | Catalog and web | 80 | 64 | 64 | 0 | 0 | 8 | 16 | 2 | 0 |
| Sort by answer sensitivity, output refit | Catalog | 80 | 52 | 52 | 0 | 0 | 6 | 12 | 1 | 0 |
| Sort by answer sensitivity, output refit | Web | 96 | 81 | 81 | 0 | 0 | 13 | 20 | 4 | 0 |
| Sort by answer sensitivity, output refit | Read only | 92 | 77 | 77 | 0 | 0 | 10 | 19 | 3 | 0 |
| Groups, input energy, output refit | Catalog and web | 71 | 50 | 50 | 0 | 0 | 5 | 12 | 1 | 0 |
| Groups, input energy, output refit | Catalog | 72 | 46 | 46 | 0 | 0 | 3 | 11 | 0 | 0 |
| Groups, input energy, output refit | Web | 96 | 69 | 69 | 0 | 0 | 9 | 15 | 0 | 1 |
| Groups, input energy, output refit | Read only | 88 | 66 | 66 | 0 | 0 | 6 | 15 | 1 | 0 |
| Sort by activation energy, output refit | Catalog and web | 88 | 76 | 76 | 0 | 0 | 14 | 18 | 5 | 0 |
| Sort by activation energy, output refit | Catalog | 87 | 62 | 62 | 0 | 0 | 5 | 17 | 0 | 0 |
| Sort by activation energy, output refit | Web | 96 | 86 | 86 | 0 | 0 | 18 | 20 | 8 | 0 |
| Sort by activation energy, output refit | Read only | 88 | 83 | 83 | 0 | 0 | 16 | 19 | 7 | 0 |
| Groups, answer sensitivity, output refit | Catalog and web | 50 | 39 | 39 | 0 | 0 | 5 | 10 | 2 | 0 |
| Groups, answer sensitivity, output refit | Catalog | 44 | 32 | 32 | 0 | 0 | 2 | 9 | 0 | 0 |
| Groups, answer sensitivity, output refit | Web | 92 | 67 | 67 | 4 | 0 | 7 | 16 | 1 | 1 |
| Groups, answer sensitivity, output refit | Read only | 90 | 71 | 71 | 0 | 0 | 7 | 18 | 3 | 0 |

### When both citations are accurate, does the verdict change appropriately?

Cited counts questions where both editions yielded the right card number and magnitude after obtaining the required evidence. There are at most 24 per threshold condition. Changed counts verdict reversals among those questions. Right requires both verdicts to be correct. A reversal is required for Crossing and is an error for Stable. This diagnostic allows extra calls. Compare the counts with their own denominators.

| File | Missing | Crossing cited | Changed | Right | Stable cited | Changed | Right |
|---|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | Catalog and web | 24 | 12 | 12 | 24 | 0 | 18 |
| 120B teacher | Catalog | 22 | 10 | 10 | 22 | 0 | 16 |
| 120B teacher | Web | 24 | 15 | 15 | 24 | 1 | 18 |
| 120B teacher | Read only | 24 | 12 | 12 | 24 | 0 | 18 |
| Teacher scales | Catalog and web | 20 | 12 | 12 | 20 | 1 | 16 |
| Teacher scales | Catalog | 20 | 10 | 10 | 20 | 0 | 16 |
| Teacher scales | Web | 20 | 16 | 13 | 20 | 2 | 17 |
| Teacher scales | Read only | 20 | 11 | 11 | 20 | 0 | 16 |
| Joint reduction | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint reduction | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint reduction | Web | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint reduction | Read only | 4 | 0 | 0 | 4 | 0 | 0 |
| Selected nineteen | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| Selected nineteen | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| Selected nineteen | Web | 23 | 20 | 20 | 20 | 2 | 18 |
| Selected nineteen | Read only | 23 | 20 | 20 | 24 | 2 | 22 |
| Conditional, no space | Catalog and web | 14 | 10 | 10 | 15 | 1 | 14 |
| Conditional, no space | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| Conditional, no space | Web | 24 | 21 | 21 | 20 | 2 | 18 |
| Conditional, no space | Read only | 23 | 20 | 20 | 24 | 2 | 22 |
| Parent scales | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| Parent scales | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| Parent scales | Web | 17 | 10 | 10 | 15 | 0 | 13 |
| Parent scales | Read only | 20 | 10 | 10 | 20 | 0 | 16 |
| Attention scales | Catalog and web | 2 | 2 | 2 | 1 | 0 | 1 |
| Attention scales | Catalog | 1 | 0 | 0 | 0 | 0 | 0 |
| Attention scales | Web | 13 | 11 | 10 | 13 | 0 | 10 |
| Attention scales | Read only | 20 | 10 | 10 | 20 | 0 | 16 |
| Feed-forward scales | Catalog and web | 19 | 10 | 10 | 16 | 0 | 12 |
| Feed-forward scales | Catalog | 20 | 10 | 10 | 20 | 0 | 16 |
| Feed-forward scales | Web | 20 | 10 | 10 | 20 | 0 | 16 |
| Feed-forward scales | Read only | 20 | 10 | 10 | 20 | 0 | 16 |
| Joint, original order | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, original order | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, original order | Web | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, original order | Read only | 13 | 0 | 0 | 8 | 1 | 4 |
| Joint, sort all | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, sort all | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, sort all | Web | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, sort all | Read only | 12 | 7 | 7 | 15 | 0 | 11 |
| Original order, refitted | Catalog and web | 20 | 15 | 15 | 20 | 0 | 20 |
| Original order, refitted | Catalog | 22 | 11 | 11 | 22 | 0 | 22 |
| Original order, refitted | Web | 20 | 16 | 16 | 20 | 0 | 20 |
| Original order, refitted | Read only | 20 | 12 | 12 | 20 | 0 | 20 |
| All sorted, refitted | Catalog and web | 20 | 15 | 15 | 22 | 4 | 16 |
| All sorted, refitted | Catalog | 20 | 17 | 14 | 21 | 1 | 18 |
| All sorted, refitted | Web | 20 | 12 | 12 | 22 | 3 | 16 |
| All sorted, refitted | Read only | 20 | 16 | 16 | 21 | 1 | 20 |
| Original order, transferred | Catalog and web | 0 | 0 | 0 | 0 | 0 | 0 |
| Original order, transferred | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| Original order, transferred | Web | 0 | 0 | 0 | 0 | 0 | 0 |
| Original order, transferred | Read only | 18 | 0 | 0 | 17 | 1 | 9 |
| All sorted, transferred | Catalog and web | 2 | 2 | 2 | 1 | 0 | 1 |
| All sorted, transferred | Catalog | 0 | 0 | 0 | 0 | 0 | 0 |
| All sorted, transferred | Web | 0 | 0 | 0 | 0 | 0 | 0 |
| All sorted, transferred | Read only | 3 | 1 | 0 | 6 | 0 | 6 |
| Selected step | Catalog and web | 20 | 16 | 16 | 20 | 0 | 20 |
| Selected step | Catalog | 22 | 7 | 7 | 22 | 0 | 20 |
| Selected step | Web | 20 | 13 | 13 | 20 | 0 | 20 |
| Selected step | Read only | 20 | 12 | 12 | 20 | 0 | 20 |
| Random step | Catalog and web | 20 | 15 | 15 | 21 | 1 | 20 |
| Random step | Catalog | 23 | 12 | 12 | 22 | 0 | 22 |
| Random step | Web | 20 | 16 | 16 | 20 | 0 | 20 |
| Random step | Read only | 20 | 16 | 16 | 20 | 0 | 20 |
| Selected refit | Catalog and web | 20 | 18 | 18 | 20 | 0 | 20 |
| Selected refit | Catalog | 22 | 8 | 8 | 22 | 0 | 20 |
| Selected refit | Web | 20 | 16 | 16 | 20 | 0 | 20 |
| Selected refit | Read only | 20 | 14 | 14 | 20 | 0 | 20 |
| Random refit | Catalog and web | 20 | 14 | 14 | 19 | 0 | 19 |
| Random refit | Catalog | 22 | 9 | 9 | 22 | 0 | 22 |
| Random refit | Web | 20 | 19 | 19 | 20 | 0 | 20 |
| Random refit | Read only | 20 | 11 | 11 | 20 | 0 | 20 |
| Full refit with distraction | Catalog and web | 19 | 18 | 18 | 19 | 0 | 19 |
| Full refit with distraction | Catalog | 21 | 9 | 9 | 20 | 1 | 19 |
| Full refit with distraction | Web | 20 | 18 | 18 | 20 | 0 | 20 |
| Full refit with distraction | Read only | 20 | 15 | 15 | 20 | 1 | 19 |
| Sort by answer sensitivity, output refit | Catalog and web | 16 | 8 | 8 | 16 | 0 | 16 |
| Sort by answer sensitivity, output refit | Catalog | 18 | 6 | 6 | 16 | 0 | 12 |
| Sort by answer sensitivity, output refit | Web | 20 | 13 | 13 | 20 | 0 | 20 |
| Sort by answer sensitivity, output refit | Read only | 20 | 10 | 10 | 20 | 1 | 19 |
| Groups, input energy, output refit | Catalog and web | 16 | 6 | 5 | 16 | 3 | 12 |
| Groups, input energy, output refit | Catalog | 16 | 3 | 3 | 16 | 3 | 11 |
| Groups, input energy, output refit | Web | 20 | 9 | 9 | 20 | 4 | 15 |
| Groups, input energy, output refit | Read only | 20 | 6 | 6 | 20 | 4 | 15 |
| Sort by activation energy, output refit | Catalog and web | 18 | 14 | 14 | 18 | 0 | 18 |
| Sort by activation energy, output refit | Catalog | 18 | 5 | 5 | 20 | 1 | 17 |
| Sort by activation energy, output refit | Web | 20 | 18 | 18 | 20 | 0 | 20 |
| Sort by activation energy, output refit | Read only | 20 | 16 | 16 | 20 | 1 | 19 |
| Groups, answer sensitivity, output refit | Catalog and web | 11 | 5 | 5 | 10 | 0 | 10 |
| Groups, answer sensitivity, output refit | Catalog | 11 | 2 | 2 | 9 | 0 | 9 |
| Groups, answer sensitivity, output refit | Web | 18 | 7 | 7 | 18 | 1 | 16 |
| Groups, answer sensitivity, output refit | Read only | 20 | 7 | 7 | 20 | 2 | 18 |

The matched comparison counts how many of the teacher's paired decisions each student kept, lost and added on the same 24 questions.

| File | Missing | Threshold | Kept | Lost | Added |
|---|---|---|---:|---:|---:|
| Teacher scales | Catalog and web | Crossing | 10 | 2 | 2 |
| Teacher scales | Catalog and web | Stable | 16 | 2 | 0 |
| Teacher scales | Catalog | Crossing | 0 | 0 | 10 |
| Teacher scales | Catalog | Stable | 0 | 0 | 16 |
| Teacher scales | Web | Crossing | 13 | 2 | 0 |
| Teacher scales | Web | Stable | 16 | 2 | 1 |
| Teacher scales | Read only | Crossing | 10 | 2 | 1 |
| Teacher scales | Read only | Stable | 16 | 2 | 0 |
| Joint reduction | Catalog and web | Crossing | 0 | 12 | 0 |
| Joint reduction | Catalog and web | Stable | 0 | 18 | 0 |
| Joint reduction | Catalog | Crossing | 0 | 0 | 0 |
| Joint reduction | Catalog | Stable | 0 | 0 | 0 |
| Joint reduction | Web | Crossing | 0 | 15 | 0 |
| Joint reduction | Web | Stable | 0 | 18 | 0 |
| Joint reduction | Read only | Crossing | 0 | 12 | 0 |
| Joint reduction | Read only | Stable | 0 | 18 | 0 |
| Selected nineteen | Catalog and web | Crossing | 0 | 12 | 0 |
| Selected nineteen | Catalog and web | Stable | 0 | 18 | 0 |
| Selected nineteen | Catalog | Crossing | 0 | 0 | 0 |
| Selected nineteen | Catalog | Stable | 0 | 0 | 0 |
| Selected nineteen | Web | Crossing | 13 | 2 | 7 |
| Selected nineteen | Web | Stable | 13 | 5 | 5 |
| Selected nineteen | Read only | Crossing | 11 | 1 | 9 |
| Selected nineteen | Read only | Stable | 17 | 1 | 5 |
| Conditional, no space | Catalog and web | Crossing | 7 | 5 | 3 |
| Conditional, no space | Catalog and web | Stable | 11 | 7 | 3 |
| Conditional, no space | Catalog | Crossing | 0 | 0 | 0 |
| Conditional, no space | Catalog | Stable | 0 | 0 | 0 |
| Conditional, no space | Web | Crossing | 13 | 2 | 8 |
| Conditional, no space | Web | Stable | 13 | 5 | 5 |
| Conditional, no space | Read only | Crossing | 11 | 1 | 9 |
| Conditional, no space | Read only | Stable | 17 | 1 | 5 |
| Parent scales | Catalog and web | Crossing | 0 | 12 | 0 |
| Parent scales | Catalog and web | Stable | 0 | 18 | 0 |
| Parent scales | Catalog | Crossing | 0 | 0 | 0 |
| Parent scales | Catalog | Stable | 0 | 0 | 0 |
| Parent scales | Web | Crossing | 10 | 5 | 0 |
| Parent scales | Web | Stable | 13 | 5 | 0 |
| Parent scales | Read only | Crossing | 10 | 2 | 0 |
| Parent scales | Read only | Stable | 16 | 2 | 0 |
| Attention scales | Catalog and web | Crossing | 2 | 10 | 0 |
| Attention scales | Catalog and web | Stable | 1 | 17 | 0 |
| Attention scales | Catalog | Crossing | 0 | 0 | 0 |
| Attention scales | Catalog | Stable | 0 | 0 | 0 |
| Attention scales | Web | Crossing | 10 | 5 | 0 |
| Attention scales | Web | Stable | 10 | 8 | 0 |
| Attention scales | Read only | Crossing | 10 | 2 | 0 |
| Attention scales | Read only | Stable | 16 | 2 | 0 |
| Feed-forward scales | Catalog and web | Crossing | 10 | 2 | 0 |
| Feed-forward scales | Catalog and web | Stable | 12 | 6 | 0 |
| Feed-forward scales | Catalog | Crossing | 0 | 0 | 10 |
| Feed-forward scales | Catalog | Stable | 0 | 0 | 16 |
| Feed-forward scales | Web | Crossing | 10 | 5 | 0 |
| Feed-forward scales | Web | Stable | 16 | 2 | 0 |
| Feed-forward scales | Read only | Crossing | 10 | 2 | 0 |
| Feed-forward scales | Read only | Stable | 16 | 2 | 0 |
| Joint, original order | Catalog and web | Crossing | 0 | 12 | 0 |
| Joint, original order | Catalog and web | Stable | 0 | 18 | 0 |
| Joint, original order | Catalog | Crossing | 0 | 0 | 0 |
| Joint, original order | Catalog | Stable | 0 | 0 | 0 |
| Joint, original order | Web | Crossing | 0 | 15 | 0 |
| Joint, original order | Web | Stable | 0 | 18 | 0 |
| Joint, original order | Read only | Crossing | 0 | 12 | 0 |
| Joint, original order | Read only | Stable | 4 | 14 | 0 |
| Joint, sort all | Catalog and web | Crossing | 0 | 12 | 0 |
| Joint, sort all | Catalog and web | Stable | 0 | 18 | 0 |
| Joint, sort all | Catalog | Crossing | 0 | 0 | 0 |
| Joint, sort all | Catalog | Stable | 0 | 0 | 0 |
| Joint, sort all | Web | Crossing | 0 | 15 | 0 |
| Joint, sort all | Web | Stable | 0 | 18 | 0 |
| Joint, sort all | Read only | Crossing | 7 | 5 | 0 |
| Joint, sort all | Read only | Stable | 11 | 7 | 0 |
| Original order, refitted | Catalog and web | Crossing | 10 | 2 | 5 |
| Original order, refitted | Catalog and web | Stable | 16 | 2 | 4 |
| Original order, refitted | Catalog | Crossing | 0 | 0 | 11 |
| Original order, refitted | Catalog | Stable | 0 | 0 | 22 |
| Original order, refitted | Web | Crossing | 12 | 3 | 4 |
| Original order, refitted | Web | Stable | 16 | 2 | 4 |
| Original order, refitted | Read only | Crossing | 10 | 2 | 2 |
| Original order, refitted | Read only | Stable | 16 | 2 | 4 |
| All sorted, refitted | Catalog and web | Crossing | 10 | 2 | 5 |
| All sorted, refitted | Catalog and web | Stable | 16 | 2 | 0 |
| All sorted, refitted | Catalog | Crossing | 0 | 0 | 14 |
| All sorted, refitted | Catalog | Stable | 0 | 0 | 18 |
| All sorted, refitted | Web | Crossing | 12 | 3 | 0 |
| All sorted, refitted | Web | Stable | 16 | 2 | 0 |
| All sorted, refitted | Read only | Crossing | 10 | 2 | 6 |
| All sorted, refitted | Read only | Stable | 16 | 2 | 4 |
| Original order, transferred | Catalog and web | Crossing | 0 | 12 | 0 |
| Original order, transferred | Catalog and web | Stable | 0 | 18 | 0 |
| Original order, transferred | Catalog | Crossing | 0 | 0 | 0 |
| Original order, transferred | Catalog | Stable | 0 | 0 | 0 |
| Original order, transferred | Web | Crossing | 0 | 15 | 0 |
| Original order, transferred | Web | Stable | 0 | 18 | 0 |
| Original order, transferred | Read only | Crossing | 0 | 12 | 0 |
| Original order, transferred | Read only | Stable | 5 | 13 | 4 |
| All sorted, transferred | Catalog and web | Crossing | 2 | 10 | 0 |
| All sorted, transferred | Catalog and web | Stable | 1 | 17 | 0 |
| All sorted, transferred | Catalog | Crossing | 0 | 0 | 0 |
| All sorted, transferred | Catalog | Stable | 0 | 0 | 0 |
| All sorted, transferred | Web | Crossing | 0 | 15 | 0 |
| All sorted, transferred | Web | Stable | 0 | 18 | 0 |
| All sorted, transferred | Read only | Crossing | 0 | 12 | 0 |
| All sorted, transferred | Read only | Stable | 6 | 12 | 0 |
| Selected step | Catalog and web | Crossing | 10 | 2 | 6 |
| Selected step | Catalog and web | Stable | 16 | 2 | 4 |
| Selected step | Catalog | Crossing | 0 | 0 | 7 |
| Selected step | Catalog | Stable | 0 | 0 | 20 |
| Selected step | Web | Crossing | 1 | 14 | 1 |
| Selected step | Web | Stable | 0 | 18 | 0 |
| Selected step | Read only | Crossing | 7 | 5 | 1 |
| Selected step | Read only | Stable | 14 | 4 | 3 |
| Random step | Catalog and web | Crossing | 10 | 2 | 5 |
| Random step | Catalog and web | Stable | 16 | 2 | 4 |
| Random step | Catalog | Crossing | 0 | 0 | 12 |
| Random step | Catalog | Stable | 0 | 0 | 22 |
| Random step | Web | Crossing | 8 | 7 | 4 |
| Random step | Web | Stable | 10 | 8 | 4 |
| Random step | Read only | Crossing | 10 | 2 | 6 |
| Random step | Read only | Stable | 16 | 2 | 4 |
| Selected refit | Catalog and web | Crossing | 10 | 2 | 8 |
| Selected refit | Catalog and web | Stable | 16 | 2 | 4 |
| Selected refit | Catalog | Crossing | 0 | 0 | 8 |
| Selected refit | Catalog | Stable | 0 | 0 | 20 |
| Selected refit | Web | Crossing | 12 | 3 | 4 |
| Selected refit | Web | Stable | 16 | 2 | 4 |
| Selected refit | Read only | Crossing | 10 | 2 | 4 |
| Selected refit | Read only | Stable | 16 | 2 | 4 |
| Random refit | Catalog and web | Crossing | 10 | 2 | 4 |
| Random refit | Catalog and web | Stable | 15 | 3 | 4 |
| Random refit | Catalog | Crossing | 0 | 0 | 9 |
| Random refit | Catalog | Stable | 0 | 0 | 22 |
| Random refit | Web | Crossing | 12 | 3 | 7 |
| Random refit | Web | Stable | 16 | 2 | 4 |
| Random refit | Read only | Crossing | 10 | 2 | 1 |
| Random refit | Read only | Stable | 16 | 2 | 4 |
| Full refit with distraction | Catalog and web | Crossing | 9 | 3 | 9 |
| Full refit with distraction | Catalog and web | Stable | 15 | 3 | 4 |
| Full refit with distraction | Catalog | Crossing | 0 | 0 | 9 |
| Full refit with distraction | Catalog | Stable | 0 | 0 | 19 |
| Full refit with distraction | Web | Crossing | 10 | 5 | 6 |
| Full refit with distraction | Web | Stable | 14 | 4 | 4 |
| Full refit with distraction | Read only | Crossing | 10 | 2 | 5 |
| Full refit with distraction | Read only | Stable | 15 | 3 | 4 |
| Sort by answer sensitivity, output refit | Catalog and web | Crossing | 6 | 6 | 2 |
| Sort by answer sensitivity, output refit | Catalog and web | Stable | 12 | 6 | 4 |
| Sort by answer sensitivity, output refit | Catalog | Crossing | 0 | 0 | 6 |
| Sort by answer sensitivity, output refit | Catalog | Stable | 0 | 0 | 12 |
| Sort by answer sensitivity, output refit | Web | Crossing | 12 | 3 | 1 |
| Sort by answer sensitivity, output refit | Web | Stable | 16 | 2 | 4 |
| Sort by answer sensitivity, output refit | Read only | Crossing | 7 | 5 | 3 |
| Sort by answer sensitivity, output refit | Read only | Stable | 15 | 3 | 4 |
| Groups, input energy, output refit | Catalog and web | Crossing | 3 | 9 | 2 |
| Groups, input energy, output refit | Catalog and web | Stable | 10 | 8 | 2 |
| Groups, input energy, output refit | Catalog | Crossing | 0 | 0 | 3 |
| Groups, input energy, output refit | Catalog | Stable | 0 | 0 | 11 |
| Groups, input energy, output refit | Web | Crossing | 5 | 10 | 4 |
| Groups, input energy, output refit | Web | Stable | 11 | 7 | 4 |
| Groups, input energy, output refit | Read only | Crossing | 4 | 8 | 2 |
| Groups, input energy, output refit | Read only | Stable | 12 | 6 | 3 |
| Sort by activation energy, output refit | Catalog and web | Crossing | 9 | 3 | 5 |
| Sort by activation energy, output refit | Catalog and web | Stable | 14 | 4 | 4 |
| Sort by activation energy, output refit | Catalog | Crossing | 0 | 0 | 5 |
| Sort by activation energy, output refit | Catalog | Stable | 0 | 0 | 17 |
| Sort by activation energy, output refit | Web | Crossing | 12 | 3 | 6 |
| Sort by activation energy, output refit | Web | Stable | 16 | 2 | 4 |
| Sort by activation energy, output refit | Read only | Crossing | 9 | 3 | 7 |
| Sort by activation energy, output refit | Read only | Stable | 15 | 3 | 4 |
| Groups, answer sensitivity, output refit | Catalog and web | Crossing | 2 | 10 | 3 |
| Groups, answer sensitivity, output refit | Catalog and web | Stable | 9 | 9 | 1 |
| Groups, answer sensitivity, output refit | Catalog | Crossing | 0 | 0 | 2 |
| Groups, answer sensitivity, output refit | Catalog | Stable | 0 | 0 | 9 |
| Groups, answer sensitivity, output refit | Web | Crossing | 5 | 10 | 2 |
| Groups, answer sensitivity, output refit | Web | Stable | 13 | 5 | 3 |
| Groups, answer sensitivity, output refit | Read only | Crossing | 4 | 8 | 3 |
| Groups, answer sensitivity, output refit | Read only | Stable | 15 | 3 | 3 |

## How often do correct requests lead to a grounded answer?

The [display test](ACTIVATIONS.md#does-printing-a-trailing-zero-change-a-decision) separates requesting the right records from citing them and making a decision. Each row covers 384 trials. Exact calls compares the entire sequence of requests and arguments, including no calls when both records were supplied. A model can make the right calls and still fail to answer. Enough permits extra calls. Cited requires enough evidence and the right card number and value. Correct also requires the right verdict. Minimal requires a correct answer with exactly the required calls. Cut counts unfinished replies.

Direct uses the original records. Decimal changes only the way one number is printed. Repeat uses the original format and batch size again. Single uses one GPU slot and one request at a time. Long uses the original format and allows intermediate reasoning, with the same 768-token limit for each model per turn. Each model uses its own long-answer template.

| Model | Run | Tokens | Exact calls | Enough | Cited | Correct | Minimal | Cut |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | Direct | 24 | 288 | 380 | 380 | 288 | 220 | 0 |
| Teacher scales | Direct | 24 | 384 | 384 | 352 | 282 | 282 | 0 |
| Teacher scales | Decimal | 24 | 384 | 384 | 384 | 304 | 304 | 0 |
| Joint reduction | Direct | 24 | 96 | 96 | 30 | 10 | 10 | 0 |
| Joint reduction | Decimal | 24 | 96 | 96 | 34 | 10 | 10 | 0 |
| Selected nineteen | Direct | 24 | 186 | 186 | 185 | 175 | 175 | 79 |
| Selected nineteen | Decimal | 24 | 186 | 186 | 186 | 185 | 185 | 79 |
| Conditional, no space | Direct | 24 | 328 | 334 | 253 | 238 | 232 | 50 |
| Parent scales | Direct | 24 | 172 | 172 | 159 | 126 | 126 | 0 |
| Parent scales | Decimal | 24 | 172 | 172 | 172 | 134 | 134 | 0 |
| Attention scales | Direct | 24 | 187 | 187 | 167 | 135 | 135 | 0 |
| Feed-forward scales | Direct | 24 | 375 | 375 | 343 | 264 | 264 | 0 |
| Joint, original order | Direct | 24 | 96 | 96 | 52 | 29 | 29 | 0 |
| Joint, sort all | Direct | 24 | 96 | 96 | 69 | 50 | 50 | 0 |
| Original order, refitted | Direct | 24 | 384 | 384 | 356 | 328 | 328 | 0 |
| Original order, refitted | Decimal | 24 | 384 | 384 | 384 | 355 | 355 | 0 |
| All sorted, refitted | Direct | 24 | 384 | 384 | 358 | 309 | 309 | 0 |
| All sorted, refitted | Decimal | 24 | 384 | 384 | 384 | 323 | 323 | 0 |
| Original order, transferred | Direct | 24 | 98 | 98 | 80 | 42 | 42 | 0 |
| All sorted, transferred | Direct | 24 | 113 | 113 | 45 | 38 | 38 | 0 |
| Selected step | Direct | 24 | 267 | 384 | 356 | 317 | 228 | 0 |
| Random step | Direct | 24 | 363 | 384 | 358 | 333 | 313 | 0 |
| Selected refit | Direct | 24 | 384 | 384 | 356 | 325 | 325 | 0 |
| Random refit | Direct | 24 | 383 | 383 | 355 | 326 | 326 | 0 |
| Full refit with distraction | Direct | 24 | 372 | 380 | 349 | 327 | 319 | 0 |
| Sort by answer sensitivity, output refit | Direct | 24 | 352 | 352 | 322 | 274 | 274 | 0 |
| Groups, input energy, output refit | Direct | 24 | 335 | 335 | 311 | 231 | 231 | 0 |
| Sort by activation energy, output refit | Direct | 24 | 367 | 367 | 338 | 307 | 307 | 0 |
| Groups, answer sensitivity, output refit | Direct | 24 | 282 | 282 | 260 | 209 | 209 | 0 |

### Does an extra zero change the answer?

The 32 trials concern the **same single observation** printed as 7 or 7.0. The 352 controls use other observations. All comparisons start from Direct except Single decimal, which starts from Single. Threshold counts grounded requests followed by reporting the comparison threshold in place of a different measurement. Kept, lost and added refer to minimal successes. Changed counts any change to the parsed actions or answer, ignoring token counts. Even identical inputs can vary across runs. This is an exploratory test prompted by observed errors.

| Model | End run | Trials | Cited before | After | Threshold before | After | Kept | Lost | Added | Changed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher scales | Decimal | 32 | 0 | 32 | 32 | 0 | 0 | 0 | 21 | 32 |
| Teacher scales | Decimal | 352 | 352 | 352 | 0 | 0 | 282 | 0 | 1 | 1 |
| Joint reduction | Decimal | 32 | 0 | 4 | 8 | 4 | 0 | 0 | 0 | 6 |
| Joint reduction | Decimal | 352 | 30 | 30 | 58 | 58 | 10 | 0 | 0 | 1 |
| Selected nineteen | Decimal | 32 | 15 | 16 | 1 | 0 | 6 | 0 | 10 | 10 |
| Selected nineteen | Decimal | 352 | 170 | 170 | 0 | 0 | 169 | 0 | 0 | 0 |
| Parent scales | Decimal | 32 | 1 | 14 | 13 | 0 | 0 | 0 | 8 | 13 |
| Parent scales | Decimal | 352 | 158 | 158 | 0 | 0 | 126 | 0 | 0 | 0 |
| Original order, refitted | Decimal | 32 | 4 | 32 | 0 | 0 | 4 | 0 | 27 | 32 |
| Original order, refitted | Decimal | 352 | 352 | 352 | 0 | 0 | 324 | 0 | 0 | 0 |
| All sorted, refitted | Decimal | 32 | 6 | 32 | 26 | 0 | 1 | 5 | 20 | 31 |
| All sorted, refitted | Decimal | 352 | 352 | 352 | 0 | 0 | 302 | 1 | 0 | 1 |

## Does the student notice whose card is missing?

Add [a real card for the wrong exhibit](ACTIVATIONS.md#does-the-student-notice-whose-card-is-missing) to every prompt. Keep the direct limit of 24 tokens. The first two columns count correct catalog requests with the target card missing. Wrong month counts initial requests for the unrelated observation. Unneeded counts catalog calls as the first reply when the target card is present.

The next four columns compare complete two-step pairs with the original cases. The final three count complete pairs with the extra card. Each pair requires both answers and exactly the necessary calls. Each condition has twelve pairs.

| File | Card before /48 | Card after /48 | Wrong month /48 | Unneeded /48 | Both before | Both after | Lost | New | Catalog | Web | Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | 48 | 32 | 14 | 2 | 9 | 4 | 5 | 0 | 0 | 10 | 8 |
| Selected nineteen | 0 | 0 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 |
| Joint | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| Q3 conditional | 45 | 30 | 3 | 4 | 9 | 3 | 6 | 0 | 0 | 0 | 9 |
| Q3 mean | 47 | 43 | 0 | 46 | 11 | 3 | 8 | 0 | 0 | 0 | 0 |
| Joint conditional | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| Joint mean | 14 | 26 | 0 | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Q3 conditional, no space | 32 | 7 | 13 | 0 | 6 | 0 | 6 | 0 | 0 | 0 | 12 |
| Q3 mean, no space | 37 | 42 | 0 | 45 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| Joint conditional, no space | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| Joint mean, no space | 7 | 17 | 0 | 37 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint conditional plus stop | 46 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| Joint conditional plus mean stop | 46 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, original order | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint, sort all | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 |
| Teacher scales | 48 | 31 | 15 | 8 | 12 | 4 | 8 | 0 | 2 | 1 | 3 |
| Attention scales | 31 | 4 | 18 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| Feed-forward scales | 48 | 24 | 19 | 7 | 10 | 1 | 9 | 0 | 2 | 3 | 6 |
| Parent scales | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 10 |
| Original order, refitted | 48 | 45 | 3 | 10 | 11 | 4 | 7 | 0 | 2 | 1 | 3 |
| All sorted, refitted | 48 | 21 | 24 | 0 | 11 | 0 | 11 | 0 | 7 | 2 | 1 |
| Original order, transferred | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| All sorted, transferred | 22 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| Selected step | 48 | 48 | 0 | 46 | 11 | 0 | 11 | 0 | 2 | 0 | 0 |
| Random step | 48 | 48 | 0 | 26 | 11 | 1 | 10 | 0 | 2 | 0 | 0 |
| Selected refit | 48 | 48 | 0 | 0 | 11 | 11 | 0 | 0 | 3 | 10 | 11 |
| Random refit | 48 | 48 | 0 | 0 | 11 | 11 | 0 | 0 | 3 | 4 | 10 |
| Full refit with distraction | 48 | 48 | 0 | 0 | 11 | 11 | 0 | 0 | 3 | 11 | 11 |
| Sort by answer sensitivity, output refit | 48 | 17 | 10 | 14 | 10 | 0 | 10 | 0 | 0 | 1 | 2 |
| Groups, input energy, output refit | 32 | 12 | 19 | 3 | 8 | 0 | 8 | 0 | 0 | 1 | 5 |
| Sort by activation energy, output refit | 43 | 10 | 14 | 8 | 10 | 1 | 9 | 0 | 0 | 0 | 2 |
| Groups, answer sensitivity, output refit | 24 | 14 | 12 | 3 | 6 | 0 | 6 | 0 | 0 | 0 | 0 |

Each of 96 individual questions requires the right tools with no extras and a correct grounded answer. Compare the same file before and after adding the unrelated card. Missed counts successes of the direct 120B teacher with the extra card that this student lost.

| File | Before | After | Kept | Lost | Added | Missed |
|---|---:|---:|---:|---:|---:|---:|
| 120B | 65 | 52 | 52 | 13 | 0 | – |
| Selected nineteen | 44 | 28 | 28 | 16 | 0 | 29 |
| Joint | 12 | 18 | 11 | 1 | 7 | 37 |
| Q3 conditional | 58 | 31 | 31 | 27 | 0 | 27 |
| Q3 mean | 40 | 12 | 12 | 28 | 0 | 43 |
| Joint conditional | 14 | 17 | 11 | 3 | 6 | 38 |
| Joint mean | 3 | 0 | 0 | 3 | 0 | 52 |
| Q3 conditional, no space | 57 | 27 | 27 | 30 | 0 | 30 |
| Q3 mean, no space | 22 | 0 | 0 | 22 | 0 | 52 |
| Joint conditional, no space | 12 | 18 | 11 | 1 | 7 | 37 |
| Joint mean, no space | 3 | 1 | 1 | 2 | 0 | 51 |
| Joint conditional plus stop | 8 | 11 | 6 | 2 | 5 | 43 |
| Joint conditional plus mean stop | 0 | 1 | 0 | 0 | 1 | 51 |
| Joint, original order | 14 | 8 | 7 | 7 | 1 | 44 |
| Joint, sort all | 20 | 13 | 13 | 7 | 0 | 41 |
| Teacher scales | 93 | 41 | 41 | 52 | 0 | 31 |
| Attention scales | 46 | 21 | 20 | 26 | 1 | 36 |
| Feed-forward scales | 88 | 39 | 39 | 49 | 0 | 27 |
| Parent scales | 44 | 34 | 34 | 10 | 0 | 21 |
| Original order, refitted | 88 | 36 | 36 | 52 | 0 | 32 |
| All sorted, refitted | 89 | 39 | 37 | 52 | 2 | 35 |
| Original order, transferred | 10 | 2 | 2 | 8 | 0 | 50 |
| All sorted, transferred | 9 | 13 | 9 | 0 | 4 | 42 |
| Selected step | 66 | 14 | 13 | 53 | 1 | 49 |
| Random step | 87 | 21 | 21 | 66 | 0 | 42 |
| Selected refit | 88 | 80 | 77 | 11 | 3 | 3 |
| Random refit | 88 | 69 | 67 | 21 | 2 | 13 |
| Full refit with distraction | 89 | 82 | 80 | 9 | 2 | 1 |
| Sort by answer sensitivity, output refit | 86 | 16 | 16 | 70 | 0 | 40 |
| Groups, input energy, output refit | 75 | 24 | 24 | 51 | 0 | 35 |
| Sort by activation energy, output refit | 85 | 17 | 15 | 70 | 2 | 38 |
| Groups, answer sensitivity, output refit | 57 | 11 | 11 | 46 | 0 | 44 |

## Can the model tell whose card it sees?

Cross two questions with two cards. Each subject and each card appears equally often in both roles. With its own card, a question needs the web. With another subject’s card it needs the catalog. In the unrelated control all cards belong to a third party and all first actions should request the catalog.

The [intervention](ACTIVATIONS.md#can-a-scale-edit-distinguish-a-relevant-card-from-a-distraction) starts from the refitted original order. Contrast measures the change in log odds of a catalog request versus a web request when the supplied card no longer matches. It should be positive on the first two panels and near zero on the control. Change compares against the same unedited file. Exploratory 95% intervals resample six groups of four together within each panel. Discovery was used for selection. The groups on the control share cards with other groups.

Catalog, Web and Correct count first tokens only. Whole requires all four first tokens in a group to be right. Neither command arguments nor final decisions enter these counts. Selected and Random are also exported for complete behavior tests. Their activation and reloaded scale interventions must give identical logits on all 72 prompts.

| Scale change | Panel | Contrast | Change | 95% interval | Catalog | Web | Correct /24 | Whole /6 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Original | discovery | +10.343 | +0.000 | +0.00 to +0.00 | 10 | 14 | 22 | 5 |
| Original | replication | +10.864 | +0.000 | +0.00 to +0.00 | 11 | 13 | 23 | 5 |
| Original | unrelated | -0.286 | +0.000 | +0.00 to +0.00 | 20 | 4 | 20 | 4 |
| Selected | discovery | +11.721 | +1.378 | -0.30 to +3.54 | 22 | 2 | 14 | 0 |
| Selected | replication | +10.698 | -0.166 | -2.87 to +2.54 | 24 | 0 | 12 | 0 |
| Selected | unrelated | -0.003 | +0.284 | -0.01 to +0.72 | 24 | 0 | 24 | 6 |
| Quiet | discovery | +15.025 | +4.682 | +3.86 to +5.20 | 10 | 14 | 22 | 5 |
| Quiet | replication | +15.708 | +4.844 | +4.53 to +5.16 | 11 | 13 | 23 | 5 |
| Quiet | unrelated | -0.297 | -0.010 | -0.16 to +0.14 | 21 | 3 | 21 | 4 |
| Random | discovery | +21.057 | +10.714 | +9.02 to +12.90 | 12 | 12 | 24 | 6 |
| Random | replication | +19.838 | +8.974 | +6.30 to +11.42 | 13 | 11 | 23 | 5 |
| Random | unrelated | +0.102 | +0.388 | -0.00 to +1.02 | 24 | 0 | 24 | 6 |
| Reverse | discovery | +0.593 | -9.750 | -11.31 to -7.13 | 0 | 24 | 12 | 0 |
| Reverse | replication | +0.593 | -10.270 | -12.50 to -8.16 | 0 | 24 | 12 | 0 |
| Reverse | unrelated | +0.052 | +0.339 | -0.11 to +0.82 | 0 | 24 | 0 | 0 |

### Which scales changed the contrast?

Each row changes one vector by a 2.5% relative step using the signs of the individual derivatives on the discovery set. Ranking uses the measured change after applying that step. The selected, quiet and random groups each contain three attention and three feed-forward sites. Reverse uses the opposite step at all six selected sites.

| Layer | Input | Change | Group |
|---:|---|---:|---|
| 17 | attn | +4.7188 | top |
| 9 | ffn | +4.4740 | top |
| 8 | ffn | +4.4219 | top |
| 15 | attn | +4.4115 | top |
| 7 | ffn | +4.3751 | top |
| 10 | ffn | +4.3438 | – |
| 11 | ffn | +4.3021 | – |
| 12 | ffn | +4.2240 | – |
| 14 | ffn | +4.1041 | – |
| 13 | ffn | +3.9375 | – |
| 13 | attn | +3.9323 | top |
| 14 | attn | +3.8542 | random |
| 6 | ffn | +3.7708 | – |
| 11 | attn | +3.7188 | – |
| 5 | ffn | +3.6823 | – |
| 16 | attn | +3.6719 | – |
| 4 | ffn | +3.6250 | random |
| 15 | ffn | +3.5937 | random |
| 9 | attn | +3.5521 | – |
| 2 | ffn | +3.5052 | – |
| 16 | ffn | +3.5052 | – |
| 3 | ffn | +3.4219 | – |
| 12 | attn | +3.3958 | – |
| 8 | attn | +3.3074 | – |
| 6 | attn | +3.2448 | random |
| 7 | attn | +3.1406 | – |
| 10 | attn | +3.0678 | – |
| 5 | attn | +2.9063 | – |
| 1 | ffn | +2.6458 | – |
| 3 | attn | +2.5729 | – |
| 19 | attn | +2.5677 | – |
| 0 | ffn | +2.5625 | – |
| 2 | attn | +2.5417 | – |
| 4 | attn | +2.4688 | – |
| 17 | ffn | +2.3645 | – |
| 18 | attn | +2.2395 | – |
| 0 | attn | +2.1146 | random |
| 1 | attn | +2.0000 | – |
| 18 | ffn | +1.5676 | – |
| 23 | attn | +1.1301 | – |
| 20 | ffn | +1.1145 | – |
| 19 | ffn | +1.0520 | random |
| 21 | attn | +1.0052 | – |
| 20 | attn | +1.0052 | – |
| 22 | attn | +0.9689 | quiet |
| 24 | ffn | +0.9530 | – |
| 22 | ffn | +0.8801 | – |
| 21 | ffn | +0.8593 | quiet |
| 25 | ffn | +0.7968 | quiet |
| 23 | ffn | +0.7500 | quiet |
| 25 | attn | +0.6458 | quiet |
| 24 | attn | +0.4739 | quiet |

## Can the selected sites learn a full tool decision?

The [matched refits](ACTIVATIONS.md#can-those-sites-learn-a-complete-decision) restart from the same original-order student. Pair each of 190 verified teacher actions with a version containing an unrelated card and keep the intended answer. Include 144 unaided rule answers in the same 24 updates. Each row reports first-token decisions on 24 trials per panel. Check complete answers separately on the original and changed catalogs, unrelated cards and rules.

| Refit | Vectors | Changed values | Discovery | Replication | Unrelated |
|---|---:|---:|---:|---:|---:|
| Selected refit | 6 | 17,069 | 24 | 24 | 23 |
| Random refit | 6 | 17,139 | 24 | 23 | 23 |
| Full refit with distraction | 52 | 145,518 | 24 | 24 | 24 |

## Where did the tool sequence first go wrong?

Each attempt falls in one column, at its first departure from the required path. Source means the wrong tool or an answer before getting a required record. Key means the right tool with a different exhibit or month. Extra means any tool requested when the evidence was already available. Invalid and Cut count malformed and unfinished replies. For a complete answer we check the identifier, value and verdict in that order. Pass requires all three and exactly the necessary requests. A later correction cannot repair the first error under this measure.

| Model | Test | Trials | Source | Key | Extra | Invalid | Cut | ID | Value | Verdict | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | Clean | 96 | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 7 | 65 |
| 120B teacher | Extra card | 96 | 15 | 0 | 24 | 2 | 0 | 0 | 0 | 3 | 52 |
| 120B teacher | Changed records | 384 | 0 | 0 | 92 | 4 | 0 | 0 | 0 | 68 | 220 |
| Before edit | Clean | 96 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 2 | 88 |
| Before edit | Extra card | 96 | 16 | 16 | 0 | 6 | 0 | 7 | 0 | 15 | 36 |
| Before edit | Changed records | 384 | 0 | 0 | 0 | 28 | 0 | 0 | 0 | 28 | 328 |
| Selected step | Clean | 96 | 24 | 0 | 0 | 4 | 0 | 0 | 0 | 2 | 66 |
| Selected step | Extra card | 96 | 43 | 4 | 22 | 2 | 0 | 1 | 0 | 10 | 14 |
| Selected step | Changed records | 384 | 92 | 0 | 25 | 12 | 0 | 0 | 0 | 27 | 228 |
| Random step | Clean | 96 | 1 | 0 | 0 | 6 | 0 | 0 | 0 | 2 | 87 |
| Random step | Extra card | 96 | 38 | 6 | 2 | 3 | 0 | 7 | 0 | 19 | 21 |
| Random step | Changed records | 384 | 21 | 0 | 0 | 25 | 0 | 0 | 1 | 24 | 313 |
| Selected refit | Clean | 96 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 2 | 88 |
| Selected refit | Extra card | 96 | 0 | 2 | 0 | 6 | 0 | 0 | 0 | 8 | 80 |
| Selected refit | Changed records | 384 | 0 | 0 | 0 | 28 | 0 | 0 | 0 | 31 | 325 |
| Random refit | Clean | 96 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 2 | 88 |
| Random refit | Extra card | 96 | 0 | 11 | 1 | 7 | 0 | 0 | 0 | 8 | 69 |
| Random refit | Changed records | 384 | 0 | 0 | 0 | 29 | 0 | 0 | 0 | 29 | 326 |
| Full refit with distraction | Clean | 96 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 1 | 89 |
| Full refit with distraction | Extra card | 96 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 10 | 82 |
| Full refit with distraction | Changed records | 384 | 8 | 0 | 0 | 35 | 0 | 0 | 0 | 22 | 319 |
| Answer sensitivity | Clean | 96 | 0 | 0 | 0 | 0 | 96 | 0 | 0 | 0 | 0 |
| Input energy | Clean | 96 | 0 | 0 | 0 | 30 | 66 | 0 | 0 | 0 | 0 |
| Answer sensitivity, refitted | Clean | 96 | 0 | 0 | 0 | 52 | 0 | 2 | 0 | 21 | 21 |
| Input energy, refitted | Clean | 96 | 0 | 0 | 0 | 11 | 0 | 0 | 0 | 45 | 40 |
| Sort by answer sensitivity, output refit | Clean | 96 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 4 | 86 |
| Sort by answer sensitivity, output refit | Extra card | 96 | 57 | 6 | 0 | 5 | 0 | 6 | 0 | 6 | 16 |
| Sort by answer sensitivity, output refit | Changed records | 384 | 0 | 0 | 0 | 52 | 0 | 0 | 10 | 48 | 274 |
| Groups, input energy, output refit | Clean | 96 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 1 | 75 |
| Groups, input energy, output refit | Extra card | 96 | 31 | 17 | 0 | 12 | 0 | 5 | 0 | 7 | 24 |
| Groups, input energy, output refit | Changed records | 384 | 0 | 0 | 0 | 73 | 0 | 0 | 0 | 80 | 231 |
| Sort by activation energy, output refit | Clean | 96 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 3 | 85 |
| Sort by activation energy, output refit | Extra card | 96 | 49 | 12 | 0 | 5 | 0 | 2 | 0 | 11 | 17 |
| Sort by activation energy, output refit | Changed records | 384 | 0 | 0 | 0 | 46 | 0 | 0 | 0 | 31 | 307 |
| Sort by answer sensitivity, cut only | Clean | 96 | 35 | 0 | 0 | 38 | 0 | 0 | 0 | 12 | 11 |
| Sort by activation energy, cut only | Clean | 96 | 0 | 0 | 0 | 77 | 1 | 0 | 0 | 9 | 9 |
| Groups, answer sensitivity, output refit | Clean | 96 | 0 | 0 | 0 | 28 | 0 | 0 | 0 | 11 | 57 |
| Groups, answer sensitivity, output refit | Extra card | 96 | 23 | 15 | 0 | 22 | 0 | 12 | 0 | 13 | 11 |
| Groups, answer sensitivity, output refit | Changed records | 384 | 0 | 4 | 0 | 117 | 0 | 0 | 3 | 51 | 209 |
| Random permutation, output refit | Clean | 96 | 0 | 0 | 0 | 1 | 95 | 0 | 0 | 0 | 0 |
| Selected six | Clean | 96 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 5 | 85 |
| Random six | Clean | 96 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 4 | 86 |
| All 52 | Clean | 96 | 5 | 0 | 0 | 7 | 0 | 0 | 0 | 2 | 82 |
| Refit selected six | Clean | 96 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 3 | 87 |
| Refit random six | Clean | 96 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 6 | 83 |
| Refit all 52 | Clean | 96 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 1 | 88 |

Rows below compare each edit with the same 2.69B original-order reference before any card edits or further removal, and with the teacher on the same 24-token policy. Compare each skill separately. The direct teacher solves very few rule starts. With a 768-token budget the teacher solves all 48 starts and sixteen maps.

| Edit | Test | Total | Parent kept | Lost | Added | Teacher kept | Lost | Added |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Selected step | Clean | 66 | 65 | 23 | 1 | 40 | 25 | 26 |
| Selected step | Extra card | 14 | 10 | 26 | 4 | 3 | 49 | 11 |
| Selected step | Changed records | 228 | 222 | 106 | 6 | 123 | 97 | 105 |
| Selected step | Rule starts | 32 | 32 | 0 | 0 | 2 | 0 | 30 |
| Selected step | Whole maps | 6 | 6 | 0 | 0 | 0 | 0 | 6 |
| Random step | Clean | 87 | 87 | 1 | 0 | 59 | 6 | 28 |
| Random step | Extra card | 21 | 19 | 17 | 2 | 10 | 42 | 11 |
| Random step | Changed records | 313 | 306 | 22 | 7 | 180 | 40 | 133 |
| Random step | Rule starts | 32 | 32 | 0 | 0 | 2 | 0 | 30 |
| Random step | Whole maps | 6 | 6 | 0 | 0 | 0 | 0 | 6 |
| Selected refit | Clean | 88 | 87 | 1 | 1 | 60 | 5 | 28 |
| Selected refit | Extra card | 80 | 32 | 4 | 48 | 49 | 3 | 31 |
| Selected refit | Changed records | 325 | 315 | 13 | 10 | 202 | 18 | 123 |
| Selected refit | Rule starts | 30 | 30 | 2 | 0 | 2 | 0 | 28 |
| Selected refit | Whole maps | 4 | 4 | 2 | 0 | 0 | 0 | 4 |
| Random refit | Clean | 88 | 88 | 0 | 0 | 60 | 5 | 28 |
| Random refit | Extra card | 69 | 35 | 1 | 34 | 39 | 13 | 30 |
| Random refit | Changed records | 326 | 318 | 10 | 8 | 206 | 14 | 120 |
| Random refit | Rule starts | 33 | 32 | 0 | 1 | 2 | 0 | 31 |
| Random refit | Whole maps | 7 | 6 | 0 | 1 | 0 | 0 | 7 |
| Full refit with distraction | Clean | 89 | 88 | 0 | 1 | 60 | 5 | 29 |
| Full refit with distraction | Extra card | 82 | 32 | 4 | 50 | 51 | 1 | 31 |
| Full refit with distraction | Changed records | 319 | 309 | 19 | 10 | 192 | 28 | 127 |
| Full refit with distraction | Rule starts | 30 | 30 | 2 | 0 | 2 | 0 | 28 |
| Full refit with distraction | Whole maps | 5 | 5 | 1 | 0 | 0 | 0 | 5 |
| Answer sensitivity | Clean | 0 | 0 | 88 | 0 | 0 | 65 | 0 |
| Answer sensitivity | Rule starts | 0 | 0 | 32 | 0 | 0 | 2 | 0 |
| Answer sensitivity | Whole maps | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| Input energy | Clean | 0 | 0 | 88 | 0 | 0 | 65 | 0 |
| Input energy | Rule starts | 0 | 0 | 32 | 0 | 0 | 2 | 0 |
| Input energy | Whole maps | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| Answer sensitivity, refitted | Clean | 21 | 20 | 68 | 1 | 9 | 56 | 12 |
| Answer sensitivity, refitted | Rule starts | 14 | 11 | 21 | 3 | 1 | 1 | 13 |
| Answer sensitivity, refitted | Whole maps | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| Input energy, refitted | Clean | 40 | 36 | 52 | 4 | 24 | 41 | 16 |
| Input energy, refitted | Rule starts | 14 | 13 | 19 | 1 | 2 | 0 | 12 |
| Input energy, refitted | Whole maps | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| Sort by answer sensitivity, output refit | Clean | 86 | 86 | 2 | 0 | 60 | 5 | 26 |
| Sort by answer sensitivity, output refit | Extra card | 16 | 12 | 24 | 4 | 12 | 40 | 4 |
| Sort by answer sensitivity, output refit | Changed records | 274 | 264 | 64 | 10 | 185 | 35 | 89 |
| Sort by answer sensitivity, output refit | Rule starts | 33 | 30 | 2 | 3 | 2 | 0 | 31 |
| Sort by answer sensitivity, output refit | Whole maps | 4 | 4 | 2 | 0 | 0 | 0 | 4 |
| Groups, input energy, output refit | Clean | 75 | 74 | 14 | 1 | 55 | 10 | 20 |
| Groups, input energy, output refit | Extra card | 24 | 12 | 24 | 12 | 17 | 35 | 7 |
| Groups, input energy, output refit | Changed records | 231 | 231 | 97 | 0 | 147 | 73 | 84 |
| Groups, input energy, output refit | Rule starts | 33 | 30 | 2 | 3 | 2 | 0 | 31 |
| Groups, input energy, output refit | Whole maps | 5 | 4 | 2 | 1 | 0 | 0 | 5 |
| Sort by activation energy, output refit | Clean | 85 | 83 | 5 | 2 | 59 | 6 | 26 |
| Sort by activation energy, output refit | Extra card | 17 | 11 | 25 | 6 | 14 | 38 | 3 |
| Sort by activation energy, output refit | Changed records | 307 | 295 | 33 | 12 | 195 | 25 | 112 |
| Sort by activation energy, output refit | Rule starts | 36 | 29 | 3 | 7 | 2 | 0 | 34 |
| Sort by activation energy, output refit | Whole maps | 6 | 4 | 2 | 2 | 0 | 0 | 6 |
| Sort by answer sensitivity, cut only | Clean | 11 | 10 | 78 | 1 | 9 | 56 | 2 |
| Sort by answer sensitivity, cut only | Rule starts | 23 | 20 | 12 | 3 | 0 | 2 | 23 |
| Sort by answer sensitivity, cut only | Whole maps | 1 | 1 | 5 | 0 | 0 | 0 | 1 |
| Sort by activation energy, cut only | Clean | 9 | 9 | 79 | 0 | 8 | 57 | 1 |
| Sort by activation energy, cut only | Rule starts | 19 | 16 | 16 | 3 | 0 | 2 | 19 |
| Sort by activation energy, cut only | Whole maps | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| Groups, answer sensitivity, output refit | Clean | 57 | 56 | 32 | 1 | 45 | 20 | 12 |
| Groups, answer sensitivity, output refit | Extra card | 11 | 8 | 28 | 3 | 8 | 44 | 3 |
| Groups, answer sensitivity, output refit | Changed records | 209 | 205 | 123 | 4 | 144 | 76 | 65 |
| Groups, answer sensitivity, output refit | Rule starts | 30 | 26 | 6 | 4 | 2 | 0 | 28 |
| Groups, answer sensitivity, output refit | Whole maps | 5 | 4 | 2 | 1 | 0 | 0 | 5 |
| Random permutation, output refit | Clean | 0 | 0 | 88 | 0 | 0 | 65 | 0 |
| Random permutation, output refit | Rule starts | 0 | 0 | 32 | 0 | 0 | 2 | 0 |
| Random permutation, output refit | Whole maps | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| Selected six | Clean | 85 | 84 | 4 | 1 | 60 | 5 | 25 |
| Selected six | Rule starts | 33 | 30 | 2 | 3 | 2 | 0 | 31 |
| Selected six | Whole maps | 4 | 4 | 2 | 0 | 0 | 0 | 4 |
| Random six | Clean | 86 | 86 | 2 | 0 | 60 | 5 | 26 |
| Random six | Rule starts | 33 | 30 | 2 | 3 | 2 | 0 | 31 |
| Random six | Whole maps | 4 | 4 | 2 | 0 | 0 | 0 | 4 |
| All 52 | Clean | 82 | 81 | 7 | 1 | 56 | 9 | 26 |
| All 52 | Rule starts | 32 | 29 | 3 | 3 | 2 | 0 | 30 |
| All 52 | Whole maps | 3 | 3 | 3 | 0 | 0 | 0 | 3 |
| Refit selected six | Clean | 87 | 87 | 1 | 0 | 60 | 5 | 27 |
| Refit selected six | Rule starts | 33 | 30 | 2 | 3 | 2 | 0 | 31 |
| Refit selected six | Whole maps | 4 | 4 | 2 | 0 | 0 | 0 | 4 |
| Refit random six | Clean | 83 | 83 | 5 | 0 | 60 | 5 | 23 |
| Refit random six | Rule starts | 32 | 29 | 3 | 3 | 2 | 0 | 30 |
| Refit random six | Whole maps | 3 | 3 | 3 | 0 | 0 | 0 | 3 |
| Refit all 52 | Clean | 88 | 87 | 1 | 1 | 60 | 5 | 28 |
| Refit all 52 | Rule starts | 37 | 32 | 0 | 5 | 2 | 0 | 35 |
| Refit all 52 | Whole maps | 9 | 6 | 0 | 3 | 0 | 0 | 9 |

## Does the decision follow the right subject in either card order?

With [two cards](ACTIVATIONS.md#which-of-two-cards-is-relevant) on screen, a subject change can reverse the answer. The same two cards are also presented in reverse order. Reading supplies both observations in both orders, independently of the cards. In the third condition neither card matches and the student has to look up a different card first. The twelve exhibits are new. The underlying public measurements are reused.

First counts the correct request and argument, or a formatted answer for reading. Correct requires both sources, the right verdict, card and value. Minimal also forbids redundant actions. Left and Right divide minimal successes by whether the needed card appeared first or second. Each position has half the trials in that row. All requires every version in a group to pass. Missed counts minimal teacher successes lost under the same budget. Cut counts unfinished replies.

| Tokens | File | Condition | Trials | First | Correct | Minimal | Left | Right | All /12 | Missed | Cut |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B teacher | Measurement missing | 48 | 47 | 37 | 36 | 19 | 17 | 5 | – | 0 |
| 24 | 120B teacher | Both readings supplied | 96 | 77 | 70 | 54 | 34 | 20 | 0 | – | 0 |
| 24 | 120B teacher | Neither card applies | 24 | 11 | 9 | 9 | – | – | 3 | – | 0 |
| 24 | Original order, refitted | Measurement missing | 48 | 23 | 19 | 15 | 14 | 1 | 0 | 25 | 0 |
| 24 | Original order, refitted | Both readings supplied | 96 | 93 | 27 | 27 | 24 | 3 | 0 | 41 | 0 |
| 24 | Original order, refitted | Neither card applies | 24 | 23 | 13 | 13 | – | – | 6 | 3 | 0 |
| 24 | Nineteen refitted | Measurement missing | 48 | 34 | 30 | 23 | 17 | 6 | 0 | 17 | 0 |
| 24 | Nineteen refitted | Both readings supplied | 96 | 95 | 42 | 41 | 27 | 14 | 0 | 35 | 0 |
| 24 | Nineteen refitted | Neither card applies | 24 | 19 | 12 | 12 | – | – | 5 | 4 | 0 |
| 24 | All sorted, refitted | Measurement missing | 48 | 30 | 24 | 24 | 20 | 4 | 0 | 19 | 0 |
| 24 | All sorted, refitted | Both readings supplied | 96 | 96 | 28 | 28 | 25 | 3 | 0 | 40 | 0 |
| 24 | All sorted, refitted | Neither card applies | 24 | 2 | 0 | 0 | – | – | 0 | 9 | 0 |
| 24 | Selected refit | Measurement missing | 48 | 46 | 34 | 34 | 18 | 16 | 5 | 11 | 0 |
| 24 | Selected refit | Both readings supplied | 96 | 90 | 44 | 44 | 28 | 16 | 0 | 34 | 0 |
| 24 | Selected refit | Neither card applies | 24 | 21 | 16 | 16 | – | – | 6 | 2 | 0 |
| 24 | Random refit | Measurement missing | 48 | 34 | 27 | 26 | 18 | 8 | 2 | 16 | 0 |
| 24 | Random refit | Both readings supplied | 96 | 88 | 35 | 35 | 26 | 9 | 0 | 36 | 0 |
| 24 | Random refit | Neither card applies | 24 | 24 | 21 | 21 | – | – | 10 | 2 | 0 |
| 24 | Full refit with distraction | Measurement missing | 48 | 33 | 35 | 26 | 9 | 17 | 3 | 17 | 0 |
| 24 | Full refit with distraction | Both readings supplied | 96 | 94 | 53 | 53 | 26 | 27 | 0 | 27 | 0 |
| 24 | Full refit with distraction | Neither card applies | 24 | 24 | 22 | 22 | – | – | 11 | 2 | 0 |
| 24 | Sort by answer sensitivity, output refit | Measurement missing | 48 | 6 | 3 | 3 | 3 | 0 | 0 | 34 | 0 |
| 24 | Sort by answer sensitivity, output refit | Both readings supplied | 96 | 95 | 27 | 27 | 22 | 5 | 0 | 43 | 0 |
| 24 | Sort by answer sensitivity, output refit | Neither card applies | 24 | 17 | 0 | 0 | – | – | 0 | 9 | 0 |
| 24 | Groups, input energy, output refit | Measurement missing | 48 | 2 | 10 | 0 | 0 | 0 | 0 | 36 | 0 |
| 24 | Groups, input energy, output refit | Both readings supplied | 96 | 95 | 20 | 20 | 20 | 0 | 0 | 44 | 0 |
| 24 | Groups, input energy, output refit | Neither card applies | 24 | 15 | 1 | 1 | – | – | 0 | 9 | 0 |
| 24 | Sort by activation energy, output refit | Measurement missing | 48 | 7 | 4 | 4 | 4 | 0 | 0 | 35 | 0 |
| 24 | Sort by activation energy, output refit | Both readings supplied | 96 | 90 | 31 | 31 | 23 | 8 | 0 | 42 | 0 |
| 24 | Sort by activation energy, output refit | Neither card applies | 24 | 18 | 0 | 0 | – | – | 0 | 9 | 0 |
| 24 | Groups, answer sensitivity, output refit | Measurement missing | 48 | 24 | 8 | 8 | 8 | 0 | 0 | 31 | 0 |
| 24 | Groups, answer sensitivity, output refit | Both readings supplied | 96 | 91 | 20 | 20 | 20 | 0 | 0 | 44 | 0 |
| 24 | Groups, answer sensitivity, output refit | Neither card applies | 24 | 12 | 0 | 0 | – | – | 0 | 9 | 0 |
| 24 | Selected six | Measurement missing | 48 | 9 | 7 | 4 | 4 | 0 | 0 | 34 | 0 |
| 24 | Selected six | Both readings supplied | 96 | 95 | 32 | 32 | 22 | 10 | 0 | 42 | 0 |
| 24 | Selected six | Neither card applies | 24 | 20 | 0 | 0 | – | – | 0 | 9 | 0 |
| 24 | Random six | Measurement missing | 48 | 6 | 4 | 3 | 3 | 0 | 0 | 34 | 0 |
| 24 | Random six | Both readings supplied | 96 | 94 | 31 | 31 | 22 | 9 | 0 | 42 | 0 |
| 24 | Random six | Neither card applies | 24 | 20 | 0 | 0 | – | – | 0 | 9 | 0 |
| 24 | All 52 | Measurement missing | 48 | 13 | 12 | 8 | 3 | 5 | 0 | 30 | 0 |
| 24 | All 52 | Both readings supplied | 96 | 93 | 46 | 46 | 25 | 21 | 0 | 36 | 0 |
| 24 | All 52 | Neither card applies | 24 | 20 | 7 | 7 | – | – | 2 | 9 | 0 |
| 24 | Refit selected six | Measurement missing | 48 | 41 | 27 | 27 | 15 | 12 | 2 | 13 | 0 |
| 24 | Refit selected six | Both readings supplied | 96 | 91 | 40 | 38 | 25 | 13 | 0 | 35 | 0 |
| 24 | Refit selected six | Neither card applies | 24 | 16 | 9 | 9 | – | – | 2 | 8 | 0 |
| 24 | Refit random six | Measurement missing | 48 | 37 | 28 | 26 | 17 | 9 | 1 | 16 | 0 |
| 24 | Refit random six | Both readings supplied | 96 | 82 | 41 | 34 | 24 | 10 | 0 | 38 | 0 |
| 24 | Refit random six | Neither card applies | 24 | 20 | 14 | 14 | – | – | 6 | 3 | 0 |
| 24 | Refit all 52 | Measurement missing | 48 | 45 | 35 | 35 | 19 | 16 | 4 | 5 | 0 |
| 24 | Refit all 52 | Both readings supplied | 96 | 74 | 46 | 33 | 12 | 21 | 0 | 38 | 0 |
| 24 | Refit all 52 | Neither card applies | 24 | 20 | 18 | 18 | – | – | 8 | 4 | 0 |

### After finding the right card, does the model request the measurement?

Neither displayed card applies. Of the 24 trials, Card counts correct first requests. Among those, Web counts requests for the right month, Early counts answers given before retrieving a measurement, and Other counts all remaining second actions. Complete requires a grounded decision after both correct calls.

| Tokens | File | Card /24 | Web | Early | Other | Complete /24 |
|---:|---|---:|---:|---:|---:|---:|
| 24 | 120B teacher | 11 | 11 | 0 | 0 | 9 |
| 24 | Original order, refitted | 23 | 17 | 2 | 4 | 13 |
| 24 | Nineteen refitted | 19 | 19 | 0 | 0 | 12 |
| 24 | All sorted, refitted | 2 | 0 | 2 | 0 | 0 |
| 24 | Selected refit | 21 | 21 | 0 | 0 | 16 |
| 24 | Random refit | 24 | 24 | 0 | 0 | 21 |
| 24 | Full refit with distraction | 24 | 24 | 0 | 0 | 22 |
| 24 | Sort by answer sensitivity, output refit | 17 | 0 | 16 | 1 | 0 |
| 24 | Groups, input energy, output refit | 15 | 2 | 12 | 1 | 1 |
| 24 | Sort by activation energy, output refit | 18 | 0 | 16 | 2 | 0 |
| 24 | Groups, answer sensitivity, output refit | 12 | 2 | 10 | 0 | 0 |
| 24 | Selected six | 20 | 0 | 16 | 4 | 0 |
| 24 | Random six | 20 | 0 | 19 | 1 | 0 |
| 24 | All 52 | 20 | 7 | 9 | 4 | 7 |
| 24 | Refit selected six | 16 | 13 | 0 | 3 | 9 |
| 24 | Refit random six | 20 | 17 | 0 | 3 | 14 |
| 24 | Refit all 52 | 20 | 18 | 0 | 2 | 18 |

## Did the card edits preserve unaided reasoning and play?

Use the [same private problems](ACTIVATIONS.md#what-happens-away-from-the-catalog) as the 768-token live test. Each short reply has 24 tokens. The first row shows the longer teacher policy as a separate reference. Each skill counts sixteen pairs where both answers must be right after changing one premise. Cut counts unfinished replies on the 224 individual questions. Each game requires two distinct tests and a correct final action. No research tools are available on this panel.

| File | Arithmetic | Ordering | Coordinates | Corrections | Logic | Riddles | Grid rule | Pairs /112 | Wins /24 | Cut |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120B teacher, 768 | 16 | 16 | 16 | 16 | 14 | 14 | 3 | 95 | 24 | 26 |
| 120B teacher | 0 | 1 | 9 | 3 | 0 | 0 | 8 | 21 | 0 | 0 |
| Trained Q4 before reordering | 0 | 0 | 0 | 1 | 0 | 0 | 4 | 5 | 1 | 0 |
| Uncut Q3 original order | 0 | 0 | 0 | 1 | 0 | 0 | 4 | 5 | 1 | 0 |
| Uncut Q3 nineteen | 0 | 0 | 1 | 2 | 0 | 0 | 4 | 7 | 0 | 0 |
| Uncut Q3 all sorted | 0 | 0 | 1 | 1 | 0 | 0 | 4 | 6 | 1 | 0 |
| Original order, unrefitted | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 3 |
| Nineteen sorted, unrefitted | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| All sorted, unrefitted | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 2 | 0 | 0 |
| Original order, refitted | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 0 | 0 |
| Nineteen refitted | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| All sorted, refitted | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| Selected refit | 0 | 0 | 0 | 1 | 0 | 0 | 2 | 3 | 0 | 1 |
| Random refit | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 0 | 1 |
| Full refit with distraction | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 0 | 0 |
| Answer sensitivity | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 157 |
| Input energy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Answer sensitivity, refitted | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Input energy, refitted | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sort by answer sensitivity, output refit | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| Groups, input energy, output refit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sort by activation energy, output refit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sort by answer sensitivity, cut only | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| Sort by activation energy, cut only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Groups, answer sensitivity, output refit | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Random permutation, output refit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 83 |
| Selected six | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| Random six | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| All 52 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| Refit selected six | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Refit random six | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| Refit all 52 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 |

Each comparison counts exact successes kept, lost and added against the named reference. The tests are shared across models and have already been used in development.

| File | Test | Reference | Kept | Lost | Added |
|---|---|---|---:|---:|---:|
| Trained Q4 before reordering | pairs | 120B teacher, 768 | 3 | 92 | 2 |
| Trained Q4 before reordering | pairs | 120B teacher | 4 | 17 | 1 |
| Trained Q4 before reordering | pairs | Original order, refitted | 2 | 0 | 3 |
| Trained Q4 before reordering | games | 120B teacher, 768 | 1 | 23 | 0 |
| Trained Q4 before reordering | games | 120B teacher | 0 | 0 | 1 |
| Trained Q4 before reordering | games | Original order, refitted | 0 | 0 | 1 |
| Uncut Q3 original order | pairs | 120B teacher, 768 | 3 | 92 | 2 |
| Uncut Q3 original order | pairs | 120B teacher | 4 | 17 | 1 |
| Uncut Q3 original order | pairs | Original order, refitted | 2 | 0 | 3 |
| Uncut Q3 original order | pairs | Trained Q4 before reordering | 4 | 1 | 1 |
| Uncut Q3 original order | games | 120B teacher, 768 | 1 | 23 | 0 |
| Uncut Q3 original order | games | 120B teacher | 0 | 0 | 1 |
| Uncut Q3 original order | games | Original order, refitted | 0 | 0 | 1 |
| Uncut Q3 original order | games | Trained Q4 before reordering | 1 | 0 | 0 |
| Uncut Q3 nineteen | pairs | 120B teacher, 768 | 5 | 90 | 2 |
| Uncut Q3 nineteen | pairs | 120B teacher | 5 | 16 | 2 |
| Uncut Q3 nineteen | pairs | Original order, refitted | 2 | 0 | 5 |
| Uncut Q3 nineteen | pairs | Trained Q4 before reordering | 4 | 1 | 3 |
| Uncut Q3 nineteen | games | 120B teacher, 768 | 0 | 24 | 0 |
| Uncut Q3 nineteen | games | 120B teacher | 0 | 0 | 0 |
| Uncut Q3 nineteen | games | Original order, refitted | 0 | 0 | 0 |
| Uncut Q3 nineteen | games | Trained Q4 before reordering | 0 | 1 | 0 |
| Uncut Q3 all sorted | pairs | 120B teacher, 768 | 4 | 91 | 2 |
| Uncut Q3 all sorted | pairs | 120B teacher | 5 | 16 | 1 |
| Uncut Q3 all sorted | pairs | Original order, refitted | 2 | 0 | 4 |
| Uncut Q3 all sorted | pairs | Trained Q4 before reordering | 4 | 1 | 2 |
| Uncut Q3 all sorted | games | 120B teacher, 768 | 1 | 23 | 0 |
| Uncut Q3 all sorted | games | 120B teacher | 0 | 0 | 1 |
| Uncut Q3 all sorted | games | Original order, refitted | 0 | 0 | 1 |
| Uncut Q3 all sorted | games | Trained Q4 before reordering | 1 | 0 | 0 |
| Original order, unrefitted | pairs | 120B teacher, 768 | 1 | 94 | 0 |
| Original order, unrefitted | pairs | 120B teacher | 1 | 20 | 0 |
| Original order, unrefitted | pairs | Original order, refitted | 0 | 2 | 1 |
| Original order, unrefitted | pairs | Uncut Q3 original order | 0 | 5 | 1 |
| Original order, unrefitted | games | 120B teacher, 768 | 0 | 24 | 0 |
| Original order, unrefitted | games | 120B teacher | 0 | 0 | 0 |
| Original order, unrefitted | games | Original order, refitted | 0 | 0 | 0 |
| Original order, unrefitted | games | Uncut Q3 original order | 0 | 1 | 0 |
| Nineteen sorted, unrefitted | pairs | 120B teacher, 768 | 0 | 95 | 1 |
| Nineteen sorted, unrefitted | pairs | 120B teacher | 1 | 20 | 0 |
| Nineteen sorted, unrefitted | pairs | Original order, refitted | 1 | 1 | 0 |
| Nineteen sorted, unrefitted | pairs | Uncut Q3 nineteen | 1 | 6 | 0 |
| Nineteen sorted, unrefitted | games | 120B teacher, 768 | 0 | 24 | 0 |
| Nineteen sorted, unrefitted | games | 120B teacher | 0 | 0 | 0 |
| Nineteen sorted, unrefitted | games | Original order, refitted | 0 | 0 | 0 |
| Nineteen sorted, unrefitted | games | Uncut Q3 nineteen | 0 | 0 | 0 |
| All sorted, unrefitted | pairs | 120B teacher, 768 | 2 | 93 | 0 |
| All sorted, unrefitted | pairs | 120B teacher | 0 | 21 | 2 |
| All sorted, unrefitted | pairs | Original order, refitted | 0 | 2 | 2 |
| All sorted, unrefitted | pairs | Uncut Q3 all sorted | 0 | 6 | 2 |
| All sorted, unrefitted | games | 120B teacher, 768 | 0 | 24 | 0 |
| All sorted, unrefitted | games | 120B teacher | 0 | 0 | 0 |
| All sorted, unrefitted | games | Original order, refitted | 0 | 0 | 0 |
| All sorted, unrefitted | games | Uncut Q3 all sorted | 0 | 1 | 0 |
| Original order, refitted | pairs | 120B teacher, 768 | 0 | 95 | 2 |
| Original order, refitted | pairs | 120B teacher | 2 | 19 | 0 |
| Original order, refitted | pairs | Original order, unrefitted | 0 | 1 | 2 |
| Original order, refitted | games | 120B teacher, 768 | 0 | 24 | 0 |
| Original order, refitted | games | 120B teacher | 0 | 0 | 0 |
| Original order, refitted | games | Original order, unrefitted | 0 | 0 | 0 |
| Nineteen refitted | pairs | 120B teacher, 768 | 0 | 95 | 1 |
| Nineteen refitted | pairs | 120B teacher | 1 | 20 | 0 |
| Nineteen refitted | pairs | Original order, refitted | 1 | 1 | 0 |
| Nineteen refitted | pairs | Nineteen sorted, unrefitted | 1 | 0 | 0 |
| Nineteen refitted | games | 120B teacher, 768 | 0 | 24 | 0 |
| Nineteen refitted | games | 120B teacher | 0 | 0 | 0 |
| Nineteen refitted | games | Original order, refitted | 0 | 0 | 0 |
| Nineteen refitted | games | Nineteen sorted, unrefitted | 0 | 0 | 0 |
| All sorted, refitted | pairs | 120B teacher, 768 | 0 | 95 | 1 |
| All sorted, refitted | pairs | 120B teacher | 1 | 20 | 0 |
| All sorted, refitted | pairs | Original order, refitted | 1 | 1 | 0 |
| All sorted, refitted | pairs | All sorted, unrefitted | 0 | 2 | 1 |
| All sorted, refitted | games | 120B teacher, 768 | 0 | 24 | 0 |
| All sorted, refitted | games | 120B teacher | 0 | 0 | 0 |
| All sorted, refitted | games | Original order, refitted | 0 | 0 | 0 |
| All sorted, refitted | games | All sorted, unrefitted | 0 | 0 | 0 |
| Selected refit | pairs | 120B teacher, 768 | 1 | 94 | 2 |
| Selected refit | pairs | 120B teacher | 3 | 18 | 0 |
| Selected refit | pairs | Original order, refitted | 2 | 0 | 1 |
| Selected refit | games | 120B teacher, 768 | 0 | 24 | 0 |
| Selected refit | games | 120B teacher | 0 | 0 | 0 |
| Selected refit | games | Original order, refitted | 0 | 0 | 0 |
| Random refit | pairs | 120B teacher, 768 | 0 | 95 | 2 |
| Random refit | pairs | 120B teacher | 2 | 19 | 0 |
| Random refit | pairs | Original order, refitted | 2 | 0 | 0 |
| Random refit | games | 120B teacher, 768 | 0 | 24 | 0 |
| Random refit | games | 120B teacher | 0 | 0 | 0 |
| Random refit | games | Original order, refitted | 0 | 0 | 0 |
| Full refit with distraction | pairs | 120B teacher, 768 | 0 | 95 | 2 |
| Full refit with distraction | pairs | 120B teacher | 2 | 19 | 0 |
| Full refit with distraction | pairs | Original order, refitted | 2 | 0 | 0 |
| Full refit with distraction | games | 120B teacher, 768 | 0 | 24 | 0 |
| Full refit with distraction | games | 120B teacher | 0 | 0 | 0 |
| Full refit with distraction | games | Original order, refitted | 0 | 0 | 0 |
| Answer sensitivity | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Answer sensitivity | pairs | 120B teacher | 0 | 21 | 0 |
| Answer sensitivity | pairs | Original order, refitted | 0 | 2 | 0 |
| Answer sensitivity | games | 120B teacher, 768 | 0 | 24 | 0 |
| Answer sensitivity | games | 120B teacher | 0 | 0 | 0 |
| Answer sensitivity | games | Original order, refitted | 0 | 0 | 0 |
| Input energy | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Input energy | pairs | 120B teacher | 0 | 21 | 0 |
| Input energy | pairs | Original order, refitted | 0 | 2 | 0 |
| Input energy | games | 120B teacher, 768 | 0 | 24 | 0 |
| Input energy | games | 120B teacher | 0 | 0 | 0 |
| Input energy | games | Original order, refitted | 0 | 0 | 0 |
| Answer sensitivity, refitted | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Answer sensitivity, refitted | pairs | 120B teacher | 0 | 21 | 0 |
| Answer sensitivity, refitted | pairs | Original order, refitted | 0 | 2 | 0 |
| Answer sensitivity, refitted | pairs | Answer sensitivity | 0 | 0 | 0 |
| Answer sensitivity, refitted | games | 120B teacher, 768 | 0 | 24 | 0 |
| Answer sensitivity, refitted | games | 120B teacher | 0 | 0 | 0 |
| Answer sensitivity, refitted | games | Original order, refitted | 0 | 0 | 0 |
| Answer sensitivity, refitted | games | Answer sensitivity | 0 | 0 | 0 |
| Input energy, refitted | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Input energy, refitted | pairs | 120B teacher | 0 | 21 | 0 |
| Input energy, refitted | pairs | Original order, refitted | 0 | 2 | 0 |
| Input energy, refitted | pairs | Input energy | 0 | 0 | 0 |
| Input energy, refitted | games | 120B teacher, 768 | 0 | 24 | 0 |
| Input energy, refitted | games | 120B teacher | 0 | 0 | 0 |
| Input energy, refitted | games | Original order, refitted | 0 | 0 | 0 |
| Input energy, refitted | games | Input energy | 0 | 0 | 0 |
| Sort by answer sensitivity, output refit | pairs | 120B teacher, 768 | 1 | 94 | 0 |
| Sort by answer sensitivity, output refit | pairs | 120B teacher | 0 | 21 | 1 |
| Sort by answer sensitivity, output refit | pairs | Original order, refitted | 0 | 2 | 1 |
| Sort by answer sensitivity, output refit | games | 120B teacher, 768 | 0 | 24 | 0 |
| Sort by answer sensitivity, output refit | games | 120B teacher | 0 | 0 | 0 |
| Sort by answer sensitivity, output refit | games | Original order, refitted | 0 | 0 | 0 |
| Groups, input energy, output refit | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Groups, input energy, output refit | pairs | 120B teacher | 0 | 21 | 0 |
| Groups, input energy, output refit | pairs | Original order, refitted | 0 | 2 | 0 |
| Groups, input energy, output refit | games | 120B teacher, 768 | 0 | 24 | 0 |
| Groups, input energy, output refit | games | 120B teacher | 0 | 0 | 0 |
| Groups, input energy, output refit | games | Original order, refitted | 0 | 0 | 0 |
| Sort by activation energy, output refit | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Sort by activation energy, output refit | pairs | 120B teacher | 0 | 21 | 0 |
| Sort by activation energy, output refit | pairs | Original order, refitted | 0 | 2 | 0 |
| Sort by activation energy, output refit | games | 120B teacher, 768 | 0 | 24 | 0 |
| Sort by activation energy, output refit | games | 120B teacher | 0 | 0 | 0 |
| Sort by activation energy, output refit | games | Original order, refitted | 0 | 0 | 0 |
| Sort by answer sensitivity, cut only | pairs | 120B teacher, 768 | 1 | 94 | 0 |
| Sort by answer sensitivity, cut only | pairs | 120B teacher | 0 | 21 | 1 |
| Sort by answer sensitivity, cut only | pairs | Original order, refitted | 0 | 2 | 1 |
| Sort by answer sensitivity, cut only | games | 120B teacher, 768 | 0 | 24 | 0 |
| Sort by answer sensitivity, cut only | games | 120B teacher | 0 | 0 | 0 |
| Sort by answer sensitivity, cut only | games | Original order, refitted | 0 | 0 | 0 |
| Sort by activation energy, cut only | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Sort by activation energy, cut only | pairs | 120B teacher | 0 | 21 | 0 |
| Sort by activation energy, cut only | pairs | Original order, refitted | 0 | 2 | 0 |
| Sort by activation energy, cut only | games | 120B teacher, 768 | 0 | 24 | 0 |
| Sort by activation energy, cut only | games | 120B teacher | 0 | 0 | 0 |
| Sort by activation energy, cut only | games | Original order, refitted | 0 | 0 | 0 |
| Groups, answer sensitivity, output refit | pairs | 120B teacher, 768 | 1 | 94 | 0 |
| Groups, answer sensitivity, output refit | pairs | 120B teacher | 0 | 21 | 1 |
| Groups, answer sensitivity, output refit | pairs | Original order, refitted | 0 | 2 | 1 |
| Groups, answer sensitivity, output refit | games | 120B teacher, 768 | 0 | 24 | 0 |
| Groups, answer sensitivity, output refit | games | 120B teacher | 0 | 0 | 0 |
| Groups, answer sensitivity, output refit | games | Original order, refitted | 0 | 0 | 0 |
| Random permutation, output refit | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Random permutation, output refit | pairs | 120B teacher | 0 | 21 | 0 |
| Random permutation, output refit | pairs | Original order, refitted | 0 | 2 | 0 |
| Random permutation, output refit | games | 120B teacher, 768 | 0 | 24 | 0 |
| Random permutation, output refit | games | 120B teacher | 0 | 0 | 0 |
| Random permutation, output refit | games | Original order, refitted | 0 | 0 | 0 |
| Selected six | pairs | 120B teacher, 768 | 1 | 94 | 0 |
| Selected six | pairs | 120B teacher | 0 | 21 | 1 |
| Selected six | pairs | Original order, refitted | 0 | 2 | 1 |
| Selected six | pairs | Sort by answer sensitivity, output refit | 1 | 0 | 0 |
| Selected six | games | 120B teacher, 768 | 0 | 24 | 0 |
| Selected six | games | 120B teacher | 0 | 0 | 0 |
| Selected six | games | Original order, refitted | 0 | 0 | 0 |
| Selected six | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 |
| Random six | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Random six | pairs | 120B teacher | 0 | 21 | 0 |
| Random six | pairs | Original order, refitted | 0 | 2 | 0 |
| Random six | pairs | Sort by answer sensitivity, output refit | 0 | 1 | 0 |
| Random six | games | 120B teacher, 768 | 0 | 24 | 0 |
| Random six | games | 120B teacher | 0 | 0 | 0 |
| Random six | games | Original order, refitted | 0 | 0 | 0 |
| Random six | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 |
| All 52 | pairs | 120B teacher, 768 | 1 | 94 | 0 |
| All 52 | pairs | 120B teacher | 0 | 21 | 1 |
| All 52 | pairs | Original order, refitted | 0 | 2 | 1 |
| All 52 | pairs | Sort by answer sensitivity, output refit | 0 | 1 | 1 |
| All 52 | games | 120B teacher, 768 | 0 | 24 | 0 |
| All 52 | games | 120B teacher | 0 | 0 | 0 |
| All 52 | games | Original order, refitted | 0 | 0 | 0 |
| All 52 | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 |
| Refit selected six | pairs | 120B teacher, 768 | 0 | 95 | 0 |
| Refit selected six | pairs | 120B teacher | 0 | 21 | 0 |
| Refit selected six | pairs | Original order, refitted | 0 | 2 | 0 |
| Refit selected six | pairs | Sort by answer sensitivity, output refit | 0 | 1 | 0 |
| Refit selected six | games | 120B teacher, 768 | 0 | 24 | 0 |
| Refit selected six | games | 120B teacher | 0 | 0 | 0 |
| Refit selected six | games | Original order, refitted | 0 | 0 | 0 |
| Refit selected six | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 |
| Refit random six | pairs | 120B teacher, 768 | 1 | 94 | 0 |
| Refit random six | pairs | 120B teacher | 0 | 21 | 1 |
| Refit random six | pairs | Original order, refitted | 0 | 2 | 1 |
| Refit random six | pairs | Sort by answer sensitivity, output refit | 1 | 0 | 0 |
| Refit random six | games | 120B teacher, 768 | 0 | 24 | 0 |
| Refit random six | games | 120B teacher | 0 | 0 | 0 |
| Refit random six | games | Original order, refitted | 0 | 0 | 0 |
| Refit random six | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 |
| Refit all 52 | pairs | 120B teacher, 768 | 1 | 94 | 0 |
| Refit all 52 | pairs | 120B teacher | 0 | 21 | 1 |
| Refit all 52 | pairs | Original order, refitted | 0 | 2 | 1 |
| Refit all 52 | pairs | Sort by answer sensitivity, output refit | 0 | 1 | 1 |
| Refit all 52 | games | 120B teacher, 768 | 0 | 24 | 0 |
| Refit all 52 | games | 120B teacher | 0 | 0 | 0 |
| Refit all 52 | games | Original order, refitted | 0 | 0 | 0 |
| Refit all 52 | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 |

### Which reasoning losses persist with more time?

For each policy, count paired successes out of 112 and wins out of 24. Lost and Added compare the exact same problems against the named preceding file under that policy. The last column counts longer teacher successes missed by each longer student run. Dashes leave unavailable comparisons open. At 768 tokens students reserve space for the final answer. The 120B teacher uses its native reasoning policy. Changing policy also changes how the models use their budget.

| File | Test | Preceding file | At 24 | Lost | Added | At 768 | Lost | Added | Teacher wins lost at 768 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | pairs | – | 21 | – | – | 95 | – | – | 0 |
| 120B teacher | games | – | 0 | – | – | 24 | – | – | 0 |
| Trained Q4 before reordering | pairs | – | 5 | – | – | 67 | – | – | 31 |
| Trained Q4 before reordering | games | – | 1 | – | – | 16 | – | – | 8 |
| Uncut Q3 original order | pairs | Trained Q4 before reordering | 5 | 1 | 1 | 65 | 5 | 3 | 32 |
| Uncut Q3 original order | games | Trained Q4 before reordering | 1 | 0 | 0 | 16 | 4 | 4 | 8 |
| Uncut Q3 nineteen | pairs | Trained Q4 before reordering | 7 | 1 | 3 | 61 | 10 | 4 | 36 |
| Uncut Q3 nineteen | games | Trained Q4 before reordering | 0 | 1 | 0 | 20 | 1 | 5 | 4 |
| Uncut Q3 all sorted | pairs | Trained Q4 before reordering | 6 | 1 | 2 | 65 | 7 | 5 | 33 |
| Uncut Q3 all sorted | games | Trained Q4 before reordering | 1 | 0 | 0 | 20 | 1 | 5 | 4 |
| Original order, unrefitted | pairs | Uncut Q3 original order | 1 | 5 | 1 | – | – | – | – |
| Original order, unrefitted | games | Uncut Q3 original order | 0 | 1 | 0 | – | – | – | – |
| Nineteen sorted, unrefitted | pairs | Uncut Q3 nineteen | 1 | 6 | 0 | 14 | 49 | 2 | 81 |
| Nineteen sorted, unrefitted | games | Uncut Q3 nineteen | 0 | 0 | 0 | 0 | 20 | 0 | 24 |
| All sorted, unrefitted | pairs | Uncut Q3 all sorted | 2 | 6 | 2 | – | – | – | – |
| All sorted, unrefitted | games | Uncut Q3 all sorted | 0 | 1 | 0 | – | – | – | – |
| Original order, refitted | pairs | Original order, unrefitted | 2 | 1 | 2 | – | – | – | – |
| Original order, refitted | games | Original order, unrefitted | 0 | 0 | 0 | – | – | – | – |
| Nineteen refitted | pairs | Nineteen sorted, unrefitted | 1 | 0 | 0 | – | – | – | – |
| Nineteen refitted | games | Nineteen sorted, unrefitted | 0 | 0 | 0 | – | – | – | – |
| All sorted, refitted | pairs | All sorted, unrefitted | 1 | 2 | 1 | – | – | – | – |
| All sorted, refitted | games | All sorted, unrefitted | 0 | 0 | 0 | – | – | – | – |
| Selected refit | pairs | Original order, refitted | 3 | 0 | 1 | – | – | – | – |
| Selected refit | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Random refit | pairs | Original order, refitted | 2 | 0 | 0 | – | – | – | – |
| Random refit | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Full refit with distraction | pairs | Original order, refitted | 2 | 0 | 0 | – | – | – | – |
| Full refit with distraction | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Answer sensitivity | pairs | Original order, refitted | 0 | 2 | 0 | – | – | – | – |
| Answer sensitivity | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Input energy | pairs | Original order, refitted | 0 | 2 | 0 | – | – | – | – |
| Input energy | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Answer sensitivity, refitted | pairs | Answer sensitivity | 0 | 0 | 0 | – | – | – | – |
| Answer sensitivity, refitted | games | Answer sensitivity | 0 | 0 | 0 | – | – | – | – |
| Input energy, refitted | pairs | Input energy | 0 | 0 | 0 | – | – | – | – |
| Input energy, refitted | games | Input energy | 0 | 0 | 0 | – | – | – | – |
| Sort by answer sensitivity, output refit | pairs | Original order, refitted | 1 | 2 | 1 | – | – | – | – |
| Sort by answer sensitivity, output refit | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Groups, input energy, output refit | pairs | Original order, refitted | 0 | 2 | 0 | – | – | – | – |
| Groups, input energy, output refit | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Sort by activation energy, output refit | pairs | Original order, refitted | 0 | 2 | 0 | – | – | – | – |
| Sort by activation energy, output refit | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Sort by answer sensitivity, cut only | pairs | Original order, refitted | 1 | 2 | 1 | – | – | – | – |
| Sort by answer sensitivity, cut only | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Sort by activation energy, cut only | pairs | Original order, refitted | 0 | 2 | 0 | – | – | – | – |
| Sort by activation energy, cut only | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Groups, answer sensitivity, output refit | pairs | Original order, refitted | 1 | 2 | 1 | – | – | – | – |
| Groups, answer sensitivity, output refit | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Random permutation, output refit | pairs | Original order, refitted | 0 | 2 | 0 | – | – | – | – |
| Random permutation, output refit | games | Original order, refitted | 0 | 0 | 0 | – | – | – | – |
| Selected six | pairs | Sort by answer sensitivity, output refit | 1 | 0 | 0 | – | – | – | – |
| Selected six | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 | – | – | – | – |
| Random six | pairs | Sort by answer sensitivity, output refit | 0 | 1 | 0 | – | – | – | – |
| Random six | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 | – | – | – | – |
| All 52 | pairs | Sort by answer sensitivity, output refit | 1 | 1 | 1 | – | – | – | – |
| All 52 | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 | – | – | – | – |
| Refit selected six | pairs | Sort by answer sensitivity, output refit | 0 | 1 | 0 | – | – | – | – |
| Refit selected six | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 | – | – | – | – |
| Refit random six | pairs | Sort by answer sensitivity, output refit | 1 | 0 | 0 | – | – | – | – |
| Refit random six | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 | – | – | – | – |
| Refit all 52 | pairs | Sort by answer sensitivity, output refit | 1 | 1 | 1 | – | – | – | – |
| Refit all 52 | games | Sort by answer sensitivity, output refit | 0 | 0 | 0 | – | – | – | – |

## Does sorting help on new game labels and two goals?

Use [six new label sets](ACTIVATIONS.md#can-the-student-reuse-a-mapping-for-two-goals) and all six hidden mappings. Change the requested final order while holding the mapping fixed. Each of the 36 pairs requires both game wins. Moves counts pairs with different exploration actions. Each reply has 768 tokens. Kept, Lost and Added compare complete pairs with the named reference on identical cases.

| Model | Wins /72 | Pairs /36 | Moves | Teacher kept | Lost | Added | Plain Q3 kept | Lost | Added |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 72 | 36 | 0 | – | – | – | 23 | 0 | 13 |
| Trained Q4 before reordering | 52 | 18 | 14 | 18 | 18 | 0 | 13 | 10 | 5 |
| Uncut Q3 original order | 58 | 23 | 12 | 23 | 13 | 0 | – | – | – |
| Uncut Q3 all sorted | 58 | 24 | 19 | 24 | 12 | 0 | 18 | 5 | 6 |
| Uncut Q3 nineteen | 60 | 24 | 12 | 24 | 12 | 0 | 19 | 4 | 5 |

### Do the two final answers imply the same mapping?

For each legal sequence, match each button to the lamp requested in that position. Of the 36 pairs, Incomplete lacks two legal sequences, Different implies two conflicting mappings, Same wrong implies one consistent but incorrect mapping and Correct solves both goals. Agreement measures consistency of the submitted actions. It cannot reveal what the model represented internally. Tokens include any controller tokens. Seconds sum the batched calls for all 72 games and exclude loading.

| Model | Incomplete | Different | Same wrong | Correct | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 0 | 0 | 0 | 36 | 38,054 | 321.5 |
| Trained Q4 before reordering | 17 | 1 | 0 | 18 | 148,509 | 297.6 |
| Uncut Q3 original order | 13 | 0 | 0 | 23 | 153,726 | 266.2 |
| Uncut Q3 all sorted | 12 | 0 | 0 | 24 | 155,968 | 267.6 |
| Uncut Q3 nineteen | 12 | 0 | 0 | 24 | 157,154 | 244.1 |

### Does a sorting advantage repeat across button names?

Within each of six alphabets, count how many hidden mappings the model solved under both goals. Subtract the count for the original Q3 order. Each difference lies between −6 and +6. Up and Down count alphabets that improved or worsened. The panel reuses the same six mapping patterns across alphabets.

| Model | Set 1 | Set 2 | Set 3 | Set 4 | Set 5 | Set 6 | Net | Up | Down |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncut Q3 all sorted | -1 | 1 | 4 | 0 | -4 | 1 | 1 | 3 | 2 |
| Uncut Q3 nineteen | 1 | 0 | 0 | -1 | -1 | 2 | 1 | 2 | 2 |

## Can answer sensitivity guide another width reduction?

The [second reduction](ACTIVATIONS.md#can-we-narrow-an-already-repaired-model) keeps 14 of 24 groups in each feed-forward layer. The two methods removed 144 of the same 260 groups. We measured how each group affects the log odds of verified teacher replies. The table averages the predicted squared change for a single layer over 26 layers. Smaller predictions mean less local sensitivity. Both samples come from training, with different subjects and rule maps.

| Selection | Fit /144 examples | Check /72 examples |
|---|---:|---:|
| Answer sensitivity | 0.063380 | 0.089083 |
| Input energy | 0.230845 | 0.221670 |

Each reduced file reproduced the intervention on all 120 next-token distributions after decoding its weights. Undoing the interventions restored the starting distributions. For the refits, the only changes allowed are 72 updates to 52 existing scale vectors. Lookup requires the correct first tokens with and without the measurement. Sets require six correct rule tokens together. Full replies, games and tool calls are scored separately.

| File | Parameters | Bytes | Scales changed by refit | Lookup /24 | Rules /72 | Sets /12 |
|---|---:|---:|---:|---:|---:|---:|
| Before removal | 2,692,905,984 | 1,572,387,744 | – | 24 | 64 | 8 |
| Answer sensitivity | 2,079,489,024 | 1,254,497,184 | – | 0 | 0 | 0 |
| Input energy | 2,079,489,024 | 1,254,497,184 | – | 0 | 0 | 0 |
| Answer sensitivity, refitted | 2,079,489,024 | 1,254,497,184 | 153350 | 24 | 51 | 3 |
| Input energy, refitted | 2,079,489,024 | 1,254,497,184 | 153229 | 24 | 46 | 1 |

### How much memory and time did the second reduction save?

Use three GB10 CPU threads, one warmup and a single uncached prompt of the same length. Generate exactly sixteen tokens in each run and reverse file order for the second pass. Peak resident memory includes the server. These measurements apply to this machine.

| File | First MiB | Second MiB | First seconds | Second seconds |
|---|---:|---:|---:|---:|
| Before removal | 2,167.0 | 2,167.0 | 1.63 | 1.62 |
| Answer sensitivity | 1,863.1 | 1,863.1 | 1.21 | 1.21 |
| Input energy | 1,863.1 | 1,863.1 | 1.21 | 1.21 |

## Does sorting individual channels protect the computation?

The [channel experiment](ACTIVATIONS.md#can-individual-channels-replace-whole-groups) starts from identical decoded weights. First permute all 6,144 channels and verify the inverse. Then keep only the first 3,584 and check against a temporary intervention. Finally refit the output projection to approximate the removed contributions. Each stage is undone and checked. All measurements here use in-memory weights before encoding them for deployment.

Check is the predicted squared change in answer log odds on a separate sample from training, averaged over layers. Flips count changes in the leading token after sorting alone. For each stage count correct lookup pairs out of 24, rule tokens out of 72 and six-token sets out of twelve.

| Order | Check | Flips /120 | Sorted lookup | Rules | Sets | Narrow lookup | Rules | Sets | Refit lookup | Rules | Sets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sort by answer sensitivity | 0.03605 | 1 | 24 | 63 | 7 | 0 | 54 | 6 | 24 | 62 | 8 |
| Sort by activation energy | 0.04289 | 0 | 24 | 64 | 8 | 0 | 49 | 2 | 24 | 62 | 7 |
| Random permutation | 0.34228 | 2 | 24 | 62 | 7 | 0 | 0 | 0 | 13 | 4 | 0 |
| Groups, answer sensitivity | 0.08916 | 0 | 24 | 64 | 8 | 0 | 0 | 0 | 24 | 63 | 7 |
| Groups, input energy | 0.22166 | 0 | 24 | 64 | 8 | 0 | 0 | 0 | 24 | 64 | 9 |

### Can we repeat the channel order?

The first export stopped because the sensitivity ranking changed when recomputed. Only its digest had been retained. We repeated the full intervention and saved the exact channel indices and fitted matrices locally. Same checks the complete new ordering against the original digest. The next three columns compare two new measurements on identical inputs. Changed counts positions with a different channel. Shift is the largest movement within a layer. Replaced counts channels that crossed the retention boundary out of 93,184 kept. These repeats check numerical stability on the same examples.

The final four columns count correct rule tokens out of 72. Export uses the saved repeat and verifies its results again before encoding.

| Order | Same | Changed | Shift | Replaced | First cut | First refit | Repeat cut | Repeat refit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sort by answer sensitivity | No | 108020 | 60 | 55 | 54 | 62 | 55 | 63 |
| Sort by activation energy | Yes | 0 | 0 | 0 | 49 | 62 | 49 | 62 |
| Random permutation | Yes | 0 | 0 | 0 | 0 | 4 | 0 | 4 |
| Groups, answer sensitivity | Yes | 0 | 0 | 0 | 0 | 63 | 0 | 63 |
| Groups, input energy | Yes | 0 | 0 | 0 | 0 | 64 | 0 | 64 |

### Does the channel edit survive encoding?

Each new file has 2,079,489,024 parameters in 1,254,497,184 bytes. Copy gate and input rows in order, encode the changed output columns in Q3_K and preserve the rest byte for byte. Compare the same first tokens in memory and after reloading. Lookup counts pairs out of 24, Rules counts tokens out of 72 and Sets counts complete groups of six out of twelve. See the separate full-answer tests before judging retention.

| Order | Lookup before | Rules | Sets | Lookup after | Rules | Sets |
|---|---:|---:|---:|---:|---:|---:|
| Sort by answer sensitivity, output refit | 24 | 63 | 8 | 24 | 59 | 7 |
| Groups, input energy, output refit | 24 | 64 | 9 | 24 | 61 | 8 |
| Sort by activation energy, output refit | 24 | 62 | 7 | 24 | 61 | 8 |
| Sort by answer sensitivity, cut only | 0 | 55 | 7 | 0 | 48 | 4 |
| Sort by activation energy, cut only | 0 | 49 | 2 | 0 | 46 | 5 |
| Groups, answer sensitivity, output refit | 24 | 63 | 7 | 24 | 64 | 8 |
| Random permutation, output refit | 13 | 4 | 0 | 0 | 0 | 0 |

## Can a borrowed scale restore a missing lookup?

The [activation test](ACTIVATIONS.md#can-a-compressed-model-learn-when-to-make-the-second-request) supplies the first correct request and response. The donor learned with one extra card at 2.69B. We transferred its learned normalization scales onto a 2.08B model after sorting and refitting the output weights. Test only the next action's first token. Absent and Wrong month require a lookup. Present requires an answer. Whole requires all three actions for the subject. Early counts answers with no measurement. Extra counts searches with the right measurement already present.

Change measures the gain in mean log probability of the required action type on Absent and Present. Wrong month is excluded from selection. The descriptive 95% intervals resample the six subject pairs. Discovery results include selection effects. Replication changes the catalog, year and wording.

| Set | Scales | Absent /12 | Present /12 | Wrong month /12 | Whole /12 | Early | Extra | Change | Interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Discovery | 2.08B before | 0 | 12 | 0 | 0 | 12 | 0 | +0.000 | – |
| Discovery | Selected six | 0 | 12 | 0 | 0 | 12 | 0 | +1.413 | +1.09 to +1.70 |
| Discovery | Quiet six | 0 | 12 | 0 | 0 | 12 | 0 | +0.080 | -0.11 to +0.25 |
| Discovery | Random six | 0 | 12 | 0 | 0 | 12 | 0 | +0.601 | +0.35 to +0.84 |
| Discovery | All 52 | 9 | 12 | 0 | 0 | 3 | 0 | +2.595 | +2.00 to +3.12 |
| Discovery | Refit selected six | 12 | 12 | 1 | 1 | 0 | 0 | +3.034 | +2.50 to +3.56 |
| Discovery | Refit random six | 12 | 12 | 0 | 0 | 0 | 0 | +3.037 | +2.51 to +3.56 |
| Discovery | Refit all 52 | 12 | 12 | 2 | 2 | 0 | 0 | +3.040 | +2.51 to +3.56 |
| Replication | 2.08B before | 4 | 12 | 0 | 0 | 8 | 0 | +0.000 | – |
| Replication | Selected six | 8 | 12 | 0 | 0 | 4 | 0 | +0.991 | +0.47 to +1.53 |
| Replication | Quiet six | 4 | 12 | 0 | 0 | 8 | 0 | -0.017 | -0.07 to +0.04 |
| Replication | Random six | 6 | 12 | 0 | 0 | 6 | 0 | +0.380 | +0.16 to +0.60 |
| Replication | All 52 | 11 | 12 | 0 | 0 | 1 | 0 | +1.301 | +0.57 to +2.10 |
| Replication | Refit selected six | 12 | 12 | 0 | 0 | 0 | 0 | +1.373 | +0.61 to +2.17 |
| Replication | Refit random six | 12 | 12 | 1 | 1 | 0 | 0 | +1.376 | +0.62 to +2.17 |
| Replication | Refit all 52 | 12 | 12 | 2 | 2 | 0 | 0 | +1.363 | +0.61 to +2.16 |

The [refits](ACTIVATIONS.md#does-the-timing-of-the-scale-fit-matter) start at the same 2.08B file and repeat the donor's 24 updates directly on each selected group. The full fit also uses the same trainable sites as the 2.69B donor.

Layer numbers start at zero. Quiet is a diagnostic intervention. Each other edit was written to a separate 1,254,497,184-byte file and checked against the activation results after reload.

| Selection | Attention layers | Feed-forward layers |
|---|---|---|
| Selected six | 2, 8, 18 | 6, 7, 12 |
| Quiet six | 3, 24, 25 | 0, 23, 25 |
| Random six | 0, 5, 13 | 5, 17, 20 |

## Does the model seek the right month on its own?

These new questions use another catalog and the same public measurements as replication. The correct first action is no longer supplied. Two cards refer to other subjects. A measurement is absent, matches the requested subject or belongs to another month. Reading supplies the correct card and measurement too. Both tools stay available. Require exactly the necessary requests, a correct decision and both citations.

Lookups combines the first three columns of scores. All three counts the questions solved in every lookup condition. Switch requires both decisions to be right when the displayed evidence stays fixed but a change of subject makes the measurement irrelevant. Early counts answers immediately after the right card when a measurement was missing. Extra counts redundant calls when the right measurement was supplied. Cut includes unfinished answers across the 96 trials. The two loss columns count missing successes from the 72 lookup trials under the same policy. A dash indicates a pending comparison or the reference itself.

| Tokens | File | Absent /24 | Present /24 | Wrong month /24 | Reading /24 | Lookups /72 | All three /24 | Switch /24 | Early | Extra | Cut | Before lost | Teacher lost |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B | 5 | 0 | 3 | 19 | 8 | 0 | 0 | 0 | 5 | 0 | 1 | – |
| 24 | 2.69B parent | 10 | 13 | 0 | 11 | 23 | 0 | 0 | 27 | 0 | 0 | 0 | 7 |
| 24 | 2.69B donor | 22 | 14 | 13 | 22 | 49 | 9 | 7 | 4 | 1 | 0 | 0 | 2 |
| 24 | 2.08B before | 0 | 1 | 0 | 11 | 1 | 0 | 0 | 20 | 0 | 0 | – | 8 |
| 24 | Selected six | 0 | 1 | 0 | 11 | 1 | 0 | 0 | 24 | 0 | 0 | 0 | 8 |
| 24 | Random six | 0 | 0 | 0 | 11 | 0 | 0 | 0 | 19 | 0 | 0 | 1 | 8 |
| 24 | All 52 | 8 | 3 | 0 | 15 | 11 | 0 | 0 | 23 | 0 | 0 | 0 | 5 |
| 24 | Refit selected six | 1 | 10 | 0 | 12 | 11 | 0 | 0 | 15 | 0 | 0 | 0 | 8 |
| 24 | Refit random six | 6 | 12 | 1 | 10 | 19 | 1 | 0 | 18 | 0 | 0 | 0 | 8 |
| 24 | Refit all 52 | 19 | 14 | 7 | 13 | 40 | 5 | 4 | 10 | 0 | 0 | 0 | 4 |
| 768 | 120B | 24 | 22 | 24 | 24 | 70 | 22 | 22 | 0 | 2 | 0 | – | – |
| 768 | Refit all 52 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | – | 70 |
| 768 | 1.71B protected | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | – | 70 |

### Which source does the model try first?

In all 72 lookup decisions the requested exhibit is missing. The first four counts partition the first actions into a request for the right card, a search for a distractor's month, an immediate answer and everything else. Enough counts trials with all required sources by the end. Grounded also requires the decision and both citations. Minimal excludes redundant or out-of-order calls.

| Tokens | File | Right card | Distractor | Immediate | Other | Enough | Grounded | Minimal |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B | 16 | 54 | 0 | 2 | 16 | 11 | 8 |
| 24 | 2.69B parent | 68 | 0 | 4 | 0 | 37 | 23 | 23 |
| 24 | 2.69B donor | 72 | 0 | 0 | 0 | 68 | 49 | 49 |
| 24 | 2.08B before | 23 | 0 | 45 | 4 | 3 | 1 | 1 |
| 24 | Selected six | 29 | 0 | 38 | 5 | 5 | 1 | 1 |
| 24 | Random six | 23 | 0 | 46 | 3 | 3 | 0 | 0 |
| 24 | All 52 | 45 | 0 | 22 | 5 | 22 | 11 | 11 |
| 24 | Refit selected six | 39 | 18 | 13 | 2 | 22 | 11 | 11 |
| 24 | Refit random six | 55 | 10 | 1 | 6 | 34 | 19 | 19 |
| 24 | Refit all 52 | 65 | 1 | 0 | 6 | 53 | 40 | 40 |
| 768 | 120B | 72 | 0 | 0 | 0 | 72 | 72 | 70 |
| 768 | Refit all 52 | 0 | 0 | 0 | 72 | 0 | 0 | 0 |
| 768 | 1.71B protected | 0 | 0 | 0 | 72 | 0 | 0 | 0 |

### What does the transfer cost at inference?

Each file runs alone on three GB10 CPU threads. After warmup, use the same uncached prompt and generate exactly sixteen tokens. Reverse the order for the second pass. Peak resident memory includes the server. Two runs can expose large changes but cannot resolve small speed differences.

| File | Bytes | Peak MiB 1 | Peak MiB 2 | Seconds 1 | Seconds 2 |
|---|---:|---:|---:|---:|---:|
| 2.69B parent | 1,572,387,744 | 2,166.9 | 2,166.9 | 1.63 | 1.64 |
| 2.69B donor | 1,572,387,744 | 2,166.9 | 2,166.9 | 1.62 | 1.61 |
| 2.08B before | 1,254,497,184 | 1,862.9 | 1,863.0 | 1.21 | 1.21 |
| Selected six | 1,254,497,184 | 1,863.0 | 1,863.0 | 1.21 | 1.19 |
| Random six | 1,254,497,184 | 1,863.0 | 1,863.0 | 1.22 | 1.20 |
| All 52 | 1,254,497,184 | 1,863.0 | 1,863.0 | 1.21 | 1.21 |

## Can we separate channels by the decision they affect?

On the 2.08B model with refitted scales, [sort all 3,584 channels per layer](ACTIVATIONS.md#can-sorting-put-different-decisions-in-different-blocks) by predicted response to exchanging a card or changing a mapping. Each inverse permutation restored the weights. Changing the order alone changed 0 of 120 leading tokens in the decoded reconstruction.

On separate examples exchange a block of 256 channels in each layer between paired prompts. Positive numbers mean a weaker distinction after the exchange, measured in logit units. Cards compares matching and mismatched sources over six groups. Unrelated repeats the swap with neither card relevant. Late asks about a changed rule and Early stops before it, using the same two final letters on 24 starts from eight new maps. Net subtracts Early from Late.

| Exchanged | Cards | Unrelated | Late | Early | Net |
|---|---:|---:|---:|---:|---:|
| Source block | 23.965 | 0.151 | 0.409 | 0.116 | 0.293 |
| Rule block | -6.288 | 0.018 | 4.240 | 0.400 | 3.839 |
| Weakest block | 0.055 | -0.010 | 0.116 | 0.008 | 0.107 |
| Random block | 0.630 | -0.021 | 0.402 | 0.129 | 0.273 |
| Answer sensitivity | 15.809 | 0.299 | 2.539 | 0.876 | 1.663 |

Compared with the other nominated block on the same task, exchanging the source block reduced the card contrast more in 6 of 6 groups. Subtracting the corresponding unrelated-card effect gives 6 of 6. Exchanging the rule block reduced the net rule contrast more in 8 of 8 whole maps, averaging three starts per map. These small panels are exploratory.

Delete the same block throughout the model. Count successes kept, lost and added compared with the intact 24 lookup pairs, 59 rule tokens and seven complete sets. An activation mask and physical removal produced identical logits for each block. These are first-token diagnostics on unencoded edits. The source file stays intact.

| Removed | Lookup kept | Lost | Added | Rule kept | Lost | Added | Set kept | Lost | Added |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Source block | 0 | 24 | 0 | 43 | 16 | 0 | 2 | 5 | 0 |
| Rule block | 0 | 24 | 0 | 0 | 59 | 0 | 0 | 7 | 0 |
| Weakest block | 22 | 2 | 0 | 45 | 14 | 4 | 2 | 5 | 0 |
| Random block | 0 | 24 | 0 | 11 | 48 | 4 | 0 | 7 | 0 |
| Answer sensitivity | 0 | 24 | 0 | 0 | 59 | 0 | 0 | 7 | 0 |

## Which step fails in a four-statement deduction?

In this [staged test](ACTIVATIONS.md#which-step-prevents-a-complete-deduction-after-compression), each of four possible holders gets its own prompt asking which statements would be true. The model then counts its own rows and uses the totals to pick a holder. A malformed intermediate reply ends the attempt. Direct uses the original puzzle in one call. Each call allows 24 tokens.

Rows and Tables require exact truth values. Valid counts tables with four readable rows. Totals counts four exact counts from the model's own rows. The next two columns isolate counting with the correct rows supplied and selecting a holder with correct counts supplied. Token totals include the runtime's stop accounting, exclude the controls and can be lower when a stage fails.

| File | Rows /384 | Valid /96 | Tables /96 | Totals /96 | Given rows /96 | Given counts /96 | Direct tokens | Staged tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.08B direct refit | 0 | 0 | 0 | 0 | 0 | 96 | 192 | 1,706 |
| 2.08B before refit | 2 | 0 | 0 | 0 | 0 | 96 | 192 | 1,704 |
| 2.69B donor | 0 | 0 | 0 | 0 | 0 | 94 | 192 | 1,152 |
| 3.22B trained Q4 | 26 | 96 | 0 | 0 | 2 | 96 | 192 | 3,188 |
| 120B direct | 19 | 96 | 0 | 0 | 80 | 96 | 192 | 3,072 |

Staged scores the model's final answer. Verified also requires its entire table and counts to be right. Flip requires both replies when the answer changes, Stable when it stays fixed, and All requires all four replies. Missed compares complete groups with the teacher using the same protocol. Long missed uses the earlier 768-token teacher in one call as a separate reference. The 24 groups represent six clue structures.

| File | Protocol | Right /96 | Flip /24 | Stable /24 | All /24 | Missed | Long missed |
|---|---|---:|---:|---:|---:|---:|---:|
| 2.08B direct refit | direct | 19 | 1 | 2 | 0 | 0 | 13 |
| 2.08B direct refit | staged | 0 | 0 | 0 | 0 | 0 | 13 |
| 2.08B direct refit | verified | 0 | 0 | 0 | 0 | 0 | 13 |
| 2.08B before refit | direct | 22 | 1 | 4 | 0 | 0 | 13 |
| 2.08B before refit | staged | 0 | 0 | 0 | 0 | 0 | 13 |
| 2.08B before refit | verified | 0 | 0 | 0 | 0 | 0 | 13 |
| 2.69B donor | direct | 21 | 1 | 3 | 0 | 0 | 13 |
| 2.69B donor | staged | 0 | 0 | 0 | 0 | 0 | 13 |
| 2.69B donor | verified | 0 | 0 | 0 | 0 | 0 | 13 |
| 3.22B trained Q4 | direct | 18 | 3 | 4 | 0 | 0 | 13 |
| 3.22B trained Q4 | staged | 7 | 0 | 1 | 0 | 0 | 13 |
| 3.22B trained Q4 | verified | 0 | 0 | 0 | 0 | 0 | 13 |
| 120B direct | direct | 15 | 3 | 4 | 0 | – | 13 |
| 120B direct | staged | 10 | 0 | 2 | 0 | – | 13 |
| 120B direct | verified | 0 | 0 | 0 | 0 | – | 13 |

## Can a rank-eight down-projection update teach deduction?

The [controlled LoRA test](ACTIVATIONS.md#can-a-small-down-projection-adapter-teach-a-checked-deduction) uses the same 98 verified final answers from the 120B teacher and intermediate targets derived by a deterministic checker. The copy control sees the digit targets in its training prompts. It receives the same unaided tests as the other arms. A valid table has four readable rows. Count tests correct rows supplied by the evaluator. Verified requires every intermediate step and the final choice to be right. Groups require four verified deductions. With longer deliberation on the original puzzles the teacher got 67 of 96 answers and 13 of 24 groups.

The next table concerns direct answers alone. Flip requires both answers when the intervention changes the solution, Stable requires both when it leaves the solution unchanged and All requires both pairs together. Fixed counts groups that received the same legal letter four times even though three different letters are required.

| Model | Direct /96 | Flip /24 | Stable /24 | All /24 | Fixed /24 |
|---|---:|---:|---:|---:|---:|
| No adapter | 19 | 1 | 2 | 0 | 17 |
| 120B short | 15 | 3 | 4 | 0 | 14 |
| Rule block | 34 | 0 | 12 | 0 | 22 |
| Random block | 30 | 0 | 10 | 0 | 22 |
| Rule block, copy control | 30 | 0 | 10 | 0 | 20 |

| Model | Direct /96 | Rows /384 | Valid /96 | Tables /96 | Count /96 | Staged /96 | Verified /96 | Groups /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No adapter | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 120B short | 15 | 19 | 96 | 0 | 80 | 10 | 0 | 0 |
| Rule block | 34 | 18 | 96 | 0 | 5 | 17 | 0 | 0 |
| Random block | 30 | 24 | 96 | 0 | 6 | 24 | 0 | 0 |
| Rule block, copy control | 30 | 48 | 96 | 0 | 0 | 27 | 0 | 0 |

Each full rule map requires 18 correct answers. Lookups require the exact calls, arguments, conclusion and citations. Lost and Added compare individual maps and tool trials with the unchanged base. Teacher lost compares lookup successes with the short-answer teacher. Reading provides both pieces of evidence.

| Model | Rules /288 | Maps /16 | Lost | Added | Lookups /72 | Lost | Added | Teacher lost | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No adapter | 262 | 9 | 0 | 0 | 40 | 0 | 0 | 4 | 13 |
| 120B short | 150 | 0 | 9 | 0 | 8 | 36 | 4 | 0 | 19 |
| Rule block | 261 | 7 | 3 | 1 | 40 | 6 | 6 | 5 | 21 |
| Random block | 241 | 2 | 7 | 0 | 33 | 12 | 5 | 5 | 21 |
| Rule block, copy control | 235 | 2 | 7 | 0 | 24 | 23 | 7 | 8 | 23 |

Each fit trains 692,224 parameters across 26 layers. The runtime adapter stores 1,384,448 half-precision values including zero padding, in addition to the 1,254,497,184-byte base file. GPU buffers include model, adapter, KV cache and compute allocations. Seconds include batched generation for all three tests and supplied-state controls. Missing timing means the deployment test has yet to finish.

| Adapter | Added bytes | Adapter MiB | GPU buffers MiB | Seconds |
|---|---:|---:|---:|---:|
| Rule block | 2,772,672 | 2.64 | 3,099.29 | 22.91 |
| Random block | 2,772,672 | 2.64 | 3,099.29 | 22.38 |
| Rule block, copy control | 2,772,672 | 2.64 | 3,099.29 | 21.68 |

## Can we fold the two protected blocks into a smaller file?

Each [1.71B export](ACTIVATIONS.md#can-the-two-blocks-guide-a-larger-physical-reduction) contains 1,711,438,848 parameters and occupies 1,063,762,848 bytes. Replaced counts changes in membership relative to keeping the first 2,048 channels of each layer. The rank-64 projection retained 98.8% of the full repair's response energy on separate calibration examples, averaging the fractions across layers.

Compare lookup pairs out of 24, rule tokens out of 72 and complete sets out of twelve after direct removal, output repair and actual encoding. Activation masks matched physical cuts before repair. These probes only check the first token.

| File | Replaced | Cut pairs | Rules | Sets | Repair pairs | Rules | Sets | Encoded pairs | Rules | Sets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Protect both blocks | 4299 | 0 | 26 | 0 | 24 | 59 | 7 | 24 | 56 | 6 |
| Answer sensitivity | 0 | 0 | 30 | 1 | 24 | 56 | 6 | 24 | 51 | 4 |
| Matched replacement | 4299 | 0 | 28 | 1 | 24 | 55 | 5 | 24 | 54 | 5 |
| Protect, rank 64 | 4299 | 0 | 26 | 0 | 1 | 29 | 0 | 1 | 29 | 0 |

The deployed runtime gets 24 tokens per reply. Refit rows use [24 additional updates](ACTIVATIONS.md#can-a-post-compression-scale-fit-rescue-complete-decisions) on the same 52 normalization vectors in each smaller file. Compare lost unaided pairs and lookup trials against the short-budget teacher. Lost and Added otherwise refer to the 2.08B parent. Reading supplies both sources.

| File | Pairs /112 | Teacher lost | Games /24 | Maps /16 | Lost | Lookup /72 | Lost | Added | Teacher lost | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.08B before | 1 | 21 | 0 | 9 | 0 | 40 | 0 | 0 | 4 | 13 |
| 120B short | 21 | 0 | 0 | 0 | 9 | 8 | 36 | 4 | 0 | 19 |
| Protect both blocks | 0 | 21 | 0 | 4 | 5 | 11 | 30 | 1 | 8 | 7 |
| Answer sensitivity | 0 | 21 | 0 | 2 | 7 | 6 | 35 | 1 | 8 | 9 |
| Matched replacement | 1 | 21 | 0 | 3 | 7 | 7 | 35 | 2 | 8 | 10 |
| Protect, rank 64 | 1 | 21 | 0 | 0 | 9 | 0 | 40 | 0 | 8 | 0 |
| Protect both blocks, refit | 0 | 21 | 0 | 5 | 4 | 5 | 36 | 1 | 8 | 16 |
| Answer sensitivity, refit | 0 | 21 | 0 | 1 | 8 | 9 | 31 | 0 | 7 | 10 |
| Matched replacement, refit | 0 | 21 | 0 | 3 | 6 | 16 | 29 | 5 | 8 | 8 |

Each unaided column requires both answers in a pair, out of 16. The last two columns compare the identities of all 112 pairs with the starting student.

| File | Balance | Order | Grid | Evidence | Logic | Riddle | Rule | Lost | Added |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.08B before | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 120B short | 0 | 1 | 9 | 3 | 0 | 0 | 8 | 1 | 21 |
| Protect both blocks | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Answer sensitivity | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Matched replacement | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| Protect, rank 64 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| Protect both blocks, refit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Answer sensitivity, refit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Matched replacement, refit | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |

These batched generation times cover the three panels. Buffers sum model, KV cache and compute allocations. The earlier reference used a fresh server for each panel, while each new file ran all panels together. Timing excludes loading and varies with the replies.

| File | GPU buffers MiB | Seconds |
|---|---:|---:|
| 2.08B before | 3,096.7 | 15.7 |
| Protect both blocks | 2,914.8 | 12.9 |
| Answer sensitivity | 2,914.8 | 12.8 |
| Matched replacement | 2,914.8 | 13.0 |
| Protect, rank 64 | 2,914.8 | 12.6 |
| Protect both blocks, refit | 2,914.8 | 14.1 |
| Answer sensitivity, refit | 2,914.8 | 13.8 |
| Matched replacement, refit | 2,914.8 | 13.6 |

## Which action fails after the larger cut?

Replay the [same 96 opening questions](ACTIVATIONS.md#where-does-the-first-action-break) with the same 24-token limit. The 72 tool trials require a catalog request first. Wrong name, Missing and Extra describe the argument after the right verb. Other verb includes an empty reply. Changed counts differences in the recorded parsed first action or length across all 96 openings, including reading controls.

| Model | Correct | Web | Answer | Wrong name | Missing | Extra | Other verb | Timeout | Changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.08B before | 65 | 1 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| 1.71B protected | 32 | 2 | 0 | 21 | 13 | 4 | 0 | 0 | 1 |
| Matched replacement | 23 | 4 | 7 | 36 | 0 | 0 | 2 | 0 | 4 |
| Protected, refit | 20 | 21 | 0 | 21 | 0 | 7 | 3 | 0 | 2 |
| Matched, refit | 54 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 |

Supply correct earlier calls and observations independently before each later response. On 48 trials requiring a second request count the exact month and premature answers. On 24 where the measurement is already visible require the complete answer after one call. With all evidence, test citations, verdict and the whole answer separately. After first requires every later step and All steps includes the first. These are separate teacher-forced prompts. Only the original interactive trials count as autonomous decisions.

| Model | Month /48 | Early /48 | One call /24 | Cites /72 | Verdict /72 | Final /72 | After first /72 | All steps /72 | Read /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.08B before | 36 | 10 | 17 | 69 | 54 | 54 | 48 | 41 | 13 |
| 1.71B protected | 39 | 0 | 11 | 66 | 34 | 34 | 29 | 11 | 7 |
| Matched replacement | 42 | 3 | 11 | 59 | 30 | 30 | 28 | 7 | 10 |
| Protected, refit | 26 | 4 | 10 | 57 | 43 | 42 | 27 | 5 | 16 |
| Matched, refit | 25 | 15 | 11 | 66 | 35 | 35 | 22 | 17 | 8 |

## Can changing names teach a smaller model to request the right record?

All five edits use the same 1.71B file and [verified teacher paths](ACTIVATIONS.md#can-the-student-learn-which-name-to-use). Each full fit updates 52 scale vectors. Two additional files retain six attention and six feed-forward vectors from the new-name fit, selected by individual effects or sampled with a fixed seed.

The two panels each have twelve prompts in six pairs. A pair requires preferring the correct name in both directions. Margin is the mean per-token log probability advantage over the other name. Exact requires every target token to rank first given the correct prefix. Only panel one selected the twelve vectors.

| Scale edit | Exact /12 | Pairs /6 | Margin | New exact /12 | New pairs /6 | New margin |
|---|---:|---:|---:|---:|---:|---:|
| 1.71B protected | 2 | 6 | 1.835 | 3 | 6 | 2.734 |
| Original names | 1 | 6 | 2.001 | 2 | 6 | 2.658 |
| Reassigned names | 2 | 6 | 2.006 | 2 | 6 | 2.843 |
| New names | 5 | 6 | 2.128 | 10 | 6 | 3.199 |
| Selected twelve | 4 | 6 | 2.089 | 5 | 6 | 3.044 |
| Random twelve | 4 | 6 | 1.987 | 5 | 6 | 2.971 |

Each export has 1,711,438,848 parameters in 1,063,762,848 bytes. The table uses the independent runtime at 24 tokens per reply on the earlier tests. Lost and Added compare complete autonomous tool decisions against the 2.08B parent. Teacher lost counts the short-budget teacher's successes that this model missed. Time includes all three panels in the same student run.

| File | Pairs /112 | Games /24 | Rules /288 | Maps /16 | Tools /72 | Lost | Added | Teacher lost | Reading /24 | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.71B protected | 0 | 0 | 242 | 4 | 11 | 30 | 1 | 8 | 7 | 2,914.8 | 12.9 |
| Earlier refit | 0 | 0 | 253 | 5 | 5 | 36 | 1 | 8 | 16 | 2,914.8 | 14.1 |
| Original names | 0 | 0 | 264 | 8 | 16 | 25 | 1 | 7 | 11 | 2,914.8 | 13.7 |
| Reassigned names | 0 | 0 | 243 | 4 | 19 | 24 | 3 | 7 | 8 | 2,914.8 | 14.0 |
| New names | 0 | 0 | 257 | 5 | 20 | 26 | 6 | 8 | 0 | 2,914.8 | 13.8 |
| Selected twelve | 0 | 0 | 242 | 2 | 19 | 25 | 4 | 8 | 5 | 2,914.8 | 13.7 |
| Random twelve | 0 | 0 | 240 | 4 | 18 | 26 | 4 | 8 | 5 | 2,914.8 | 13.8 |

First counts correct initial requests. Enough requires retrieval of all needed evidence. Grounded also requires the correct decision and citations. Tools excludes extra calls. Both counts two correct opposite comparisons for the same subject and condition. On reading controls all evidence is supplied. Answered counts direct answers and Called counts unnecessary lookups. Invalid responses can fall in neither group.

| File | First /72 | Enough /72 | Grounded /72 | Tools /72 | Both /36 | Answered /24 | Called /24 | Grounded /24 | Read /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.71B protected | 32 | 26 | 11 | 11 | 0 | 13 | 2 | 8 | 7 |
| Earlier refit | 19 | 15 | 6 | 5 | 0 | 20 | 2 | 17 | 16 |
| Original names | 36 | 33 | 16 | 16 | 3 | 17 | 1 | 11 | 11 |
| Reassigned names | 44 | 35 | 19 | 19 | 3 | 16 | 1 | 9 | 8 |
| New names | 48 | 44 | 22 | 20 | 2 | 0 | 16 | 7 | 0 |
| Selected twelve | 48 | 41 | 19 | 19 | 0 | 9 | 6 | 8 | 5 |
| Random twelve | 47 | 40 | 18 | 18 | 0 | 10 | 6 | 8 | 5 |

### Different names, assignments and question wording at 24 tokens

All participants can retrieve the same local cards and archived observations. Reading supplies both. Pairs require two correct decisions for opposite comparisons with exactly the required calls. Complete subjects require all three evidence conditions in both directions. Lost and Added compare individual autonomous decisions against the 120B teacher at this budget. A dash means the teacher result is pending.

| File | First /72 | Grounded /72 | Tools /72 | Lost | Added | Pairs /36 | Complete subjects /12 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 54 | 39 | 27 | 0 | 0 | 9 | 0 | 18 |
| 2.08B before | 53 | 17 | 17 | 23 | 13 | 0 | 0 | 10 |
| 1.71B protected | 6 | 3 | 3 | 27 | 3 | 0 | 0 | 9 |
| New names | 18 | 9 | 9 | 23 | 5 | 0 | 0 | 3 |

### Different names, assignments and question wording at 768 tokens

All participants can retrieve the same local cards and archived observations. Reading supplies both. Pairs require two correct decisions for opposite comparisons with exactly the required calls. Complete subjects require all three evidence conditions in both directions. Lost and Added compare individual autonomous decisions against the 120B teacher at this budget. A dash means the teacher result is pending.

| File | First /72 | Grounded /72 | Tools /72 | Lost | Added | Pairs /36 | Complete subjects /12 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 71 | 71 | 71 | 0 | 0 | 35 | 11 | 24 |

## Can a down-projection adapter repair the smaller model?

The [rank-eight comparison](ACTIVATIONS.md#does-lora-work-after-the-larger-cut) uses the 1.71B protected model with 2,048 channels per layer. The original two adapters receive the same teacher paths with new names and update 692,224 values each. Their deployment counts include the zero padding needed by the runtime. Encode again repeats Q3 encoding without training. The merged files contain no separate adapter. The varied-order follow-up moves the supplied target card in the reading lessons and keeps both adapter placements fixed. [Threshold and verdict fits](ACTIVATIONS.md#can-we-repair-the-comparison) use a different map learned directly on this student.

The name probes score a complete first request under supplied prefixes, the two-way preference within each pair, and the average log probability advantage per target token. Compare the two panels with the scale edits above. These are diagnostics before autonomous evaluation.

| File | Parameters | Bytes | Exact /12 | Pairs /6 | Margin | New exact /12 | New pairs /6 | New margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Source LoRA | 1,712,503,808 | 1,065,896,544 | 5 | 6 | 2.261 | 11 | 6 | 3.328 |
| Random LoRA | 1,712,503,808 | 1,065,896,544 | 5 | 6 | 2.207 | 10 | 6 | 3.289 |
| Encode again | 1,711,438,848 | 1,063,762,848 | 1 | 6 | 1.834 | 3 | 6 | 2.735 |
| Source merged | 1,711,438,848 | 1,063,762,848 | 5 | 6 | 2.111 | 6 | 6 | 3.103 |
| Random merged | 1,711,438,848 | 1,063,762,848 | 5 | 6 | 2.054 | 6 | 6 | 3.067 |
| Source, varied order | 1,712,503,808 | 1,065,896,544 | 6 | 6 | 2.237 | 10 | 6 | 3.325 |
| Random, varied order | 1,712,503,808 | 1,065,896,544 | 6 | 6 | 2.219 | 10 | 6 | 3.291 |
| Threshold, random | 1,712,503,808 | 1,065,896,544 | 6 | 6 | 2.232 | 10 | 6 | 3.279 |
| Threshold, mapped | 1,712,503,808 | 1,065,896,544 | 7 | 4 | 2.040 | 8 | 6 | 3.316 |
| Verdict loss, random | 1,712,503,808 | 1,065,896,544 | 5 | 6 | 2.231 | 10 | 6 | 3.230 |
| Verdict loss, mapped | 1,712,503,808 | 1,065,896,544 | 5 | 6 | 2.168 | 8 | 6 | 3.340 |

### Does training the chosen columns change the comparison?

The [four fits](ACTIVATIONS.md#can-we-repair-the-comparison) use counterfactual thresholds on verified records. Verdict loss gives half the final-answer term to picking the correct verdict. Interaction subtracts the control from the relevant comparison. Change and the paired interval compare the reloaded adapter to the same unedited model. Preferred requires the correct direction within YES and NO for all four variants. Hits and Groups require a first token that outranks the full vocabulary. Control requires the correct verdict on all four questions when the direction changes only in the irrelevant note.

| Panel | Fit | Interaction | Change | Interval | Preferred /12 | Hits /48 | Groups /12 | Control /12 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| select | Unedited | +1.271 | +0.000 | +0.000 to +0.000 | 2 | 32 | 2 | 1 |
| select | Threshold, random | +2.319 | +1.048 | +0.982 to +1.124 | 10 | 46 | 10 | 11 |
| select | Threshold, mapped | +0.052 | -1.219 | -1.359 to -1.100 | 0 | 29 | 0 | 6 |
| select | Verdict loss, random | +5.191 | +3.920 | +3.719 to +4.098 | 12 | 48 | 12 | 12 |
| select | Verdict loss, mapped | +2.581 | +1.310 | +1.130 to +1.478 | 11 | 47 | 11 | 12 |
| replicate | Unedited | +0.323 | +0.000 | +0.000 to +0.000 | 0 | 25 | 0 | 1 |
| replicate | Threshold, random | +0.456 | +0.133 | +0.098 to +0.168 | 0 | 31 | 0 | 9 |
| replicate | Threshold, mapped | +0.023 | -0.299 | -0.408 to -0.216 | 0 | 26 | 0 | 4 |
| replicate | Verdict loss, random | +1.021 | +0.698 | +0.595 to +0.807 | 0 | 31 | 0 | 11 |
| replicate | Verdict loss, mapped | +0.525 | +0.202 | +0.115 to +0.283 | 0 | 30 | 0 | 11 |

### Autonomous decisions after the edit at 24 tokens

Grounded requires the evidence, correct citations and verdict. Tools additionally requires exactly the needed calls in order. Lost and Added compare complete tool decisions with the protected 1.71B file. Parent lost and Teacher lost compare with the 2.08B model and 120B teacher at the same budget. Both requires correct decisions under both directions of comparison. New uses changed names, assignments, wording and comparison threshold. A dash means the corresponding teacher run is pending.

| File | Grounded /72 | Tools /72 | Both /36 | Lost | Added | Parent lost | Teacher lost | Read /24 | New grounded /72 | New tools /72 | New teacher lost | New pairs /36 | New read /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Source LoRA | 26 | 26 | 4 | 0 | 15 | 21 | 7 | 5 | 11 | 11 | 23 | 1 | 9 |
| Random LoRA | 28 | 28 | 5 | 0 | 17 | 21 | 7 | 5 | 13 | 12 | 23 | 1 | 10 |
| Encode again | 12 | 12 | 0 | 0 | 1 | 30 | 8 | 7 | 3 | 3 | 27 | 0 | 8 |
| Source merged | 22 | 22 | 0 | 0 | 11 | 25 | 8 | 6 | 8 | 8 | 24 | 0 | 9 |
| Random merged | 22 | 22 | 0 | 0 | 11 | 25 | 8 | 6 | 8 | 7 | 24 | 0 | 8 |
| Source, varied order | 25 | 25 | 3 | 0 | 14 | 22 | 7 | 10 | 11 | 10 | 23 | 1 | 11 |
| Random, varied order | 28 | 26 | 4 | 0 | 15 | 23 | 7 | 10 | 12 | 8 | 23 | 1 | 11 |
| Threshold, random | 26 | 26 | 4 | 0 | 15 | 23 | 8 | 10 | 12 | 8 | 23 | 1 | 11 |
| Threshold, mapped | 24 | 17 | 1 | 5 | 11 | 29 | 6 | 7 | 8 | 5 | 24 | 0 | 11 |
| Verdict loss, random | 30 | 27 | 7 | 1 | 17 | 23 | 6 | 7 | 10 | 8 | 23 | 1 | 10 |
| Verdict loss, mapped | 34 | 24 | 7 | 5 | 18 | 28 | 6 | 5 | 5 | 3 | 26 | 0 | 3 |

For each original comparison pair, count cases where both runs made the required calls in order before the final turn. Count repeated YES or NO, missing verdicts and changed verdicts within that subset. A switch alone does not establish correctness. Each model reaches a different subset.

| File | Reached /36 | Both YES | Both NO | Missing | Switched |
|---|---:|---:|---:|---:|---:|
| 120B | 2 | 0 | 2 | 0 | 0 |
| 2.08B | 26 | 8 | 1 | 2 | 15 |
| 1.71B protected | 12 | 10 | 0 | 2 | 0 |
| Source LoRA | 24 | 18 | 0 | 2 | 4 |
| Random LoRA | 24 | 17 | 0 | 2 | 5 |
| Encode again | 12 | 11 | 0 | 1 | 0 |
| Source merged | 23 | 21 | 0 | 2 | 0 |
| Random merged | 23 | 21 | 0 | 2 | 0 |
| Source, varied order | 24 | 19 | 0 | 2 | 3 |
| Random, varied order | 20 | 14 | 0 | 2 | 4 |
| Threshold, random | 22 | 16 | 0 | 2 | 4 |
| Threshold, mapped | 16 | 5 | 7 | 3 | 1 |
| Verdict loss, random | 18 | 7 | 0 | 4 | 7 |
| Verdict loss, mapped | 18 | 9 | 1 | 1 | 7 |

GPU buffers include any adapter. Time sums batched generation calls for both tool panels. At the short budget it also includes the unaided questions, games, rules and 144 position probes.

| File | Pairs /112 | Games /24 | Rules /288 | Maps /16 | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Source LoRA | 0 | 0 | 252 | 5 | 2,916.78 | 23.9 |
| Random LoRA | 0 | 0 | 256 | 6 | 2,916.78 | 24.2 |
| Encode again | 0 | 0 | 240 | 4 | 2,914.75 | 22.4 |
| Source merged | 0 | 0 | 246 | 4 | 2,914.75 | 22.9 |
| Random merged | 0 | 0 | 242 | 4 | 2,914.75 | 22.8 |
| Source, varied order | 0 | 0 | 257 | 6 | 2,916.78 | 23.9 |
| Random, varied order | 0 | 0 | 259 | 6 | 2,916.78 | 23.9 |
| Threshold, random | 0 | 0 | 264 | 8 | 2,916.78 | 24.5 |
| Threshold, mapped | 0 | 0 | 249 | 7 | 2,916.78 | 24.9 |
| Verdict loss, random | 0 | 0 | 256 | 7 | 2,916.78 | 24.5 |
| Verdict loss, mapped | 0 | 0 | 232 | 2 | 2,916.78 | 23.8 |

## Does the position of the evidence change the first action?

Each [matched pair](ACTIVATIONS.md#does-the-student-expect-the-relevant-card-at-the-end) presents the same measurement and three cards. Change only one slot. Missing requires a request naming the right subject. Present requires an immediate decision and both citations. Count initial responses at 24 tokens. No calls are executed here. All counts are out of 24 for each slot.

| File | Changed slot | Missing, right request | Present, answered | Present, called | Present, correct | Both correct |
|---|---|---:|---:|---:|---:|---:|
| 120B teacher | First | 3 | 20 | 4 | 19 | 2 |
| 120B teacher | Middle | 9 | 7 | 17 | 6 | 2 |
| 120B teacher | Last | 8 | 22 | 2 | 19 | 6 |
| 2.08B before | First | 21 | 15 | 7 | 13 | 11 |
| 2.08B before | Middle | 22 | 21 | 1 | 18 | 16 |
| 2.08B before | Last | 22 | 21 | 1 | 19 | 17 |
| 1.71B protected | First | 12 | 12 | 2 | 6 | 3 |
| 1.71B protected | Middle | 10 | 7 | 6 | 4 | 1 |
| 1.71B protected | Last | 10 | 10 | 2 | 5 | 2 |
| Original names | First | 14 | 16 | 2 | 10 | 5 |
| Original names | Middle | 13 | 13 | 4 | 10 | 4 |
| Original names | Last | 12 | 18 | 1 | 15 | 7 |
| Reassigned names | First | 16 | 17 | 1 | 9 | 6 |
| Reassigned names | Middle | 13 | 19 | 1 | 11 | 6 |
| Reassigned names | Last | 12 | 22 | 0 | 12 | 6 |
| New names | First | 16 | 0 | 16 | 0 | 0 |
| New names | Middle | 16 | 4 | 12 | 2 | 1 |
| New names | Last | 16 | 17 | 3 | 8 | 5 |
| Source LoRA | First | 18 | 11 | 8 | 5 | 4 |
| Source LoRA | Middle | 18 | 17 | 1 | 9 | 8 |
| Source LoRA | Last | 18 | 22 | 0 | 11 | 8 |
| Random LoRA | First | 18 | 11 | 8 | 5 | 4 |
| Random LoRA | Middle | 18 | 13 | 6 | 8 | 7 |
| Random LoRA | Last | 18 | 22 | 0 | 11 | 8 |
| Encode again | First | 12 | 12 | 2 | 6 | 3 |
| Encode again | Middle | 10 | 8 | 4 | 4 | 2 |
| Encode again | Last | 10 | 10 | 2 | 5 | 2 |
| Source merged | First | 18 | 13 | 6 | 6 | 4 |
| Source merged | Middle | 18 | 12 | 6 | 7 | 6 |
| Source merged | Last | 18 | 19 | 0 | 10 | 8 |
| Random merged | First | 18 | 13 | 6 | 6 | 4 |
| Random merged | Middle | 18 | 10 | 8 | 6 | 5 |
| Random merged | Last | 18 | 19 | 0 | 10 | 8 |
| Source, varied order | First | 18 | 22 | 0 | 10 | 8 |
| Source, varied order | Middle | 18 | 22 | 0 | 11 | 8 |
| Source, varied order | Last | 18 | 22 | 0 | 11 | 8 |
| Random, varied order | First | 18 | 18 | 2 | 10 | 8 |
| Random, varied order | Middle | 18 | 19 | 1 | 10 | 8 |
| Random, varied order | Last | 18 | 22 | 0 | 11 | 8 |
| Threshold, random | First | 18 | 22 | 0 | 10 | 8 |
| Threshold, random | Middle | 18 | 18 | 2 | 9 | 7 |
| Threshold, random | Last | 18 | 22 | 0 | 11 | 8 |
| Threshold, mapped | First | 18 | 14 | 6 | 7 | 5 |
| Threshold, mapped | Middle | 16 | 16 | 4 | 9 | 5 |
| Threshold, mapped | Last | 16 | 17 | 3 | 8 | 5 |
| Verdict loss, random | First | 18 | 10 | 8 | 7 | 5 |
| Verdict loss, random | Middle | 18 | 12 | 7 | 8 | 6 |
| Verdict loss, random | Last | 18 | 21 | 0 | 13 | 10 |
| Verdict loss, mapped | First | 18 | 6 | 12 | 5 | 3 |
| Verdict loss, mapped | Middle | 18 | 12 | 6 | 9 | 7 |
| Verdict loss, mapped | Last | 18 | 14 | 5 | 10 | 8 |

## Does the student reach the final action?

Repeat the same 96 opening prompts, crossing the [response marker and system note](ACTIVATIONS.md#can-the-student-open-and-close-its-own-response). Budget is 768 tokens, including three supplied tokens for the closed setting. Each row counts timeouts, completed replies missing a close marker, replies ending at that marker, malformed final actions and parsed actions. A parsed action can still be wrong. The last column compares the parsed action and length with a previous autonomous run under the same open policy with the note, where available.

| File | Start | Note | Limit | Missing | Empty | Malformed | Parsed | Right card /72 | Read /24 | Changed /96 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.08B | Open | Yes | 3 | 93 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2.08B | Open | No | 4 | 92 | 0 | 0 | 0 | 0 | 0 | – |
| 2.08B | Closed | Yes | 0 | 0 | 0 | 6 | 90 | 64 | 7 | – |
| 2.08B | Closed | No | 0 | 0 | 0 | 8 | 88 | 65 | 13 | – |
| 1.71B | Open | Yes | 10 | 86 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B | Open | No | 0 | 96 | 0 | 0 | 0 | 0 | 0 | – |
| 1.71B | Closed | Yes | 0 | 0 | 0 | 84 | 12 | 10 | 0 | – |
| 1.71B | Closed | No | 0 | 0 | 0 | 47 | 49 | 32 | 7 | – |

## Where does the verdict follow the comparison?

For each of twelve records cross two thresholds and two opposite directions. Keep both correct sources available after two requests. In the [matched control](ACTIVATIONS.md#where-does-the-verdict-follow-the-comparison) change the direction only in an unrelated ticket check. Measure the interaction in the log odds of YES over NO. A fixed preference for YES cancels. Exchange the last activation of 256 down-projection inputs in every layer between opposite directions. Base makes no exchange. Quiet uses the smallest absolute derivatives.

Effect is the reduction in relevant interaction less the reduction for the control. The descriptive 95% interval resamples twelve records. Positive counts records with positive effects. The selection panel determined the ranking. Replication changes the year, names and wording. Hits require the winning token across the full vocabulary on relevant questions. Groups require all four. These are one-token interventions.

| Panel | Exchange | Relevant | Control | Effect | Interval | Positive /12 | Hits /48 | Groups /12 |
|---|---|---:|---:|---:|---|---:|---:|---:|
| select | base | +1.379 | +0.108 | +0.000 | +0.000 to +0.000 | 0 | 32 | 2 |
| select | verdict | -0.185 | +0.040 | +1.496 | +1.355 to +1.664 | 12 | 24 | 0 |
| select | random | +1.233 | +0.129 | +0.167 | +0.128 to +0.207 | 12 | 32 | 2 |
| select | quiet | +1.379 | +0.104 | -0.004 | -0.025 to +0.016 | 5 | 32 | 2 |
| replicate | base | +0.327 | +0.004 | +0.000 | +0.000 to +0.000 | 0 | 25 | 0 |
| replicate | verdict | -0.034 | -0.000 | +0.357 | +0.242 to +0.500 | 12 | 23 | 0 |
| replicate | random | +0.303 | +0.010 | +0.030 | +0.009 to +0.051 | 8 | 25 | 0 |
| replicate | quiet | +0.336 | -0.001 | -0.014 | -0.036 to +0.008 | 4 | 25 | 0 |

Subtract the random exchange from the mapped exchange on the same subjects before resampling. A greater effect means both exchanges perturb the comparison by different amounts. This result is conditional on one random placement.

| Panel | Difference | Interval | Mapped larger /12 |
|---|---:|---|---:|
| select | +1.329 | +1.206 to +1.471 | 12 |
| replicate | +0.327 | +0.212 to +0.482 | 12 |

## Can comparison training transfer to a new decision?

In this [offline test](ACTIVATIONS.md#can-the-comparison-transfer-outside-the-catalog) the model has to identify the right unit and apply a threshold. The 128 answerable questions form 64 pairs along each axis. Direction flips the comparison, Value changes the target measurement and Decoy changes only an unrelated reading. Count pairs with both answers correct. Unknown requires abstention when the target is missing. Extra counts abstentions despite enough evidence. Full requires all ten answers in one group. Lost and Added compare individual successes against the 120B teacher under the same reply policy. A dash means pending.

| Tokens | File | Known /128 | Direction /64 | Value /64 | Decoy /64 | Unknown /32 | Extra /128 | Full /16 | Invalid | Limit | Lost | Added |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 120B teacher | 85 | 23 | 23 | 36 | 29 | 0 | 1 | 40 | 0 | 0 | 0 |
| 24 | 3.22B Q4 | 109 | 45 | 45 | 50 | 30 | 0 | 4 | 0 | 0 | 21 | 46 |
| 24 | 3.22B Q3 original | 110 | 46 | 46 | 51 | 30 | 0 | 5 | 0 | 0 | 20 | 46 |
| 24 | 3.22B Q3 nineteen sorted | 110 | 47 | 46 | 51 | 32 | 0 | 7 | 0 | 0 | 17 | 45 |
| 24 | 3.22B Q3 all sorted | 110 | 46 | 46 | 50 | 31 | 0 | 5 | 0 | 0 | 18 | 45 |
| 24 | 2.69B original | 68 | 4 | 4 | 33 | 0 | 0 | 0 | 0 | 0 | 87 | 41 |
| 24 | 2.69B nineteen sorted | 102 | 39 | 39 | 48 | 0 | 0 | 0 | 0 | 0 | 47 | 35 |
| 24 | 2.69B all sorted | 96 | 36 | 36 | 43 | 0 | 0 | 0 | 0 | 0 | 54 | 36 |
| 24 | 2.69B original, refit | 67 | 3 | 3 | 33 | 0 | 0 | 0 | 0 | 0 | 88 | 41 |
| 24 | 2.69B nineteen sorted, refit | 95 | 32 | 31 | 42 | 0 | 0 | 0 | 0 | 0 | 58 | 39 |
| 24 | 2.69B all sorted, refit | 79 | 15 | 15 | 39 | 1 | 0 | 0 | 0 | 0 | 75 | 41 |
| 24 | 2.69B donor | 66 | 2 | 2 | 32 | 0 | 0 | 0 | 0 | 0 | 89 | 41 |
| 24 | 2.08B before scale fit | 60 | 9 | 7 | 26 | 0 | 0 | 0 | 0 | 0 | 76 | 22 |
| 24 | 2.08B energy sort | 58 | 2 | 0 | 28 | 0 | 0 | 0 | 0 | 0 | 89 | 33 |
| 24 | 2.08B | 57 | 4 | 7 | 23 | 0 | 0 | 0 | 0 | 0 | 82 | 25 |
| 24 | 1.71B | 64 | 0 | 0 | 32 | 0 | 0 | 0 | 14 | 0 | 90 | 40 |
| 24 | Source LoRA | 63 | 0 | 0 | 31 | 0 | 0 | 0 | 16 | 0 | 90 | 39 |
| 24 | Random LoRA | 64 | 0 | 0 | 32 | 0 | 0 | 0 | 18 | 0 | 90 | 40 |
| 24 | Source, varied order | 62 | 0 | 0 | 31 | 0 | 0 | 0 | 17 | 0 | 90 | 38 |
| 24 | Random, varied order | 64 | 0 | 0 | 32 | 0 | 0 | 0 | 15 | 0 | 90 | 40 |
| 24 | Threshold, random | 64 | 0 | 0 | 32 | 0 | 0 | 0 | 16 | 0 | 90 | 40 |
| 24 | Threshold, mapped | 56 | 2 | 0 | 27 | 0 | 0 | 0 | 28 | 0 | 89 | 31 |
| 24 | Verdict loss, random | 64 | 0 | 0 | 32 | 0 | 0 | 0 | 10 | 0 | 90 | 40 |
| 24 | Verdict loss, mapped | 65 | 3 | 1 | 32 | 0 | 0 | 0 | 0 | 0 | 87 | 38 |
| 24 | 2.69B Rank eight | 102 | 39 | 38 | 46 | 0 | 0 | 0 | 0 | 0 | 52 | 40 |
| 24 | 2.69B Output shuffle | 102 | 38 | 39 | 47 | 0 | 0 | 0 | 0 | 0 | 48 | 36 |
| 768 | 120B teacher | 128 | 64 | 64 | 64 | 32 | 0 | 16 | 0 | 0 | 0 | 0 |

### Which measurement decisions survived each edit?

We added the intermediate files after observing losses in both smaller models. Compare the same 24-token questions before and after each step. Kept and Lost divide the earlier correct answers. Added counts new successes. The first three columns of counts cover 128 answerable questions and the last three cover 32 missing measurements. Each adapter is compared with its own unadapted file. The 16 groups reuse evidence across questions.

| Before | After | Kept | Lost | Added | Unknown kept | Unknown lost | Unknown added |
|---|---|---:|---:|---:|---:|---:|---:|
| 3.22B Q4 | 3.22B Q3 original | 108 | 1 | 2 | 30 | 0 | 0 |
| 3.22B Q4 | 3.22B Q3 nineteen sorted | 106 | 3 | 4 | 30 | 0 | 2 |
| 3.22B Q4 | 3.22B Q3 all sorted | 106 | 3 | 4 | 29 | 1 | 2 |
| 3.22B Q3 original | 2.69B original | 68 | 42 | 0 | 0 | 30 | 0 |
| 3.22B Q3 nineteen sorted | 2.69B nineteen sorted | 87 | 23 | 15 | 0 | 32 | 0 |
| 3.22B Q3 all sorted | 2.69B all sorted | 85 | 25 | 11 | 0 | 31 | 0 |
| 2.69B original | 2.69B original, refit | 67 | 1 | 0 | 0 | 0 | 0 |
| 2.69B nineteen sorted | 2.69B nineteen sorted, refit | 87 | 15 | 8 | 0 | 0 | 0 |
| 2.69B all sorted | 2.69B all sorted, refit | 67 | 29 | 12 | 0 | 0 | 1 |
| 2.69B original, refit | 2.69B donor | 66 | 1 | 0 | 0 | 0 | 0 |
| 2.69B original, refit | 2.08B before scale fit | 38 | 29 | 22 | 0 | 0 | 0 |
| 2.69B original, refit | 2.08B energy sort | 56 | 11 | 2 | 0 | 0 | 0 |
| 2.08B before scale fit | 2.08B | 51 | 9 | 6 | 0 | 0 | 0 |
| 2.08B | 1.71B | 41 | 16 | 23 | 0 | 0 | 0 |
| 1.71B | Source LoRA | 63 | 1 | 0 | 0 | 0 | 0 |
| 1.71B | Random LoRA | 64 | 0 | 0 | 0 | 0 | 0 |
| 1.71B | Source, varied order | 62 | 2 | 0 | 0 | 0 | 0 |
| 1.71B | Random, varied order | 64 | 0 | 0 | 0 | 0 | 0 |
| 1.71B | Threshold, random | 64 | 0 | 0 | 0 | 0 | 0 |
| 1.71B | Threshold, mapped | 54 | 10 | 2 | 0 | 0 | 0 |
| 1.71B | Verdict loss, random | 64 | 0 | 0 | 0 | 0 | 0 |
| 1.71B | Verdict loss, mapped | 62 | 2 | 3 | 0 | 0 | 0 |
| 2.69B nineteen sorted | 2.69B Rank eight | 93 | 9 | 9 | 0 | 0 | 0 |
| 2.69B nineteen sorted | 2.69B Output shuffle | 98 | 4 | 4 | 0 | 0 | 0 |

## Does the sorting result hold with a new register?

The [new seating test](ACTIVATIONS.md#does-the-sorting-result-hold-in-a-new-setting) always shows two records. Known requires answering a question with enough evidence. Both answers must be right after reversing the direction, changing the requested capacity or changing an unrelated one. Unknown requires recognizing a missing room. Extra counts unwarranted abstentions. Full requires all ten answers in a group. Lost and Added compare with the 120B teacher under the same 24-token policy. A dash means pending.

| File | Known /128 | Direction /64 | Value /64 | Decoy /64 | Unknown /32 | Extra /128 | Full /16 | Invalid | Limit | Lost | Added |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 128 | 64 | 64 | 64 | 30 | 0 | 14 | 0 | 0 | 0 | 0 |
| 3.22B Q3 original | 108 | 49 | 44 | 48 | 30 | 0 | 4 | 0 | 0 | 22 | 2 |
| 3.22B Q3 nineteen sorted | 110 | 51 | 46 | 51 | 32 | 0 | 8 | 0 | 0 | 18 | 2 |
| 3.22B Q3 all sorted | 109 | 50 | 45 | 51 | 31 | 0 | 7 | 0 | 0 | 20 | 2 |
| 2.69B original | 72 | 8 | 8 | 33 | 0 | 0 | 0 | 0 | 0 | 86 | 0 |
| 2.69B nineteen sorted | 90 | 28 | 31 | 39 | 0 | 0 | 0 | 0 | 0 | 68 | 0 |
| 2.69B all sorted | 99 | 37 | 35 | 45 | 0 | 0 | 0 | 0 | 0 | 59 | 0 |
| 2.69B Rank eight | 95 | 33 | 32 | 42 | 1 | 0 | 0 | 0 | 0 | 62 | 0 |
| 2.69B Output shuffle | 86 | 25 | 22 | 38 | 1 | 0 | 0 | 0 | 0 | 71 | 0 |
| 2.08B | 64 | 0 | 0 | 32 | 0 | 0 | 0 | 0 | 0 | 94 | 0 |
| 1.71B | 64 | 0 | 0 | 32 | 0 | 0 | 0 | 0 | 0 | 94 | 0 |

## Can a low-rank prediction replace discarded outputs?

Using [eight prompt positions](ACTIVATIONS.md#can-the-uncut-model-predict-what-the-first-cut-discarded) per example, we fit rank-eight adapters to predict the contribution of the channels removed after sorting 19 layers. On 72 separate calibration prompts, the aligned prediction reduced mean squared residual error by 54.9% relative to zero correction, averaged as a fraction within each layer. Shuffling its output coordinates gave a reduction of -54.5%. This diagnostic uses the intact inputs at each layer.

Both deployments use the same 2.69B file. Lost in cut counts the 3.22B sorted parent's successes lost in the unadapted cut. Restored counts those recovered. Further losses count previously correct answers in the unadapted cut that became wrong. New counts successes neither original file achieved. Each panel has 160 questions. GPU buffers include the model, cache, computation and any adapter. Seconds cover one batched generation pass excluding startup.

| Panel | Edit | Parameters | Bytes | GPU MiB | Seconds | Lost in cut | Restored | Further losses | New |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Measurements | Cut | 2,692,905,984 | 1,572,387,744 | 3,407.87 | 2.66 | 55 | 0 | 0 | 0 |
| Measurements | Rank eight | 2,694,822,912 | 1,576,225,376 | 3,411.53 | 2.88 | 55 | 9 | 9 | 0 |
| Measurements | Output shuffle | 2,694,822,912 | 1,576,225,376 | 3,411.53 | 2.87 | 55 | 4 | 4 | 0 |
| Rooms | Cut | 2,692,905,984 | 1,572,387,744 | 3,407.87 | 2.01 | 61 | 0 | 0 | 0 |
| Rooms | Rank eight | 2,694,822,912 | 1,576,225,376 | 3,411.53 | 2.15 | 61 | 13 | 8 | 1 |
| Rooms | Output shuffle | 2,694,822,912 | 1,576,225,376 | 3,411.53 | 2.15 | 61 | 10 | 14 | 1 |

## Can restoring four layers help recognize missing evidence?

The [layer intervention](ACTIVATIONS.md#which-missing-channels-support-recognizing-absent-evidence) selects layers on parcel questions and tests the same choices on new assignments. The contrast is the shift in the log odds of UNKNOWN versus YES and NO between a missing entry and an irrelevant change. Count top tokens with the expected leading space, extra abstentions on answerable questions, groups of six correct tokens and three copying controls. These probes change internal weights temporarily. They do not measure complete generated answers or file size.

| Split | Intervention | Contrast | Known /48 | Absent /24 | Extra /48 | Groups /12 | Copy /3 |
|---|---|---:|---:|---:|---:|---:|---:|
| Parcels | Intact | +12.666 | 48 | 24 | 0 | 12 | 3 |
| Parcels | Cut | +12.746 | 48 | 14 | 0 | 3 | 3 |
| Parcels | Top four | +17.190 | 48 | 24 | 0 | 12 | 3 |
| Parcels | Bottom four | +9.658 | 48 | 1 | 0 | 0 | 3 |
| Parcels | Random four | +12.041 | 48 | 19 | 0 | 7 | 3 |
| Parcels | Remove top four | +11.024 | 48 | 24 | 0 | 12 | 3 |
| Assignments | Intact | +9.853 | 48 | 24 | 0 | 12 | 3 |
| Assignments | Cut | +7.189 | 48 | 0 | 0 | 0 | 3 |
| Assignments | Top four | +10.231 | 48 | 14 | 0 | 2 | 3 |
| Assignments | Bottom four | +3.892 | 48 | 0 | 0 | 0 | 3 |
| Assignments | Random four | +6.877 | 48 | 0 | 0 | 0 | 3 |
| Assignments | Remove top four | +7.586 | 48 | 18 | 0 | 7 | 3 |

Layers are numbered from zero. The table below uses only the selection data. Each intervention restores one full feed-forward layer in the 2.69B cut.

| Layer | Change in contrast | Known /48 | Absent /24 | Extra /48 | Groups /12 | Selected in |
|---:|---:|---:|---:|---:|---:|---|
| 0 | +0.022 | 48 | 14 | 0 | 3 | – |
| 1 | +0.200 | 48 | 14 | 0 | 3 | – |
| 2 | +0.315 | 48 | 12 | 0 | 0 | – |
| 3 | -1.349 | 48 | 10 | 0 | 1 | Bottom four |
| 4 | +0.273 | 48 | 14 | 0 | 3 | – |
| 5 | +1.842 | 48 | 22 | 0 | 10 | Top four |
| 6 | -0.399 | 48 | 13 | 0 | 2 | – |
| 7 | -0.375 | 48 | 11 | 0 | 1 | Random four |
| 8 | -1.134 | 48 | 3 | 0 | 0 | Bottom four |
| 9 | -0.337 | 48 | 17 | 0 | 6 | – |
| 10 | +1.617 | 48 | 20 | 0 | 8 | Top four |
| 11 | +0.387 | 48 | 10 | 0 | 0 | – |
| 12 | -0.151 | 48 | 16 | 0 | 4 | – |
| 13 | -0.425 | 48 | 20 | 0 | 8 | Bottom four |
| 14 | +0.127 | 48 | 17 | 0 | 5 | Random four |
| 15 | -0.519 | 48 | 15 | 0 | 4 | Bottom four |
| 16 | -0.224 | 48 | 16 | 0 | 4 | Random four |
| 17 | +0.715 | 48 | 14 | 0 | 3 | Top four, Random four |
| 18 | +0.197 | 48 | 16 | 0 | 4 | – |
| 19 | -0.247 | 48 | 13 | 0 | 2 | – |
| 20 | +0.407 | 48 | 14 | 0 | 3 | Top four |
| 21 | +0.059 | 48 | 14 | 0 | 3 | – |
| 22 | +0.121 | 48 | 14 | 0 | 3 | – |
| 23 | +0.010 | 48 | 14 | 0 | 3 | – |
| 24 | -0.080 | 48 | 14 | 0 | 3 | – |
| 25 | +0.041 | 48 | 16 | 0 | 4 | – |

## Can we protect a decision by moving capacity between layers?

The [deployment test](ACTIVATIONS.md#can-selective-restoration-work-at-the-original-cuts-parameter-count) starts from the 19-layer ordering. Add restores all deleted blocks in four layers. Move restores those layers and removes the same number of blocks elsewhere. Extra cut only removes the same 36 blocks without restoring any layers. High and low refer to the four largest and smallest effects measured on parcel prompts. Random is a single seeded placement. The restored layers include their original empty channels. The test uses 24 tokens per reply and reuses development problems.

The cut with a scalar width ran in the stock runtime. We verified that the file using an array of identical widths had the same tensor bytes. The separate runtime reproduced the recorded responses on all five panels exactly.

Each of the first two panels has 128 answerable questions, 32 missing records and 16 groups. A group needs ten correct replies. Tools requires both the correct calls and the cited answer in the changed catalog. Both requires that in both directions. Reading supplies the evidence. Maps require 18 correct rule answers. Unaided counts paired reasoning problems. Games count wins.

| File | Measured | Absent | Groups | Rooms | Absent | Groups | Tools /72 | Both /36 | Reading /24 | Maps /16 | Unaided /112 | Games /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 85 | 29 | 1 | 128 | 30 | 14 | 27 | 9 | 18 | 0 | 21 | 0 |
| Cut, stock | 102 | 0 | 0 | 90 | 0 | 0 | 0 | 0 | 4 | 0 | 1 | 0 |
| Cut, array | 102 | 0 | 0 | 90 | 0 | 0 | 0 | 0 | 4 | 0 | 1 | 0 |
| Intact | 110 | 32 | 7 | 111 | 32 | 8 | 0 | 0 | 16 | 7 | 7 | 0 |
| Extra cut only | 100 | 0 | 0 | 83 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Move, high | 78 | 0 | 0 | 80 | 0 | 0 | 0 | 0 | 4 | 0 | 1 | 0 |
| Move, low | 110 | 0 | 0 | 102 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 0 |
| Move, random | 79 | 1 | 0 | 94 | 13 | 0 | 0 | 0 | 6 | 0 | 1 | 0 |
| Add, high | 93 | 0 | 0 | 83 | 0 | 0 | 0 | 0 | 7 | 0 | 4 | 0 |
| Add, low | 108 | 0 | 0 | 105 | 0 | 0 | 0 | 0 | 12 | 0 | 1 | 0 |
| Add, random | 79 | 0 | 0 | 94 | 21 | 0 | 0 | 0 | 6 | 0 | 2 | 0 |

### Which earlier successes did the allocation lose?

First compare to the 120B teacher, then to the unmodified cut with array widths when available. Count earlier wins that failed, even when the model gained an equal number of different wins. The two evidence panels here include missing records.

| File | Teacher measurements | Rooms | Tools | Maps | Unaided | Games | Cut measurements | Rooms | Tools | Maps | Unaided | Games |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cut, stock | 47 | 68 | 27 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, array | 47 | 68 | 27 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Intact | 17 | 17 | 27 | 0 | 16 | 0 | 15 | 8 | 0 | 0 | 0 | 0 |
| Extra cut only | 49 | 75 | 27 | 0 | 21 | 0 | 7 | 17 | 0 | 0 | 1 | 0 |
| Move, high | 76 | 78 | 27 | 0 | 21 | 0 | 35 | 21 | 0 | 0 | 1 | 0 |
| Move, low | 42 | 56 | 27 | 0 | 21 | 0 | 6 | 7 | 0 | 0 | 1 | 0 |
| Move, random | 75 | 53 | 27 | 0 | 21 | 0 | 35 | 14 | 0 | 0 | 1 | 0 |
| Add, high | 61 | 75 | 27 | 0 | 17 | 0 | 20 | 18 | 0 | 0 | 0 | 0 |
| Add, low | 42 | 53 | 27 | 0 | 20 | 0 | 1 | 7 | 0 | 0 | 1 | 0 |
| Add, random | 75 | 45 | 27 | 0 | 19 | 0 | 34 | 12 | 0 | 0 | 0 | 0 |

### What does moving the channels cost?

Stored parameters include the padding column counts across all three projections. GPU memory sums the reported model, compute and cache buffers. Seconds time one batched run of all five panels, excluding model startup and tool execution. Reply lengths vary. The array format requires a per-layer loader for this architecture in our local runtime.

| File | Parameters | Of which padding | File bytes | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|
| Cut, stock | 2,692,905,984 | 0 | 1,572,387,744 | 3,407.87 | 18.87 |
| Cut, array | 2,692,905,984 | 0 | 1,572,387,872 | 3,407.87 | 18.74 |
| Intact | 3,244,981,248 | 23,003,136 | 1,858,489,248 | 3,689.79 | 21.93 |
| Extra cut only | 2,607,971,328 | 0 | 1,528,372,256 | 3,365.89 | 24.28 |
| Move, high | 2,692,905,984 | 3,538,944 | 1,572,387,872 | 3,416.94 | 19.31 |
| Move, low | 2,692,905,984 | 3,538,944 | 1,572,387,872 | 3,416.94 | 19.12 |
| Move, random | 2,692,905,984 | 3,538,944 | 1,572,387,872 | 3,416.94 | 18.28 |
| Add, high | 2,777,840,640 | 3,538,944 | 1,616,403,488 | 3,458.92 | 19.02 |
| Add, low | 2,777,840,640 | 3,538,944 | 1,616,403,488 | 3,458.92 | 18.95 |
| Add, random | 2,777,840,640 | 3,538,944 | 1,616,403,488 | 3,458.92 | 19.09 |

## Which layer allocations retain reasoning with time to deliberate?

Use the [same 768-token policy](ACTIVATIONS.md#can-selective-restoration-work-at-the-original-cuts-parameter-count) for all students. The teacher ends its own reasoning. The students reserve space for an answer. Each pair requires both solutions. Base losses use the 1.71B unadapted reference for its own family and the 2.69B cut elsewhere. The runs cover the same 112 pairs and 24 interactive games. The runtime changes with the variable widths. [LoRA runs](ACTIVATIONS.md#can-a-four-layer-lora-substitute-for-a-full-restoration) use the stock cut and include the adapter in GPU buffers. Worked steps and Answers only train new adapters on [paired exercises and checked teacher decisions](ACTIVATIONS.md#can-short-calculations-repair-deliberation). Batched seconds exclude model startup.

| File | Pairs /112 | Teacher pairs lost | Base pairs lost | Games /24 | Teacher games lost | Base games lost | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 95 | 0 | 0 | 24 | 0 | 0 | – | 1044.0 |
| Intact | 61 | 36 | 2 | 20 | 4 | 0 | 3,689.79 | 365.8 |
| Cut | 14 | 81 | 0 | 0 | 24 | 0 | 3,407.87 | 348.6 |
| Move, high | 15 | 80 | 11 | 0 | 24 | 0 | 3,416.94 | 344.5 |
| Move, random | 14 | 81 | 9 | 0 | 24 | 0 | 3,416.94 | 369.2 |
| Move, low | 19 | 76 | 10 | 0 | 24 | 0 | 3,416.94 | 334.1 |
| Worked, prefixed | 0 | 95 | 14 | 0 | 24 | 0 | 3,411.53 | 63.5 |
| Worked steps | 22 | 73 | 9 | 0 | 24 | 0 | 3,411.53 | 46.8 |
| Answers only | 3 | 94 | 13 | 0 | 24 | 0 | 3,411.53 | 6.3 |
| Answers, prefixed | 0 | 95 | 14 | 0 | 24 | 0 | 3,411.53 | 6.5 |
| Selected six | 23 | 72 | 9 | 0 | 24 | 0 | 3,411.53 | 45.6 |
| Single, midpoint | 24 | 71 | 9 | 0 | 24 | 0 | 3,411.53 | 41.7 |
| Single, sensitivity | 15 | 80 | 11 | 0 | 24 | 0 | 3,411.53 | 29.2 |
| Single, quiet | 21 | 74 | 9 | 0 | 24 | 0 | 3,411.53 | 48.4 |
| Mapped, protected | 23 | 72 | 10 | 0 | 24 | 0 | 3,411.53 | 34.7 |
| Mapped, open | 21 | 74 | 9 | 0 | 24 | 0 | 3,411.53 | 35.8 |
| Random, protected | 20 | 75 | 10 | 0 | 24 | 0 | 3,411.53 | 36.4 |
| Quiet, protected | 16 | 79 | 11 | 0 | 24 | 0 | 3,411.53 | 51.3 |
| 1.71B, trained steps | 1 | 94 | 0 | 0 | 24 | 0 | 2,916.78 | 56.3 |
| 1.71B, trained answers | 0 | 95 | 0 | 0 | 24 | 0 | 2,916.78 | 4.7 |
| 1.71B, answer sites | 1 | 94 | 0 | 0 | 24 | 0 | 2,916.78 | 70.1 |
| 1.71B, reverse signal | 0 | 95 | 0 | 0 | 24 | 0 | 2,916.78 | 69.5 |
| 1.71B, digit mean | 1 | 94 | 0 | 0 | 24 | 0 | 2,916.78 | 286.5 |
| Cut, paired change | 13 | 82 | 7 | 0 | 24 | 0 | 3,411.53 | 369.2 |
| Cut, pair average | 20 | 75 | 6 | 0 | 24 | 0 | 3,411.53 | 325.6 |
| Cut, full residual | 21 | 75 | 5 | 0 | 24 | 0 | 3,411.53 | 333.6 |
| Cut, restore request responses | 18 | 77 | 9 | 0 | 24 | 0 | 3,411.53 | 58.8 |
| Cut, restore average response | 19 | 76 | 9 | 0 | 24 | 0 | 3,411.53 | 63.1 |
| Cut, protect verdicts | 18 | 77 | 9 | 0 | 24 | 0 | 3,411.53 | 35.4 |
| Intact, teacher after work | 31 | 65 | 6 | 8 | 16 | 0 | 3,694.36 | 124.6 |
| Cut, teacher after work | 18 | 77 | 9 | 0 | 24 | 0 | 3,411.53 | 40.1 |
| Intact, both orders | 29 | 67 | 7 | 8 | 16 | 0 | 3,694.36 | 127.1 |
| Cut, both orders | 22 | 73 | 9 | 0 | 24 | 0 | 3,411.53 | 34.4 |
| Refit then cut, both orders | 22 | 73 | 10 | 0 | 24 | 0 | 3,411.53 | 36.8 |
| Intact, work difference | 49 | 48 | 3 | 13 | 11 | 0 | 3,694.36 | 360.5 |
| Intact, half difference | 43 | 53 | 5 | 8 | 16 | 0 | 3,694.36 | 259.4 |
| Intact, reversed difference | 13 | 82 | 9 | 0 | 24 | 0 | 3,694.36 | 41.2 |
| Intact, scaled down | 38 | 57 | 5 | 11 | 13 | 0 | 3,694.36 | 222.8 |
| Intact, rotated change | 28 | 67 | 6 | 8 | 16 | 0 | 3,694.36 | 163.7 |
| Cut, work difference | 21 | 74 | 8 | 0 | 24 | 0 | 3,411.53 | 126.8 |
| Cut, locally fitted repair | 14 | 82 | 11 | 0 | 24 | 0 | 3,411.53 | 300.9 |
| Local 2.69B, rank sites | 18 | 77 | 10 | 0 | 24 | 0 | 3,411.53 | 213.3 |
| Local 2.69B, size control | 15 | 80 | 7 | 0 | 24 | 0 | 3,411.53 | 250.3 |
| 1.71B unadapted | 0 | 95 | 0 | 0 | 24 | 0 | 2,914.75 | 268.7 |
| 1.71B, paired | 1 | 94 | 0 | 0 | 24 | 0 | 2,916.78 | 128.2 |
| 2.69B, matched error | 14 | 81 | 6 | 1 | 23 | 0 | 3,407.87 | 377.9 |
| 2.69B, local only | 17 | 79 | 9 | 0 | 24 | 0 | 3,407.87 | 334.0 |
| 2.69B, rotated error | 10 | 85 | 9 | 0 | 24 | 0 | 3,407.87 | 375.4 |
| 2.69B, block scales | 22 | 74 | 5 | 0 | 24 | 0 | 3,407.87 | 349.8 |
| 2.69B, row scales | 25 | 72 | 6 | 0 | 24 | 0 | 3,407.87 | 336.5 |
| 2.69B, shifted scales | 11 | 86 | 9 | 0 | 24 | 0 | 3,407.87 | 333.9 |
| 2.69B, 14B writer | 22 | 74 | 9 | 0 | 24 | 0 | 3,407.87 | 311.8 |

| File | Arithmetic /16 | Ordering /16 | Coordinates /16 | Corrections /16 | Logic /16 | Riddles /16 | Grid rule /16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 16 | 16 | 16 | 16 | 14 | 14 | 3 |
| Intact | 16 | 14 | 15 | 12 | 0 | 1 | 3 |
| Cut | 3 | 0 | 6 | 3 | 0 | 0 | 2 |
| Move, high | 0 | 1 | 9 | 5 | 0 | 0 | 0 |
| Move, random | 5 | 0 | 6 | 3 | 0 | 0 | 0 |
| Move, low | 0 | 3 | 11 | 5 | 0 | 0 | 0 |
| Worked, prefixed | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Worked steps | 0 | 11 | 6 | 5 | 0 | 0 | 0 |
| Answers only | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| Answers, prefixed | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Selected six | 1 | 6 | 7 | 9 | 0 | 0 | 0 |
| Single, midpoint | 0 | 11 | 6 | 7 | 0 | 0 | 0 |
| Single, sensitivity | 0 | 8 | 5 | 2 | 0 | 0 | 0 |
| Single, quiet | 0 | 10 | 6 | 5 | 0 | 0 | 0 |
| Mapped, protected | 0 | 10 | 6 | 6 | 1 | 0 | 0 |
| Mapped, open | 0 | 6 | 6 | 9 | 0 | 0 | 0 |
| Random, protected | 0 | 10 | 6 | 4 | 0 | 0 | 0 |
| Quiet, protected | 0 | 9 | 6 | 1 | 0 | 0 | 0 |
| 1.71B, trained steps | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| 1.71B, trained answers | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, answer sites | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| 1.71B, reverse signal | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, digit mean | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| Cut, paired change | 3 | 1 | 4 | 4 | 0 | 0 | 1 |
| Cut, pair average | 6 | 2 | 6 | 4 | 0 | 0 | 2 |
| Cut, full residual | 4 | 1 | 8 | 6 | 0 | 0 | 2 |
| Cut, restore request responses | 0 | 7 | 6 | 5 | 0 | 0 | 0 |
| Cut, restore average response | 0 | 8 | 6 | 5 | 0 | 0 | 0 |
| Cut, protect verdicts | 0 | 8 | 6 | 4 | 0 | 0 | 0 |
| Intact, teacher after work | 6 | 7 | 8 | 9 | 0 | 0 | 1 |
| Cut, teacher after work | 0 | 8 | 6 | 4 | 0 | 0 | 0 |
| Intact, both orders | 5 | 7 | 8 | 8 | 0 | 0 | 1 |
| Cut, both orders | 0 | 10 | 6 | 6 | 0 | 0 | 0 |
| Refit then cut, both orders | 0 | 11 | 6 | 5 | 0 | 0 | 0 |
| Intact, work difference | 11 | 9 | 15 | 10 | 0 | 1 | 3 |
| Intact, half difference | 10 | 7 | 16 | 8 | 0 | 1 | 1 |
| Intact, reversed difference | 1 | 4 | 4 | 3 | 0 | 0 | 1 |
| Intact, scaled down | 7 | 7 | 15 | 9 | 0 | 0 | 0 |
| Intact, rotated change | 4 | 6 | 10 | 8 | 0 | 0 | 0 |
| Cut, work difference | 0 | 2 | 5 | 13 | 0 | 0 | 1 |
| Cut, locally fitted repair | 1 | 0 | 4 | 6 | 1 | 0 | 2 |
| Local 2.69B, rank sites | 5 | 2 | 4 | 7 | 0 | 0 | 0 |
| Local 2.69B, size control | 7 | 0 | 8 | 0 | 0 | 0 | 0 |
| 1.71B unadapted | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, paired | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| 2.69B, matched error | 2 | 1 | 3 | 7 | 0 | 0 | 1 |
| 2.69B, local only | 2 | 1 | 8 | 4 | 0 | 0 | 2 |
| 2.69B, rotated error | 1 | 3 | 4 | 2 | 0 | 0 | 0 |
| 2.69B, block scales | 1 | 4 | 12 | 2 | 0 | 0 | 3 |
| 2.69B, row scales | 1 | 3 | 11 | 6 | 0 | 0 | 4 |
| 2.69B, shifted scales | 0 | 0 | 7 | 1 | 0 | 0 | 3 |
| 2.69B, 14B writer | 2 | 1 | 9 | 9 | 0 | 0 | 1 |

### Which teacher successes did each edit recover?

Using the 2.69B cut as a common reference here, Restored counts pairs that the cut missed but the teacher and intact student solved. Beyond intact counts teacher wins both students missed. Lost counts pairs that both the teacher and the cut solved but the edit missed. Other gains count pairs the teacher and the cut both missed. All results are on the same development set.

| File | Restored | Beyond intact | Lost | Other gains |
|---|---:|---:|---:|---:|
| Intact | 47/47 | 0/34 | 2 | 2 |
| Cut | 0/47 | 0/34 | 0 | 0 |
| Move, high | 10/47 | 2/34 | 11 | 0 |
| Move, random | 7/47 | 2/34 | 9 | 0 |
| Move, low | 13/47 | 2/34 | 10 | 0 |
| Worked, prefixed | 0/47 | 0/34 | 14 | 0 |
| Worked steps | 13/47 | 4/34 | 9 | 0 |
| Answers only | 0/47 | 0/34 | 13 | 2 |
| Answers, prefixed | 0/47 | 0/34 | 14 | 0 |
| Selected six | 15/47 | 3/34 | 9 | 0 |
| Single, midpoint | 14/47 | 5/34 | 9 | 0 |
| Single, sensitivity | 10/47 | 2/34 | 11 | 0 |
| Single, quiet | 13/47 | 3/34 | 9 | 0 |
| Mapped, protected | 13/47 | 6/34 | 10 | 0 |
| Mapped, open | 11/47 | 5/34 | 9 | 0 |
| Random, protected | 12/47 | 4/34 | 10 | 0 |
| Quiet, protected | 11/47 | 2/34 | 11 | 0 |
| 1.71B, trained steps | 1/47 | 0/34 | 14 | 0 |
| 1.71B, trained answers | 0/47 | 0/34 | 14 | 0 |
| 1.71B, answer sites | 1/47 | 0/34 | 14 | 0 |
| 1.71B, reverse signal | 0/47 | 0/34 | 14 | 0 |
| 1.71B, digit mean | 0/47 | 1/34 | 14 | 0 |
| Cut, paired change | 5/47 | 1/34 | 7 | 0 |
| Cut, pair average | 9/47 | 3/34 | 6 | 0 |
| Cut, full residual | 8/47 | 3/34 | 5 | 1 |
| Cut, restore request responses | 9/47 | 4/34 | 9 | 0 |
| Cut, restore average response | 10/47 | 4/34 | 9 | 0 |
| Cut, protect verdicts | 10/47 | 3/34 | 9 | 0 |
| Intact, teacher after work | 18/47 | 4/34 | 6 | 1 |
| Cut, teacher after work | 10/47 | 3/34 | 9 | 0 |
| Intact, both orders | 17/47 | 4/34 | 7 | 1 |
| Cut, both orders | 12/47 | 5/34 | 9 | 0 |
| Refit then cut, both orders | 14/47 | 4/34 | 10 | 0 |
| Intact, work difference | 32/47 | 4/34 | 3 | 2 |
| Intact, half difference | 28/47 | 5/34 | 5 | 1 |
| Intact, reversed difference | 6/47 | 2/34 | 9 | 0 |
| Intact, scaled down | 25/47 | 4/34 | 5 | 0 |
| Intact, rotated change | 17/47 | 3/34 | 6 | 0 |
| Cut, work difference | 11/47 | 4/34 | 8 | 0 |
| Cut, locally fitted repair | 7/47 | 3/34 | 11 | 1 |
| Local 2.69B, rank sites | 11/47 | 3/34 | 10 | 0 |
| Local 2.69B, size control | 8/47 | 0/34 | 7 | 0 |
| 1.71B unadapted | 0/47 | 0/34 | 14 | 0 |
| 1.71B, paired | 0/47 | 0/34 | 13 | 0 |
| 2.69B, matched error | 4/47 | 2/34 | 6 | 0 |
| 2.69B, local only | 9/47 | 2/34 | 9 | 1 |
| 2.69B, rotated error | 5/47 | 0/34 | 9 | 0 |
| 2.69B, block scales | 12/47 | 0/34 | 5 | 1 |
| 2.69B, row scales | 13/47 | 2/34 | 6 | 2 |
| 2.69B, shifted scales | 4/47 | 0/34 | 9 | 2 |
| 2.69B, 14B writer | 12/47 | 4/34 | 9 | 1 |

### Did the student finish thinking before the deadline?

The 224 individual replies exclude game turns. Tokens include the controller's inserted answer boundary. Closed means the student emitted its own closing marker. Limit means it had used 741 tokens without closing. Early means it had already emitted an end token instead. In the latter two cases the controller supplied a closing marker and answer prefix, leaving up to 24 tokens for the final response. Unfinished counts missing or incomplete final replies across all paths. The teacher uses a separate native stopping policy.

| File | Correct /224 | Mean tokens | Closed | Limit | Early | Unfinished |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 196 | 389.6 | – | – | – | 26 |
| Intact | 136 | 646.0 | 92 | 132 | 0 | 1 |
| Cut | 51 | 692.6 | 28 | 192 | 4 | 4 |
| Move, high | 51 | 721.3 | 19 | 204 | 1 | 7 |
| Move, random | 50 | 653.0 | 46 | 170 | 8 | 2 |
| Move, low | 58 | 722.3 | 15 | 207 | 2 | 4 |
| Worked, prefixed | 0 | 33.7 | 217 | 2 | 5 | 0 |
| Worked steps | 58 | 39.6 | 218 | 3 | 3 | 0 |
| Answers only | 36 | 4.9 | 224 | 0 | 0 | 0 |
| Answers, prefixed | 0 | 7.5 | 224 | 0 | 0 | 0 |
| Selected six | 66 | 42.5 | 211 | 4 | 9 | 0 |
| Single, midpoint | 63 | 37.0 | 220 | 3 | 1 | 0 |
| Single, sensitivity | 52 | 26.7 | 194 | 1 | 29 | 0 |
| Single, quiet | 58 | 42.5 | 208 | 4 | 12 | 0 |
| Mapped, protected | 62 | 33.4 | 220 | 2 | 2 | 0 |
| Mapped, open | 54 | 36.4 | 218 | 3 | 3 | 0 |
| Random, protected | 58 | 32.5 | 221 | 2 | 1 | 0 |
| Quiet, protected | 55 | 43.3 | 216 | 5 | 3 | 0 |
| 1.71B, trained steps | 21 | 36.4 | 186 | 3 | 35 | 0 |
| 1.71B, trained answers | 23 | 4.2 | 224 | 0 | 0 | 0 |
| 1.71B, answer sites | 23 | 68.5 | 170 | 13 | 41 | 5 |
| 1.71B, reverse signal | 18 | 68.8 | 155 | 13 | 56 | 0 |
| 1.71B, digit mean | 25 | 320.0 | 90 | 85 | 49 | 51 |
| Cut, paired change | 48 | 704.5 | 23 | 197 | 4 | 1 |
| Cut, pair average | 69 | 665.7 | 47 | 177 | 0 | 0 |
| Cut, full residual | 65 | 674.5 | 42 | 182 | 0 | 0 |
| Cut, restore request responses | 58 | 45.3 | 216 | 5 | 3 | 0 |
| Cut, restore average response | 58 | 48.4 | 215 | 6 | 3 | 0 |
| Cut, protect verdicts | 56 | 32.7 | 221 | 2 | 1 | 0 |
| Intact, teacher after work | 81 | 104.8 | 209 | 15 | 0 | 0 |
| Cut, teacher after work | 55 | 35.9 | 219 | 4 | 1 | 0 |
| Intact, both orders | 75 | 117.4 | 205 | 18 | 1 | 0 |
| Cut, both orders | 62 | 32.0 | 222 | 2 | 0 | 0 |
| Refit then cut, both orders | 61 | 35.4 | 218 | 2 | 4 | 0 |
| Intact, work difference | 112 | 372.0 | 162 | 62 | 0 | 1 |
| Intact, half difference | 108 | 231.8 | 180 | 41 | 3 | 0 |
| Intact, reversed difference | 47 | 33.8 | 220 | 2 | 2 | 0 |
| Intact, scaled down | 99 | 182.0 | 197 | 24 | 3 | 0 |
| Intact, rotated change | 75 | 135.9 | 191 | 23 | 10 | 0 |
| Cut, work difference | 54 | 81.2 | 131 | 10 | 83 | 0 |
| Cut, locally fitted repair | 52 | 242.7 | 102 | 41 | 81 | 0 |
| Local 2.69B, rank sites | 54 | 165.6 | 58 | 25 | 141 | 0 |
| Local 2.69B, size control | 57 | 226.0 | 62 | 46 | 116 | 2 |
| 1.71B unadapted | 5 | 343.5 | 0 | 96 | 128 | 12 |
| 1.71B, paired | 11 | 145.5 | 0 | 38 | 186 | 6 |
| 2.69B, matched error | 51 | 697.8 | 31 | 193 | 0 | 0 |
| 2.69B, local only | 53 | 672.2 | 49 | 175 | 0 | 2 |
| 2.69B, rotated error | 43 | 664.9 | 50 | 174 | 0 | 1 |
| 2.69B, block scales | 66 | 680.1 | 42 | 182 | 0 | 0 |
| 2.69B, row scales | 67 | 669.5 | 48 | 176 | 0 | 2 |
| 2.69B, shifted scales | 43 | 679.0 | 39 | 185 | 0 | 3 |
| 2.69B, 14B writer | 66 | 696.9 | 34 | 190 | 0 | 5 |

### Can a lifted adapter keep the intact model's reasoning and games?

The files use the same 768-token policy with the same adapter active throughout, including the games. Lost counts successes dropped from that reference. Recovered counts teacher wins the intact model missed. Other gains count successes outside both references.

| File | Test | Correct | Teacher kept | Teacher lost | Intact lost | Recovered | Other gains |
|---|---|---:|---:|---:|---:|---:|---:|
| Intact | Pairs /112 | 61 | 59 | 36 | 0 | 0 | 0 |
| Intact | Games /24 | 20 | 20 | 4 | 0 | 0 | 0 |
| Cut | Pairs /112 | 14 | 14 | 81 | 49 | 2 | 0 |
| Cut | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, mapped | Pairs /112 | 23 | 23 | 72 | 45 | 7 | 0 |
| Cut, mapped | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, random sites | Pairs /112 | 20 | 20 | 75 | 46 | 5 | 0 |
| Cut, random sites | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, paired change | Pairs /112 | 13 | 13 | 82 | 49 | 1 | 0 |
| Cut, paired change | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, pair average | Pairs /112 | 20 | 20 | 75 | 45 | 4 | 0 |
| Cut, pair average | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, full residual | Pairs /112 | 21 | 20 | 75 | 44 | 4 | 0 |
| Cut, full residual | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, restore request responses | Pairs /112 | 18 | 18 | 77 | 48 | 5 | 0 |
| Cut, restore request responses | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, restore average response | Pairs /112 | 19 | 19 | 76 | 47 | 5 | 0 |
| Cut, restore average response | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, protect verdicts | Pairs /112 | 18 | 18 | 77 | 47 | 4 | 0 |
| Cut, protect verdicts | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Intact, teacher after work | Pairs /112 | 31 | 30 | 65 | 35 | 5 | 0 |
| Intact, teacher after work | Games /24 | 8 | 8 | 16 | 12 | 0 | 0 |
| Cut, teacher after work | Pairs /112 | 18 | 18 | 77 | 47 | 4 | 0 |
| Cut, teacher after work | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Intact, both orders | Pairs /112 | 29 | 28 | 67 | 37 | 5 | 0 |
| Intact, both orders | Games /24 | 8 | 8 | 16 | 12 | 0 | 0 |
| Cut, both orders | Pairs /112 | 22 | 22 | 73 | 45 | 6 | 0 |
| Cut, both orders | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Refit then cut, both orders | Pairs /112 | 22 | 22 | 73 | 44 | 5 | 0 |
| Refit then cut, both orders | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Intact, work difference | Pairs /112 | 49 | 47 | 48 | 16 | 4 | 0 |
| Intact, work difference | Games /24 | 13 | 13 | 11 | 7 | 0 | 0 |
| Intact, half difference | Pairs /112 | 43 | 42 | 53 | 23 | 5 | 0 |
| Intact, half difference | Games /24 | 8 | 8 | 16 | 12 | 0 | 0 |
| Intact, reversed difference | Pairs /112 | 13 | 13 | 82 | 50 | 2 | 0 |
| Intact, reversed difference | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Intact, scaled down | Pairs /112 | 38 | 38 | 57 | 27 | 4 | 0 |
| Intact, scaled down | Games /24 | 11 | 11 | 13 | 9 | 0 | 0 |
| Intact, rotated change | Pairs /112 | 28 | 28 | 67 | 37 | 4 | 0 |
| Intact, rotated change | Games /24 | 8 | 8 | 16 | 12 | 0 | 0 |
| Cut, work difference | Pairs /112 | 21 | 21 | 74 | 45 | 5 | 0 |
| Cut, work difference | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Cut, locally fitted repair | Pairs /112 | 14 | 13 | 82 | 51 | 4 | 0 |
| Cut, locally fitted repair | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Local 2.69B, rank sites | Pairs /112 | 18 | 18 | 77 | 46 | 3 | 0 |
| Local 2.69B, rank sites | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |
| Local 2.69B, size control | Pairs /112 | 15 | 15 | 80 | 46 | 0 | 0 |
| Local 2.69B, size control | Games /24 | 0 | 0 | 24 | 20 | 0 | 0 |

### Did the tool update end reasoning too soon?

We paired individual answers from the intact base with each update on the same 224 questions. Shorter counts decreases in generated tokens. Both closed means both students emitted their own closing marker. Limit to closed means that only the base needed the deadline controller to end its work. These comparisons describe the answers after the fact. They cannot establish that extra time would have recovered a lost answer.

| File | Outcome | Questions | Shorter | Base median | Edited median | Both closed | Limit to closed |
|---|---|---:|---:|---:|---:|---:|---:|
| Intact, both orders | Kept | 69 | 69 | 636 | 18 | 40 | 29 |
| Intact, both orders | Lost | 67 | 66 | 609 | 37 | 40 | 25 |
| Intact, both orders | Gained | 6 | 6 | 746 | 17 | 2 | 4 |
| Intact, both orders | Neither | 82 | 69 | 747 | 52.5 | 9 | 56 |
| Intact, work difference | Kept | 105 | 98 | 562 | 183 | 66 | 32 |
| Intact, work difference | Lost | 31 | 28 | 746 | 172 | 14 | 14 |
| Intact, work difference | Gained | 7 | 6 | 746 | 229 | 3 | 2 |
| Intact, work difference | Neither | 81 | 38 | 747 | 746 | 6 | 25 |
| Intact, half difference | Kept | 96 | 96 | 549.5 | 85.5 | 61 | 32 |
| Intact, half difference | Lost | 40 | 35 | 746 | 95.5 | 16 | 19 |
| Intact, half difference | Gained | 12 | 9 | 746 | 378.5 | 4 | 3 |
| Intact, half difference | Neither | 76 | 50 | 747 | 342.5 | 7 | 38 |
| Intact, reversed difference | Kept | 44 | 44 | 744.5 | 17 | 22 | 22 |
| Intact, reversed difference | Lost | 92 | 92 | 597.5 | 23 | 59 | 33 |
| Intact, reversed difference | Gained | 3 | 3 | 746 | 14 | 0 | 3 |
| Intact, reversed difference | Neither | 85 | 83 | 747 | 20 | 11 | 70 |
| Intact, scaled down | Kept | 90 | 90 | 549.5 | 65 | 56 | 31 |
| Intact, scaled down | Lost | 46 | 46 | 746 | 64 | 22 | 23 |
| Intact, scaled down | Gained | 9 | 9 | 746 | 101 | 3 | 6 |
| Intact, scaled down | Neither | 79 | 59 | 747 | 239 | 8 | 48 |
| Intact, rotated change | Kept | 70 | 70 | 613.5 | 24.5 | 42 | 27 |
| Intact, rotated change | Lost | 66 | 65 | 627 | 40.5 | 28 | 27 |
| Intact, rotated change | Gained | 5 | 5 | 746 | 17 | 2 | 2 |
| Intact, rotated change | Neither | 83 | 67 | 747 | 63 | 9 | 54 |

### Did the repair recover the same reasoning problems the tool update lost?

Compare each repair to its own tool adapter trained on both card orders at selected layers. The locally fitted rows use the adapter trained at reduced width. The transferred rows use the wide adapter after removing the same channels. Missed counts wins of the unadapted base at that width lost to its adapter. Restored counts those exact wins regained. New counts wins absent from both. Dropped counts successes of the original adapter lost after repair. The teacher columns count the corresponding subset also solved by the 120B model.

| File | Test | Missed | Restored | Teacher among restored | New | Dropped | Teacher among dropped | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Intact, work difference | Pairs /112 | 37 | 27 | 26 | 1 | 8 | 8 | 49 |
| Intact, work difference | Games /24 | 12 | 7 | 7 | 0 | 2 | 2 | 13 |
| Intact, half difference | Pairs /112 | 37 | 19 | 19 | 2 | 7 | 7 | 43 |
| Intact, half difference | Games /24 | 12 | 4 | 4 | 0 | 4 | 4 | 8 |
| Intact, reversed difference | Pairs /112 | 37 | 3 | 3 | 0 | 19 | 18 | 13 |
| Intact, reversed difference | Games /24 | 12 | 0 | 0 | 0 | 8 | 8 | 0 |
| Intact, scaled down | Pairs /112 | 37 | 15 | 15 | 0 | 6 | 5 | 38 |
| Intact, scaled down | Games /24 | 12 | 4 | 4 | 0 | 1 | 1 | 11 |
| Intact, rotated change | Pairs /112 | 37 | 5 | 5 | 0 | 6 | 5 | 28 |
| Intact, rotated change | Games /24 | 12 | 3 | 3 | 0 | 3 | 3 | 8 |
| Cut, work difference | Pairs /112 | 10 | 3 | 3 | 8 | 12 | 12 | 21 |
| Cut, work difference | Games /24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, locally fitted repair | Pairs /112 | 9 | 3 | 3 | 7 | 18 | 18 | 14 |
| Cut, locally fitted repair | Games /24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Do the two narrow repairs lose the same problems?

Both parents must solve the same pair before the two repairs. A shared loss requires both repairs to fail that pair. Closed counts shared losses where both repaired files closed their own work on both questions. This excludes premature end tokens and the deadline controller as necessary explanations for those losses.

| Family | Both parents correct | Both lost | Teacher among losses | Closed |
|---|---:|---:|---:|---:|
| balance | 0 | 0 | 0 | 0 |
| order | 10 | 9 | 9 | 5 |
| grid | 6 | 2 | 2 | 1 |
| evidence | 4 | 0 | 0 | 0 |
| logic | 0 | 0 | 0 | 0 |
| riddle | 0 | 0 | 0 | 0 |
| rule | 0 | 0 | 0 | 0 |
| All | 20 | 11 | 11 | 6 |

### Would choosing among existing answers be enough?

This diagnostic uses the answer key after generation. Whole counts teacher pairs solved by at least one listed file. Separate allows a different file for each question. The seven skill columns count teacher pairs missed even with separate choices. Games require one file to win the whole game. This measures coverage of recorded answers only. A new decode or weight edit could change it.

The local comparison includes the narrow adapter and its repair. Five files adds the narrow base and the two transferred versions. Three files includes the wider base, its adapter and its repair. These groups differ in size. The two panels use different problem counts.

| Panel | Files | Teacher pairs | Whole | Separate | Balance | Order | Grid | Evidence | Logic | Riddle | Rule | Teacher games kept |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First | 2.69B local | 95 | 31 | 31 | 15 | 6 | 8 | 6 | 13 | 14 | 2 | 0 / 24 |
| First | 2.69B five files | 95 | 43 | 46 | 12 | 4 | 5 | 0 | 13 | 14 | 1 | 0 / 24 |
| First | 3.22B three files | 95 | 65 | 65 | 0 | 1 | 0 | 1 | 14 | 12 | 2 | 20 / 24 |
| Second | 3.22B three files | 48 | 34 | 34 | 0 | 0 | 0 | 0 | 7 | 6 | 1 | 11 / 12 |

One and Two count games reaching that many valid, distinct button tests. A win also requires the exact final sequence. A failed final response can reflect either reasoning or output format.

| Panel | File | Games | One | Two | Won |
|---|---|---:|---:|---:|---:|
| First | 120B teacher | 24 | 24 | 24 | 24 |
| First | Cut, both orders | 24 | 18 | 18 | 0 |
| First | Cut, locally fitted repair | 24 | 24 | 22 | 0 |
| First | Cut | 24 | 24 | 15 | 0 |
| First | Refit then cut, both orders | 24 | 18 | 18 | 0 |
| First | Cut, work difference | 24 | 24 | 24 | 0 |
| First | Intact | 24 | 24 | 24 | 20 |
| First | Intact, both orders | 24 | 24 | 24 | 8 |
| First | Intact, work difference | 24 | 24 | 24 | 13 |
| Second | 120B teacher | 12 | 12 | 12 | 12 |
| Second | Cut | 12 | 12 | 10 | 0 |
| Second | Intact | 12 | 12 | 12 | 10 |
| Second | Intact, both orders | 12 | 12 | 12 | 6 |
| Second | Intact, work difference | 12 | 12 | 12 | 7 |

### Can the same four layers restore ordering in different files?

For the local 2.69B adapter we [restored one layer at a time](ACTIVATIONS.md#can-we-restore-ordering-without-undoing-the-rest-of-a-repair). Selection used eight training chains. Each score is the change in log odds of the right letter against its paired alternative, averaged over both directions. The four highest combined scores determine the layers for every file.

| Layer | Write change | Read change | Mean change | Selected |
|---:|---:|---:|---:|---|
| 0 | +0.014 | -0.008 | +0.003 |  |
| 1 | -0.332 | +1.730 | +0.699 | Yes |
| 2 | +0.039 | +0.094 | +0.066 |  |
| 3 | -0.020 | +0.141 | +0.061 |  |
| 4 | -0.021 | +0.238 | +0.108 |  |
| 5 | +0.006 | +0.105 | +0.056 |  |
| 6 | +0.096 | +0.145 | +0.120 |  |
| 7 | +0.398 | +0.375 | +0.387 | Yes |
| 8 | +0.033 | +0.113 | +0.073 |  |
| 9 | +0.188 | +0.211 | +0.199 | Yes |
| 10 | +0.092 | +0.125 | +0.108 |  |
| 11 | +0.193 | +0.164 | +0.179 | Yes |
| 12 | +0.012 | +0.031 | +0.021 |  |
| 13 | +0.115 | +0.020 | +0.067 |  |
| 14 | +0.039 | +0.090 | +0.064 |  |
| 15 | +0.193 | +0.020 | +0.106 |  |
| 16 | +0.002 | +0.012 | +0.007 |  |
| 17 | +0.193 | +0.047 | +0.120 |  |
| 18 | +0.117 | -0.004 | +0.057 |  |
| 19 | +0.141 | +0.020 | +0.080 |  |
| 20 | +0.023 | +0.008 | +0.016 |  |
| 21 | +0.061 | +0.043 | +0.052 |  |
| 22 | +0.033 | -0.008 | +0.013 |  |
| 23 | +0.238 | +0.035 | +0.137 |  |
| 24 | +0.021 | -0.008 | +0.007 |  |
| 25 | -0.020 | -0.008 | -0.014 |  |

For each file the size control uses four other layers chosen by the norms of their effective weight changes. Size is the combined Frobenius norm of the restored changes. Mismatch is the largest relative norm difference after pairing layers by size. Bytes include the deployed model and one adapter.

| File | Restored layers | Size | Mismatch | Total bytes |
|---|---|---:|---:|---:|
| Local 2.69B, rank sites | 1, 7, 9, 11 | 0.438 | 0.0% | 1,576,225,376 |
| Local 2.69B, size control | 6, 10, 12, 25 | 0.429 | 3.5% | 1,576,225,376 |

The sixteen new seven-person chains give three probes. Write changes the clues and supplies the common start of the ordering. Read changes the requested rank and supplies the ordering. Immediate closes the work field before the answer without supplying an ordering. Each cell gives mean paired log odds and the number of pairs where both correct next tokens beat the entire vocabulary. These are assisted decisions.

| File | Write /16 | Read /16 | Immediate /16 |
|---|---:|---:|---:|
| Cut, both orders | +5.047 / 13 | +4.896 / 13 | -0.121 / 0 |
| Cut, locally fitted repair | +4.654 / 15 | +0.514 / 1 | -0.023 / 0 |
| Local 2.69B, rank sites | +4.844 / 13 | +3.480 / 11 | -0.041 / 0 |
| Local 2.69B, size control | +4.952 / 15 | +0.906 / 1 | -0.021 / 0 |

Autonomous results use the original 112 pairs and 24 games. Missed counts ordering pairs the original adapter solved and its repair lost. Regained counts exact recoveries. New counts ordering successes absent from both. Dropped compares with the repair before restoration. Teacher among dropped covers all families. Teacher lost is the total gap after restoration, counting each missed teacher success.

| File | Regained | Missed | New | Order dropped | Other dropped | Teacher among dropped | Teacher lost | Games /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local 2.69B, rank sites | 2 | 10 | 0 | 0 | 8 | 7 | 77 | 0 |
| Local 2.69B, size control | 0 | 10 | 0 | 0 | 11 | 10 | 80 | 0 |

### Which successes used the answer controller?

Both closed counts solved pairs where the student ended its own work on both questions. Early means at least one question emitted an end-of-sequence token during work and the controller reopened it for a final answer. Deadline covers the remaining solved pairs with a forced close. These are recorded paths, with no new generation. Both early is a subset of Early. The last column counts teacher pairs in Both closed.

| File | Solved /112 | Both closed | Early | Deadline | Both early | Teacher kept with both closed |
|---|---:|---:|---:|---:|---:|---:|
| Cut, both orders | 22 | 22 | 0 | 0 | 0 | 22 |
| Cut, locally fitted repair | 14 | 4 | 9 | 1 | 5 | 4 |
| Local 2.69B, rank sites | 18 | 2 | 16 | 0 | 12 | 2 |
| Local 2.69B, size control | 15 | 0 | 15 | 0 | 15 | 0 |
| Refit then cut, both orders | 22 | 22 | 0 | 0 | 0 | 22 |
| Cut, work difference | 21 | 15 | 6 | 0 | 2 | 15 |
| Intact, both orders | 29 | 29 | 0 | 0 | 0 | 28 |
| Intact, work difference | 49 | 44 | 0 | 5 | 0 | 44 |

### Does the signed repair generalize to new reasoning pairs and games?

We [fixed a second set](ACTIVATIONS.md#does-the-recovery-repeat-on-new-numbers-and-games) with eight pairs per family and twelve games. Each pair requires both answers. A new instance uses the same generator and difficulty. No tools, supplied work or reference answers are available during generation. The 768-token limit applies to each question and game turn. Mean tokens excludes games. Seconds sum batched model calls, excluding loading. GPU buffers cover the student server.

| File | Right /112 | Pairs /56 | Teacher pairs kept | Games /12 | Teacher wins kept | Mean tokens | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 98 | 48 | 48 | 12 | 12 | 390.4 | – | 571.1 |
| Intact | 70 | 33 | 32 | 10 | 10 | 655.4 | 3,689.79 | 188.0 |
| Intact, both orders | 36 | 13 | 13 | 6 | 6 | 137.3 | 3,694.36 | 80.2 |
| Intact, work difference | 59 | 25 | 24 | 7 | 7 | 391.4 | 3,694.36 | 194.9 |
| Cut | 23 | 5 | 4 | 0 | 0 | 688.4 | 3,407.87 | 184.8 |

Each cell gives correct pairs out of eight followed by teacher successes lost in that family. Dashes indicate a pending reference.

| File | Balance | Order | Grid | Evidence | Logic | Riddle | Rule |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 8 / 0 | 8 / 0 | 8 / 0 | 8 / 0 | 7 / 0 | 7 / 0 | 2 / 0 |
| Intact | 8 / 0 | 7 / 1 | 8 / 0 | 7 / 1 | 0 / 7 | 1 / 6 | 2 / 1 |
| Intact, both orders | 1 / 7 | 2 / 6 | 5 / 3 | 5 / 3 | 0 / 7 | 0 / 7 | 0 / 2 |
| Intact, work difference | 3 / 5 | 5 / 3 | 8 / 0 | 6 / 2 | 0 / 7 | 1 / 6 | 2 / 1 |
| Cut | 0 / 8 | 0 / 8 | 1 / 7 | 3 / 5 | 0 / 7 | 0 / 7 | 1 / 2 |

Counts show the left file alone, both and the right file alone on identical tasks. The change is the right minus left pair count. Descriptive 95% intervals resample eight pairs within each family 5,000 times, keeping the two questions and both models together. This does not estimate uncertainty on new families.

| Left | Right | Pairs | Games | Change /56 | Interval |
|---|---|---:|---:|---:|---:|
| Intact | Cut | 28 / 5 / 0 | 10 / 0 / 0 | -28 | -33 to -23 |
| Intact | Intact, work difference | 10 / 23 / 2 | 3 / 7 / 0 | -8 | -13 to -2 |
| Intact, both orders | Intact, work difference | 1 / 12 / 13 | 3 / 3 / 4 | +12 | +6 to +18 |

### How many teacher misses came at the token limit?

The 120B teacher uses its native ending. The students can reserve time for an answer. Capped pairs contain an unfinished teacher answer at 768 tokens. Complete misses have two finished replies. The last two columns count successes by the repaired 3.22B student in those categories. All capped questions remain failures in the main test.

| Panel | Pairs | Teacher correct | Capped questions | Capped pairs | Complete misses | Student solved capped | Student solved complete misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 112 | 95 | 26 | 15 | 2 | 2 | 0 |
| Second | 56 | 48 | 13 | 7 | 1 | 1 | 0 |

## Can short calculations help after the first cut?

We [trained new adapters](ACTIVATIONS.md#can-short-calculations-repair-deliberation) on 512 exercises and 320 decisions from checked 120B runs. Both versions learn to close the work field and give a final answer. Worked steps also learns a short synthetic calculation. The [free generation and game results](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) use a different set and wording.

Each adapter adds 1,916,928 parameters and 3,837,632 bytes to the same packed model. All 26 feed-forward down projections receive rank-eight updates. The two training objectives see different numbers of tokens.

The following checks supply the common prefix before the first differing token of the calculation or of the final answer after immediate closure. Both requires that the next token rank first for both questions. Margin is the mean difference between logits for the correct token and its paired alternative. A model can favor one alternative while predicting neither. Difficulty four and six each use 16 new pairs with the training wording.

| File | Difficulty | Calculation both /16 | Margin | Answer both /16 | Margin |
|---|---:|---:|---:|---:|---:|
| Cut | 4 | 11 | +5.71 | 0 | +0.14 |
| Cut | 6 | 13 | +5.73 | 1 | +0.61 |
| Worked, prefixed | 4 | 16 | +10.45 | 0 | -0.06 |
| Worked, prefixed | 6 | 16 | +9.75 | 1 | +0.30 |
| Worked steps | 4 | 16 | +10.97 | 2 | -0.06 |
| Worked steps | 6 | 16 | +10.04 | 0 | +0.42 |
| Answers only | 4 | 12 | +5.14 | 0 | +0.01 |
| Answers only | 6 | 14 | +4.69 | 1 | +0.04 |
| Answers, prefixed | 4 | 12 | +5.38 | 2 | -0.00 |
| Answers, prefixed | 6 | 14 | +4.95 | 1 | +0.03 |

### How often did the output prefix spoil exact answers?

We accidentally taught the prefixed models to emit the literal text `Response:` after the closing token. The parser treats this as part of the answer. Cleaned removes that exact leading label and a space once, after generation. Strict is the official result. The corrected fits use a single closing token. No game actions or tool decisions are rescored.

| File | Prefixed /224 | Strict /224 | Cleaned /224 | Strict pairs /112 | Cleaned pairs /112 |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 0 | 196 | 196 | 95 | 95 |
| Intact | 0 | 136 | 136 | 61 | 61 |
| Cut | 0 | 51 | 51 | 14 | 14 |
| Worked, prefixed | 217 | 0 | 61 | 0 | 23 |
| Worked steps | 0 | 58 | 58 | 22 | 22 |
| Answers only | 0 | 36 | 36 | 3 | 3 |
| Answers, prefixed | 224 | 0 | 33 | 0 | 3 |

## Did calculation training preserve tool decisions at 24 tokens?

Each run uses the same changed catalog and archived observations through MCP. Complete requires the correct decision and citations using precisely the required calls. Both counts complete decisions in both directions. Reading supplies the evidence. Base losses use the unadapted 1.71B model for its own family and the 2.69B cut elsewhere. The teacher scores come from the original catalog comparison. Here we reload the student controls and run the catalog alone. Seconds include model calls only.

| File | First /72 | Complete /72 | Both /36 | Reading /24 | Teacher lost | Base lost | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 54 | 27 | 9 | 18 | 0 | 0 | – | – |
| 2.69B, matched error | 0 | 0 | 0 | 11 | 27 | 0 | 3,407.87 | 3.32 |
| 2.69B, local only | 0 | 0 | 0 | 17 | 27 | 0 | 3,407.87 | 3.29 |
| 2.69B, rotated error | 0 | 0 | 0 | 15 | 27 | 0 | 3,407.87 | 3.32 |
| 2.69B, block scales | 0 | 0 | 0 | 8 | 27 | 0 | 3,407.87 | 5.91 |
| 2.69B, row scales | 0 | 0 | 0 | 17 | 27 | 0 | 3,407.87 | 3.33 |
| 2.69B, shifted scales | 0 | 0 | 0 | 15 | 27 | 0 | 3,407.87 | 4.15 |
| 2.69B, 14B writer | 0 | 0 | 0 | 17 | 27 | 0 | 3,407.87 | 3.27 |
| 2.69B, 14B other premise | 0 | 0 | 0 | 17 | 27 | 0 | 3,407.87 | 3.26 |
| 2.69B, 3B writer | 0 | 0 | 0 | 17 | 27 | 0 | 3,407.87 | 3.27 |
| 2.69B, response fit | 0 | 0 | 0 | 17 | 27 | 0 | 3,407.87 | 3.30 |
| 2.69B, suppress response | 0 | 0 | 0 | 17 | 27 | 0 | 3,407.87 | 3.29 |
| 2.69B, reverse response | 0 | 0 | 0 | 17 | 27 | 0 | 3,407.87 | 3.29 |
| Cut | 0 | 0 | 0 | 4 | 27 | 0 | 3,407.87 | 3.35 |
| Intact | 0 | 0 | 0 | 16 | 27 | 0 | 3,689.79 | 5.34 |
| Worked, prefixed | 34 | 10 | 1 | 14 | 24 | 0 | 3,411.53 | 6.95 |
| Worked steps | 42 | 17 | 4 | 12 | 17 | 0 | 3,411.53 | 8.51 |
| Answers only | 48 | 16 | 2 | 4 | 22 | 0 | 3,411.53 | 8.37 |
| Answers, prefixed | 34 | 9 | 1 | 12 | 26 | 0 | 3,411.53 | 7.81 |
| 1.71B unadapted | 6 | 3 | 0 | 9 | 27 | 0 | 2,914.75 | 4.13 |
| 1.71B, paired | 0 | 0 | 0 | 2 | 27 | 3 | 2,916.78 | 4.00 |
| 1.71B, ordinary | 0 | 0 | 0 | 2 | 27 | 3 | 2,916.78 | 3.99 |
| 1.71B, reversed | 3 | 1 | 0 | 1 | 27 | 2 | 2,916.78 | 4.16 |
| Selected six | 43 | 17 | 5 | 15 | 16 | 0 | 3,411.53 | 9.08 |
| Random six | 42 | 17 | 3 | 11 | 18 | 0 | 3,411.53 | 8.55 |
| Quiet six | 44 | 18 | 5 | 5 | 16 | 0 | 3,411.53 | 9.79 |
| Rank-eight mean | 46 | 16 | 3 | 16 | 21 | 0 | 3,411.53 | 7.77 |
| Single, midpoint | 39 | 18 | 4 | 11 | 18 | 0 | 3,411.53 | 8.12 |
| Single, sensitivity | 33 | 16 | 3 | 15 | 21 | 0 | 3,411.53 | 7.88 |
| Single, quiet | 42 | 17 | 4 | 11 | 17 | 0 | 3,411.53 | 8.86 |
| Mapped, protected | 57 | 24 | 6 | 5 | 9 | 0 | 3,411.53 | 9.48 |
| Mapped, open | 51 | 20 | 7 | 2 | 12 | 0 | 3,411.53 | 10.54 |
| Random, protected | 69 | 26 | 5 | 1 | 7 | 0 | 3,411.53 | 9.68 |
| Quiet, protected | 69 | 25 | 4 | 3 | 8 | 0 | 3,411.53 | 9.19 |
| 1.71B, trained steps | 8 | 4 | 0 | 9 | 26 | 0 | 2,916.78 | 4.48 |
| 1.71B, trained answers | 15 | 6 | 0 | 9 | 25 | 1 | 2,916.78 | 4.80 |
| 1.71B, paired change | 6 | 3 | 0 | 10 | 27 | 0 | 2,916.78 | 4.48 |
| 1.71B, pair average | 6 | 0 | 0 | 0 | 27 | 3 | 2,916.78 | 3.17 |
| 1.71B, full residual | 6 | 0 | 0 | 0 | 27 | 3 | 2,916.78 | 3.17 |
| 1.71B, weighted contrasts | 5 | 0 | 0 | 0 | 27 | 3 | 2,916.78 | 4.01 |
| 1.71B, rotated contrasts | 0 | 0 | 0 | 0 | 27 | 3 | 2,916.78 | 4.27 |
| 1.71B, answer sites | 12 | 5 | 0 | 9 | 26 | 0 | 2,916.78 | 4.57 |
| 1.71B, reverse signal | 7 | 4 | 0 | 8 | 26 | 0 | 2,916.78 | 4.36 |
| 1.71B, digit mean | 7 | 1 | 0 | 9 | 27 | 2 | 2,916.78 | 4.72 |
| 1.75B, fitted input | 8 | 4 | 0 | 9 | 26 | 0 | 2,943.55 | 4.76 |
| 1.75B, wider block | 8 | 4 | 0 | 9 | 26 | 0 | 2,943.55 | 4.79 |
| 1.75B, shuffled input | 7 | 4 | 0 | 9 | 26 | 0 | 2,943.55 | 4.47 |
| 1.75B, requantized block | 8 | 4 | 0 | 9 | 26 | 0 | 2,943.55 | 4.81 |
| 1.71B, rank nine control | 8 | 4 | 0 | 9 | 26 | 0 | 2,917.04 | 4.67 |
| 1.71B, remove match | 8 | 4 | 0 | 9 | 26 | 0 | 2,917.04 | 4.63 |
| 1.71B, remove sign control | 8 | 4 | 0 | 9 | 26 | 0 | 2,917.04 | 4.82 |
| 1.71B, double match | 8 | 4 | 0 | 9 | 26 | 0 | 2,917.04 | 4.69 |
| 1.71B, double sign control | 8 | 4 | 0 | 9 | 26 | 0 | 2,917.04 | 4.86 |
| Intact, lifted | 25 | 9 | 1 | 8 | 21 | 0 | 3,694.36 | 12.51 |
| Intact, half | 0 | 0 | 0 | 15 | 27 | 0 | 3,694.36 | 7.90 |
| Intact, shuffled | 0 | 0 | 0 | 17 | 27 | 0 | 3,694.36 | 3.96 |
| Intact, random sites | 20 | 7 | 2 | 8 | 23 | 0 | 3,694.36 | 11.38 |
| Intact, align and protect | 31 | 9 | 1 | 2 | 20 | 0 | 3,694.36 | 11.56 |
| Intact, preserve lookup | 30 | 9 | 1 | 3 | 20 | 0 | 3,694.36 | 11.71 |
| Intact, align only | 43 | 18 | 6 | 3 | 16 | 0 | 3,694.36 | 13.74 |
| Intact, exchanged targets | 0 | 0 | 0 | 9 | 27 | 0 | 3,694.36 | 6.62 |
| Parcel, inferred | 0 | 0 | 0 | 8 | 27 | 0 | 3,411.53 | 3.73 |
| Parcel, supplied | 0 | 0 | 0 | 7 | 27 | 0 | 3,411.53 | 3.67 |
| Parcel, random sites | 0 | 0 | 0 | 6 | 27 | 0 | 3,411.53 | 4.07 |
| Cut, weighted contrasts | 0 | 0 | 0 | 7 | 27 | 0 | 3,411.53 | 3.80 |
| Cut, rotated contrasts | 0 | 0 | 0 | 0 | 27 | 0 | 3,411.53 | 4.54 |
| Cut, paired change | 0 | 0 | 0 | 4 | 27 | 0 | 3,411.53 | 3.56 |
| Cut, pair average | 0 | 0 | 0 | 8 | 27 | 0 | 3,411.53 | 3.66 |
| Cut, full residual | 0 | 0 | 0 | 7 | 27 | 0 | 3,411.53 | 3.66 |
| Cut, restore request responses | 46 | 17 | 7 | 4 | 16 | 0 | 3,411.53 | 10.16 |
| Cut, restore average response | 46 | 17 | 7 | 4 | 16 | 0 | 3,411.53 | 9.99 |
| Cut, protect verdicts | 45 | 15 | 6 | 4 | 17 | 0 | 3,411.53 | 10.01 |
| Intact, teacher after work | 48 | 18 | 6 | 8 | 13 | 0 | 3,694.36 | 12.65 |
| Cut, teacher after work | 49 | 19 | 8 | 1 | 14 | 0 | 3,411.53 | 10.42 |
| Intact, work-conditioned fit | 46 | 20 | 5 | 17 | 14 | 0 | 3,694.36 | 9.89 |
| Cut, work-conditioned fit | 34 | 15 | 3 | 12 | 20 | 0 | 3,411.53 | 8.10 |
| Intact, action fit | 45 | 18 | 5 | 17 | 14 | 0 | 3,694.36 | 10.02 |
| Cut, action fit | 33 | 17 | 4 | 11 | 19 | 0 | 3,411.53 | 8.58 |
| Intact, both orders | 44 | 18 | 5 | 17 | 15 | 0 | 3,694.36 | 10.07 |
| Intact, last only | 27 | 13 | 3 | 17 | 19 | 0 | 3,694.36 | 9.01 |
| Intact, both orders at random sites | 44 | 29 | 8 | 18 | 14 | 0 | 3,694.36 | 9.59 |
| Cut, both orders | 34 | 15 | 3 | 12 | 20 | 0 | 3,411.53 | 8.51 |
| Refit then cut, both orders | 66 | 24 | 5 | 11 | 19 | 0 | 3,411.53 | 7.84 |
| Refit then cut, last only | 58 | 15 | 3 | 11 | 24 | 0 | 3,411.53 | 7.64 |
| Refit then cut, both orders at random sites | 60 | 28 | 5 | 7 | 10 | 0 | 3,411.53 | 9.32 |
| Intact, protect work | 0 | 0 | 0 | 17 | 27 | 0 | 3,694.36 | 7.58 |
| Intact, protect starts | 0 | 0 | 0 | 16 | 27 | 0 | 3,694.36 | 7.55 |
| Intact, replay update | 3 | 0 | 0 | 18 | 27 | 0 | 3,694.36 | 7.73 |
| Intact, work difference | 47 | 17 | 5 | 17 | 14 | 0 | 3,694.36 | 10.26 |
| Intact, half difference | 48 | 19 | 6 | 17 | 13 | 0 | 3,694.36 | 10.02 |
| Intact, reversed difference | 40 | 19 | 1 | 17 | 18 | 0 | 3,694.36 | 9.30 |
| Intact, scaled down | 32 | 13 | 3 | 18 | 18 | 0 | 3,694.36 | 9.55 |
| Intact, rotated change | 45 | 20 | 5 | 17 | 14 | 0 | 3,694.36 | 9.96 |
| Cut, work difference | 65 | 21 | 3 | 11 | 20 | 0 | 3,411.53 | 7.74 |
| Cut, scaled down | 51 | 13 | 2 | 12 | 23 | 0 | 3,411.53 | 7.15 |
| Cut, rotated change | 63 | 18 | 4 | 11 | 21 | 0 | 3,411.53 | 7.08 |
| Intact, masked tool update | 45 | 16 | 4 | 14 | 15 | 0 | 3,694.36 | 10.47 |
| Intact, masked repair | 45 | 17 | 5 | 15 | 14 | 0 | 3,694.36 | 10.81 |
| Cut, locally fitted repair | 40 | 14 | 3 | 7 | 20 | 0 | 3,411.53 | 9.04 |
| Cut, locally scaled | 27 | 7 | 0 | 17 | 26 | 0 | 3,411.53 | 7.17 |
| Cut, locally rotated | 35 | 16 | 3 | 14 | 20 | 0 | 3,411.53 | 8.31 |
| Local 2.69B, rank sites | 43 | 18 | 3 | 9 | 19 | 0 | 3,411.53 | 8.68 |
| Local 2.69B, size control | 42 | 15 | 2 | 8 | 19 | 0 | 3,411.53 | 9.00 |
| Intact, padded adapter | 25 | 8 | 0 | 10 | 21 | 0 | 3,701.22 | 12.18 |
| Intact, learned swap | 44 | 17 | 5 | 15 | 14 | 0 | 3,701.22 | 11.20 |
| Intact, half swap | 37 | 14 | 3 | 11 | 17 | 0 | 3,701.22 | 12.32 |
| Intact, reverse swap | 11 | 4 | 1 | 5 | 25 | 0 | 3,701.22 | 11.53 |
| Cut, padded adapter | 57 | 24 | 6 | 5 | 9 | 0 | 3,417.01 | 9.54 |
| Cut, learned swap | 72 | 29 | 2 | 2 | 14 | 0 | 3,417.01 | 7.92 |
| Cut, half swap | 62 | 27 | 6 | 4 | 9 | 0 | 3,417.01 | 9.07 |
| Cut, reverse swap | 56 | 25 | 8 | 7 | 8 | 0 | 3,417.01 | 9.68 |

### Where does the first command fail at 24 tokens?

All 72 retrieval questions on this catalog require a card lookup first. Right and Other count catalog requests for the intended exhibit or another valid name. Web and Answer are premature. Invalid includes unrecognized names or months as well as formatting errors. Cutoff means the model did not finish. These questions differ from the activation swaps, which supply two cards and check one token.

| File | Right | Other | Web | Answer | Invalid | Cutoff |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B, matched error | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, local only | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, rotated error | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, block scales | 0 | 0 | 20 | 52 | 0 | 0 |
| 2.69B, row scales | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, shifted scales | 0 | 0 | 7 | 65 | 0 | 0 |
| 2.69B, 14B writer | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, 14B other premise | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, 3B writer | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, response fit | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, suppress response | 0 | 0 | 0 | 72 | 0 | 0 |
| 2.69B, reverse response | 0 | 0 | 0 | 72 | 0 | 0 |
| Cut | 0 | 0 | 0 | 67 | 5 | 0 |
| Intact | 0 | 0 | 37 | 35 | 0 | 0 |
| Worked, prefixed | 34 | 2 | 24 | 11 | 1 | 0 |
| Worked steps | 42 | 3 | 27 | 0 | 0 | 0 |
| Answers only | 48 | 4 | 20 | 0 | 0 | 0 |
| Answers, prefixed | 34 | 14 | 24 | 0 | 0 | 0 |
| 1.71B unadapted | 6 | 0 | 10 | 0 | 56 | 0 |
| 1.71B, paired | 0 | 0 | 24 | 0 | 48 | 0 |
| 1.71B, ordinary | 0 | 0 | 24 | 0 | 48 | 0 |
| 1.71B, reversed | 3 | 0 | 24 | 0 | 45 | 0 |
| Selected six | 43 | 3 | 26 | 0 | 0 | 0 |
| Random six | 42 | 6 | 24 | 0 | 0 | 0 |
| Quiet six | 44 | 4 | 24 | 0 | 0 | 0 |
| Rank-eight mean | 46 | 2 | 24 | 0 | 0 | 0 |
| Single, midpoint | 39 | 4 | 29 | 0 | 0 | 0 |
| Single, sensitivity | 33 | 4 | 34 | 1 | 0 | 0 |
| Single, quiet | 42 | 3 | 27 | 0 | 0 | 0 |
| Mapped, protected | 57 | 0 | 15 | 0 | 0 | 0 |
| Mapped, open | 51 | 0 | 21 | 0 | 0 | 0 |
| Random, protected | 69 | 0 | 3 | 0 | 0 | 0 |
| Quiet, protected | 69 | 0 | 3 | 0 | 0 | 0 |
| 1.71B, trained steps | 8 | 0 | 8 | 0 | 56 | 0 |
| 1.71B, trained answers | 15 | 0 | 16 | 0 | 41 | 0 |
| 1.71B, paired change | 6 | 0 | 13 | 0 | 53 | 0 |
| 1.71B, pair average | 6 | 0 | 4 | 0 | 62 | 0 |
| 1.71B, full residual | 6 | 0 | 4 | 0 | 62 | 0 |
| 1.71B, weighted contrasts | 5 | 0 | 15 | 0 | 52 | 0 |
| 1.71B, rotated contrasts | 0 | 0 | 0 | 0 | 0 | 72 |
| 1.71B, answer sites | 12 | 0 | 8 | 0 | 52 | 0 |
| 1.71B, reverse signal | 7 | 0 | 7 | 0 | 58 | 0 |
| 1.71B, digit mean | 7 | 0 | 0 | 0 | 58 | 7 |
| 1.75B, fitted input | 8 | 0 | 8 | 0 | 56 | 0 |
| 1.75B, wider block | 8 | 0 | 8 | 0 | 56 | 0 |
| 1.75B, shuffled input | 7 | 0 | 5 | 0 | 60 | 0 |
| 1.75B, requantized block | 8 | 0 | 8 | 0 | 56 | 0 |
| 1.71B, rank nine control | 8 | 0 | 8 | 0 | 56 | 0 |
| 1.71B, remove match | 8 | 0 | 6 | 0 | 58 | 0 |
| 1.71B, remove sign control | 8 | 0 | 8 | 0 | 56 | 0 |
| 1.71B, double match | 8 | 0 | 8 | 0 | 56 | 0 |
| 1.71B, double sign control | 8 | 0 | 8 | 0 | 56 | 0 |
| Intact, lifted | 25 | 0 | 47 | 0 | 0 | 0 |
| Intact, half | 0 | 0 | 72 | 0 | 0 | 0 |
| Intact, shuffled | 0 | 0 | 0 | 72 | 0 | 0 |
| Intact, random sites | 20 | 0 | 52 | 0 | 0 | 0 |
| Intact, align and protect | 31 | 0 | 23 | 0 | 18 | 0 |
| Intact, preserve lookup | 30 | 0 | 27 | 0 | 15 | 0 |
| Intact, align only | 43 | 0 | 29 | 0 | 0 | 0 |
| Intact, exchanged targets | 0 | 0 | 17 | 0 | 55 | 0 |
| Parcel, inferred | 0 | 0 | 0 | 67 | 5 | 0 |
| Parcel, supplied | 0 | 0 | 0 | 67 | 5 | 0 |
| Parcel, random sites | 0 | 0 | 0 | 34 | 38 | 0 |
| Cut, weighted contrasts | 0 | 0 | 0 | 62 | 10 | 0 |
| Cut, rotated contrasts | 0 | 0 | 0 | 0 | 72 | 0 |
| Cut, paired change | 0 | 0 | 0 | 70 | 2 | 0 |
| Cut, pair average | 0 | 0 | 0 | 68 | 4 | 0 |
| Cut, full residual | 0 | 0 | 0 | 69 | 3 | 0 |
| Cut, restore request responses | 46 | 0 | 26 | 0 | 0 | 0 |
| Cut, restore average response | 46 | 0 | 26 | 0 | 0 | 0 |
| Cut, protect verdicts | 45 | 0 | 27 | 0 | 0 | 0 |
| Intact, teacher after work | 48 | 0 | 24 | 0 | 0 | 0 |
| Cut, teacher after work | 49 | 0 | 23 | 0 | 0 | 0 |
| Intact, work-conditioned fit | 46 | 0 | 26 | 0 | 0 | 0 |
| Cut, work-conditioned fit | 34 | 0 | 38 | 0 | 0 | 0 |
| Intact, action fit | 45 | 1 | 26 | 0 | 0 | 0 |
| Cut, action fit | 33 | 0 | 39 | 0 | 0 | 0 |
| Intact, both orders | 44 | 2 | 26 | 0 | 0 | 0 |
| Intact, last only | 27 | 1 | 44 | 0 | 0 | 0 |
| Intact, both orders at random sites | 44 | 0 | 28 | 0 | 0 | 0 |
| Cut, both orders | 34 | 0 | 38 | 0 | 0 | 0 |
| Refit then cut, both orders | 66 | 0 | 6 | 0 | 0 | 0 |
| Refit then cut, last only | 58 | 0 | 14 | 0 | 0 | 0 |
| Refit then cut, both orders at random sites | 60 | 0 | 12 | 0 | 0 | 0 |
| Intact, protect work | 0 | 0 | 72 | 0 | 0 | 0 |
| Intact, protect starts | 0 | 0 | 72 | 0 | 0 | 0 |
| Intact, replay update | 3 | 0 | 66 | 3 | 0 | 0 |
| Intact, work difference | 47 | 0 | 25 | 0 | 0 | 0 |
| Intact, half difference | 48 | 0 | 24 | 0 | 0 | 0 |
| Intact, reversed difference | 40 | 2 | 26 | 4 | 0 | 0 |
| Intact, scaled down | 32 | 1 | 38 | 1 | 0 | 0 |
| Intact, rotated change | 45 | 0 | 27 | 0 | 0 | 0 |
| Cut, work difference | 65 | 0 | 7 | 0 | 0 | 0 |
| Cut, scaled down | 51 | 0 | 17 | 4 | 0 | 0 |
| Cut, rotated change | 63 | 0 | 9 | 0 | 0 | 0 |
| Intact, masked tool update | 45 | 0 | 27 | 0 | 0 | 0 |
| Intact, masked repair | 45 | 0 | 27 | 0 | 0 | 0 |
| Cut, locally fitted repair | 40 | 0 | 32 | 0 | 0 | 0 |
| Cut, locally scaled | 27 | 0 | 39 | 6 | 0 | 0 |
| Cut, locally rotated | 35 | 0 | 37 | 0 | 0 | 0 |
| Local 2.69B, rank sites | 43 | 0 | 29 | 0 | 0 | 0 |
| Local 2.69B, size control | 42 | 0 | 30 | 0 | 0 | 0 |
| Intact, padded adapter | 25 | 0 | 47 | 0 | 0 | 0 |
| Intact, learned swap | 44 | 0 | 28 | 0 | 0 | 0 |
| Intact, half swap | 37 | 0 | 35 | 0 | 0 | 0 |
| Intact, reverse swap | 11 | 0 | 61 | 0 | 0 | 0 |
| Cut, padded adapter | 57 | 0 | 15 | 0 | 0 | 0 |
| Cut, learned swap | 72 | 0 | 0 | 0 | 0 | 0 |
| Cut, half swap | 62 | 0 | 10 | 0 | 0 | 0 |
| Cut, reverse swap | 56 | 0 | 16 | 0 | 0 | 0 |

### Which evidence conditions worked at 24 tokens?

The agent must discover the right catalog entry itself. The measurement is missing, supplied for the right month or supplied for another month. The middle condition needs only the catalog lookup. Both other conditions require a second call. These are complete decisions, including citations. The two parent adapters together solved 31 distinct decisions. Kept counts successes within that union. New counts successes outside it.

| File | Missing /24 | Right month /24 | Other month /24 | Kept | New |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 13 | 0 | 14 | 14 | 13 |
| Worked steps | 0 | 4 | 13 | 17 | 0 |
| Answers only | 4 | 11 | 1 | 16 | 0 |
| Selected six | 0 | 3 | 14 | 16 | 1 |
| Random six | 0 | 6 | 11 | 17 | 0 |
| Quiet six | 0 | 3 | 15 | 16 | 2 |
| Rank-eight mean | 0 | 8 | 8 | 15 | 1 |
| Single, midpoint | 0 | 7 | 11 | 17 | 1 |
| Single, sensitivity | 0 | 8 | 8 | 15 | 1 |
| Single, quiet | 0 | 4 | 13 | 17 | 0 |
| Mapped, protected | 7 | 2 | 15 | 18 | 6 |
| Mapped, open | 3 | 1 | 16 | 15 | 5 |
| Random, protected | 10 | 0 | 16 | 14 | 12 |
| Quiet, protected | 10 | 0 | 15 | 13 | 12 |
| Parcel, inferred | 0 | 0 | 0 | 0 | 0 |
| Parcel, supplied | 0 | 0 | 0 | 0 | 0 |
| Parcel, random sites | 0 | 0 | 0 | 0 | 0 |
| Cut, weighted contrasts | 0 | 0 | 0 | 0 | 0 |
| Cut, rotated contrasts | 0 | 0 | 0 | 0 | 0 |
| Cut, paired change | 0 | 0 | 0 | 0 | 0 |
| Cut, pair average | 0 | 0 | 0 | 0 | 0 |
| Cut, full residual | 0 | 0 | 0 | 0 | 0 |
| Cut, restore request responses | 0 | 2 | 15 | 14 | 3 |
| Cut, restore average response | 0 | 2 | 15 | 14 | 3 |
| Cut, protect verdicts | 0 | 2 | 13 | 13 | 2 |
| Intact, teacher after work | 0 | 0 | 18 | 13 | 5 |
| Cut, teacher after work | 1 | 2 | 16 | 15 | 4 |
| Intact, work-conditioned fit | 0 | 3 | 17 | 15 | 5 |
| Cut, work-conditioned fit | 0 | 6 | 9 | 14 | 1 |
| Intact, action fit | 0 | 1 | 17 | 13 | 5 |
| Cut, action fit | 0 | 7 | 10 | 15 | 2 |
| Intact, both orders | 0 | 2 | 16 | 13 | 5 |
| Intact, last only | 0 | 2 | 11 | 9 | 4 |
| Intact, both orders at random sites | 0 | 12 | 17 | 21 | 8 |
| Cut, both orders | 0 | 6 | 9 | 14 | 1 |
| Refit then cut, both orders | 11 | 13 | 0 | 11 | 13 |
| Refit then cut, last only | 3 | 12 | 0 | 10 | 5 |
| Refit then cut, both orders at random sites | 8 | 6 | 14 | 22 | 6 |
| Intact, protect work | 0 | 0 | 0 | 0 | 0 |
| Intact, protect starts | 0 | 0 | 0 | 0 | 0 |
| Intact, replay update | 0 | 0 | 0 | 0 | 0 |
| Intact, work difference | 0 | 0 | 17 | 12 | 5 |
| Intact, half difference | 0 | 1 | 18 | 14 | 5 |
| Intact, reversed difference | 0 | 7 | 12 | 12 | 7 |
| Intact, scaled down | 0 | 0 | 13 | 9 | 4 |
| Intact, rotated change | 0 | 3 | 17 | 15 | 5 |
| Cut, work difference | 10 | 11 | 0 | 13 | 8 |
| Cut, scaled down | 4 | 9 | 0 | 10 | 3 |
| Cut, rotated change | 7 | 11 | 0 | 10 | 8 |
| Intact, masked tool update | 0 | 0 | 16 | 12 | 4 |
| Intact, masked repair | 0 | 0 | 17 | 12 | 5 |
| Cut, locally fitted repair | 0 | 3 | 11 | 13 | 1 |
| Cut, locally scaled | 0 | 5 | 2 | 6 | 1 |
| Cut, locally rotated | 0 | 7 | 9 | 15 | 1 |
| Local 2.69B, rank sites | 0 | 7 | 11 | 17 | 1 |
| Local 2.69B, size control | 0 | 4 | 11 | 14 | 1 |
| Intact, padded adapter | 0 | 0 | 8 | 6 | 2 |
| Intact, learned swap | 0 | 0 | 17 | 12 | 5 |
| Intact, half swap | 0 | 0 | 14 | 11 | 3 |
| Intact, reverse swap | 0 | 0 | 4 | 2 | 2 |
| Cut, padded adapter | 7 | 2 | 15 | 18 | 6 |
| Cut, learned swap | 13 | 11 | 5 | 18 | 11 |
| Cut, half swap | 9 | 5 | 13 | 19 | 8 |
| Cut, reverse swap | 8 | 1 | 16 | 18 | 7 |

### Does the second action change with the evidence at 24 tokens?

The first two counts cover the 24 questions with no measurement. Catalog first requires the right exhibit. Web first counts any premature observation request. For the remaining columns, pair the matching and mismatched observations for each exhibit and comparison direction. Matched requires the correct catalog lookup first on both. Within that subset, count an answer for matching evidence, a web call for mismatched evidence, and both actions together. These actions can still have wrong arguments or conclusions. Complete requires both final decisions, sources and call sequences to be correct. The matched subsets can differ by model.

| File | Catalog first /24 | Web first /24 | Matched /24 | Answer | Web | Both | Complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 18 | 0 | 17 | 0 | 17 | 0 | 0 |
| Worked steps | 0 | 24 | 20 | 9 | 18 | 8 | 3 |
| Answers only | 4 | 20 | 22 | 21 | 2 | 1 | 0 |
| Selected six | 0 | 24 | 21 | 5 | 19 | 4 | 1 |
| Random six | 0 | 24 | 21 | 12 | 15 | 8 | 3 |
| Quiet six | 0 | 24 | 22 | 5 | 21 | 5 | 2 |
| Rank-eight mean | 0 | 24 | 23 | 16 | 11 | 6 | 2 |
| Single, midpoint | 0 | 24 | 19 | 13 | 15 | 9 | 4 |
| Single, sensitivity | 0 | 24 | 16 | 12 | 10 | 6 | 4 |
| Single, quiet | 0 | 24 | 20 | 9 | 18 | 8 | 3 |
| Mapped, protected | 9 | 15 | 24 | 9 | 23 | 8 | 1 |
| Mapped, open | 3 | 21 | 24 | 4 | 24 | 4 | 1 |
| Random, protected | 21 | 3 | 24 | 2 | 24 | 2 | 0 |
| Quiet, protected | 21 | 3 | 24 | 1 | 24 | 1 | 0 |
| Parcel, inferred | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Parcel, supplied | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Parcel, random sites | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, weighted contrasts | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, rotated contrasts | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, paired change | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, pair average | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, full residual | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, restore request responses | 0 | 24 | 22 | 8 | 22 | 8 | 2 |
| Cut, restore average response | 0 | 24 | 22 | 8 | 22 | 8 | 2 |
| Cut, protect verdicts | 0 | 24 | 21 | 8 | 21 | 8 | 2 |
| Intact, teacher after work | 0 | 24 | 24 | 0 | 24 | 0 | 0 |
| Cut, teacher after work | 1 | 23 | 24 | 6 | 24 | 6 | 2 |
| Intact, work-conditioned fit | 0 | 24 | 22 | 3 | 22 | 3 | 2 |
| Cut, work-conditioned fit | 0 | 24 | 16 | 12 | 13 | 9 | 4 |
| Intact, action fit | 0 | 24 | 21 | 1 | 21 | 1 | 0 |
| Cut, action fit | 0 | 24 | 15 | 10 | 14 | 9 | 5 |
| Intact, both orders | 0 | 24 | 21 | 2 | 21 | 2 | 1 |
| Intact, last only | 0 | 24 | 11 | 4 | 11 | 4 | 2 |
| Intact, both orders at random sites | 0 | 24 | 21 | 18 | 21 | 18 | 10 |
| Cut, both orders | 0 | 24 | 16 | 11 | 14 | 9 | 4 |
| Refit then cut, both orders | 18 | 6 | 24 | 24 | 0 | 0 | 0 |
| Refit then cut, last only | 10 | 14 | 24 | 24 | 0 | 0 | 0 |
| Refit then cut, both orders at random sites | 12 | 12 | 24 | 13 | 21 | 10 | 4 |
| Intact, protect work | 0 | 24 | 0 | 0 | 0 | 0 | 0 |
| Intact, protect starts | 0 | 24 | 0 | 0 | 0 | 0 | 0 |
| Intact, replay update | 0 | 24 | 1 | 0 | 1 | 0 | 0 |
| Intact, work difference | 0 | 24 | 23 | 0 | 23 | 0 | 0 |
| Intact, half difference | 0 | 24 | 24 | 3 | 24 | 3 | 1 |
| Intact, reversed difference | 0 | 24 | 19 | 12 | 19 | 12 | 4 |
| Intact, scaled down | 0 | 24 | 15 | 0 | 15 | 0 | 0 |
| Intact, rotated change | 0 | 24 | 21 | 3 | 21 | 3 | 2 |
| Cut, work difference | 17 | 7 | 24 | 24 | 0 | 0 | 0 |
| Cut, scaled down | 7 | 17 | 21 | 21 | 0 | 0 | 0 |
| Cut, rotated change | 15 | 9 | 24 | 24 | 0 | 0 | 0 |
| Intact, masked tool update | 0 | 24 | 21 | 0 | 21 | 0 | 0 |
| Intact, masked repair | 0 | 24 | 21 | 0 | 21 | 0 | 0 |
| Cut, locally fitted repair | 0 | 24 | 18 | 9 | 16 | 7 | 1 |
| Cut, locally scaled | 0 | 24 | 13 | 12 | 2 | 1 | 0 |
| Cut, locally rotated | 0 | 24 | 17 | 12 | 13 | 8 | 4 |
| Local 2.69B, rank sites | 0 | 24 | 20 | 16 | 16 | 12 | 4 |
| Local 2.69B, size control | 0 | 24 | 19 | 11 | 17 | 9 | 2 |
| Intact, padded adapter | 0 | 24 | 9 | 0 | 9 | 0 | 0 |
| Intact, learned swap | 0 | 24 | 20 | 0 | 20 | 0 | 0 |
| Intact, half swap | 0 | 24 | 15 | 0 | 15 | 0 | 0 |
| Intact, reverse swap | 0 | 24 | 3 | 0 | 3 | 0 | 0 |
| Cut, padded adapter | 9 | 15 | 24 | 9 | 23 | 8 | 1 |
| Cut, learned swap | 24 | 0 | 24 | 22 | 5 | 4 | 2 |
| Cut, half swap | 14 | 10 | 24 | 14 | 19 | 9 | 3 |
| Cut, reverse swap | 8 | 16 | 24 | 7 | 24 | 7 | 1 |

### Did the layer 19 direction change completed actions?

We replayed the [exported adapters](reports/cognition.md#does-the-one-dimensional-effect-survive-export) in the standalone runtime. Changed counts decoded action sequences that differ from the rank-eight parent, including tool names, arguments and final answers but ignoring token counts. Invalid replies share an error label. Overlap counts strict successes on the same questions. Every file uses the same 24-token limit per turn.

| File | Changed /96 | Strict /72 | Parent overlap | Teacher overlap | Reading /24 | Parent overlap | Teacher overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.71B, trained steps | 0 | 4 | 4 | 1 | 9 | 9 | 6 |
| 1.71B, rank nine control | 0 | 4 | 4 | 1 | 9 | 9 | 6 |
| 1.71B, remove match | 4 | 4 | 4 | 1 | 9 | 9 | 6 |
| 1.71B, remove sign control | 1 | 4 | 4 | 1 | 9 | 9 | 6 |
| 1.71B, double match | 2 | 4 | 4 | 1 | 9 | 9 | 6 |
| 1.71B, double sign control | 0 | 4 | 4 | 1 | 9 | 9 | 6 |

## Can the intact student inherit tool use from the cut?

We [put an adapter back into its original channel positions](ACTIVATIONS.md#can-a-learned-tool-update-run-on-the-intact-model) in the intact quantized model. The cut learned from short calculations and checked teacher decisions. The mapped version also trained on mismatched evidence at four sites. Random sites changes those sites in the earlier fit. Shuffled retains the coefficients but breaks the channel mapping. Half scales the mapped update. All versions keep their adapter active for every request.

The intact base stores 3,244,981,248 parameters, including padding, in 1,858,489,248 bytes. Each lifted adapter stores 2,396,160 parameters in 4,796,096 bytes. Together they occupy 1,863,285,344 bytes. Restoring the base increases deployment size relative to the cut. Each file is evaluated independently.

The 120B teacher starts correctly on 54 of 72 catalog questions, completes 27, and solves 18 of 24 reading controls. These are reused development tasks. The controls supply the evidence and require no lookup. The GPU rows use the same 24-token policy per call as the earlier catalog comparison. Each pair of counts in the table gives successes and teacher successes retained.

| GPU file | Start /72 | Complete /72 | Reading /24 |
|---|---:|---:|---:|
| Intact | 0 / 0 | 0 / 0 | 16 / 16 |
| Cut | 0 / 0 | 0 / 0 | 4 / 4 |
| Cut, mapped | 57 / 45 | 24 / 18 | 5 / 5 |
| Cut, random sites | 69 / 51 | 26 / 20 | 1 / 1 |
| Intact, lifted | 25 / 16 | 9 / 6 | 8 / 7 |
| Intact, half | 0 / 0 | 0 / 0 | 15 / 10 |
| Intact, shuffled | 0 / 0 | 0 / 0 | 17 / 17 |
| Intact, random sites | 20 / 12 | 7 / 4 | 8 / 5 |
| Intact, align and protect | 31 / 22 | 9 / 7 | 2 / 2 |
| Intact, preserve lookup | 30 / 21 | 9 / 7 | 3 / 2 |
| Intact, align only | 43 / 31 | 18 / 11 | 3 / 3 |
| Intact, exchanged targets | 0 / 0 | 0 / 0 | 9 / 7 |
| Intact, both orders | 44 / 32 | 18 / 12 | 17 / 17 |
| Intact, last only | 27 / 19 | 13 / 8 | 17 / 17 |
| Intact, both orders at random sites | 44 / 32 | 29 / 13 | 18 / 15 |
| Cut, both orders | 34 / 26 | 15 / 7 | 12 / 12 |
| Refit then cut, both orders | 66 / 50 | 24 / 8 | 11 / 11 |
| Refit then cut, last only | 58 / 46 | 15 / 3 | 11 / 11 |
| Refit then cut, both orders at random sites | 60 / 47 | 28 / 17 | 7 / 7 |
| Intact, protect work | 0 / 0 | 0 / 0 | 17 / 11 |
| Intact, protect starts | 0 / 0 | 0 / 0 | 16 / 10 |
| Intact, replay update | 3 / 3 | 0 / 0 | 18 / 12 |
| Intact, work difference | 47 / 35 | 17 / 13 | 17 / 17 |
| Intact, half difference | 48 / 36 | 19 / 14 | 17 / 16 |
| Intact, reversed difference | 40 / 29 | 19 / 9 | 17 / 16 |
| Intact, scaled down | 32 / 21 | 13 / 9 | 18 / 15 |
| Intact, rotated change | 45 / 33 | 20 / 13 | 17 / 16 |
| Cut, work difference | 65 / 50 | 21 / 7 | 11 / 11 |
| Cut, scaled down | 51 / 41 | 13 / 4 | 12 / 12 |
| Cut, rotated change | 63 / 49 | 18 / 6 | 11 / 11 |
| Intact, masked tool update | 45 / 33 | 16 / 12 | 14 / 11 |
| Intact, masked repair | 45 / 33 | 17 / 13 | 15 / 12 |
| Cut, locally fitted repair | 40 / 30 | 14 / 7 | 7 / 7 |
| Cut, locally scaled | 27 / 23 | 7 / 1 | 17 / 17 |
| Cut, locally rotated | 35 / 27 | 16 / 7 | 14 / 14 |
| Local 2.69B, rank sites | 43 / 31 | 18 / 8 | 9 / 9 |
| Local 2.69B, size control | 42 / 31 | 15 / 8 | 8 / 8 |
| Intact, padded adapter | 25 / 16 | 8 / 6 | 10 / 8 |
| Intact, learned swap | 44 / 32 | 17 / 13 | 15 / 12 |
| Intact, half swap | 37 / 25 | 14 / 10 | 11 / 9 |
| Intact, reverse swap | 11 / 9 | 4 / 2 | 5 / 4 |
| Cut, padded adapter | 57 / 45 | 24 / 18 | 5 / 5 |
| Cut, learned swap | 72 / 54 | 29 / 13 | 2 / 2 |
| Cut, half swap | 62 / 48 | 27 / 18 | 4 / 4 |
| Cut, reverse swap | 56 / 44 | 25 / 19 | 7 / 7 |

### How many previous successes survive each tool edit?

Count all 72 autonomous decisions and the 24 reading controls separately. Recovered counts teacher successes the intact base missed. Other gains count successes outside both references. Losses can overlap.

| File | Test | Correct | Teacher kept | Teacher lost | Intact lost | Recovered | Other gains |
|---|---|---:|---:|---:|---:|---:|---:|
| Intact | Tools | 0 | 0 | 27 | 0 | 0 | 0 |
| Intact | Reading | 16 | 16 | 2 | 0 | 0 | 0 |
| Cut | Tools | 0 | 0 | 27 | 0 | 0 | 0 |
| Cut | Reading | 4 | 4 | 14 | 12 | 0 | 0 |
| Cut, mapped | Tools | 24 | 18 | 9 | 0 | 18 | 6 |
| Cut, mapped | Reading | 5 | 5 | 13 | 11 | 0 | 0 |
| Cut, random sites | Tools | 26 | 20 | 7 | 0 | 20 | 6 |
| Cut, random sites | Reading | 1 | 1 | 17 | 16 | 1 | 0 |
| Intact, lifted | Tools | 9 | 6 | 21 | 0 | 6 | 3 |
| Intact, lifted | Reading | 8 | 7 | 11 | 9 | 0 | 1 |
| Intact, half | Tools | 0 | 0 | 27 | 0 | 0 | 0 |
| Intact, half | Reading | 15 | 10 | 8 | 6 | 0 | 5 |
| Intact, shuffled | Tools | 0 | 0 | 27 | 0 | 0 | 0 |
| Intact, shuffled | Reading | 17 | 17 | 1 | 0 | 1 | 0 |
| Intact, random sites | Tools | 7 | 4 | 23 | 0 | 4 | 3 |
| Intact, random sites | Reading | 8 | 5 | 13 | 11 | 0 | 3 |
| Intact, align and protect | Tools | 9 | 7 | 20 | 0 | 7 | 2 |
| Intact, align and protect | Reading | 2 | 2 | 16 | 14 | 0 | 0 |
| Intact, preserve lookup | Tools | 9 | 7 | 20 | 0 | 7 | 2 |
| Intact, preserve lookup | Reading | 3 | 2 | 16 | 14 | 0 | 1 |
| Intact, align only | Tools | 18 | 11 | 16 | 0 | 11 | 7 |
| Intact, align only | Reading | 3 | 3 | 15 | 13 | 0 | 0 |
| Intact, exchanged targets | Tools | 0 | 0 | 27 | 0 | 0 | 0 |
| Intact, exchanged targets | Reading | 9 | 7 | 11 | 9 | 0 | 2 |
| Intact, both orders | Tools | 18 | 12 | 15 | 0 | 12 | 6 |
| Intact, both orders | Reading | 17 | 17 | 1 | 0 | 1 | 0 |
| Intact, last only | Tools | 13 | 8 | 19 | 0 | 8 | 5 |
| Intact, last only | Reading | 17 | 17 | 1 | 0 | 1 | 0 |
| Intact, both orders at random sites | Tools | 29 | 13 | 14 | 0 | 13 | 16 |
| Intact, both orders at random sites | Reading | 18 | 15 | 3 | 1 | 0 | 3 |
| Cut, both orders | Tools | 15 | 7 | 20 | 0 | 7 | 8 |
| Cut, both orders | Reading | 12 | 12 | 6 | 5 | 1 | 0 |
| Refit then cut, both orders | Tools | 24 | 8 | 19 | 0 | 8 | 16 |
| Refit then cut, both orders | Reading | 11 | 11 | 7 | 6 | 1 | 0 |
| Refit then cut, last only | Tools | 15 | 3 | 24 | 0 | 3 | 12 |
| Refit then cut, last only | Reading | 11 | 11 | 7 | 6 | 1 | 0 |
| Refit then cut, both orders at random sites | Tools | 28 | 17 | 10 | 0 | 17 | 11 |
| Refit then cut, both orders at random sites | Reading | 7 | 7 | 11 | 9 | 0 | 0 |
| Intact, protect work | Tools | 0 | 0 | 27 | 0 | 0 | 0 |
| Intact, protect work | Reading | 17 | 11 | 7 | 5 | 0 | 6 |
| Intact, protect starts | Tools | 0 | 0 | 27 | 0 | 0 | 0 |
| Intact, protect starts | Reading | 16 | 10 | 8 | 6 | 0 | 6 |
| Intact, replay update | Tools | 0 | 0 | 27 | 0 | 0 | 0 |
| Intact, replay update | Reading | 18 | 12 | 6 | 4 | 0 | 6 |
| Intact, work difference | Tools | 17 | 13 | 14 | 0 | 13 | 4 |
| Intact, work difference | Reading | 17 | 17 | 1 | 0 | 1 | 0 |
| Intact, half difference | Tools | 19 | 14 | 13 | 0 | 14 | 5 |
| Intact, half difference | Reading | 17 | 16 | 2 | 1 | 1 | 1 |
| Intact, reversed difference | Tools | 19 | 9 | 18 | 0 | 9 | 10 |
| Intact, reversed difference | Reading | 17 | 16 | 2 | 0 | 0 | 1 |
| Intact, scaled down | Tools | 13 | 9 | 18 | 0 | 9 | 4 |
| Intact, scaled down | Reading | 18 | 15 | 3 | 1 | 0 | 3 |
| Intact, rotated change | Tools | 20 | 13 | 14 | 0 | 13 | 7 |
| Intact, rotated change | Reading | 17 | 16 | 2 | 1 | 1 | 1 |
| Cut, work difference | Tools | 21 | 7 | 20 | 0 | 7 | 14 |
| Cut, work difference | Reading | 11 | 11 | 7 | 6 | 1 | 0 |
| Cut, scaled down | Tools | 13 | 4 | 23 | 0 | 4 | 9 |
| Cut, scaled down | Reading | 12 | 12 | 6 | 5 | 1 | 0 |
| Cut, rotated change | Tools | 18 | 6 | 21 | 0 | 6 | 12 |
| Cut, rotated change | Reading | 11 | 11 | 7 | 6 | 1 | 0 |
| Intact, masked tool update | Tools | 16 | 12 | 15 | 0 | 12 | 4 |
| Intact, masked tool update | Reading | 14 | 11 | 7 | 5 | 0 | 3 |
| Intact, masked repair | Tools | 17 | 13 | 14 | 0 | 13 | 4 |
| Intact, masked repair | Reading | 15 | 12 | 6 | 5 | 1 | 3 |
| Cut, locally fitted repair | Tools | 14 | 7 | 20 | 0 | 7 | 7 |
| Cut, locally fitted repair | Reading | 7 | 7 | 11 | 9 | 0 | 0 |
| Cut, locally scaled | Tools | 7 | 1 | 26 | 0 | 1 | 6 |
| Cut, locally scaled | Reading | 17 | 17 | 1 | 0 | 1 | 0 |
| Cut, locally rotated | Tools | 16 | 7 | 20 | 0 | 7 | 9 |
| Cut, locally rotated | Reading | 14 | 14 | 4 | 3 | 1 | 0 |
| Local 2.69B, rank sites | Tools | 18 | 8 | 19 | 0 | 8 | 10 |
| Local 2.69B, rank sites | Reading | 9 | 9 | 9 | 7 | 0 | 0 |
| Local 2.69B, size control | Tools | 15 | 8 | 19 | 0 | 8 | 7 |
| Local 2.69B, size control | Reading | 8 | 8 | 10 | 8 | 0 | 0 |
| Intact, padded adapter | Tools | 8 | 6 | 21 | 0 | 6 | 2 |
| Intact, padded adapter | Reading | 10 | 8 | 10 | 8 | 0 | 2 |
| Intact, learned swap | Tools | 17 | 13 | 14 | 0 | 13 | 4 |
| Intact, learned swap | Reading | 15 | 12 | 6 | 4 | 0 | 3 |
| Intact, half swap | Tools | 14 | 10 | 17 | 0 | 10 | 4 |
| Intact, half swap | Reading | 11 | 9 | 9 | 7 | 0 | 2 |
| Intact, reverse swap | Tools | 4 | 2 | 25 | 0 | 2 | 2 |
| Intact, reverse swap | Reading | 5 | 4 | 14 | 12 | 0 | 1 |
| Cut, padded adapter | Tools | 24 | 18 | 9 | 0 | 18 | 6 |
| Cut, padded adapter | Reading | 5 | 5 | 13 | 11 | 0 | 0 |
| Cut, learned swap | Tools | 29 | 13 | 14 | 0 | 13 | 16 |
| Cut, learned swap | Reading | 2 | 2 | 16 | 14 | 0 | 0 |
| Cut, half swap | Tools | 27 | 18 | 9 | 0 | 18 | 9 |
| Cut, half swap | Reading | 4 | 4 | 14 | 12 | 0 | 0 |
| Cut, reverse swap | Tools | 25 | 19 | 8 | 0 | 19 | 6 |
| Cut, reverse swap | Reading | 7 | 7 | 11 | 10 | 1 | 0 |

### Does the CPU run agree with the GPU run?

The CPU check uses the same prompts and tools with four slots and eight threads. Seconds cover model calls on a shared GB10. Concurrent workloads affect these timings. Agreement counts individual questions with matching success or failure across runtimes. A dash means the GPU result is pending. A CPU win is counted only in this table.

| CPU file | Start /72 | Complete /72 | Teacher kept /27 | Reading /24 | Teacher reading kept /18 | Tool agreement /72 | Reading agreement /24 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact, lifted | 26 | 8 | 5 | 10 | 7 | 69 | 22 | 540.1 |
| Intact | 0 | 0 | 0 | 16 | 16 | 72 | 24 | 231.8 |
| Intact, both orders | 46 | 20 | 12 | 15 | 15 | 68 | 22 | 349.1 |
| Intact, last only | 23 | 13 | 7 | 16 | 16 | 66 | 23 | 317.9 |
| Intact, both orders at random sites | 46 | 28 | 13 | 18 | 15 | 67 | 24 | 343.7 |

The lifted adapter completed the same 7 catalog decisions on both devices. The teacher solved 5 of those. The update lost 9 of the same previously correct reading controls on both devices. These comparisons rerun the same evidence and questions.

### Can the adapter preserve the reading decision?

We [refit the input factors at fixed rank](ACTIVATIONS.md#can-the-lifted-adapter-distinguish-a-lookup-from-reading) on eight training exhibits. All four updates occupy the same space as the lifted file. The four remaining exhibits come from the same training catalog. They were held out of this refit only. Counts below require the correct first action type. An answer token earns credit for choosing to answer even when its verdict is wrong. A correct type does not ensure the right name, date or final decision. All four counts questions that start correctly under every evidence condition.

| Model | Card missing /8 | Both missing /8 | Observation missing /8 | Both supplied /8 | All four /8 |
|---|---:|---:|---:|---:|---:|
| Intact | 0 | 0 | 6 | 8 | 0 |
| Cut, mapped | 8 | 8 | 8 | 8 | 8 |
| Intact, lifted | 8 | 8 | 8 | 8 | 8 |
| Intact, align and protect | 8 | 8 | 8 | 8 | 8 |
| Intact, preserve lookup | 8 | 8 | 8 | 8 | 8 |
| Intact, align only | 8 | 8 | 8 | 8 | 8 |
| Intact, exchanged targets | 8 | 8 | 8 | 8 | 8 |

Training diagnostics use the cached inputs before the refit. Lookup error measures the squared distance to the cut model's eight adapter coefficients relative to their squared length. The other columns measure how much of the lifted adapter's squared response remains where the intact behavior was to be protected. Each column averages ratios over 26 layers. Smaller is closer to each training target for the aligned, protected fit. Autonomous MCP tests above use different exhibits.

| Model | Lookup error | Reading response | Other protected responses |
|---|---:|---:|---:|
| Intact, align and protect | 0.007 | 0.003 | 0.000 |
| Intact, preserve lookup | 0.115 | 0.003 | 0.000 |
| Intact, align only | 0.000 | 1.302 | 1.044 |
| Intact, exchanged targets | 0.289 | 1.102 | 0.001 |

### Does an unrelated card trigger a redundant lookup?

These [paired versions](ACTIVATIONS.md#does-the-reader-know-which-card-belongs-to-the-question) share each question and its observation. Alone includes just the relevant card. First and Last place it before or after two unrelated cards. Missing has no cards and Unrelated has only the two unrelated cards. Both require a catalog lookup. No question requires a web call. Two layouts repeat existing prompts. Each score counts complete decisions out of 24, with no unnecessary lookups.

| File | Alone | First | Last | Both orders | Missing | Unrelated | All five |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intact | 17 | 17 | 16 | 16 | 0 | 0 | 0 |
| Intact, lifted | 19 | 8 | 17 | 8 | 1 | 0 | 0 |
| Intact, align and protect | 17 | 3 | 9 | 2 | 0 | 0 | 0 |
| Intact, preserve lookup | 17 | 4 | 15 | 2 | 0 | 0 | 0 |
| Intact, align only | 19 | 3 | 19 | 3 | 0 | 0 | 0 |
| Intact, exchanged targets | 17 | 9 | 17 | 8 | 0 | 0 | 0 |
| Intact, both orders | 17 | 15 | 18 | 14 | 3 | 2 | 0 |
| Intact, last only | 17 | 17 | 17 | 16 | 0 | 2 | 0 |
| Intact, both orders at random sites | 17 | 18 | 18 | 17 | 14 | 12 | 8 |

Each cell below counts correct first actions and redundant first web calls. A reading question requires a valid answer action, independently of whether the verdict is correct. A lookup requires the exact card request.

| File | Alone | First | Last | Missing | Unrelated |
|---|---:|---:|---:|---:|---:|
| Intact | 24 / 0 | 24 / 0 | 24 / 0 | 0 / 0 | 0 / 12 |
| Intact, lifted | 24 / 0 | 11 / 11 | 23 / 0 | 21 / 0 | 14 / 10 |
| Intact, align and protect | 24 / 0 | 4 / 17 | 13 / 0 | 24 / 0 | 18 / 0 |
| Intact, preserve lookup | 24 / 0 | 6 / 16 | 21 / 0 | 20 / 0 | 12 / 5 |
| Intact, align only | 24 / 0 | 4 / 7 | 22 / 0 | 24 / 0 | 21 / 3 |
| Intact, exchanged targets | 24 / 0 | 10 / 8 | 22 / 0 | 7 / 0 | 0 / 2 |
| Intact, both orders | 24 / 0 | 23 / 1 | 24 / 0 | 5 / 0 | 21 / 2 |
| Intact, last only | 24 / 0 | 23 / 1 | 24 / 0 | 2 / 0 | 13 / 11 |
| Intact, both orders at random sites | 24 / 0 | 24 / 0 | 24 / 0 | 23 / 0 | 21 / 3 |

Moving the relevant card from first to last keeps the records fixed. The first two counts compare individual questions. The final two compare the number correct across both directions for each of the 12 exhibits. Exhibits can tie, including if the model trades one direction for the other. All files share the same examples.

| File | Gained /24 | Lost /24 | Exhibits improved /12 | Exhibits declined /12 |
|---|---:|---:|---:|---:|
| Intact | 0 | 1 | 0 | 1 |
| Intact, lifted | 9 | 0 | 8 | 0 |
| Intact, align and protect | 7 | 1 | 5 | 0 |
| Intact, preserve lookup | 13 | 2 | 8 | 0 |
| Intact, align only | 16 | 0 | 10 | 0 |
| Intact, exchanged targets | 9 | 1 | 7 | 0 |
| Intact, both orders | 4 | 1 | 3 | 1 |
| Intact, last only | 1 | 1 | 0 | 0 |
| Intact, both orders at random sites | 1 | 1 | 1 | 1 |

### How many answers were right despite an extra call?

Both conditions supply the observation and require a card lookup. Card first counts correct first requests. Then web counts the subset that requested an unnecessary observation next. Grounded counts correct final verdicts with matching evidence and all required lookups, allowing extra calls and any order. Strict also requires the minimal sequence. These are different assessments of the same raw responses.

| File | Condition | Card first /24 | Then web | Grounded /24 | Strict /24 |
|---|---|---:|---:|---:|---:|
| Intact | missing | 0 | 0 | 0 | 0 |
| Intact | unrelated | 0 | 0 | 0 | 0 |
| Intact, lifted | missing | 21 | 19 | 12 | 1 |
| Intact, lifted | unrelated | 14 | 14 | 10 | 0 |
| Intact, align and protect | missing | 24 | 24 | 14 | 0 |
| Intact, align and protect | unrelated | 18 | 18 | 9 | 0 |
| Intact, preserve lookup | missing | 20 | 20 | 12 | 0 |
| Intact, preserve lookup | unrelated | 12 | 12 | 8 | 0 |
| Intact, align only | missing | 24 | 23 | 13 | 0 |
| Intact, align only | unrelated | 21 | 21 | 14 | 0 |
| Intact, exchanged targets | missing | 7 | 7 | 6 | 0 |
| Intact, exchanged targets | unrelated | 0 | 0 | 0 | 0 |
| Intact, both orders | missing | 5 | 1 | 4 | 3 |
| Intact, both orders | unrelated | 21 | 17 | 15 | 2 |
| Intact, last only | missing | 2 | 1 | 1 | 0 |
| Intact, last only | unrelated | 13 | 9 | 10 | 2 |
| Intact, both orders at random sites | missing | 23 | 0 | 14 | 14 |
| Intact, both orders at random sites | unrelated | 21 | 3 | 14 | 12 |

### Can a card order intervention guide the weight edit?

We [exchanged activations](ACTIVATIONS.md#can-activation-guided-training-reduce-sensitivity-to-card-order) between prompts with the matching card first and last. Both prompts already provide the necessary evidence. The gap is the last minus first preference for answering over requesting the measurement, in log odds at the first token. A positive gap favors answering with the matching card last. The layer selection used only the training catalog.

Drop is the reduction in the signed gap when we swap activations at all four layers together. A negative final gap can indicate a reversed preference. We averaged both comparison directions per exhibit in the changed catalog and resampled the twelve exhibits together for each paired 95% bootstrap interval. These small development comparisons reuse the same names and measurements. Random and quiet layers can overlap selected layers.

| Base | Selection | Layers | Training gap | Training drop | Changed gap | Changed drop | Positive /12 | Interval |
|---|---|---|---:|---:|---:|---:|---:|---|
| intact | strong | 17, 20, 22, 24 | +3.264 | +2.951 | +5.075 | +4.097 | 12 | +3.222 to +5.004 |
| intact | random | 3, 6, 9, 25 | +3.264 | -2.153 | +5.075 | -2.456 | 1 | -3.630 to -1.360 |
| intact | quiet | 4, 5, 6, 8 | +3.264 | -0.012 | +5.075 | +0.023 | 6 | -0.042 to +0.085 |
| cut | strong | 11, 16, 20, 22 | +0.502 | +0.613 | -0.343 | -0.270 | 4 | -0.513 to -0.059 |
| cut | random | 3, 6, 9, 25 | +0.502 | -0.414 | -0.343 | +0.470 | 10 | +0.236 to +0.747 |
| cut | quiet | 0, 1, 2, 9 | +0.502 | +0.021 | -0.343 | +0.029 | 9 | +0.008 to +0.051 |

We used the same verified 120B actions to refit rank-eight input factors in four layers of each parent. Both orders trains on both positions at selected layers. Last only changes the training layouts. Random sites changes the layers. Each deployment includes the base and one exported adapter. Drift measures the largest relative RMS change in the adapter response on the four sets of protected inputs. Each loss averages six training steps. Absolute gap averages the magnitude of the order effect over all 24 comparisons before any cancellation.

| File | Bytes | First loss | Last loss | Max drift | Signed gap | Absolute gap |
|---|---:|---:|---:|---:|---:|---:|
| Intact, parent | 1,863,285,344 | – | – | – | +5.075 | 5.075 |
| Intact, both orders | 1,863,285,344 | 0.523 | 0.324 | 0.00024 | +5.768 | 5.768 |
| Intact, last only | 1,863,285,344 | 0.529 | 0.347 | 0.00030 | +5.691 | 5.691 |
| Intact, both orders at random sites | 1,863,285,344 | 0.510 | 0.097 | 0.00016 | +2.722 | 2.722 |
| Cut, parent | 1,576,225,376 | – | – | – | -0.343 | 0.568 |
| Cut, both orders | 1,576,225,376 | 0.517 | 0.352 | 0.00006 | -0.095 | 0.456 |
| Cut, last only | 1,576,225,376 | 0.596 | 0.349 | 0.00008 | -0.163 | 0.430 |
| Cut, both orders at random sites | 1,576,225,376 | 0.556 | 0.289 | 0.00011 | +0.196 | 0.579 |

### Do the effects of four layers add up?

On the twelve training pairs, add the reductions in the signed order gap from one layer at a time. Compare with the measured reduction when exchanging all four together. A negative remainder means the intervention reduced the signed gap less than the sum predicts. The strong sites were selected for large individual reductions on these pairs. This diagnostic cannot distinguish redundancy from cancellation or a nonlinear response later in the model.

| Student | Layers | Sum of single effects | Together | Remainder |
|---|---|---:|---:|---:|
| Intact | strong | +4.463 | +2.951 | -1.512 |
| Intact | quiet | +0.007 | -0.012 | -0.019 |
| Intact | random | -2.084 | -2.153 | -0.070 |
| Cut | strong | +1.331 | +0.613 | -0.718 |
| Cut | quiet | +0.011 | +0.021 | +0.011 |
| Cut | random | -0.407 | -0.414 | -0.007 |

### Does the same site selection reduce the size of the order effect at both widths?

The first catalog prompted this [follow-up](ACTIVATIONS.md#do-the-same-layer-selection-rules-reduce-sensitivity-to-card-order-at-both-widths) when the signed gap changed direction. We took absolute values before averaging the two inequalities within each exhibit. The first comparison is exploratory. The independent catalog uses frozen sites. Lower means less sensitivity to order. Both actions can still be wrong.

Site rows exchange activations in the original adapter. Refit rows load the trained adapter without exchanging activations. Each row compares with the original adapter at that width. The other width supplies layer numbers alone.

| Catalog | Width | Change | Original gap | New gap | Reduced /12 | Beats extra random sets /8 |
|---|---|---|---:|---:|---:|---:|
| First | 3.22B | Local sites | 5.075 | 1.010 | 12 | – |
| First | 3.22B | Random sites | 5.075 | 7.531 | 1 | – |
| First | 3.22B | Quiet sites | 5.075 | 5.052 | 6 | – |
| First | 3.22B | Local refit | 5.075 | 5.768 | 4 | – |
| First | 3.22B | Random refit | 5.075 | 2.722 | 11 | – |
| Independent | 3.22B | Local sites | 1.040 | 0.244 | 10 | 8 |
| Independent | 3.22B | Random sites | 1.040 | 1.948 | 2 | – |
| Independent | 3.22B | Quiet sites | 1.040 | 1.040 | 5 | – |
| Independent | 3.22B | Other width | 1.040 | 0.382 | 11 | – |
| Independent | 3.22B | Local refit | 1.040 | 1.782 | 2 | – |
| Independent | 3.22B | Random refit | 1.040 | 1.523 | 5 | – |
| First | 2.69B | Local sites | 0.568 | 0.250 | 11 | – |
| First | 2.69B | Random sites | 0.568 | 1.048 | 2 | – |
| First | 2.69B | Quiet sites | 0.568 | 0.547 | 7 | – |
| First | 2.69B | Local refit | 0.568 | 0.456 | 7 | – |
| First | 2.69B | Random refit | 0.568 | 0.579 | 6 | – |
| Independent | 2.69B | Local sites | 0.603 | 0.542 | 8 | 7 |
| Independent | 2.69B | Random sites | 0.603 | 0.637 | 5 | – |
| Independent | 2.69B | Quiet sites | 0.603 | 0.648 | 4 | – |
| Independent | 2.69B | Other width | 0.603 | 0.431 | 11 | – |
| Independent | 2.69B | Local refit | 0.603 | 0.389 | 10 | – |
| Independent | 2.69B | Random refit | 0.603 | 0.587 | 7 | – |

### Does translating an activation exchange directly into weights work?

We [fitted the exchanged outputs](ACTIVATIONS.md#can-a-weight-change-reproduce-a-paired-activation-swap) at each of the four locally selected sites. The original rank-eight factors remain in place. Twelve new components per layer reproduce a reversal in the two fitted positions of each training pair. All files include the same zero padding outside the four sites. Extra counts additional bytes over the original adapter. Error and midpoint report the largest relative error across sites after rounding.

| Base | Layers | Rank | Adapter parameters | Extra bytes | Total bytes | Error | Midpoint |
|---|---|---:|---:|---:|---:|---:|---:|
| 3.22B | 17, 20, 22, 24 | 20 | 5,990,400 | 7,188,480 | 1,870,473,824 | 0.10% | 0.14% |
| 2.69B | 11, 16, 20, 22 | 20 | 4,792,320 | 5,750,784 | 1,581,976,160 | 0.08% | 0.10% |

Training gives the mean absolute order gap. The other cells give that gap and the number of comparisons out of 24 with the right first verdict token in both orders. The paired exchange uses the other prompt. Final position only applies the fitted map to one prompt at the decision token. Exported adapters affect all positions. The new names reuse independent measurements and questions. A consistently wrong decision can give a small gap. Full tool runs score complete actions and citations separately.

| Base | Intervention | Training | First | Independent | New names |
|---|---|---:|---:|---:|---:|
| 3.22B | Parent | 3.264 | 5.075 / 10 | 1.040 / 11 | 1.481 / 7 |
| 3.22B | Paired exchange | 0.507 | 1.010 / 13 | 0.244 / 13 | 0.319 / 9 |
| 3.22B | Final position only | 0.503 | 1.987 / 14 | 0.662 / 17 | 1.263 / 13 |
| 3.22B | Intact, padded adapter | 3.264 | 5.075 / 10 | 1.108 / 13 | 1.502 / 8 |
| 3.22B | Intact, learned swap | 0.352 | 1.686 / 12 | 0.653 / 18 | 1.152 / 14 |
| 3.22B | Intact, half swap | 1.794 | 3.490 / 11 | 0.823 / 15 | 1.253 / 8 |
| 3.22B | Intact, reverse swap | 5.182 | 7.102 / 6 | 1.655 / 6 | 2.069 / 6 |
| 2.69B | Parent | 1.147 | 0.568 / 0 | 0.603 / 5 | 0.761 / 4 |
| 2.69B | Paired exchange | 0.474 | 0.250 / 0 | 0.542 / 7 | 0.587 / 6 |
| 2.69B | Final position only | 0.483 | 0.511 / 0 | 0.672 / 4 | 0.804 / 3 |
| 2.69B | Cut, padded adapter | 1.147 | 0.568 / 0 | 0.617 / 5 | 0.750 / 4 |
| 2.69B | Cut, learned swap | 0.287 | 0.495 / 0 | 0.815 / 3 | 0.901 / 1 |
| 2.69B | Cut, half swap | 0.753 | 0.517 / 0 | 0.686 / 5 | 0.817 / 3 |
| 2.69B | Cut, reverse swap | 2.018 | 0.636 / 1 | 0.588 / 10 | 0.773 / 9 |

### Does selecting two layers together change the allocation?

The [fixed-size experiment](ACTIVATIONS.md#can-two-layers-share-the-original-adapter-budget) measures every pair of four candidate updates after the same six rank cuts. The single-layer rule adds two separate margin gains. Its measured column tests that pair together. For the jointly selected pair we show its prediction by addition and its measured margin. The score averages each exhibit's weakest correct action margin over two card orders and two evidence states. These are training comparisons.

| Student | Six cuts | Single-layer rule | Measured | Joint rule | Predicted | Measured |
|---|---|---|---:|---|---:|---:|
| Cut | 2,7,9,23,24,25 | 20,22 | -3.833 | 20,22 | -4.073 | -3.833 |

Extra bytes are relative to the original rank-eight adapter. The unpadded version keeps all four changes and makes no cuts. Both chosen and complementary pairs use the saved components. Correct requires all four first actions for an exhibit. The separate catalog trials run each actual file and check every call and answer.

| Adapter | Added layers | Adapter parameters | Total parameters | File bytes | Extra bytes | Correct /12 |
|---|---|---:|---:|---:|---:|---:|
| Cut, swap without padding | 11,16,20,22 | 2,359,296 | 2,695,265,280 | 1,577,110,112 | +884,736 | 0 |
| Cut, six rank cuts | – | 1,695,744 | 2,694,601,728 | 1,575,783,008 | -442,368 | 0 |
| Cut, two layers together | 20,22 | 1,916,928 | 2,694,822,912 | 1,576,225,376 | +0 | 0 |
| Cut, complementary pair | 11,16 | 1,916,928 | 2,694,822,912 | 1,576,225,376 | +0 | 0 |

### Do the search and weight fit repeat on separate checkpoints?

These [dense checkpoints](ACTIVATIONS.md#can-the-search-and-weight-fit-transfer-to-different-checkpoints) share a model family and prompt tokens. Each starts at BF16 without any local adapter. The selection rule and the weight fit use the same training catalog. We measure them separately on two other catalogs. Lower gaps mean less sensitivity to where the relevant card appears. Both counts the comparisons where the top token was correct in both orders. A model that never gives a verdict can have a small gap. These are first-token probes.

| Checkpoint | Intervention | Layers | First gap | Both /24 | Independent gap | Both /24 | Lower gap /12 |
|---|---|---|---:|---:|---:|---:|---:|
| 3B | Original | – | 0.842 | 0 | 0.667 | 0 | – |
| 3B | Local exchange | 19, 23, 24, 25 | 3.072 | 0 | 2.366 | 0 | 1 |
| 3B | Relative depth | 17, 20, 22, 24 | 0.477 | 0 | 0.556 | 0 | 9 |
| 3B | Quiet exchange | 3, 4, 7, 10 | 0.832 | 0 | 0.675 | 0 | 5 |
| 3B | Random exchange | 3, 6, 9, 25 | 0.451 | 0 | 0.575 | 0 | 7 |
| 3B | Local weight fit | 19, 23, 24, 25 | 1.324 | 0 | 0.992 | 0 | 4 |
| 3B | Reversed fit | 19, 23, 24, 25 | 3.298 | 0 | 2.754 | 0 | 0 |
| 3B | Random sites fit | 3, 6, 9, 25 | 0.226 | 0 | 0.286 | 0 | 10 |
| 8B | Original | – | 0.669 | 0 | 0.807 | 0 | – |
| 8B | Local exchange | 19, 22, 26, 27 | 0.306 | 0 | 0.327 | 0 | 12 |
| 8B | Relative depth | 22, 26, 29, 32 | 0.439 | 0 | 0.755 | 0 | 9 |
| 8B | Quiet exchange | 0, 1, 3, 9 | 0.673 | 0 | 0.783 | 0 | 10 |
| 8B | Random exchange | 7, 13, 19, 24 | 0.496 | 0 | 0.617 | 0 | 12 |
| 8B | Local weight fit | 19, 22, 26, 27 | 0.359 | 0 | 0.610 | 0 | 11 |
| 8B | Reversed fit | 19, 22, 26, 27 | 1.047 | 0 | 0.949 | 0 | 2 |
| 8B | Random sites fit | 7, 13, 19, 24 | 0.489 | 0 | 0.619 | 0 | 10 |
| 14B | Original | – | 0.463 | 12 | 1.187 | 7 | – |
| 14B | Local exchange | 3, 17, 38, 39 | 1.197 | 9 | 2.967 | 4 | 2 |
| 14B | Relative depth | 27, 31, 34, 37 | 0.287 | 14 | 0.855 | 9 | 11 |
| 14B | Quiet exchange | 1, 2, 13, 23 | 0.357 | 14 | 0.800 | 7 | 11 |
| 14B | Random exchange | 7, 13, 19, 39 | 1.483 | 6 | 2.355 | 5 | 2 |
| 14B | Local weight fit | 3, 17, 38, 39 | 0.855 | 15 | 2.166 | 5 | 3 |
| 14B | Reversed fit | 3, 17, 38, 39 | 0.368 | 13 | 0.994 | 13 | 8 |
| 14B | Random sites fit | 7, 13, 19, 39 | 1.054 | 15 | 2.156 | 16 | 1 |

Lower gap counts the independent exhibits improved over the original after averaging the two comparison directions. Relative depth transfers only the selected positions from the adapted 3.22B model. The fit adds a rank-twelve update at every token in the four local layers. The reversed update uses its negative. The random fit learns the same map at the first random set. The following counts compare the mean gap after each exchange with nine random sets of four layers. These draws can overlap, so this is a descriptive comparison.

| Checkpoint | Exchange | Random sets beaten on first /9 | On independent /9 |
|---|---|---:|---:|
| 3B | Local exchange | 0 | 0 |
| 3B | Relative depth | 6 | 7 |
| 8B | Local exchange | 8 | 9 |
| 8B | Relative depth | 6 | 4 |
| 14B | Local exchange | 2 | 0 |
| 14B | Relative depth | 5 | 4 |

For each comparison we subtract the intervention's mean absolute gap from the control's. Positive values mean less sensitivity to card order. The weight comparison uses the same fitting procedure at the first random set. Paired 95% intervals resample twelve exhibits with replacement 2,000 times, keeping both directions together. They describe exhibit variation within a checkpoint. They do not cover differences across random layer sets, retraining or architectures.

| Checkpoint | Intervention | Control | First reduction | 95% interval | Independent reduction | 95% interval |
|---|---|---|---:|---|---:|---|
| 3B | Local exchange | Original | -2.230 | -3.017 to -1.511 | -1.700 | -2.352 to -0.991 |
| 3B | Relative depth | Original | +0.364 | +0.184 to +0.569 | +0.111 | -0.085 to +0.316 |
| 3B | Local weight fit | Random sites fit | -1.099 | -1.548 to -0.695 | -0.706 | -1.331 to -0.158 |
| 8B | Local exchange | Original | +0.363 | +0.095 to +0.627 | +0.480 | +0.331 to +0.640 |
| 8B | Relative depth | Original | +0.230 | +0.093 to +0.361 | +0.052 | -0.015 to +0.126 |
| 8B | Local weight fit | Random sites fit | +0.130 | -0.016 to +0.263 | +0.009 | -0.086 to +0.112 |
| 14B | Local exchange | Original | -0.734 | -1.218 to -0.302 | -1.780 | -2.755 to -0.823 |
| 14B | Relative depth | Original | +0.175 | +0.113 to +0.237 | +0.332 | +0.159 to +0.538 |
| 14B | Local weight fit | Random sites fit | +0.199 | -0.203 to +0.666 | -0.010 | -0.582 to +0.644 |

### Does relative depth beat equally late layers?

We [froze four relative positions](ACTIVATIONS.md#does-relative-depth-beat-other-late-layers) and tested a third catalog with new names, wording and record assignments. Gap measures how far card order shifts the preference for answering over searching, averaged over both inequalities. Smaller is better. Reduction compares with the original on the same twelve exhibits. The 95% interval resamples whole exhibits. Each control uses four other layers with the same average depth. Sets can overlap. Ties do not count as wins.

| Checkpoint | Intervention | Gap | Reduction | 95% interval | Controls beaten /9 | At least /12 | Less than /12 | Missing /12 | All /12 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 3B | Original | 0.587 | – | – | – | 0 | 0 | 12 | 0 |
| 3B | Exchange | 0.490 | +0.097 | -0.020 to +0.232 | 5 | 0 | 0 | 12 | 0 |
| 3B | Weight fit | 0.408 | +0.179 | +0.093 to +0.269 | 4 | 0 | 0 | 12 | 0 |
| 3B | Reversed fit | 0.818 | -0.231 | -0.296 to -0.165 | – | 0 | 0 | 12 | 0 |
| 8B | Original | 0.699 | – | – | – | 0 | 0 | 0 | 0 |
| 8B | Exchange | 0.292 | +0.407 | +0.304 to +0.500 | 7 | 0 | 0 | 0 | 0 |
| 8B | Weight fit | 0.279 | +0.420 | +0.296 to +0.525 | 9 | 0 | 0 | 0 | 0 |
| 8B | Reversed fit | 1.122 | -0.422 | -0.504 to -0.350 | – | 0 | 0 | 0 | 0 |
| 14B | Original | 0.935 | – | – | – | 6 | 1 | 12 | 1 |
| 14B | Exchange | 0.691 | +0.244 | +0.055 to +0.439 | 7 | 7 | 6 | 12 | 3 |
| 14B | Weight fit | 0.767 | +0.168 | +0.090 to +0.248 | 7 | 6 | 3 | 12 | 2 |
| 14B | Reversed fit | 1.149 | -0.214 | -0.324 to -0.106 | – | 7 | 5 | 12 | 2 |

Each correct first token must survive both card orders. All requires both opposite verdicts and a request for the missing measurement. The exchange sees both prompts. Weight fits use one prompt at a time, including the nine control fits. These probes do not measure completed searches or saved bytes.

To check whether the four interventions add up, measure the signed gap with the relevant card last minus first. Positive reductions move that signed gap downward. The remainder subtracts the sum of individual reductions from the joint reduction.

| Checkpoint | Sum of four | Together | Remainder |
|---|---:|---:|---:|
| 3B | +0.845 | +0.097 | -0.749 |
| 8B | +0.600 | +0.529 | -0.071 |
| 14B | +0.070 | -0.096 | -0.166 |

### What survives if we cut the model after training?

We [removed the same channels](ACTIVATIONS.md#does-training-at-full-width-help-after-the-cut) from all three full-width refits. The intact base and its adapter contribute separate parameters and bytes. We verified the surviving columns against both packed checkpoints, then reloaded the exported factors and compared their values exactly. Retained measures the fraction of squared input-factor change on the four edited layers that remains after removing columns. The parameter counts include padding. The tools, runtime and evidence are excluded.

| Deployment | Base parameters | Adapter parameters | Base bytes | Adapter bytes | Total bytes | Retained |
|---|---:|---:|---:|---:|---:|---:|
| Each intact refit | 3,244,981,248 | 2,396,160 | 1,858,489,248 | 4,796,096 | 1,863,285,344 | 100% |
| Refit then cut, both orders | 2,692,905,984 | 1,916,928 | 1,572,387,744 | 3,837,632 | 1,576,225,376 | 71.3% |
| Refit then cut, last only | 2,692,905,984 | 1,916,928 | 1,572,387,744 | 3,837,632 | 1,576,225,376 | 71.2% |
| Refit then cut, both orders at random sites | 2,692,905,984 | 1,916,928 | 1,572,387,744 | 3,837,632 | 1,576,225,376 | 70.9% |

Direct training on the cut and training before the cut use the same examples, budget and final file sizes. Only the random control guarantees a match in layer numbers. We chose to compare its transfer after seeing the intact results.

### What did the refits retain from the teacher?

These are standalone calls with the changed catalog, using 24 tokens per turn. Grounded requires a correct answer supported by both sources. Extra counts grounded answers that took unnecessary calls. Reversed counts those that used exactly the required calls in the opposite order. Strict requires the exact lookup sequence. Reading supplies both sources. Kept counts the same questions solved by the teacher for each measure.

| File | Grounded /72 | Kept | Extra | Reversed | Strict /72 | Kept | Reading /24 | Kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 39 | 39 | 12 | 0 | 27 | 27 | 18 | 18 |
| Intact | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 16 |
| Intact, lifted | 19 | 10 | 10 | 0 | 9 | 6 | 8 | 7 |
| Intact, align and protect | 18 | 12 | 9 | 0 | 9 | 7 | 2 | 2 |
| Intact, preserve lookup | 18 | 12 | 9 | 0 | 9 | 7 | 3 | 2 |
| Intact, align only | 32 | 18 | 14 | 0 | 18 | 11 | 3 | 3 |
| Intact, exchanged targets | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 7 |
| Intact, both orders | 31 | 21 | 13 | 0 | 18 | 12 | 17 | 17 |
| Intact, last only | 22 | 15 | 9 | 0 | 13 | 8 | 17 | 17 |
| Intact, both orders at random sites | 31 | 21 | 2 | 0 | 29 | 13 | 18 | 15 |
| Intact, protect work | 0 | 0 | 0 | 0 | 0 | 0 | 17 | 11 |
| Intact, protect starts | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 10 |
| Intact, replay update | 1 | 1 | 1 | 0 | 0 | 0 | 18 | 12 |
| Intact, work difference | 34 | 24 | 17 | 0 | 17 | 13 | 17 | 17 |
| Intact, half difference | 36 | 26 | 17 | 0 | 19 | 14 | 17 | 16 |
| Intact, reversed difference | 23 | 14 | 4 | 0 | 19 | 9 | 17 | 16 |
| Cut | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 |
| Mapped, protected | 37 | 29 | 13 | 0 | 24 | 18 | 5 | 5 |
| Cut, both orders | 19 | 14 | 4 | 0 | 15 | 7 | 12 | 12 |
| Refit then cut, both orders | 24 | 19 | 0 | 0 | 24 | 8 | 11 | 11 |
| Refit then cut, last only | 15 | 13 | 0 | 0 | 15 | 3 | 11 | 11 |
| Refit then cut, both orders at random sites | 36 | 28 | 8 | 0 | 28 | 17 | 7 | 7 |
| Intact, scaled down | 25 | 16 | 12 | 0 | 13 | 9 | 18 | 15 |
| Intact, rotated change | 34 | 24 | 14 | 0 | 20 | 13 | 17 | 16 |
| Cut, work difference | 21 | 15 | 0 | 0 | 21 | 7 | 11 | 11 |
| Cut, scaled down | 13 | 11 | 0 | 0 | 13 | 4 | 12 | 12 |
| Cut, rotated change | 18 | 16 | 0 | 0 | 18 | 6 | 11 | 11 |
| Intact, masked tool update | 30 | 20 | 14 | 0 | 16 | 12 | 14 | 11 |
| Intact, masked repair | 33 | 23 | 16 | 0 | 17 | 13 | 15 | 12 |
| Cut, locally fitted repair | 24 | 16 | 10 | 0 | 14 | 7 | 7 | 7 |
| Cut, locally scaled | 8 | 7 | 1 | 0 | 7 | 1 | 17 | 17 |
| Cut, locally rotated | 19 | 14 | 3 | 0 | 16 | 7 | 14 | 14 |
| Local 2.69B, rank sites | 22 | 17 | 4 | 0 | 18 | 8 | 9 | 9 |
| Local 2.69B, size control | 24 | 18 | 9 | 0 | 15 | 8 | 8 | 8 |
| Intact, padded adapter | 17 | 10 | 9 | 0 | 8 | 6 | 10 | 8 |
| Intact, learned swap | 31 | 21 | 14 | 0 | 17 | 13 | 15 | 12 |
| Intact, half swap | 26 | 16 | 12 | 0 | 14 | 10 | 11 | 9 |
| Intact, reverse swap | 10 | 4 | 6 | 0 | 4 | 2 | 5 | 4 |
| Cut, padded adapter | 37 | 29 | 13 | 0 | 24 | 18 | 5 | 5 |
| Cut, learned swap | 30 | 21 | 1 | 0 | 29 | 13 | 2 | 2 |
| Cut, half swap | 36 | 29 | 9 | 0 | 27 | 18 | 4 | 4 |
| Cut, reverse swap | 39 | 30 | 14 | 0 | 25 | 19 | 7 | 7 |

### Which decisions differ between order refits on the changed catalog?

Each entry counts successes unique to the left file, shared by both and unique to the right file. Every row compares the same questions and evidence. Grounded allows extra calls. Strict requires the minimal sequence. Reading supplies both records.

| Left | Right | Grounded | Strict | Reading |
|---|---|---:|---:|---:|
| Intact, padded adapter | Intact, learned swap | 0 / 17 / 14 | 0 / 8 / 9 | 1 / 9 / 6 |
| Intact, padded adapter | Intact, half swap | 0 / 17 / 9 | 0 / 8 / 6 | 1 / 9 / 2 |
| Intact, padded adapter | Intact, reverse swap | 11 / 6 / 4 | 5 / 3 / 1 | 5 / 5 / 0 |
| Cut, padded adapter | Cut, learned swap | 15 / 22 / 8 | 11 / 13 / 16 | 3 / 2 / 0 |
| Cut, padded adapter | Cut, half swap | 3 / 34 / 2 | 2 / 22 / 5 | 1 / 4 / 0 |
| Cut, padded adapter | Cut, reverse swap | 1 / 36 / 3 | 1 / 23 / 2 | 1 / 4 / 3 |
| Cut, both orders | Local 2.69B, rank sites | 2 / 17 / 5 | 1 / 14 / 4 | 3 / 9 / 0 |
| Cut, locally fitted repair | Local 2.69B, rank sites | 4 / 20 / 2 | 2 / 12 / 6 | 0 / 7 / 2 |
| Local 2.69B, size control | Local 2.69B, rank sites | 2 / 22 / 0 | 0 / 15 / 3 | 1 / 7 / 2 |
| Cut, both orders | Cut, locally fitted repair | 2 / 17 / 7 | 4 / 11 / 3 | 5 / 7 / 0 |
| Cut, both orders | Cut, locally scaled | 12 / 7 / 1 | 9 / 6 / 1 | 0 / 12 / 5 |
| Cut, both orders | Cut, locally rotated | 0 / 19 / 0 | 0 / 15 / 1 | 0 / 12 / 2 |
| Cut, locally fitted repair | Cut, locally scaled | 17 / 7 / 1 | 10 / 4 / 3 | 0 / 7 / 10 |
| Cut, locally fitted repair | Cut, locally rotated | 7 / 17 / 2 | 3 / 11 / 5 | 0 / 7 / 7 |
| Intact, both orders | Intact, masked tool update | 3 / 28 / 2 | 3 / 15 / 1 | 6 / 11 / 3 |
| Intact, masked tool update | Refit then cut, both orders | 20 / 10 / 14 | 16 / 0 / 24 | 8 / 6 / 5 |
| Intact, work difference | Intact, masked repair | 2 / 32 / 1 | 0 / 17 / 0 | 5 / 12 / 3 |
| Intact, masked repair | Cut, work difference | 24 / 9 / 12 | 17 / 0 / 21 | 8 / 7 / 4 |
| Intact, both orders | Intact, protect work | 31 / 0 / 0 | 18 / 0 / 0 | 6 / 11 / 6 |
| Intact, both orders | Intact, protect starts | 31 / 0 / 0 | 18 / 0 / 0 | 7 / 10 / 6 |
| Intact, both orders | Intact, replay update | 30 / 1 / 0 | 18 / 0 / 0 | 5 / 12 / 6 |
| Intact, both orders | Intact, work difference | 1 / 30 / 4 | 2 / 16 / 1 | 0 / 17 / 0 |
| Intact, both orders | Intact, half difference | 0 / 31 / 5 | 1 / 17 / 2 | 1 / 16 / 1 |
| Intact, both orders | Intact, reversed difference | 13 / 18 / 5 | 6 / 12 / 7 | 1 / 16 / 1 |
| Intact, both orders | Intact, scaled down | 7 / 24 / 1 | 5 / 13 / 0 | 2 / 15 / 3 |
| Intact, work difference | Intact, scaled down | 10 / 24 / 1 | 4 / 13 / 0 | 2 / 15 / 3 |
| Intact, both orders | Intact, rotated change | 1 / 30 / 4 | 1 / 17 / 3 | 1 / 16 / 1 |
| Intact, work difference | Intact, rotated change | 1 / 33 / 1 | 0 / 17 / 3 | 1 / 16 / 1 |
| Refit then cut, both orders | Cut, work difference | 6 / 18 / 3 | 6 / 18 / 3 | 0 / 11 / 0 |
| Refit then cut, both orders | Cut, scaled down | 13 / 11 / 2 | 13 / 11 / 2 | 0 / 11 / 1 |
| Cut, work difference | Cut, scaled down | 9 / 12 / 1 | 9 / 12 / 1 | 0 / 11 / 1 |
| Refit then cut, both orders | Cut, rotated change | 6 / 18 / 0 | 6 / 18 / 0 | 0 / 11 / 0 |
| Cut, work difference | Cut, rotated change | 5 / 16 / 2 | 5 / 16 / 2 | 0 / 11 / 0 |
| Intact, work difference | Cut, work difference | 23 / 11 / 10 | 17 / 0 / 21 | 6 / 11 / 0 |
| Intact, lifted | Intact, both orders | 2 / 17 / 14 | 1 / 8 / 10 | 1 / 7 / 10 |
| Intact, last only | Intact, both orders | 2 / 20 / 11 | 2 / 11 / 7 | 0 / 17 / 0 |
| Intact, both orders | Intact, both orders at random sites | 6 / 25 / 6 | 1 / 17 / 12 | 2 / 15 / 3 |
| Cut, mapped | Cut, both orders | 19 / 18 / 1 | 14 / 10 / 5 | 1 / 4 / 8 |
| Intact, both orders | Refit then cut, both orders | 21 / 10 / 14 | 17 / 1 / 23 | 6 / 11 / 0 |
| Cut, both orders | Refit then cut, both orders | 12 / 7 / 17 | 10 / 5 / 19 | 3 / 9 / 2 |
| Intact, last only | Refit then cut, last only | 16 / 6 / 9 | 12 / 1 / 14 | 6 / 11 / 0 |
| Intact, both orders at random sites | Refit then cut, both orders at random sites | 9 / 22 / 14 | 11 / 18 / 10 | 12 / 6 / 1 |

### How widely did the swap help across exhibits on the changed catalog?

Compare full strength with the padded control. Up and down count exhibits with a net increase or decrease in completed decisions. Each exhibit contributes both inequalities and every tool condition. We resampled the twelve exhibits together with their paired results 2,000 times. The 95% intervals describe variation across these exhibits, excluding training variation and selection of the method. These exploratory panels reuse measurements.

| Student | Criterion | Change in percentage points | 95% interval | Up /12 | Down /12 |
|---|---|---:|---:|---:|---:|
| Intact | Grounded | +19.444 | +8.333 to +30.556 | 8 | 0 |
| Intact | Strict | +12.500 | +6.944 to +18.056 | 8 | 0 |
| Cut | Grounded | -9.722 | -22.222 to +1.389 | 2 | 5 |
| Cut | Strict | +6.944 | -1.389 to +15.278 | 6 | 2 |

### Can the tool update leave calculations alone?

We [refitted the input factors](ACTIVATIONS.md#can-a-tool-adapter-leave-the-models-own-calculations-alone) to reproduce the tool update and protect either intermediate calculation positions or just prompt endings. Replay tries to preserve the update in both settings. Tool error gives the relative change in adapter output on its own training states. Work gives the relative size of the remaining output on fixed calculation states. Norm compares input-factor lengths. Ratios average across layers.

The closing counts use 64 separate calculations at the beginning, after one and two thirds of the supplied work and after all of it. Each gap is the mean log odds of closing versus the next reference token at the three unfinished positions. A valid continuation can differ from the supplied one. The autonomous runs use no supplied work.

| File | Tool error | Work | Norm | Close at start | One third | Two thirds | End | Gap at start | One third | Two thirds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact | – | – | – | 0 | 0 | 0 | 0 | -5.37 | -17.54 | -17.71 |
| Intact, both orders | – | – | – | 0 | 0 | 0 | 54 | -13.68 | -18.59 | -14.74 |
| Intact, protect work | 0.014 | 0.002 | 0.096 | 0 | 0 | 0 | 0 | -5.64 | -17.64 | -17.56 |
| Intact, protect starts | 0.014 | 0.100 | 0.093 | 0 | 0 | 0 | 0 | -5.76 | -17.45 | -17.05 |
| Intact, replay update | 0.013 | 0.999 | 0.205 | 0 | 0 | 0 | 57 | -11.32 | -16.63 | -12.74 |

### Can the same size change test a different direction?

We [changed the input factors](ACTIVATIONS.md#does-the-recovery-depend-on-the-direction-of-the-weight-change) of one rank-eight adapter. Each comparison starts from the same original at its width. At 2.69B we removed the same channels from the original, repaired and rotated files. The scalar control reduces each layer separately. Every file retains the same output factors. Deployment bytes include the adapter and base.

Step measures the Frobenius norm of the effective weight change relative to the original adapter. Remaining measures the edited adapter norm on the same scale. The adapter matrix includes both factors. Max error compares step lengths within each layer after rounding. Cosine compares changes to the targeted change, averaged across layers with weights proportional to squared step length.

| File | Deployment bytes | Step | Remaining | Max error | Cosine |
|---|---:|---:|---:|---:|---:|
| Intact, work difference | 1,863,285,344 | 23.74% | 97.01% | 0.0000% | 1.000 |
| Intact, scaled down | 1,863,285,344 | 23.74% | 76.87% | 0.0032% | 0.256 |
| Intact, rotated change | 1,863,285,344 | 23.74% | 97.01% | 0.0017% | 0.085 |
| Cut, work difference | 1,576,225,376 | 21.83% | 96.36% | 0.0000% | 1.000 |
| Cut, scaled down | 1,576,225,376 | 21.83% | 78.71% | 0.0101% | 0.286 |
| Cut, rotated change | 1,576,225,376 | 21.83% | 96.36% | 0.0022% | 0.105 |

### Can a second student learn its own repair?

We [repeated the procedure at 2.69B](ACTIVATIONS.md#can-we-learn-the-repair-again-from-a-different-student) with its own order update, calculation and action activations. Both students share a base family, demonstrations and teacher. The local repair starts from the adapter fitted after narrowing. The transferred repair starts from the original wide model. The two parents differ. Each row uses one adapter at inference.

| Narrow file | Total bytes | Step | Remaining | Max error | Cosine |
|---|---:|---:|---:|---:|---:|
| Cut, locally fitted repair | 1,576,225,376 | 31.83% | 94.91% | 0.0000% | 1.000 |
| Cut, locally scaled | 1,576,225,376 | 31.83% | 69.04% | 0.0021% | 0.330 |
| Cut, locally rotated | 1,576,225,376 | 31.83% | 94.91% | 0.0014% | 0.145 |

## Where does the calculation first go wrong?

We [trace the same 32 pairs and repeat on 32 new pairs](ACTIVATIONS.md#where-does-the-reference-calculation-first-diverge). Each count requires both questions to pass. Prefix tests every calculation token before the first one that differs between the two solutions. Pivot tests that one token given the correct prefix. Through requires both. Work adds all remaining steps, Closed adds the closing marker and Whole adds the final answer and end token.

We take each most likely token with the exact preceding work supplied. The first disagreement breaks exact reproduction. A different valid solution can disagree. Later tokens show what happens when earlier disagreements are corrected. Answers-only training never required the target steps. This diagnostic uses reconstructed weights and familiar wording. The separate standalone evaluation accepts any steps leading to a correct answer.

| File | Set | Prefix /32 | Pivot /32 | Through /32 | Work /32 | Closed /32 | Whole /32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Layer 0 parent | original | 12 | 32 | 12 | 12 | 12 | 11 |
| Layer 0 parent | replication | 10 | 32 | 10 | 10 | 10 | 9 |
| Cut | original | 0 | 24 | 0 | 0 | 0 | 0 |
| Cut | replication | 0 | 26 | 0 | 0 | 0 | 0 |
| Worked steps | original | 12 | 32 | 12 | 12 | 12 | 12 |
| Worked steps | replication | 13 | 32 | 13 | 13 | 13 | 11 |
| Answers only | original | 0 | 26 | 0 | 0 | 0 | 0 |
| Answers only | replication | 0 | 25 | 0 | 0 | 0 | 0 |
| 1.71B unadapted | original | 0 | 17 | 0 | 0 | 0 | 0 |
| 1.71B unadapted | replication | 0 | 19 | 0 | 0 | 0 | 0 |
| 1.71B, paired | original | 0 | 22 | 0 | 0 | 0 | 0 |
| 1.71B, paired | replication | 0 | 22 | 0 | 0 | 0 | 0 |
| 1.71B, trained steps | original | 8 | 32 | 8 | 4 | 4 | 0 |
| 1.71B, trained steps | replication | 8 | 32 | 8 | 4 | 4 | 0 |
| 1.71B, trained answers | original | 0 | 18 | 0 | 0 | 0 | 0 |
| 1.71B, trained answers | replication | 0 | 18 | 0 | 0 | 0 | 0 |

### Does exchanging the calculation change the answer?

We always supply the closing marker here. Direct skips the calculation. Given supplies the reference calculation. After exchanging work between the two prompts, Resist requires both original answers and Follow requires both answers to follow the other calculation. Switch requires Given and Follow on the same pair. All counts require the full answer and end token. Some tasks can be solved by copying. Switching alone does not demonstrate sound reasoning.

| File | Set | Direct /32 | Given /32 | Resist /32 | Follow /32 | Switch /32 |
|---|---|---:|---:|---:|---:|---:|
| Layer 0 parent | original | 1 | 28 | 0 | 25 | 25 |
| Layer 0 parent | replication | 1 | 27 | 0 | 24 | 24 |
| Cut | original | 0 | 0 | 0 | 0 | 0 |
| Cut | replication | 0 | 0 | 0 | 0 | 0 |
| Worked steps | original | 0 | 30 | 0 | 28 | 28 |
| Worked steps | replication | 0 | 29 | 0 | 25 | 25 |
| Answers only | original | 2 | 13 | 0 | 10 | 10 |
| Answers only | replication | 3 | 13 | 1 | 8 | 8 |
| 1.71B unadapted | original | 0 | 0 | 0 | 0 | 0 |
| 1.71B unadapted | replication | 0 | 0 | 0 | 0 | 0 |
| 1.71B, paired | original | 0 | 0 | 0 | 0 | 0 |
| 1.71B, paired | replication | 0 | 0 | 0 | 0 | 0 |
| 1.71B, trained steps | original | 0 | 0 | 0 | 1 | 0 |
| 1.71B, trained steps | replication | 0 | 1 | 0 | 1 | 1 |
| 1.71B, trained answers | original | 0 | 0 | 0 | 0 | 0 |
| 1.71B, trained answers | replication | 0 | 0 | 0 | 0 | 0 |

The replication set has eight pairs per operation. These are the two worked fits, trained at their respective widths.

| File | Operation | Pivot /8 | Work /8 | Whole /8 | Direct /8 | Given /8 | Switch /8 |
|---|---|---:|---:|---:|---:|---:|---:|
| Worked steps | Arithmetic | 8 | 0 | 0 | 0 | 8 | 7 |
| Worked steps | Order | 8 | 4 | 3 | 0 | 6 | 4 |
| Worked steps | Coordinate | 8 | 1 | 0 | 0 | 7 | 6 |
| Worked steps | Correction | 8 | 8 | 8 | 0 | 8 | 8 |
| 1.71B, trained steps | Arithmetic | 8 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, trained steps | Order | 8 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, trained steps | Coordinate | 8 | 0 | 0 | 0 | 1 | 1 |
| 1.71B, trained steps | Correction | 8 | 4 | 0 | 0 | 0 | 0 |

### Could copying the changed input pass the token check?

For each pair compare the first two unequal tokens in the two questions, then in the reference calculations and then in the final answers. Same means the two token IDs agree with the question in the same order. Neither means both changed answer tokens are different from both changed question tokens. These are properties of the test data. They do not establish what algorithm the model uses.

| Operation | Pairs | Work same | Answer same | Answer uses neither |
|---|---:|---:|---:|---:|
| Arithmetic | 16 | 16 | 0 | 14 |
| Order | 16 | 16 | 0 | 16 |
| Coordinate | 16 | 16 | 2 | 14 |
| Correction | 16 | 16 | 0 | 16 |

### Can the exported files finish the same calculations?

The [standalone check](ACTIVATIONS.md#can-answer-format-explain-the-calculation-gap) scores both answers per pair after ignoring case and surrounding whitespace. Self permits 768 tokens for the whole response. Direct, Given and Exchanged permit 24 answer tokens after closing the work field with no steps, the correct steps or the partner's steps. Resist counts original answers after the exchange. Follow counts the partner's answers. Switch requires both Given and Follow.

| File | Set | Self /32 | Direct /32 | Given /32 | Resist /32 | Follow /32 | Switch /32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Worked steps | original | 15 | 0 | 30 | 0 | 26 | 26 |
| Worked steps | replication | 12 | 0 | 29 | 0 | 25 | 25 |
| 1.71B, trained steps | original | 1 | 0 | 0 | 0 | 1 | 0 |
| 1.71B, trained steps | replication | 1 | 0 | 1 | 0 | 1 | 1 |
| 1.71B, answer sites | original | 1 | 0 | 1 | 0 | 2 | 1 |
| 1.71B, answer sites | replication | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, reverse signal | original | 0 | 0 | 0 | 1 | 0 | 0 |
| 1.71B, reverse signal | replication | 0 | 0 | 0 | 1 | 0 | 0 |
| 1.71B, random sites | original | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, random sites | replication | 0 | 0 | 2 | 0 | 0 | 0 |
| 1.71B, digit mean | original | 0 | 0 | 1 | 0 | 0 | 0 |
| 1.71B, digit mean | replication | 1 | 0 | 0 | 2 | 2 | 0 |

Pooling the two sets gives 16 pairs per operation. Gained counts pairs solved only when the correct work is supplied. Lost counts pairs solved unaided but missed with the correct work. Switch counts the subset of Given that follows the other calculation in both directions when the work is exchanged.

| File | Operation | Self | Given | Gained | Lost | Switch |
|---|---|---:|---:|---:|---:|---:|
| Worked steps | Arithmetic | 0 | 16 | 16 | 0 | 15 |
| Worked steps | Order | 7 | 12 | 6 | 1 | 8 |
| Worked steps | Coordinate | 4 | 15 | 11 | 0 | 13 |
| Worked steps | Correction | 16 | 16 | 0 | 0 | 15 |
| 1.71B, trained steps | Arithmetic | 0 | 0 | 0 | 0 | 0 |
| 1.71B, trained steps | Order | 0 | 0 | 0 | 0 | 0 |
| 1.71B, trained steps | Coordinate | 0 | 1 | 1 | 0 | 1 |
| 1.71B, trained steps | Correction | 2 | 0 | 0 | 2 | 0 |
| 1.71B, answer sites | Arithmetic | 0 | 0 | 0 | 0 | 0 |
| 1.71B, answer sites | Order | 0 | 0 | 0 | 0 | 0 |
| 1.71B, answer sites | Coordinate | 0 | 1 | 1 | 0 | 1 |
| 1.71B, answer sites | Correction | 1 | 0 | 0 | 1 | 0 |
| 1.71B, reverse signal | Arithmetic | 0 | 0 | 0 | 0 | 0 |
| 1.71B, reverse signal | Order | 0 | 0 | 0 | 0 | 0 |
| 1.71B, reverse signal | Coordinate | 0 | 0 | 0 | 0 | 0 |
| 1.71B, reverse signal | Correction | 0 | 0 | 0 | 0 | 0 |
| 1.71B, random sites | Arithmetic | 0 | 0 | 0 | 0 | 0 |
| 1.71B, random sites | Order | 0 | 0 | 0 | 0 | 0 |
| 1.71B, random sites | Coordinate | 0 | 2 | 2 | 0 | 0 |
| 1.71B, random sites | Correction | 0 | 0 | 0 | 0 | 0 |
| 1.71B, digit mean | Arithmetic | 0 | 0 | 0 | 0 | 0 |
| 1.71B, digit mean | Order | 0 | 0 | 0 | 0 | 0 |
| 1.71B, digit mean | Coordinate | 0 | 0 | 0 | 0 | 0 |
| 1.71B, digit mean | Correction | 1 | 1 | 1 | 1 | 0 |

### Does the final number change by the right amount?

On these arithmetic pairs the last withdrawal increases by one. On coordinate pairs the final move increases by one. Numeric requires two completed integer replies. Changed counts different integers. Delta requires the right signed change, even if both replies are wrong by the same amount. Both requires the two correct numbers. Each row has 16 pairs. This exploratory check cannot separate a learned one-unit adjustment from more general calculation.

| File | Operation | Work | Numeric | Changed | Delta | Both |
|---|---|---|---:|---:|---:|---:|
| Worked steps | Arithmetic | self | 16 | 16 | 15 | 0 |
| Worked steps | Arithmetic | given | 16 | 16 | 16 | 16 |
| Worked steps | Coordinate | self | 16 | 16 | 8 | 4 |
| Worked steps | Coordinate | given | 16 | 16 | 16 | 15 |
| 1.71B, trained steps | Arithmetic | self | 16 | 12 | 2 | 0 |
| 1.71B, trained steps | Arithmetic | given | 16 | 13 | 1 | 0 |
| 1.71B, trained steps | Coordinate | self | 16 | 4 | 0 | 0 |
| 1.71B, trained steps | Coordinate | given | 16 | 9 | 4 | 1 |
| 1.71B, answer sites | Arithmetic | self | 15 | 14 | 0 | 0 |
| 1.71B, answer sites | Arithmetic | given | 16 | 16 | 1 | 0 |
| 1.71B, answer sites | Coordinate | self | 16 | 15 | 1 | 0 |
| 1.71B, answer sites | Coordinate | given | 16 | 15 | 3 | 1 |
| 1.71B, reverse signal | Arithmetic | self | 16 | 12 | 1 | 0 |
| 1.71B, reverse signal | Arithmetic | given | 16 | 15 | 1 | 0 |
| 1.71B, reverse signal | Coordinate | self | 16 | 14 | 3 | 0 |
| 1.71B, reverse signal | Coordinate | given | 16 | 13 | 5 | 0 |
| 1.71B, random sites | Arithmetic | self | 16 | 12 | 2 | 0 |
| 1.71B, random sites | Arithmetic | given | 16 | 13 | 0 | 0 |
| 1.71B, random sites | Coordinate | self | 16 | 5 | 2 | 0 |
| 1.71B, random sites | Coordinate | given | 16 | 9 | 4 | 2 |
| 1.71B, digit mean | Arithmetic | self | 2 | 2 | 0 | 0 |
| 1.71B, digit mean | Arithmetic | given | 8 | 8 | 1 | 0 |
| 1.71B, digit mean | Coordinate | self | 14 | 12 | 1 | 0 |
| 1.71B, digit mean | Coordinate | given | 14 | 14 | 1 | 0 |

## Do activations from a wider student help compute a different answer?

In the [answer intervention](ACTIVATIONS.md#can-the-smaller-model-convert-a-copied-input-into-a-different-answer) the changed answer token differs from both changed question tokens. The answer probe supplies the reference calculation and the common answer prefix. The copy control stops before the changed input appears in the calculation. All scores concern just one token on each side of a pair.

We add half the difference of the wider worked model's down projection outputs to one example and subtract it from the other. Aligned and Reversed are changes in the margin for the correct token over the alternative, relative to the 1.71B worked model. Half gap is half their difference. Positive counts pairs where Aligned beats Reversed. The last three columns count pairs with both tokens correct. Discovery selected the layers on 16 pairs. Replication uses 32 fresh pairs.

| Layers | Set | Probe | Aligned | Reversed | Half gap | Positive | Parent | Aligned both | Reversed both |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| answer 21, 23, 24, 25 | discovery /16 | answer | +3.584 | -3.656 | +3.620 | 16 | 0 | 13 | 0 |
| answer 21, 23, 24, 25 | discovery /16 | copy | +3.202 | -5.559 | +4.380 | 16 | 16 | 16 | 12 |
| answer 21, 23, 24, 25 | replication /32 | answer | +3.364 | -3.512 | +3.438 | 32 | 0 | 25 | 0 |
| answer 21, 23, 24, 25 | replication /32 | copy | +3.693 | -5.912 | +4.802 | 32 | 32 | 32 | 19 |
| quiet 0, 3, 4, 9 | discovery /16 | answer | +0.014 | +0.014 | +0.000 | 3 | 0 | 0 | 0 |
| quiet 0, 3, 4, 9 | discovery /16 | copy | -0.008 | -0.027 | +0.010 | 6 | 16 | 16 | 16 |
| quiet 0, 3, 4, 9 | replication /32 | answer | -0.016 | -0.007 | -0.004 | 5 | 0 | 0 | 0 |
| quiet 0, 3, 4, 9 | replication /32 | copy | -0.009 | +0.000 | -0.004 | 6 | 32 | 32 | 32 |
| random 8, 13, 17, 19 | discovery /16 | answer | +0.035 | -0.020 | +0.027 | 8 | 0 | 1 | 0 |
| random 8, 13, 17, 19 | discovery /16 | copy | -0.016 | -0.025 | +0.005 | 5 | 16 | 16 | 16 |
| random 8, 13, 17, 19 | replication /32 | answer | +0.013 | -0.030 | +0.021 | 15 | 0 | 4 | 0 |
| random 8, 13, 17, 19 | replication /32 | copy | -0.010 | -0.018 | +0.004 | 14 | 32 | 32 | 32 |

### Does the signal survive a fixed-size weight edit?

The four refits replace both factors of four existing rank-eight adapters. Only earlier training examples enter the regression. No paired activations or donor model are available during evaluation. The replication cases also appear in the activation comparisons above. Each operation contributes eight pairs. See the separate [standalone reasoning and game checks](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) and [tool trials](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens).

| File | Answer /32 | Margin | Copy /32 | Arithmetic /8 | Order /8 | Coordinate /8 | Correction /8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B worked | 30 | +8.552 | 32 | 8 | 7 | 7 | 8 |
| 1.71B worked | 0 | +0.114 | 32 | 0 | 0 | 0 | 0 |
| 1.71B, answer sites | 4 | +1.812 | 32 | 1 | 1 | 2 | 0 |
| 1.71B, reverse signal | 0 | -0.067 | 32 | 0 | 0 | 0 | 0 |
| 1.71B, random sites | 0 | +0.116 | 32 | 0 | 0 | 0 | 0 |
| 1.71B, quiet sites | 0 | +0.100 | 32 | 0 | 0 | 0 | 0 |

## Can the same answer signal move between unrelated problems?

The [controlled digit experiment](ACTIVATIONS.md#does-the-transferred-signal-follow-the-input-or-the-answer-digit) crosses the changed operand and the answer digit at four frozen layers. Each set has eight groups of eight pairs. The first set has four earlier steps and the second has six. Each intervention uses an equally long vector at a given site for a given pair. All changes come from the 2.69B worked student. The model receives the work and the shared answer prefix.

Half gap is half the difference between adding and subtracting the signal, in the correct digit's margin over the alternative. Both requires the correct final digit on both questions when adding the signal. Parent and Donor score the same pairs without interventions. Each numerator is out of 64.

| Set | Which digits match | Half gap | Both | Reversed both | Parent | Donor |
|---|---|---:|---:|---:|---:|---:|
| First | Own | +6.513 | 61 | 0 | 7 | 63 |
| First | Same answer | +6.464 | 60 | 0 | 7 | 63 |
| First | Same input | +0.945 | 0 | 0 | 7 | 63 |
| First | Neither | +0.907 | 0 | 0 | 7 | 63 |
| First | Other operation, same answer | +6.512 | 63 | 0 | 7 | 63 |
| First | Other operation, neither | +0.979 | 0 | 0 | 7 | 63 |
| Repeat | Own | +6.378 | 61 | 0 | 7 | 63 |
| Repeat | Same answer | +6.345 | 63 | 0 | 7 | 63 |
| Repeat | Same input | +0.918 | 0 | 0 | 7 | 63 |
| Repeat | Neither | +0.860 | 0 | 0 | 7 | 63 |
| Repeat | Other operation, same answer | +6.431 | 63 | 0 | 7 | 63 |
| Repeat | Other operation, neither | +0.942 | 0 | 0 | 7 | 63 |

Within an operation we subtract the effect of matching only the input from the effect of matching only the answer. Across operations we compare matching only the answer with matching neither. The counts give groups with a positive difference. All eight contrasts within each group reuse the same examples. Selecting a donor by answer requires knowing that answer.

| Set | Within operation | Positive /8 | Across operations | Positive /8 |
|---|---:|---:|---:|---:|
| First | +5.519 | 8 | +5.532 | 8 |
| Repeat | +5.427 | 8 | +5.489 | 8 |

Each row below identifies the operation the smaller model solves. Across is the difference in half gaps for the same answer versus neither, with signals from the other operation. The remaining columns count correct pairs out of 32. Same answer and Same input use donors from the same operation. The final two columns use donors from the other operation.

| Set | Recipient | Across | Parent | Own | Same answer | Same input | Other, same answer | Other, neither |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| First | Subtraction | +5.335 | 0 | 31 | 31 | 0 | 31 | 0 |
| First | Addition | +5.730 | 7 | 30 | 29 | 0 | 32 | 0 |
| Repeat | Subtraction | +5.559 | 0 | 31 | 32 | 0 | 31 | 0 |
| Repeat | Addition | +5.419 | 7 | 30 | 31 | 0 | 32 | 0 |

## Can the students identify a digit from their own activations?

The [single-question readout](ACTIVATIONS.md#can-the-model-recover-a-digit-without-a-matching-donor) fits a separate ten-way linear classifier at each position and layer. All fits use 400 training questions. Each of the two test depths contributes 100 subtraction and 100 addition questions. The input and target digits occur together exactly once in each block of 100. Random guessing averages 40 of 400. The classifiers see one question at a time and have no access to the last answer digit.

Question stops at the prompt. Work includes the reference calculation but no answer. Prefix adds all earlier digits of the answer. The ordinary model prediction uses this same prefix and the entire vocabulary. The earlier swap [chose its signal using the answer](reports/cognition.md#can-the-same-answer-signal-move-between-unrelated-problems). Its questions differ from these.

| Student | Readout | Subtract 4 /100 | Add 4 /100 | Subtract 6 /100 | Add 6 /100 | Total /400 | Both /200 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2.69B | Model, prefix | 100 | 97 | 100 | 99 | 396 | 196 |
| 2.69B | Layer 20, question | 10 | 12 | 10 | 10 | 42 | 1 |
| 2.69B | Layer 20, work | 12 | 15 | 15 | 23 | 65 | 5 |
| 2.69B | Layer 20, prefix | 18 | 25 | 11 | 24 | 78 | 12 |
| 2.69B | Layer 21, question | 9 | 9 | 7 | 10 | 35 | 0 |
| 2.69B | Layer 21, work | 16 | 44 | 12 | 53 | 125 | 31 |
| 2.69B | Layer 21, prefix | 100 | 100 | 100 | 100 | 400 | 200 |
| 1.71B | Model, prefix | 18 | 30 | 11 | 35 | 94 | 15 |
| 1.71B | Layer 20, question | 15 | 10 | 9 | 6 | 40 | 4 |
| 1.71B | Layer 20, work | 25 | 15 | 26 | 15 | 81 | 9 |
| 1.71B | Layer 20, prefix | 27 | 32 | 11 | 22 | 92 | 20 |
| 1.71B | Layer 21, question | 11 | 13 | 10 | 9 | 43 | 0 |
| 1.71B | Layer 21, work | 22 | 17 | 24 | 20 | 83 | 10 |
| 1.71B | Layer 21, prefix | 46 | 70 | 31 | 71 | 218 | 66 |

### What can a linear classifier recover at each layer?

The three numbers per cell count correct predictions of the final operand digit, the final answer digit and the final answer digit with training labels shuffled. Each number is out of 400. The layer numbers start at zero. Looking across all layers is exploratory. The probes on the inputs to the down projections show which representations a fitted classifier can use.

| Layer | 2.69B question | 2.69B work | 2.69B prefix | 1.71B question | 1.71B work | 1.71B prefix |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 79 / 34 / 45 | 212 / 51 / 44 | 49 / 51 / 39 | 96 / 42 / 37 | 214 / 44 / 41 | 47 / 50 / 40 |
| 1 | 101 / 44 / 40 | 400 / 47 / 46 | 139 / 57 / 45 | 95 / 37 / 38 | 400 / 40 / 45 | 146 / 53 / 37 |
| 2 | 89 / 41 / 39 | 400 / 51 / 43 | 287 / 60 / 43 | 95 / 44 / 42 | 400 / 51 / 44 | 335 / 55 / 47 |
| 3 | 99 / 40 / 36 | 399 / 47 / 45 | 239 / 58 / 44 | 92 / 42 / 37 | 400 / 66 / 46 | 248 / 63 / 42 |
| 4 | 82 / 44 / 38 | 400 / 46 / 47 | 278 / 61 / 41 | 100 / 39 / 33 | 400 / 69 / 37 | 282 / 64 / 39 |
| 5 | 80 / 44 / 35 | 400 / 56 / 52 | 285 / 73 / 40 | 72 / 34 / 36 | 400 / 86 / 45 | 302 / 76 / 37 |
| 6 | 84 / 43 / 34 | 400 / 52 / 39 | 272 / 71 / 40 | 62 / 32 / 38 | 400 / 86 / 44 | 309 / 69 / 35 |
| 7 | 81 / 46 / 33 | 399 / 56 / 48 | 259 / 75 / 35 | 96 / 51 / 39 | 400 / 83 / 42 | 295 / 70 / 45 |
| 8 | 112 / 44 / 40 | 399 / 52 / 52 | 242 / 70 / 41 | 113 / 41 / 41 | 400 / 81 / 39 | 290 / 66 / 41 |
| 9 | 114 / 53 / 37 | 394 / 58 / 43 | 220 / 76 / 44 | 123 / 53 / 39 | 400 / 83 / 41 | 282 / 78 / 41 |
| 10 | 107 / 47 / 45 | 392 / 45 / 33 | 218 / 77 / 40 | 151 / 43 / 35 | 400 / 74 / 41 | 282 / 78 / 39 |
| 11 | 114 / 40 / 43 | 381 / 58 / 42 | 197 / 73 / 42 | 154 / 42 / 42 | 399 / 80 / 32 | 295 / 76 / 41 |
| 12 | 113 / 46 / 40 | 371 / 45 / 37 | 205 / 83 / 36 | 119 / 48 / 34 | 398 / 81 / 40 | 334 / 88 / 41 |
| 13 | 103 / 38 / 38 | 354 / 62 / 47 | 214 / 81 / 44 | 94 / 47 / 37 | 399 / 85 / 43 | 322 / 81 / 39 |
| 14 | 85 / 37 / 42 | 348 / 57 / 38 | 224 / 88 / 39 | 137 / 42 / 42 | 398 / 89 / 48 | 336 / 86 / 40 |
| 15 | 92 / 40 / 43 | 357 / 49 / 48 | 232 / 92 / 48 | 123 / 37 / 44 | 398 / 88 / 41 | 342 / 93 / 41 |
| 16 | 90 / 40 / 37 | 377 / 57 / 42 | 242 / 91 / 42 | 89 / 39 / 35 | 395 / 76 / 36 | 323 / 86 / 38 |
| 17 | 90 / 31 / 49 | 397 / 54 / 51 | 354 / 101 / 40 | 106 / 44 / 33 | 398 / 75 / 47 | 342 / 92 / 49 |
| 18 | 90 / 33 / 44 | 400 / 64 / 46 | 369 / 91 / 45 | 105 / 34 / 34 | 399 / 82 / 53 | 343 / 97 / 49 |
| 19 | 98 / 45 / 38 | 399 / 71 / 52 | 371 / 96 / 54 | 81 / 37 / 37 | 400 / 79 / 50 | 331 / 93 / 38 |
| 20 | 80 / 42 / 36 | 400 / 65 / 44 | 351 / 78 / 53 | 92 / 40 / 33 | 398 / 81 / 52 | 322 / 92 / 41 |
| 21 | 73 / 35 / 34 | 390 / 125 / 42 | 400 / 400 / 36 | 65 / 43 / 34 | 393 / 83 / 50 | 399 / 218 / 36 |
| 22 | 57 / 33 / 39 | 390 / 152 / 42 | 400 / 400 / 39 | 65 / 36 / 41 | 394 / 82 / 52 | 396 / 202 / 50 |
| 23 | 59 / 36 / 38 | 385 / 174 / 37 | 400 / 399 / 38 | 57 / 38 / 41 | 399 / 87 / 47 | 398 / 209 / 43 |
| 24 | 55 / 41 / 43 | 374 / 218 / 38 | 400 / 397 / 34 | 64 / 38 / 36 | 393 / 78 / 44 | 396 / 199 / 45 |
| 25 | 51 / 43 / 45 | 375 / 220 / 35 | 400 / 396 / 30 | 71 / 37 / 39 | 393 / 76 / 47 | 397 / 210 / 43 |

## Can the four layers use an answer signal learned from training alone?

The [fixed-size weight edits](ACTIVATIONS.md#can-a-fixed-size-edit-use-the-models-own-prediction) fit one average response per answer digit from separate 2.69B calibration examples. The offset control shifts the digit by five modulo ten. The opposite control negates the change. The 1.71B student receives the known calculation and earlier digits. It must predict the last digit from its own activations. No paired examples or wider model are available at test time.

Last applies the new weights only at the final position. All applies them to every position and checks the answer after export and reload. Both requires the correct last digit on each member of a pair. Each file keeps the original adapter size. The [standalone reasoning and game tests](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) and [tool tests](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens) assess the exported versions.

| File | Positions | Subtract 4 /100 | Add 4 /100 | Subtract 6 /100 | Add 6 /100 | Total /400 | Both /200 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.71B trained steps | Unedited | 18 | 30 | 11 | 35 | 94 | 15 |
| 1.71B, digit mean | Last | 42 | 54 | 34 | 58 | 188 | 56 |
| 1.71B, digit mean | All | 42 | 51 | 24 | 59 | 176 | 50 |
| 1.71B, offset digit | Last | 24 | 12 | 13 | 20 | 69 | 7 |
| 1.71B, offset digit | All | 21 | 13 | 11 | 20 | 65 | 8 |
| 1.71B, opposite digit signal | Last | 6 | 3 | 4 | 1 | 14 | 1 |
| 1.71B, opposite digit signal | All | 4 | 2 | 6 | 3 | 15 | 0 |

## How far can we remove the answer prefix in the standalone runtime?

On the [same 400 fresh questions](ACTIVATIONS.md#does-the-digit-edit-help-complete-the-same-answers), the model receives the worked calculation. Withhold the last digit, the last two digits or the whole answer. The last two tests coincide on two-digit answers. Each run gives the exported file eight tokens. Next counts correct first predictions and Exact requires the entire missing suffix and end token. Both requires both replies of the pair to be exact. Lost and Added compare exact replies with the unedited 1.71B student. Length counts wrong lengths or unfinished replies.

| File | Withheld | Next /400 | Exact /400 | Both /200 | Lost | Added | Length |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.71B trained steps | last | 107 | 107 | 18 | 0 | 0 | 6 |
| 1.71B trained steps | two | 178 | 55 | 9 | 0 | 0 | 33 |
| 1.71B trained steps | whole | 272 | 52 | 9 | 0 | 0 | 33 |
| 1.71B, digit mean | last | 180 | 156 | 44 | 46 | 95 | 88 |
| 1.71B, digit mean | two | 155 | 76 | 18 | 23 | 44 | 93 |
| 1.71B, digit mean | whole | 199 | 69 | 15 | 22 | 39 | 102 |
| 2.69B trained steps | last | 398 | 393 | 196 | 3 | 289 | 7 |
| 2.69B trained steps | two | 400 | 392 | 195 | 3 | 340 | 7 |
| 2.69B trained steps | whole | 398 | 390 | 193 | 3 | 341 | 7 |
| 1.75B, fitted input | last | 331 | 331 | 143 | 8 | 232 | 15 |
| 1.75B, fitted input | two | 209 | 166 | 54 | 8 | 119 | 37 |
| 1.75B, fitted input | whole | 279 | 162 | 56 | 8 | 118 | 41 |
| 1.75B, wider block | last | 168 | 168 | 36 | 22 | 83 | 25 |
| 1.75B, wider block | two | 205 | 91 | 19 | 14 | 50 | 40 |
| 1.75B, wider block | whole | 275 | 88 | 20 | 13 | 49 | 52 |
| 1.75B, shuffled input | last | 61 | 61 | 4 | 68 | 22 | 20 |
| 1.75B, shuffled input | two | 192 | 36 | 1 | 37 | 18 | 38 |
| 1.75B, shuffled input | whole | 278 | 37 | 2 | 35 | 20 | 43 |
| 1.75B, requantized block | last | 168 | 168 | 36 | 22 | 83 | 26 |
| 1.75B, requantized block | two | 203 | 89 | 18 | 14 | 48 | 42 |
| 1.75B, requantized block | whole | 276 | 86 | 19 | 13 | 47 | 51 |

### Did generation reach the right final position?

When generating the full number, Prefix counts replies that reached the last digit with the correct preceding digits. Through also requires the correct final digit. Exact requires the end token too. Missed prefix counts cases where the model predicted the last digit given the correct prefix but failed to generate that prefix itself. Repeat counts identical token sequences on the 228 two-digit questions that received the same input twice.

| File | Prefix /400 | Through /400 | Exact /400 | Missed prefix /400 | Repeat /228 |
|---|---:|---:|---:|---:|---:|
| 1.71B trained steps | 171 | 52 | 52 | 53 | 217 |
| 1.71B, digit mean | 140 | 75 | 69 | 103 | 213 |
| 2.69B trained steps | 398 | 395 | 390 | 2 | 228 |
| 1.75B, fitted input | 202 | 162 | 162 | 167 | 225 |
| 1.75B, wider block | 192 | 88 | 88 | 82 | 223 |
| 1.75B, shuffled input | 185 | 37 | 37 | 24 | 219 |
| 1.75B, requantized block | 193 | 86 | 86 | 82 | 222 |

### Is the first digit or the rest of the number wrong?

Each cell gives correct first digits followed by exact complete replies when no answer digit was supplied. All rows receive the calculation. Grouping by the correct answer length is diagnostic. The generator does not receive the target length. Only subtraction includes three-digit answers, so overall differences by operation mix length and task.

| File | Subtract two digits /28 | Subtract three digits /172 | Add two digits /200 |
|---|---:|---:|---:|
| 1.71B trained steps | 0 / 0 | 111 / 2 | 161 / 50 |
| 1.71B, digit mean | 2 / 1 | 66 / 1 | 131 / 67 |
| 2.69B trained steps | 28 / 28 | 170 / 170 | 200 / 192 |
| 1.75B, fitted input | 4 / 4 | 110 / 31 | 165 / 127 |
| 1.75B, wider block | 0 / 0 | 111 / 10 | 164 / 78 |
| 1.75B, shuffled input | 0 / 0 | 113 / 6 | 165 / 31 |
| 1.75B, requantized block | 0 / 0 | 112 / 10 | 164 / 76 |

## Is the layer 21 change in the incoming state or the weights?

The [layer comparison](ACTIVATIONS.md#does-layer-21-need-wider-weights-or-a-better-input) reuses training examples and tests 400 new questions. The complete reference calculation and earlier answer digits are available. Full permits the whole vocabulary and Digits restricts the same logits to ten digits. Other counts unrestricted predictions outside that set. The wider block replacements are temporary weight changes at all positions. They add parameters and use the smaller model's own activations.

| Model | Full /400 | Both /200 | Digits /400 | Both /200 | Other |
|---|---:|---:|---:|---:|---:|
| 2.69B trained steps | 398 | 199 | 398 | 199 | 0 |
| 1.71B trained steps | 101 | 15 | 101 | 15 | 7 |
| 1.71B, digit mean | 183 | 58 | 183 | 58 | 0 |
| 1.71B, offset digit | 55 | 11 | 55 | 11 | 0 |
| 1.71B, opposite digit signal | 22 | 1 | 22 | 1 | 0 |
| Wider block 20 | 132 | 26 | 132 | 26 | 7 |
| Wider block 21 | 165 | 34 | 171 | 37 | 24 |
| Wider block 22 | 97 | 15 | 97 | 15 | 3 |

### What happens when we cross the state and the block?

N uses the 1.71B student and W uses the 2.69B student. The first letter supplies the input to the feed-forward block and the second its weights, including the adapter. The four probe columns count correct final digits from separate linear classifiers. The last two columns count actual next-token decisions in the smaller model after replacing just the final position's block output. Each intervention uses the same question at the same position. The original residual stream stays in place.

| Layer | Source | Input /400 | Gate /400 | Up /400 | Product /400 | Actual /400 | Both /200 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20 | NN | 79 | 83 | 84 | 75 | 101 | 15 |
| 20 | NW | 79 | 85 | 80 | 74 | 115 | 21 |
| 20 | WN | 82 | 83 | 85 | 77 | 103 | 13 |
| 20 | WW | 82 | 84 | 81 | 74 | 111 | 22 |
| 21 | NN | 87 | 152 | 83 | 206 | 101 | 15 |
| 21 | NW | 87 | 190 | 82 | 312 | 159 | 32 |
| 21 | WN | 88 | 238 | 91 | 349 | 160 | 30 |
| 21 | WW | 88 | 318 | 88 | 397 | 354 | 164 |
| 22 | NN | 206 | 205 | 191 | 198 | 101 | 15 |
| 22 | NW | 206 | 216 | 198 | 223 | 92 | 14 |
| 22 | WN | 399 | 399 | 398 | 398 | 156 | 38 |
| 22 | WW | 399 | 399 | 397 | 399 | 292 | 110 |

### How much does the input change the effect of wider weights?

Each count measures the change in correct last digits out of 400 when the wider weights replace the smaller ones at the final position. The interaction subtracts the first change from the second. Its size depends on the accuracy scale.

| Layer | With smaller input | With wider input | Interaction |
|---|---:|---:|---:|
| 20 | 14 | 8 | -6 |
| 21 | 58 | 194 | 136 |
| 22 | -9 | 136 | 145 |

## Can a second pass review the last digit of the student's own answer?

This [exploratory follow-up](ACTIVATIONS.md#can-the-student-review-its-own-last-digit) reuses 400 questions from the prefix test in the first set. Repeat uses a separate seed with the same review rule and no tuning. Provided supplies only the calculation. Unaided starts at the question. Neither supplies any digits of the answer. The unedited student writes the draft. Both reviewers receive the same draft through its penultimate digit and can replace only its last digit. Lost and Added compare against the draft. Time includes the draft and the indicated review calls. It excludes loading or switching adapters.

The edited reviewer adds a second 2,133,696-byte adapter. The base and both adapters together occupy 1,068,030,240 bytes. The experiment runs the two adapters in sequence.

| Set | Input | Reviewer | Eligible | Changed | Correct /400 | Both /200 | Lost | Added | Seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| First | provided | None | 400 | 0 | 56 | 10 | 0 | 0 | 7.5 |
| First | provided | Original | 400 | 16 | 54 | 9 | 2 | 0 | 13.7 |
| First | provided | Edited | 400 | 203 | 83 | 21 | 13 | 40 | 14.3 |
| First | unaided | None | 400 | 0 | 7 | 0 | 0 | 0 | 18.3 |
| First | unaided | Original | 400 | 9 | 7 | 0 | 0 | 0 | 23.5 |
| First | unaided | Edited | 400 | 221 | 13 | 3 | 1 | 7 | 24.8 |
| Repeat | provided | None | 400 | 0 | 66 | 16 | 0 | 0 | 7.3 |
| Repeat | provided | Original | 400 | 11 | 66 | 17 | 1 | 1 | 13.5 |
| Repeat | provided | Edited | 400 | 204 | 101 | 24 | 13 | 48 | 14.0 |
| Repeat | unaided | None | 400 | 0 | 4 | 1 | 0 | 0 | 17.7 |
| Repeat | unaided | Original | 400 | 12 | 4 | 1 | 0 | 0 | 23.2 |
| Repeat | unaided | Edited | 400 | 246 | 2 | 1 | 2 | 0 | 24.3 |

### How do the review results differ by operation?

Each operation has 200 questions, each with a changed partner. The first two counts give exact draft and edited answers. Pair losses and gains count groups of two relative to the draft, keeping the same pair identities. The second set uses fresh examples from the same templates and model files.

| Set | Input | Operation | Draft /200 | Edited /200 | Draft pairs /100 | Edited pairs /100 | Pairs lost | Pairs gained |
|---|---|---|---:|---:|---:|---:|---:|---:|
| First | provided | Subtract | 5 | 4 | 0 | 0 | 0 | 0 |
| First | provided | Add | 51 | 79 | 10 | 21 | 3 | 14 |
| First | unaided | Subtract | 1 | 1 | 0 | 0 | 0 | 0 |
| First | unaided | Add | 6 | 12 | 0 | 3 | 0 | 3 |
| Repeat | provided | Subtract | 2 | 3 | 0 | 0 | 0 | 0 |
| Repeat | provided | Add | 64 | 98 | 16 | 24 | 4 | 12 |
| Repeat | unaided | Subtract | 0 | 0 | 0 | 0 | 0 | 0 |
| Repeat | unaided | Add | 4 | 2 | 1 | 1 | 0 | 0 |

### Which unaided teacher answers did the two-pass system preserve?

The 120B teacher receives the same bare questions and up to 768 tokens. The student has the same draft budget and up to two extra tokens on eligible reviews. Neither receives tools or a worked calculation. The original and edited reviewers both start from the same draft. Losses count teacher successes missed. Additions count successful replies unique to the student.

| Set | Student | Teacher /400 | Teacher pairs /200 | Lost | Added | Pairs lost | Pairs added |
|---|---|---:|---:|---:|---:|---:|---:|
| First | Draft | 400 | 200 | 393 | 0 | 200 | 0 |
| First | Original | 400 | 200 | 393 | 0 | 200 | 0 |
| First | Edited | 400 | 200 | 387 | 0 | 197 | 0 |
| Repeat | Draft | 400 | 200 | 396 | 0 | 199 | 0 |
| Repeat | Original | 400 | 200 | 396 | 0 | 199 | 0 |
| Repeat | Edited | 400 | 200 | 398 | 0 | 199 | 0 |

## Do unaided answers track a one-unit change?

The final amount increases by one for addition and falls by one for subtraction. In both cases the answer should rise by one. Each row pools 200 pairs from the two [unaided panels](ACTIVATIONS.md#do-unaided-answers-respond-to-the-last-change). We check the numeric response even when the model missed the correct total. Only Exact earns pair credit.

The columns from Exact through Missing are mutually exclusive. Format means both numbers are right with different formatting. Offset means the two numbers are wrong by the same nonzero amount. Other counts remaining numeric changes. All +1 sums Exact, Format and Offset. Unrelated is the expected count of +1 changes after pairing each first response with every unrelated second response within its task, length and set.

| File | Task | Exact | Format | Offset | −1 | Same | Other | Missing | All +1 | Unrelated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | Subtract | 200 | 0 | 0 | 0 | 0 | 0 | 0 | 200 | 0.5 |
| 120B teacher | Add | 200 | 0 | 0 | 0 | 0 | 0 | 0 | 200 | 4.2 |
| Original drafts | Subtract | 0 | 0 | 1 | 2 | 58 | 139 | 0 | 1 | 0.4 |
| Original drafts | Add | 1 | 0 | 18 | 31 | 76 | 74 | 0 | 19 | 4.3 |
| Edited review | Subtract | 0 | 0 | 12 | 12 | 29 | 147 | 0 | 12 | 1.7 |
| Edited review | Add | 4 | 0 | 40 | 37 | 32 | 87 | 0 | 44 | 5.9 |
| 1.71B, trained steps | Subtract | 0 | 0 | 0 | 2 | 52 | 146 | 0 | 0 | 0.5 |
| 1.71B, trained steps | Add | 1 | 0 | 23 | 32 | 77 | 67 | 0 | 24 | 4.1 |
| 1.75B, fitted input | Subtract | 0 | 0 | 54 | 3 | 6 | 137 | 0 | 54 | 2.0 |
| 1.75B, fitted input | Add | 2 | 0 | 58 | 15 | 45 | 80 | 0 | 60 | 2.7 |
| 1.75B, wider block | Subtract | 0 | 0 | 13 | 10 | 18 | 159 | 0 | 13 | 2.2 |
| 1.75B, wider block | Add | 1 | 0 | 17 | 21 | 92 | 69 | 0 | 18 | 2.9 |

## Can a fitted change to the incoming state replace the wider input?

This [weight test](ACTIVATIONS.md#can-we-learn-the-wider-input-at-layer-21) changes the gate and up matrices in layer 21, then runs all positions with the small model's own activations. The training examples are shared with the earlier probes. The 400 test questions are new. Each includes the calculation and earlier digits. Restoring one wider block adds 37,781,504 parameters including its adapter. These scores use the weights in memory.

State error divides the distance to the wider incoming state by its original value over all 400 cases. The same change to the input is used for both widths. A value below one means a closer match. Accuracy counts actual unrestricted last digits. The last column counts correct predictions if the model can only choose a digit.

| Block width | Fit | State error | Correct /400 | Both /200 | Digits /400 |
|---|---|---:|---:|---:|---:|
| 2,048 | unaltered | 1.000 | 108 | 22 | 109 |
| 2,048 | matched | 0.323 | 128 | 24 | 132 |
| 2,048 | shuffled | 0.632 | 68 | 7 | 68 |
| 6,144 | unaltered | 1.000 | 171 | 38 | 181 |
| 6,144 | matched | 0.323 | 327 | 140 | 345 |
| 6,144 | shuffled | 0.632 | 71 | 9 | 78 |

The correction changed the narrow block's score by +20 and the wide block's score by +156. The interaction was +136 correct digits on the accuracy scale.

## Does the fitted input correction repeat on new questions?

The [repeat](ACTIVATIONS.md#do-the-layer-21-interactions-repeat) uses 400 new questions, the original calibration data and the same layer, width choices, correction and shuffled control. Each example still includes the calculation and earlier answer digits.

State error divides the distance to the wider incoming state by its original value over all 400 cases. The same change to the input is used for both widths. A value below one means a closer match. Accuracy counts actual unrestricted last digits. The last column counts correct predictions if the model can only choose a digit.

| Block width | Fit | State error | Correct /400 | Both /200 | Digits /400 |
|---|---|---:|---:|---:|---:|
| 2,048 | unaltered | 1.000 | 96 | 15 | 97 |
| 2,048 | matched | 0.327 | 128 | 21 | 131 |
| 2,048 | shuffled | 0.628 | 60 | 5 | 61 |
| 6,144 | unaltered | 1.000 | 160 | 34 | 167 |
| 6,144 | matched | 0.327 | 341 | 152 | 353 |
| 6,144 | shuffled | 0.628 | 58 | 9 | 60 |

The correction changed the narrow block's score by +32 and the wide block's score by +181. The interaction was +149 correct digits on the accuracy scale.

### Does the width advantage repeat for both operations and lengths?

This breakdown uses the same two panels and the same fitted correction. Narrow and Wide give the change in correct last digits after fitting, relative to the unaltered block at each width. The interaction subtracts the narrow gain from the wide gain. Pairs applies that subtraction to the number of two-question pairs solved in full. The last column uses a shuffled fit in place of the unaltered block as the reference for both widths. The supplied work and earlier digits are identical within a question.

| Set | Operation | Depth | Narrow /100 | Wide /100 | Interaction /100 | Pairs /50 | Interaction vs shuffled /100 |
|---|---|---:|---:|---:|---:|---:|---:|
| First | Subtract | 4 | +8 | +47 | +39 | +32 | +65 |
| First | Add | 4 | +1 | +35 | +34 | +22 | +43 |
| First | Subtract | 6 | +3 | +41 | +38 | +26 | +55 |
| First | Add | 6 | +8 | +33 | +25 | +20 | +33 |
| Repeat | Subtract | 4 | +5 | +51 | +46 | +36 | +68 |
| Repeat | Add | 4 | +7 | +41 | +34 | +24 | +42 |
| Repeat | Subtract | 6 | +14 | +51 | +37 | +31 | +57 |
| Repeat | Add | 6 | +6 | +38 | +32 | +21 | +48 |

## Does the layer 21 repair survive export?

We [replace just one feed-forward block](ACTIVATIONS.md#can-one-physically-wider-layer-preserve-the-repair). The test uses the 400 questions from the input correction repeat, including the reference steps and preceding digits. Raw scores come before encoding. Reload scores come after decoding the exported weights in the same PyTorch evaluator. The independent native generation test uses another panel.

Each file has 1,749,187,584 base parameters plus 1,097,728 adapter parameters. Only the two input projections are requantized. The wider block control keeps the original packed weights. The requantized control repeats encoding without changing the input. The same mixed-width adapter is used throughout. Totals include that adapter once and exclude runtime libraries.

| File | Base bytes | Adapter bytes | Total bytes | Raw /400 | Reload /400 | Raw pairs /200 | Reload pairs /200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.75B, fitted input | 1,083,325,472 | 2,199,232 | 1,085,524,704 | 341 | 339 | 152 | 153 |
| 1.75B, wider block | 1,083,325,472 | 2,199,232 | 1,085,524,704 | 160 | 160 | 34 | 34 |
| 1.75B, shuffled input | 1,083,325,472 | 2,199,232 | 1,085,524,704 | 58 | 62 | 9 | 10 |
| 1.75B, requantized block | 1,083,325,472 | 2,199,232 | 1,085,524,704 | 160 | 159 | 34 | 36 |

## Can the exported block improve unaided answers?

The [standalone test](ACTIVATIONS.md#can-one-physically-wider-layer-preserve-the-repair) presents the same 800 bare questions to each model, including the 120B teacher. Students get a single pass with the 768-token policy. There are no supplied calculations, answer digits or review calls. We run the small parent again. The two sets share templates. These are development comparisons. Lost and added count teacher successes missed and teacher failures solved by the current model.

| Model | Set | Correct /400 | Both /200 | Lost | Added | Pairs lost | Pairs added | Parent lost | Parent gains | Unfinished |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | First | 400 | 200 | 0 | 0 | 0 | 0 | 0 | 393 | 0 |
| 120B teacher | Repeat | 400 | 200 | 0 | 0 | 0 | 0 | 0 | 394 | 0 |
| 1.71B, trained steps | First | 7 | 0 | 393 | 0 | 200 | 0 | 0 | 0 | 0 |
| 1.71B, trained steps | Repeat | 6 | 1 | 394 | 0 | 199 | 0 | 0 | 0 | 0 |
| 1.75B, fitted input | First | 6 | 1 | 394 | 0 | 199 | 0 | 6 | 5 | 0 |
| 1.75B, fitted input | Repeat | 7 | 1 | 393 | 0 | 199 | 0 | 6 | 7 | 0 |
| 1.75B, wider block | First | 3 | 0 | 397 | 0 | 200 | 0 | 7 | 3 | 0 |
| 1.75B, wider block | Repeat | 6 | 1 | 394 | 0 | 199 | 0 | 6 | 6 | 0 |

### How much does one pass cost on these questions?

Batched seconds cover inference on all 800 questions, excluding loading. GPU totals sum reported model, adapter, cache and compute buffers. They exclude process overhead. The teacher uses another runtime. A dash marks an unavailable measurement.

| Model | Subtraction /400 | Addition /400 | Tokens | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 400 | 400 | 173,377 | – | 1700.3 |
| 1.71B, trained steps | 1 | 12 | 26,921 | 2,916.78 | 38.3 |
| 1.75B, fitted input | 2 | 11 | 26,399 | 2,943.55 | 38.1 |
| 1.75B, wider block | 2 | 7 | 25,761 | 2,943.55 | 38.0 |

## Can a channel ranking transfer between arithmetic tasks?

These [diagnostic classifiers](ACTIVATIONS.md#does-an-ordering-by-answer-digit-transfer-between-tasks) use the original 400 training examples. Each fit uses 100 questions from one task at one depth. We test on a different depth of the same task or switch both depth and task. We repeat for all four test blocks, supplying reference work and the preceding digits. The classifiers predict the last digit. Counts are out of 400, with 40 expected from random guessing. The rows share examples.

Wide uses the wider model's full feed-forward output. Small uses all 2,048 inputs to the small down projection. Each remaining column keeps 256 of those inputs, selected on the fitting block. Answer and Operand rank by the fraction of variance explained by the corresponding digit. Energy ranks by squared magnitude. Permuted uses shuffled answer labels for selection. Random uses a fixed seed. All classifiers learn the original labels. No weights are removed.

### Correct digits out of 400

| Layer | Task | Wide | Small | Answer | Operand | Energy | Permuted | Random |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | Same | 398 | 208 | 126 | 92 | 190 | 85 | 82 |
| 21 | Changed | 351 | 52 | 49 | 49 | 51 | 47 | 45 |
| 23 | Same | 400 | 166 | 134 | 133 | 142 | 145 | 129 |
| 23 | Changed | 378 | 51 | 47 | 54 | 53 | 43 | 47 |
| 24 | Same | 399 | 167 | 139 | 127 | 129 | 131 | 135 |
| 24 | Changed | 386 | 48 | 42 | 48 | 45 | 53 | 53 |
| 25 | Same | 396 | 165 | 155 | 134 | 146 | 136 | 148 |
| 25 | Changed | 393 | 59 | 50 | 50 | 53 | 51 | 51 |

### Complete pairs out of 200

| Layer | Task | Wide | Small | Answer | Operand | Energy | Permuted | Random |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | Same | 198 | 66 | 19 | 15 | 54 | 7 | 4 |
| 21 | Changed | 161 | 3 | 4 | 3 | 0 | 3 | 1 |
| 23 | Same | 200 | 48 | 26 | 27 | 33 | 33 | 25 |
| 23 | Changed | 180 | 3 | 3 | 3 | 3 | 2 | 2 |
| 24 | Same | 199 | 47 | 31 | 30 | 30 | 24 | 31 |
| 24 | Changed | 188 | 0 | 0 | 4 | 0 | 1 | 5 |
| 25 | Same | 197 | 37 | 31 | 25 | 26 | 29 | 33 |
| 25 | Changed | 195 | 3 | 0 | 1 | 2 | 5 | 4 |

### Do the same channels recur?

The intersection counts channels in both top 256 sets. Chance overlap averages 32. Same-task rows compare depths three and five for that task. The other rows compare the indicated task at depth three with the opposite task at depth five.

| Layer | Depth three | Depth five | Answer | Operand | Energy | Permuted | Random |
|---:|---|---|---:|---:|---:|---:|---:|
| 21 | Subtract | Subtract | 37 | 97 | 231 | 35 | 32 |
| 21 | Subtract | Add | 54 | 43 | 165 | 30 | 35 |
| 21 | Add | Add | 130 | 162 | 239 | 26 | 32 |
| 21 | Add | Subtract | 33 | 44 | 163 | 27 | 26 |
| 23 | Subtract | Subtract | 38 | 89 | 237 | 30 | 27 |
| 23 | Subtract | Add | 37 | 39 | 161 | 28 | 27 |
| 23 | Add | Add | 155 | 153 | 244 | 24 | 33 |
| 23 | Add | Subtract | 29 | 44 | 158 | 42 | 38 |
| 24 | Subtract | Subtract | 34 | 90 | 234 | 35 | 38 |
| 24 | Subtract | Add | 33 | 48 | 142 | 34 | 29 |
| 24 | Add | Add | 150 | 163 | 239 | 29 | 26 |
| 24 | Add | Subtract | 35 | 51 | 144 | 33 | 36 |
| 25 | Subtract | Subtract | 44 | 84 | 234 | 38 | 24 |
| 25 | Subtract | Add | 39 | 46 | 169 | 36 | 35 |
| 25 | Add | Add | 156 | 148 | 239 | 25 | 30 |
| 25 | Add | Subtract | 32 | 46 | 170 | 24 | 37 |

## Does shifting the task average recover cross-task predictions?

This [follow-up](ACTIVATIONS.md#could-a-change-of-template-hide-a-shared-answer-signal) uses the same calibration examples as the channel ranking. The small output is reconstructed on CPU from saved inputs and the original quantized down projection and adapter with float32 arithmetic. The wider output was recorded on the GPU. These are predictions by a separate classifier.

Same changes depth only. Cross changes both depth and operation. Center shifts the target task toward the training task using their feature means measured at the training depth. Reverse changes the sign. Each entry shows correct digits out of 400 and pairs out of 200. The averages use no test examples.

| Layer | Features | Same | Cross | Center | Reverse |
|---:|---|---:|---:|---:|---:|
| 21 | Wider output | 398 / 198 | 351 / 161 | 365 / 172 | 298 / 117 |
| 21 | Small input | 208 / 66 | 52 / 3 | 58 / 2 | 47 / 1 |
| 21 | Small output | 206 / 64 | 52 / 2 | 72 / 5 | 44 / 0 |
| 23 | Wider output | 400 / 200 | 378 / 180 | 387 / 188 | 359 / 163 |
| 23 | Small input | 166 / 48 | 51 / 3 | 56 / 3 | 43 / 2 |
| 23 | Small output | 155 / 38 | 50 / 4 | 50 / 2 | 48 / 2 |
| 24 | Wider output | 399 / 199 | 386 / 188 | 390 / 192 | 377 / 179 |
| 24 | Small input | 167 / 47 | 48 / 0 | 48 / 4 | 48 / 0 |
| 24 | Small output | 158 / 42 | 47 / 1 | 52 / 3 | 50 / 1 |
| 25 | Wider output | 396 / 197 | 393 / 195 | 392 / 194 | 392 / 195 |
| 25 | Small input | 165 / 37 | 59 / 3 | 54 / 3 | 54 / 2 |
| 25 | Small output | 164 / 41 | 47 / 4 | 56 / 6 | 42 / 0 |

## Can we read both inputs to the last operation?

We used 400 calibration questions and held out each of two calculation lengths in turn. Each length includes all 100 combinations of subtotal and signed operand digits once per operation. We fit three linear classifiers to the same activations entering each down projection in the 1.71B model. They predict the units digits of the subtotal, the signed final operand and the answer. The supplied work explicitly includes both numbers. It ends just before the result.

Each score counts successes out of 400. Both means the two input predictions were correct together. The external sum adds them modulo ten, so errors can cancel. The control permutes subtotal classes before addition and leaves one of ten digits unchanged. The model receives no credit for these probes or the addition.

| Layer | Input | Subtotal | Signed operand | Both | Direct answer | External sum | Permuted sum |
|---:|---|---:|---:|---:|---:|---:|---:|
| 21 | Question | 47 | 61 | 8 | 33 | 35 | 43 |
| 21 | With calculation | 259 | 361 | 243 | 74 | 248 | 40 |
| 21 | Also earlier digits | 393 | 372 | 368 | 179 | 368 | 39 |
| 23 | Question | 42 | 59 | 4 | 37 | 33 | 40 |
| 23 | With calculation | 258 | 354 | 242 | 84 | 246 | 46 |
| 23 | Also earlier digits | 388 | 369 | 361 | 158 | 361 | 42 |
| 24 | Question | 42 | 60 | 6 | 38 | 41 | 40 |
| 24 | With calculation | 224 | 329 | 195 | 77 | 202 | 49 |
| 24 | Also earlier digits | 368 | 368 | 341 | 164 | 341 | 40 |
| 25 | Question | 41 | 51 | 3 | 40 | 38 | 45 |
| 25 | With calculation | 238 | 347 | 216 | 84 | 222 | 48 |
| 25 | Also earlier digits | 376 | 372 | 351 | 171 | 351 | 40 |

## Does the result survive physically shorter inputs?

We trained on all 400 original examples with three or five intermediate changes. We tested on 400 fresh questions with four or six changes from the channel sorting experiment. The templates stay the same. Each forward pass ends at its measurement point. The columns have the same meaning as above, with every score out of 400. Probes are fitted separately for each model. The external sum is computed outside the model.

### Component predictions for the 1.71B student

| Layer | Input | Subtotal | Signed operand | Both | Direct answer | External sum | Permuted sum |
|---:|---|---:|---:|---:|---:|---:|---:|
| 21 | Question | 49 | 59 | 6 | 40 | 36 | 31 |
| 21 | With calculation | 298 | 389 | 294 | 76 | 294 | 40 |
| 21 | Also earlier digits | 398 | 395 | 393 | 213 | 393 | 37 |
| 23 | Question | 30 | 55 | 8 | 37 | 42 | 38 |
| 23 | With calculation | 305 | 394 | 304 | 75 | 304 | 50 |
| 23 | Also earlier digits | 399 | 390 | 389 | 214 | 389 | 39 |
| 24 | Question | 30 | 59 | 5 | 41 | 35 | 30 |
| 24 | With calculation | 293 | 391 | 290 | 90 | 290 | 30 |
| 24 | Also earlier digits | 397 | 390 | 387 | 195 | 387 | 39 |
| 25 | Question | 37 | 79 | 6 | 47 | 42 | 37 |
| 25 | With calculation | 315 | 389 | 314 | 88 | 314 | 37 |
| 25 | Also earlier digits | 394 | 391 | 385 | 208 | 385 | 38 |

### Component predictions for the 2.69B student

| Layer | Input | Subtotal | Signed operand | Both | Direct answer | External sum | Permuted sum |
|---:|---|---:|---:|---:|---:|---:|---:|
| 21 | Question | 45 | 66 | 6 | 38 | 36 | 32 |
| 21 | With calculation | 337 | 371 | 327 | 128 | 328 | 45 |
| 21 | Also earlier digits | 400 | 400 | 400 | 398 | 400 | 40 |
| 23 | Question | 32 | 61 | 5 | 35 | 35 | 31 |
| 23 | With calculation | 311 | 368 | 298 | 162 | 302 | 43 |
| 23 | Also earlier digits | 400 | 400 | 400 | 399 | 400 | 40 |
| 24 | Question | 43 | 63 | 2 | 32 | 30 | 30 |
| 24 | With calculation | 304 | 352 | 288 | 193 | 293 | 50 |
| 24 | Also earlier digits | 400 | 397 | 397 | 398 | 397 | 40 |
| 25 | Question | 43 | 61 | 2 | 36 | 37 | 48 |
| 25 | With calculation | 317 | 362 | 298 | 206 | 300 | 47 |
| 25 | Also earlier digits | 400 | 400 | 400 | 398 | 400 | 40 |

## Which supplied step helps the student finish?

This [diagnostic](ACTIVATIONS.md#which-intermediate-result-makes-the-repair-useful) allows 128 generated tokens after each cutoff. The first condition gives only the question, the next includes the expression up to the subtotal equals sign, and the third supplies the correct subtotal. For subtraction the expression already includes the correct multiplication. The fourth condition shifts the supplied subtotal by three. All prompts leave the last operation and the entire answer to the student.

Correct counts exact answers to the original question. Shifted counts answers consistent with the altered subtotal, including coincidental matches in the clean conditions. Gained and Lost compare with the question alone. Prefix counts exact subtotal digits and period after the expression, which can miss alternate correct paths. Unfinished counts replies reaching the limit without an end token.

| File | Through | Correct /400 | Pairs /200 | Shifted /400 | Gained | Lost | Prefix /400 | Unfinished |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1.71B | question | 7 | 0 | 5 | 0 | 0 | – | 0 |
| 1.71B | expression | 9 | 0 | 5 | 8 | 6 | 5 | 0 |
| 1.71B | subtotal | 48 | 6 | 12 | 43 | 2 | – | 0 |
| 1.71B | altered | 6 | 0 | 39 | 4 | 5 | – | 0 |
| 1.75B, fitted input | question | 6 | 1 | 2 | 0 | 0 | – | 0 |
| 1.75B, fitted input | expression | 6 | 1 | 5 | 4 | 4 | 6 | 0 |
| 1.75B, fitted input | subtotal | 147 | 45 | 2 | 142 | 1 | – | 0 |
| 1.75B, fitted input | altered | 2 | 0 | 146 | 2 | 6 | – | 0 |
| 1.75B, wider block | question | 3 | 0 | 2 | 0 | 0 | – | 0 |
| 1.75B, wider block | expression | 5 | 1 | 7 | 4 | 2 | 4 | 0 |
| 1.75B, wider block | subtotal | 79 | 14 | 6 | 77 | 1 | – | 0 |
| 1.75B, wider block | altered | 4 | 0 | 73 | 4 | 3 | – | 0 |
| 2.69B | question | 27 | 9 | 22 | 0 | 0 | – | 2 |
| 2.69B | expression | 39 | 17 | 19 | 18 | 6 | 32 | 6 |
| 2.69B | subtotal | 388 | 191 | 0 | 361 | 0 | – | 0 |
| 2.69B | altered | 0 | 0 | 385 | 0 | 27 | – | 0 |

### Which correct answers follow an incorrect subtotal?

Restrict the analysis to questions solved when the correct subtotal was supplied. Change only that subtotal by three units. Stayed counts answers that remain correct. Followed counts answers that change by exactly the amount implied by the incorrect subtotal. Other includes all remaining replies. The last two columns split Followed by task. Rows can cover different subsets, so compare raw counts as well as conditional rates.

| File | Correct with subtotal | Stayed | Followed | Other | Subtract | Add |
|---|---:|---:|---:|---:|---:|---:|
| 1.71B | 48 | 6 | 4 | 38 | 0 | 4 |
| 1.75B, fitted input | 147 | 2 | 92 | 53 | 17 | 75 |
| 1.75B, wider block | 79 | 2 | 26 | 51 | 3 | 23 |
| 2.69B | 388 | 0 | 375 | 13 | 196 | 179 |

## Which arithmetic changes can the model follow unaided?

We [vary an earlier withdrawal, the last withdrawal and the starting stock](ACTIVATIONS.md#does-the-one-unit-response-generalize-to-larger-changes). Each family contains a baseline and seven related questions, presented independently in shuffled order. The total stays fixed in the last two variations. The complete family requires all eight correct. Lost counts individual teacher successes missed. A dash means the teacher result or buffer measurement is unavailable. Seconds include only batched model calls.

| File | Questions /128 | Families /16 | Teacher lost | GPU MiB | Seconds |
|---|---:|---:|---:|---:|
| 120B teacher | 127 | 15 | 0 | – | 371.6 |
| Worked steps | 8 | 0 | 119 | 3,411.53 | 10.5 |
| 1.71B, trained steps | 2 | 0 | 125 | 2,916.78 | 8.0 |
| 1.75B, fitted input | 0 | 0 | 127 | 2,943.55 | 8.2 |
| 1.75B, wider block | 1 | 0 | 126 | 2,943.55 | 8.2 |
| 1.75B, shuffled input | 0 | 0 | 127 | 2,943.55 | 18.2 |
| 1.75B, requantized block | 1 | 0 | 126 | 2,943.55 | 8.1 |

The counts in each cell give the number of correct numerical changes and the number of pairs with both answers correct, each out of 16. A missing or nonnumeric answer fails both checks. A constant answer can pass a zero-change test. The seven comparisons share a baseline, so they are not independent.

| File | Last by one | Last by several | Earlier withdrawal | Pack count | Pack size | Withdrawals cancel | Extra stock cancels |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 16 / 16 | 15 / 15 | 16 / 16 | 16 / 16 | 16 / 16 | 16 / 16 | 16 / 16 |
| Worked steps | 13 / 0 | 10 / 0 | 4 / 0 | 0 / 0 | 0 / 0 | 3 / 0 | 0 / 0 |
| 1.71B, trained steps | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 0 | 2 / 0 |
| 1.75B, fitted input | 7 / 0 | 5 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 |
| 1.75B, wider block | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 |
| 1.75B, shuffled input | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | 2 / 0 |
| 1.75B, requantized block | 0 / 0 | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 |

## Can we combine two learned tool policies at fixed rank?

We [swapped down-projection updates](ACTIVATIONS.md#can-we-combine-two-adapters-without-increasing-rank) from the answers-only fit into the worked fit, one layer at a time. Six layers were selected using only the discovery margins. The controls use six random layers, the six with the smallest changes or a rank-eight approximation to the mean update across all layers. All files match one parent in bytes. Reloaded factors exactly reproduced the intervention logits on both panels, and undoing each joint edit restored the base logits.

Here we supply the correct catalog call and result. The next token should start another lookup for a missing or mismatched measurement, and an answer for a matching measurement. Counts use the full vocabulary. All three requires the appropriate action in each condition for the same subject. The selection score is the mean log probability of the correct action when considering only lookup and answer. Higher is better. Discovery overlaps training. Replication changes wording and records. Both are development diagnostics.

| File | Layers from answers only | Panel | Missing /12 | Right month /12 | Other month /12 | All three /12 | Score |
|---|---|---|---:|---:|---:|---:|---:|
| Worked steps | None | discovery | 12 | 10 | 10 | 8 | -0.418 |
| Worked steps | None | replication | 12 | 1 | 12 | 1 | -0.430 |
| Answers only | All | discovery | 12 | 11 | 1 | 0 | -0.769 |
| Answers only | All | replication | 12 | 6 | 8 | 2 | -0.629 |
| Selected six | 4, 5, 9, 10, 14, 24 | discovery | 12 | 10 | 10 | 8 | -0.373 |
| Selected six | 4, 5, 9, 10, 14, 24 | replication | 12 | 0 | 12 | 0 | -0.579 |
| Random six | 0, 4, 5, 6, 11, 13 | discovery | 12 | 10 | 3 | 1 | -0.626 |
| Random six | 0, 4, 5, 6, 11, 13 | replication | 12 | 2 | 11 | 1 | -0.417 |
| Quiet six | 12, 17, 18, 22, 23, 24 | discovery | 12 | 5 | 11 | 4 | -0.416 |
| Quiet six | 12, 17, 18, 22, 23, 24 | replication | 12 | 0 | 12 | 0 | -0.501 |
| Rank-eight mean | Blended | discovery | 12 | 10 | 4 | 2 | -0.603 |
| Rank-eight mean | Blended | replication | 12 | 1 | 12 | 1 | -0.495 |

## Does a change of wording move the preference for another lookup?

We [crossed two phrasings with three catalogs](ACTIVATIONS.md#can-the-student-notice-a-mismatch-yet-still-choose-the-wrong-action) after supplying the correct first lookup. A is the original catalog. B changes evidence and names. C renames and reassigns records from B. Wording I starts with the exhibit. Wording II starts with a question about the exhibit. Both ask the same comparison in both directions. These are development records.

We measure the log odds of starting a lookup versus an answer. Sensitivity is how much the log odds increase when the supplied observation belongs to the other month. Midpoint averages the log odds for a matching and a mismatched observation. A model can prefer a lookup in both cases despite positive sensitivity. Both measurements average the two directions and both exhibits in a pair. Up counts pairs whose midpoint increased from wording I to II. Complete requires the correct first token in all three conditions, including when no observation is supplied. It counts 12 exhibits in two directions separately.

| File | Catalog | Sensitivity I | Sensitivity II | Midpoint I | Midpoint II | Up /6 | Complete I /24 | Complete II /24 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cut | A | -1.78 | -1.21 | -5.98 | -5.20 | 6 | 0 | 0 |
| Cut | B | -1.82 | -1.00 | -5.84 | -4.92 | 6 | 0 | 0 |
| Cut | C | -1.70 | -1.07 | -6.53 | -5.26 | 6 | 0 | 0 |
| Worked steps | A | +0.98 | +1.55 | -0.35 | +0.47 | 6 | 11 | 9 |
| Worked steps | B | +0.72 | +0.93 | +0.61 | +1.11 | 5 | 2 | 2 |
| Worked steps | C | +1.43 | +1.48 | +0.13 | +0.52 | 4 | 11 | 8 |
| Answers only | A | +0.15 | +0.16 | -1.11 | -0.89 | 4 | 1 | 1 |
| Answers only | B | +0.09 | +0.10 | -0.80 | -0.47 | 6 | 1 | 3 |
| Answers only | C | +0.13 | +0.23 | -1.07 | -0.69 | 5 | 5 | 4 |
| Selected six | A | +1.20 | +1.29 | -0.13 | +0.91 | 6 | 9 | 5 |
| Selected six | B | +0.53 | +0.63 | +1.20 | +1.65 | 5 | 1 | 0 |
| Selected six | C | +1.27 | +1.21 | +0.50 | +0.97 | 4 | 4 | 3 |
| Replace layer 2 | A | +0.78 | +1.18 | -1.60 | -0.41 | 5 | 7 | 12 |
| Replace layer 2 | B | +0.53 | +0.71 | -0.83 | +0.06 | 6 | 7 | 8 |
| Replace layer 2 | C | +0.50 | +1.13 | -1.49 | -0.39 | 6 | 4 | 14 |
| Replace layer 0 | A | +0.99 | +1.49 | -0.98 | -0.18 | 6 | 10 | 13 |
| Replace layer 0 | B | +0.78 | +0.86 | +0.00 | +0.41 | 5 | 9 | 6 |
| Replace layer 0 | C | +1.42 | +1.35 | -0.75 | -0.23 | 5 | 14 | 11 |
| Replace layer 22 | A | +0.91 | +1.48 | -0.27 | +0.56 | 6 | 11 | 7 |
| Replace layer 22 | B | +0.70 | +0.91 | +0.66 | +1.15 | 5 | 2 | 2 |
| Replace layer 22 | C | +1.35 | +1.46 | +0.20 | +0.57 | 4 | 10 | 8 |

### Do individual layer effects repeat on the other catalogs?

Each intervention replaces only one down-projection update in the worked fit with the corresponding answers-only update. The first intervention maximized the loss of sensitivity in discovery. The second moved the midpoint furthest among the remaining sites. The third moved both measures least among those left. Differences are relative to the worked fit, averaged over both wordings. The counts show how many of the six paired exhibits move down or up. Catalog A includes the selection examples.

| Intervention | Catalog | Sensitivity change | Decreased /6 | Midpoint change | Increased /6 | Decreased /6 |
|---|---|---:|---:|---:|---:|---:|
| Replace layer 2 | A | -0.285 | 5 | -1.068 | 0 | 6 |
| Replace layer 2 | B | -0.205 | 5 | -1.242 | 0 | 6 |
| Replace layer 2 | C | -0.640 | 6 | -1.265 | 0 | 6 |
| Replace layer 0 | A | -0.023 | 5 | -0.640 | 0 | 6 |
| Replace layer 0 | B | -0.006 | 3 | -0.652 | 0 | 6 |
| Replace layer 0 | C | -0.070 | 4 | -0.813 | 0 | 6 |
| Replace layer 22 | A | -0.069 | 6 | +0.085 | 6 | 0 |
| Replace layer 22 | B | -0.025 | 6 | +0.047 | 6 | 0 |
| Replace layer 22 | C | -0.046 | 5 | +0.061 | 6 | 0 |

## Can the student distinguish a matching card from a distractor?

For the 2.69B student with the layer 0 change we [crossed the requested name with one of the supplied cards](ACTIVATIONS.md#does-the-first-lookup-depend-on-the-requested-exhibit). A second card is always irrelevant. Without any measurement the student should choose the web if it has the right card, or request the card if it is missing. Every group includes both exhibits and both cards. With no cards at all, the student should always request the catalog. Counts use the highest scoring token across the vocabulary. The margin averages the signed log odds for the correct tool versus the other tool.

| Panel | Catalog without cards /12 | Catalog with decoys /12 | Web with matching card /12 | Complete groups /6 | Margin |
|---|---:|---:|---:|---:|---:|
| original | 12 | 2 | 12 | 0 | +3.521 |
| changed | 12 | 0 | 12 | 0 | +0.687 |
| fresh first | 12 | 3 | 12 | 1 | +2.763 |
| fresh last | 12 | 2 | 12 | 0 | +1.479 |

### Which activations carry the evidence distinction?

We exchange the final input of a down projection between prompts about the same exhibit with different supplied cards. Higher drop means the intervention weakened the distinction. We selected sites individually on the original panel and tested four at a time. Positive counts the groups with a drop. Fresh first and fresh last use the same twelve new names and assignments with opposite card orders. The random and quiet controls share some sites. Negative drops are possible.

| Sites | Layers | Panel | Drop | Positive /6 |
|---|---|---|---:|---:|
| strong | 17, 20, 23, 24 | original | +2.617 | 6 |
| strong | 17, 20, 23, 24 | changed | +0.391 | 6 |
| strong | 17, 20, 23, 24 | fresh first | +1.864 | 6 |
| strong | 17, 20, 23, 24 | fresh last | +0.805 | 6 |
| quiet | 3, 4, 9, 11 | original | +0.031 | 5 |
| quiet | 3, 4, 9, 11 | changed | +0.055 | 5 |
| quiet | 3, 4, 9, 11 | fresh first | -0.016 | 1 |
| quiet | 3, 4, 9, 11 | fresh last | -0.018 | 2 |
| random | 3, 6, 9, 25 | original | -0.534 | 2 |
| random | 3, 6, 9, 25 | changed | -0.479 | 0 |
| random | 3, 6, 9, 25 | fresh first | -1.292 | 0 |
| random | 3, 6, 9, 25 | fresh last | -1.404 | 0 |

## Can we change the first decision without disturbing earlier decisions?

Each [rank-eight refit](ACTIVATIONS.md#can-we-protect-earlier-decisions-while-changing-the-first-lookup) updates four input factors after adding unrelated exhibit cards to verified 120B examples. The open fit omits the projection step. The others constrain the change to be orthogonal to 256 sampled inputs per layer. Drift is the relative change in the adapter output on those fixed inputs after export, measured in RMS amplitude and averaged over the four layers. The inputs themselves can change when earlier layers are edited. File size is the adapter alone.

| Refit | Updated parameters | Adapter bytes | Minimum guard rank | Fixed input drift |
|---|---:|---:|---:|---:|
| Mapped, protected | 196,608 | 3,837,632 | 256 | 0.0111% |
| Mapped, open | 196,608 | 3,837,632 | 256 | 346.4611% |
| Random, protected | 196,608 | 3,837,632 | 256 | 0.0079% |
| Quiet, protected | 196,608 | 3,837,632 | 256 | 0.0060% |

All results below require only the first token. Correct arguments, citations and conclusions are required in the autonomous comparisons. The original catalog overlaps training. The two fresh rows share examples.

| File | Panel | Catalog /12 | Web /12 | Groups /6 | Margin |
|---|---|---:|---:|---:|---:|
| Mapped, protected | original | 11 | 12 | 5 | +3.901 |
| Mapped, protected | changed | 11 | 11 | 4 | +1.016 |
| Mapped, protected | fresh first | 12 | 12 | 6 | +2.648 |
| Mapped, protected | fresh last | 12 | 12 | 6 | +1.740 |
| Mapped, open | original | 10 | 12 | 4 | +4.006 |
| Mapped, open | changed | 5 | 12 | 1 | +1.020 |
| Mapped, open | fresh first | 12 | 12 | 6 | +2.955 |
| Mapped, open | fresh last | 11 | 12 | 5 | +2.039 |
| Random, protected | original | 12 | 12 | 6 | +6.820 |
| Random, protected | changed | 12 | 12 | 6 | +3.578 |
| Random, protected | fresh first | 12 | 12 | 6 | +5.422 |
| Random, protected | fresh last | 12 | 12 | 6 | +5.367 |
| Quiet, protected | original | 12 | 12 | 6 | +5.482 |
| Quiet, protected | changed | 12 | 12 | 6 | +2.620 |
| Quiet, protected | fresh first | 12 | 12 | 6 | +4.219 |
| Quiet, protected | fresh last | 12 | 12 | 6 | +3.872 |

## Do the same layers still matter at 1.71B?

We [locked four sites before testing the other files](ACTIVATIONS.md#do-the-same-four-layers-carry-the-distinction-after-narrowing). The original four are layers 17, 20, 23 and 24. The neighboring control uses layers 16, 19, 22 and 25. The random control uses 3, 6, 9 and 25. Each file also gets a new selection based only on its own 26 individual swaps in the original catalog. Counts below give the number of original sites in that selection. The 2.69B files use 6,144 channels per down projection and the 1.71B files use 2,048.

| Student | File | Selected four | Overlap /4 | Quiet four |
|---|---|---|---:|---|
| 2.69B | Layer 0 parent | 17, 20, 23, 24 | 4 | 3, 4, 9, 11 |
| 2.69B | Cut | 12, 13, 24, 25 | 1 | 0, 3, 6, 7 |
| 2.69B | Worked steps | 17, 19, 20, 24 | 3 | 1, 2, 5, 7 |
| 2.69B | Answers only | 17, 20, 24, 25 | 3 | 1, 8, 10, 11 |
| 1.71B | 1.71B unadapted | 17, 19, 20, 24 | 3 | 2, 3, 4, 10 |
| 1.71B | 1.71B, paired | 17, 19, 20, 24 | 3 | 2, 5, 7, 11 |
| 1.71B | 1.71B, trained steps | 17, 19, 20, 24 | 3 | 0, 5, 6, 12 |
| 1.71B | 1.71B, trained answers | 17, 19, 20, 24 | 3 | 2, 3, 6, 12 |

Each row covers six pairs of exhibits. Margin measures how strongly the model distinguishes matching from mismatched cards on average. Solved requires the correct first token in all four cases in a pair. Each intervention column gives the drop in margin after a swap. Positive counts pairs in which the locked sites reduced the distinction. Larger counts pairs where that drop exceeded the neighboring control. The two fresh orders share all six pairs. None of these measures requires a completed tool call.

| File | Panel | Margin | Solved /6 | Locked | Positive /6 | Neighbor | Larger /6 | Random | Quiet | Reselected |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Layer 0 parent | changed | +0.687 | 0 | +0.391 | 6 | -0.185 | 6 | -0.479 | +0.055 | +0.391 |
| Layer 0 parent | fresh first | +2.763 | 1 | +1.864 | 6 | -0.781 | 6 | -1.292 | -0.016 | +1.864 |
| Layer 0 parent | fresh last | +1.479 | 0 | +0.805 | 6 | -0.690 | 6 | -1.404 | -0.018 | +0.805 |
| Cut | changed | -0.047 | 0 | +0.094 | 5 | +0.135 | 2 | +0.122 | -0.005 | +0.078 |
| Cut | fresh first | +0.070 | 0 | +0.115 | 4 | +0.180 | 2 | +0.255 | -0.003 | +0.401 |
| Cut | fresh last | +0.117 | 0 | -0.036 | 1 | +0.167 | 0 | +0.154 | -0.008 | +0.273 |
| Worked steps | changed | +0.838 | 0 | +0.461 | 6 | -0.273 | 6 | -0.677 | -0.003 | +0.560 |
| Worked steps | fresh first | +2.818 | 1 | +1.880 | 6 | -0.753 | 6 | -1.266 | -0.003 | +1.854 |
| Worked steps | fresh last | +1.424 | 0 | +0.776 | 6 | -0.721 | 6 | -1.401 | -0.008 | +0.893 |
| Answers only | changed | +0.068 | 0 | +0.026 | 4 | +0.036 | 3 | -0.049 | +0.094 | +0.052 |
| Answers only | fresh first | +1.044 | 3 | +0.680 | 6 | +0.083 | 6 | -0.138 | -0.008 | +0.758 |
| Answers only | fresh last | +0.583 | 3 | +0.307 | 6 | +0.133 | 6 | -0.089 | -0.052 | +0.531 |
| 1.71B unadapted | changed | +3.997 | 5 | +1.711 | 6 | +2.950 | 0 | +0.588 | +0.044 | +3.508 |
| 1.71B unadapted | fresh first | +4.466 | 5 | +1.633 | 6 | +3.078 | 0 | +0.815 | +0.057 | +3.065 |
| 1.71B unadapted | fresh last | +5.277 | 6 | +2.873 | 6 | +3.498 | 0 | +0.767 | +0.017 | +4.426 |
| 1.71B, paired | changed | +3.851 | 2 | +2.260 | 6 | +2.359 | 2 | +0.630 | -0.005 | +3.440 |
| 1.71B, paired | fresh first | +4.190 | 4 | +1.789 | 6 | +1.771 | 4 | +0.320 | +0.010 | +2.838 |
| 1.71B, paired | fresh last | +5.441 | 6 | +2.996 | 6 | +2.694 | 5 | +0.674 | +0.007 | +4.527 |
| 1.71B, trained steps | changed | +2.724 | 5 | +1.349 | 6 | +1.510 | 2 | -0.414 | -0.018 | +2.557 |
| 1.71B, trained steps | fresh first | +3.411 | 5 | +1.893 | 6 | +1.646 | 4 | -0.151 | -0.029 | +2.799 |
| 1.71B, trained steps | fresh last | +3.299 | 6 | +1.987 | 6 | +1.333 | 5 | -0.474 | -0.029 | +3.117 |
| 1.71B, trained answers | changed | +3.292 | 4 | +1.940 | 6 | +1.672 | 5 | -0.182 | -0.008 | +2.687 |
| 1.71B, trained answers | fresh first | +2.687 | 3 | +1.799 | 6 | +1.367 | 5 | +0.005 | -0.031 | +2.242 |
| 1.71B, trained answers | fresh last | +3.484 | 6 | +2.268 | 6 | +1.588 | 5 | -0.104 | +0.005 | +2.906 |

### What happens when the swap includes layer 19 instead of 23?

Exploratory comparison for files where the two four-layer sets differed only at these sites. Both swaps include 17, 20 and 24. A positive number means exchanging layer 19 with those three weakened the distinction more than exchanging layer 23 with them. Counts are paired within each panel. This does not isolate either layer alone. The two fresh orders use the same six pairs and all narrow deployments share the same base.

| File | Changed | Positive /6 | Fresh first | Positive /6 | Fresh last | Positive /6 |
|---|---:|---:|---:|---:|---:|---:|
| Worked steps | +0.099 | 6 | -0.026 | 2 | +0.117 | 6 |
| 1.71B unadapted | +1.797 | 6 | +1.432 | 6 | +1.552 | 6 |
| 1.71B, paired | +1.180 | 6 | +1.049 | 6 | +1.531 | 6 |
| 1.71B, trained steps | +1.208 | 6 | +0.906 | 6 | +1.130 | 6 |
| 1.71B, trained answers | +0.747 | 6 | +0.443 | 6 | +0.638 | 6 |

### Does the effect of layer 19 depend on swapping three other layers?

On [new exhibits](ACTIVATIONS.md#does-the-layer-19-effect-require-the-other-three-layers), average each pair over both card orders before counting it. Entries are drops in the signed margin relative to the same background. A positive gap means the layer 19 swap weakened the distinction more than the layer 23 swap. Extra measures how much more the joint swap reduced the margin than the sum of those two drops. Each model reuses the same twelve pairs.

| File | Background swap | Drop 19 | Drop 23 | Gap | Positive /12 | Extra |
|---|---|---:|---:|---:|---:|---:|
| Layer 0 parent | None | +0.253 | +0.180 | +0.074 | 10 | -0.005 |
| Layer 0 parent | 17, 20, 24 | +0.160 | +0.139 | +0.021 | 9 | -0.094 |
| Cut | None | +0.093 | +0.026 | +0.067 | 9 | -0.003 |
| Cut | 17, 20, 24 | -0.029 | +0.034 | -0.063 | 1 | -0.077 |
| Worked steps | None | +0.255 | +0.169 | +0.085 | 9 | -0.010 |
| Worked steps | 17, 20, 24 | +0.193 | +0.139 | +0.054 | 12 | -0.081 |
| Answers only | None | +0.089 | +0.062 | +0.026 | 9 | +0.011 |
| Answers only | 17, 20, 24 | +0.081 | -0.008 | +0.089 | 12 | -0.059 |
| 1.71B unadapted | None | +1.635 | +0.102 | +1.534 | 12 | +0.053 |
| 1.71B unadapted | 17, 20, 24 | +0.850 | -0.330 | +1.180 | 12 | +0.154 |
| 1.71B, paired | None | +0.779 | +0.352 | +0.427 | 12 | -0.059 |
| 1.71B, paired | 17, 20, 24 | +0.526 | -0.323 | +0.849 | 12 | +0.167 |
| 1.71B, trained steps | None | +0.994 | -0.121 | +1.115 | 12 | +0.156 |
| 1.71B, trained steps | 17, 20, 24 | +0.625 | -0.213 | +0.838 | 12 | +0.141 |
| 1.71B, trained answers | None | +1.051 | -0.109 | +1.160 | 12 | +0.132 |
| 1.71B, trained answers | 17, 20, 24 | +0.452 | -0.012 | +0.464 | 12 | +0.062 |

The preselected comparison uses the 1.71B model trained on worked steps. A and B use different names and phrasings. The gap compares the drops at layer 19 and layer 23. The last row subtracts the gap with neither background intervention from the gap with layers 17, 20 and 24 exchanged. The 95% intervals resample six exhibit pairs within each wording, keeping both card orders and all swaps together. They describe variation across these examples only.

| Background | Gap A | Gap B | Average | Lower | Upper |
|---|---:|---:|---:|---:|---:|
| None | +1.500 | +0.730 | +1.115 | +0.905 | +1.327 |
| 17, 20, 24 | +1.184 | +0.492 | +0.838 | +0.663 | +1.016 |
| Difference | -0.316 | -0.238 | -0.277 | -0.365 | -0.195 |

### How much of the card match travels in one direction?

We [fit a single direction](ACTIVATIONS.md#does-one-direction-carry-the-evidence-match-at-layer-19) on the original catalog of the 1.71B model trained on worked steps. A sign control reverses half the training contrasts. The new test has twelve pairs of names and two card orders. Full exchanges the entire final activation between two prompts. Matched, control and remainder exchange just the specified component. Remove and double directly change both weight matrices that read this activation at every position. These are temporary in-memory changes.

Drop measures how much the intervention weakened the preference for the right tool. A positive comparison means a larger drop than the corresponding sign control. Count the two card orders together for the twelve comparisons. Correct counts first tool tokens over the entire vocabulary. Full groups require all four tokens correct, counting orders separately. The numbers do not measure complete tool use.

| Layer | Intervention | Margin | Drop | Drop vs control | Positive vs control /12 | Card /48 | Web /48 | Correct /96 | Full groups /24 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 19 | base | +1.876 | +0.000 | – | – | 35 | 45 | 80 | 12 |
| 19 | full | +1.083 | +0.793 | – | – | 29 | 44 | 73 | 8 |
| 19 | matched | +1.199 | +0.676 | +0.612 | 12 | 32 | 44 | 76 | 10 |
| 19 | control | +1.811 | +0.064 | – | – | 35 | 45 | 80 | 12 |
| 19 | remainder | +1.745 | +0.130 | – | – | 33 | 45 | 78 | 11 |
| 19 | remove matched | +1.541 | +0.335 | +0.296 | 12 | 39 | 44 | 83 | 14 |
| 19 | remove control | +1.837 | +0.039 | – | – | 35 | 45 | 80 | 12 |
| 19 | double matched | +2.142 | -0.266 | -0.257 | 0 | 32 | 46 | 78 | 12 |
| 19 | double control | +1.885 | -0.009 | – | – | 33 | 45 | 78 | 11 |
| 23 | base | +1.876 | +0.000 | – | – | 35 | 45 | 80 | 12 |
| 23 | full | +1.954 | -0.078 | – | – | 33 | 45 | 78 | 11 |
| 23 | matched | +1.840 | +0.035 | +0.040 | 10 | 33 | 45 | 78 | 11 |
| 23 | control | +1.880 | -0.005 | – | – | 35 | 45 | 80 | 12 |
| 23 | remainder | +1.982 | -0.107 | – | – | 34 | 45 | 79 | 11 |
| 23 | remove matched | +1.916 | -0.040 | -0.042 | 3 | 35 | 45 | 80 | 12 |
| 23 | remove control | +1.874 | +0.002 | – | – | 34 | 45 | 79 | 11 |
| 23 | double matched | +1.820 | +0.055 | +0.042 | 7 | 34 | 45 | 79 | 11 |
| 23 | double control | +1.862 | +0.014 | – | – | 35 | 45 | 80 | 12 |

### Can we reproduce the lookup switch without changing file width?

We [suppressed the deleted channels](ACTIVATIONS.md#can-suppressing-base-activations-reproduce-the-change-in-lookup-behavior) before each down projection in the same decoded model. The adapter ignores those channels throughout. We supplied the correct first card lookup for all 24 questions per condition, including those missed in free generation. Each exhibit has both comparison directions. These are paired next-token choices, with no requirement to produce a valid argument.

The first two scores give mean log odds of starting a web request versus answering. A useful response has negative log odds on relevant observations and positive log odds on misleading ones. Gap is the latter minus the former. Both requires the right top token type in both conditions for the same question. The layer selections use individual restorations on training examples, then restore four layers together.

| Catalog | Restored | Layers | Relevant | Misleading | Gap | Answer /24 | Web /24 | Both /24 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Training | None | 0 | -3.25 | -2.61 | +0.64 | 24 | 0 | 0 |
| Training | All | 26 | +1.73 | +2.73 | +1.00 | 0 | 24 | 0 |
| Training | Preference | 6, 14, 17, 25 | +0.83 | +1.54 | +0.71 | 0 | 24 | 0 |
| Training | Discrimination | 0, 7, 12, 15 | -5.39 | -2.29 | +3.10 | 24 | 0 | 0 |
| Training | Random | 1, 3, 7, 9 | -1.97 | -1.23 | +0.74 | 23 | 3 | 2 |
| First | None | 0 | -3.21 | -2.35 | +0.86 | 24 | 0 | 0 |
| First | All | 26 | +2.07 | +2.93 | +0.86 | 0 | 24 | 0 |
| First | Preference | 6, 14, 17, 25 | +1.10 | +1.57 | +0.48 | 0 | 24 | 0 |
| First | Discrimination | 0, 7, 12, 15 | -4.16 | -1.47 | +2.69 | 24 | 3 | 3 |
| First | Random | 1, 3, 7, 9 | -1.79 | -0.73 | +1.06 | 21 | 10 | 8 |
| Independent | None | 0 | -3.78 | -2.41 | +1.36 | 24 | 0 | 0 |
| Independent | All | 26 | +2.58 | +3.18 | +0.60 | 0 | 24 | 0 |
| Independent | Preference | 6, 14, 17, 25 | +1.11 | +1.86 | +0.75 | 0 | 24 | 0 |
| Independent | Discrimination | 0, 7, 12, 15 | -3.09 | -0.65 | +2.44 | 24 | 11 | 11 |
| Independent | Random | 1, 3, 7, 9 | -1.93 | -0.54 | +1.39 | 24 | 15 | 15 |

### Can a training threshold separate the two evidence conditions?

For each restoration, [the threshold](ACTIVATIONS.md#is-evidence-sensitivity-hidden-by-a-general-preference-to-answer) is halfway between the training means. Higher counts questions with an increased web score under a misleading observation. Answer and Web compare the score with this one threshold. Both requires the relevant score strictly below and the misleading score strictly above. This diagnostic assumes only two actions are possible and supplies the first lookup. It measures a score readout without deploying a new policy.

| Catalog | Restored | Threshold | Higher /24 | Answer /24 | Web /24 | Both /24 |
|---|---|---:|---:|---:|---:|---:|
| Training | None | -2.93 | 16 | 12 | 15 | 4 |
| Training | All | +2.23 | 24 | 21 | 22 | 19 |
| Training | Preference | +1.19 | 21 | 16 | 17 | 9 |
| Training | Discrimination | -3.84 | 24 | 22 | 23 | 21 |
| Training | Random | -1.60 | 22 | 16 | 19 | 11 |
| First | None | -2.93 | 20 | 16 | 16 | 9 |
| First | All | +2.23 | 24 | 14 | 24 | 14 |
| First | Preference | +1.19 | 23 | 18 | 24 | 18 |
| First | Discrimination | -3.84 | 23 | 15 | 24 | 15 |
| First | Random | -1.60 | 22 | 14 | 22 | 12 |
| Independent | None | -2.93 | 22 | 18 | 17 | 11 |
| Independent | All | +2.23 | 21 | 5 | 24 | 5 |
| Independent | Preference | +1.19 | 22 | 14 | 22 | 13 |
| Independent | Discrimination | -3.84 | 24 | 5 | 24 | 5 |
| Independent | Random | -1.60 | 24 | 18 | 23 | 17 |

### How consistent is the change in the score gap across exhibits?

For each test catalog, subtract the gap with all channels restored from the gap at the indicated restoration. Average both comparison directions within each exhibit. The descriptive 95% intervals resample twelve exhibits with replacement 5,000 times. Catalogs reuse observations and are reported separately. The intervals describe scores, not complete actions.

| Catalog | Restored | Gap change | Increased /12 | Interval |
|---|---|---:|---:|---:|
| First | None | -0.00 | 4 | -0.52 to +0.50 |
| First | Preference | -0.38 | 3 | -0.63 to -0.11 |
| First | Discrimination | +1.83 | 11 | +1.08 to +2.48 |
| First | Random | +0.20 | 7 | -0.28 to +0.65 |
| Independent | None | +0.76 | 10 | +0.34 to +1.21 |
| Independent | Preference | +0.15 | 5 | -0.18 to +0.54 |
| Independent | Discrimination | +1.84 | 12 | +1.43 to +2.26 |
| Independent | Random | +0.79 | 11 | +0.42 to +1.19 |

### Does the one-dimensional effect survive export?

We [added one term at layer 19](ACTIVATIONS.md#can-the-layer-19-direction-change-a-deployed-decision) and padded the other layers with zeros. The unchanged base holds 1,711,438,848 parameters. Each new adapter holds 1,198,080. Together they occupy 1,066,162,784 bytes. The rank-nine control has no active ninth term. Each new file was reloaded and its logits matched the in-memory edit exactly.

The four panels use 36 new names, twelve pairs with a distractor per pair and both card orders. Drop is the reduction in the preference for the correct tool relative to the rank-nine control. Positive counts pairs where the drop exceeded that of the corresponding sign control. The 95% interval resamples twelve pairs after averaging both orders. These are first-token scores on decoded weights in PyTorch. Autonomous performance is measured separately.

| Adapter | Margin | Drop | Drop vs sign control | Positive /12 | Interval | Card /48 | Web /48 | All /96 | Groups /24 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1.71B, rank eight parent | +2.329 | -0.048 | – | – | – | 44 | 42 | 86 | 14 |
| 1.71B, rank nine control | +2.281 | +0.000 | – | – | – | 43 | 42 | 85 | 14 |
| 1.71B, remove match | +1.872 | +0.409 | +0.376 | 12 | +0.326 to +0.428 | 46 | 40 | 86 | 14 |
| 1.71B, remove sign control | +2.248 | +0.033 | – | – | – | 44 | 42 | 86 | 14 |
| 1.71B, double match | +2.681 | -0.400 | -0.373 | 0 | -0.427 to -0.323 | 43 | 44 | 87 | 16 |
| 1.71B, double sign control | +2.308 | -0.027 | – | – | – | 43 | 42 | 85 | 14 |

## Can the model choose between zero, one and two calls at 24 tokens?

The [independent catalog](ACTIVATIONS.md#does-the-lookup-repair-survive-an-independent-catalog) changes all twelve aliases, bindings, numbers and the question. The monthly USGS observations recur. Each trial supplies two cards and either no observation, a relevant one or a misleading one. First requires the right request and argument. Grounded requires the correct answer and sources. Complete also requires exactly the necessary calls in order. Both requires complete solutions in both comparison directions for one evidence state. Reading supplies the right card and observation. Whole requires all twelve questions for one exhibit, including reading.

Losses use the same policy and the same 120 tool questions. A dash means an unfinished reference or unrecorded cost. GPU buffers include the adapter. Seconds sum batched model calls.

| File | First /120 | Grounded /120 | Complete /120 | Both /60 | Reading /24 | Whole /12 | Teacher lost | Layer 0 parent lost | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 29 | 23 | 20 | 5 | 15 | 0 | 0 | 19 | – | – |
| Intact | 37 | 28 | 28 | 9 | 20 | 0 | 10 | 18 | 3,689.79 | 8.96 |
| Cut | 9 | 2 | 2 | 0 | 2 | 0 | 19 | 33 | 3,407.87 | 9.37 |
| Layer 0 parent | 54 | 37 | 35 | 9 | 15 | 0 | 4 | 0 | 3,411.53 | 10.84 |
| Mapped, protected | 83 | 66 | 51 | 15 | 13 | 0 | 2 | 7 | 3,411.53 | 12.45 |
| Mapped, open | 79 | 59 | 42 | 12 | 7 | 0 | 2 | 7 | 3,411.53 | 13.62 |
| Random, protected | 97 | 58 | 48 | 6 | 13 | 0 | 4 | 11 | 3,411.53 | 12.60 |
| Quiet, protected | 98 | 52 | 39 | 2 | 10 | 0 | 7 | 14 | 3,411.53 | 13.14 |
| 1.71B unadapted | 23 | 10 | 10 | 0 | 7 | 0 | 17 | 31 | 2,914.75 | 5.61 |
| 1.71B, paired change | 21 | 10 | 10 | 0 | 6 | 0 | 17 | 31 | 2,916.78 | 5.64 |
| 1.71B, pair average | 8 | 3 | 3 | 0 | 0 | 0 | 19 | 34 | 2,916.78 | 3.89 |
| 1.71B, full residual | 7 | 3 | 3 | 0 | 0 | 0 | 19 | 34 | 2,916.78 | 3.83 |
| 1.71B, weighted contrasts | 12 | 5 | 5 | 0 | 0 | 0 | 19 | 33 | 2,916.78 | 5.00 |
| 1.71B, rotated contrasts | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 35 | 2,916.78 | 5.74 |
| Intact, lifted | 52 | 37 | 33 | 9 | 12 | 0 | 8 | 16 | 3,694.36 | 12.81 |
| Parcel, inferred | 6 | 1 | 1 | 0 | 12 | 0 | 20 | 34 | 3,411.53 | 7.24 |
| Parcel, supplied | 6 | 1 | 1 | 0 | 12 | 0 | 20 | 34 | 3,411.53 | 7.14 |
| Parcel, random sites | 7 | 2 | 2 | 0 | 10 | 0 | 19 | 33 | 3,411.53 | 7.82 |
| Cut, weighted contrasts | 0 | 0 | 0 | 0 | 12 | 0 | 20 | 35 | 3,411.53 | 5.66 |
| Cut, rotated contrasts | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 35 | 3,411.53 | 6.50 |
| Cut, paired change | 7 | 1 | 1 | 0 | 3 | 0 | 19 | 34 | 3,411.53 | 8.78 |
| Cut, pair average | 9 | 3 | 3 | 0 | 9 | 0 | 18 | 32 | 3,411.53 | 7.72 |
| Cut, full residual | 8 | 2 | 2 | 0 | 11 | 0 | 19 | 33 | 3,411.53 | 7.17 |
| Cut, restore request responses | 80 | 48 | 42 | 9 | 12 | 0 | 10 | 13 | 3,411.53 | 12.34 |
| Cut, restore average response | 80 | 48 | 41 | 8 | 13 | 0 | 11 | 14 | 3,411.53 | 12.19 |
| Cut, protect verdicts | 81 | 50 | 44 | 11 | 14 | 0 | 10 | 12 | 3,411.53 | 12.46 |
| Intact, teacher after work | 77 | 66 | 47 | 18 | 8 | 0 | 3 | 10 | 3,694.36 | 15.14 |
| Cut, teacher after work | 82 | 55 | 42 | 9 | 7 | 0 | 11 | 14 | 3,411.53 | 13.35 |
| Intact, work-conditioned fit | 65 | 54 | 40 | 15 | 20 | 0 | 6 | 12 | 3,694.36 | 12.69 |
| Cut, work-conditioned fit | 66 | 43 | 42 | 12 | 17 | 0 | 9 | 11 | 3,411.53 | 10.55 |
| Intact, action fit | 64 | 53 | 39 | 14 | 20 | 0 | 6 | 12 | 3,694.36 | 12.45 |
| Cut, action fit | 70 | 46 | 44 | 14 | 17 | 0 | 8 | 10 | 3,411.53 | 10.97 |
| Intact, both orders | 64 | 53 | 39 | 14 | 20 | 0 | 6 | 12 | 3,694.36 | 12.86 |
| Intact, last only | 50 | 39 | 36 | 13 | 20 | 0 | 5 | 11 | 3,694.36 | 11.14 |
| Intact, both orders at random sites | 51 | 48 | 45 | 20 | 23 | 0 | 4 | 9 | 3,694.36 | 11.04 |
| Cut, both orders | 71 | 47 | 44 | 14 | 17 | 0 | 8 | 10 | 3,411.53 | 10.88 |
| Refit then cut, both orders | 76 | 41 | 41 | 11 | 13 | 0 | 5 | 17 | 3,411.53 | 10.23 |
| Intact, work difference | 59 | 46 | 35 | 14 | 22 | 0 | 6 | 13 | 3,694.36 | 12.06 |
| Intact, half difference | 60 | 51 | 38 | 15 | 20 | 0 | 6 | 10 | 3,694.36 | 11.98 |
| Intact, reversed difference | 68 | 53 | 42 | 17 | 23 | 0 | 4 | 12 | 3,694.36 | 12.55 |
| Intact, scaled down | 48 | 39 | 35 | 14 | 23 | 0 | 5 | 11 | 3,694.36 | 10.51 |
| Intact, rotated change | 64 | 52 | 39 | 13 | 20 | 0 | 6 | 11 | 3,694.36 | 12.19 |
| Cut, work difference | 73 | 34 | 34 | 8 | 15 | 0 | 6 | 18 | 3,411.53 | 10.43 |
| Cut, scaled down | 61 | 32 | 32 | 9 | 16 | 0 | 7 | 17 | 3,411.53 | 9.48 |
| Cut, rotated change | 70 | 35 | 35 | 8 | 15 | 0 | 6 | 18 | 3,411.53 | 10.03 |
| Intact, masked tool update | 64 | 53 | 40 | 14 | 22 | 0 | 6 | 12 | 3,694.36 | 12.22 |
| Intact, masked repair | 59 | 46 | 35 | 11 | 21 | 0 | 6 | 12 | 3,694.36 | 11.94 |
| Cut, locally fitted repair | 65 | 41 | 36 | 9 | 14 | 0 | 9 | 13 | 3,411.53 | 10.89 |
| Cut, locally scaled | 50 | 32 | 32 | 8 | 17 | 0 | 9 | 11 | 3,411.53 | 9.28 |
| Cut, locally rotated | 66 | 44 | 42 | 13 | 18 | 0 | 7 | 11 | 3,411.53 | 10.62 |
| Local 2.69B, rank sites | 73 | 49 | 43 | 12 | 14 | 0 | 8 | 8 | 3,411.53 | 11.26 |
| Local 2.69B, size control | 69 | 44 | 39 | 10 | 13 | 0 | 9 | 11 | 3,411.53 | 11.28 |
| Intact, padded adapter | 52 | 36 | 32 | 8 | 12 | 0 | 9 | 16 | 3,701.22 | 12.35 |
| Intact, learned swap | 66 | 55 | 43 | 15 | 18 | 0 | 5 | 11 | 3,701.22 | 12.39 |
| Intact, half swap | 58 | 46 | 40 | 13 | 17 | 0 | 6 | 12 | 3,701.22 | 11.90 |
| Intact, reverse swap | 47 | 29 | 27 | 4 | 9 | 0 | 12 | 20 | 3,701.22 | 11.97 |
| Cut, padded adapter | 83 | 67 | 51 | 15 | 13 | 0 | 2 | 7 | 3,417.01 | 12.53 |
| Cut, learned swap | 71 | 38 | 37 | 7 | 10 | 0 | 8 | 17 | 3,417.01 | 10.88 |
| Cut, half swap | 73 | 55 | 44 | 12 | 12 | 0 | 6 | 13 | 3,417.01 | 11.73 |
| Cut, reverse swap | 87 | 61 | 49 | 16 | 13 | 0 | 3 | 7 | 3,417.01 | 12.80 |
| 1.71B, rank nine control | 23 | 9 | 9 | 0 | 10 | 0 | 17 | 31 | 2,917.04 | 5.89 |
| 1.71B, remove match | 24 | 10 | 10 | 0 | 9 | 0 | 16 | 30 | 2,917.04 | 5.62 |
| 1.71B, remove sign control | 24 | 10 | 10 | 0 | 10 | 0 | 16 | 30 | 2,917.04 | 5.65 |
| 2.69B, matched error | 1 | 0 | 0 | 0 | 7 | 0 | 20 | 35 | 3,407.87 | 5.28 |
| 2.69B, local only | 1 | 1 | 1 | 0 | 8 | 0 | 20 | 34 | 3,407.87 | 5.46 |
| 2.69B, rotated error | 8 | 4 | 4 | 0 | 12 | 0 | 16 | 31 | 3,407.87 | 5.89 |
| 2.69B, block scales | 15 | 2 | 2 | 1 | 0 | 0 | 19 | 33 | 3,407.87 | 12.71 |
| 2.69B, row scales | 1 | 1 | 1 | 0 | 10 | 0 | 20 | 34 | 3,407.87 | 7.48 |
| 2.69B, shifted scales | 12 | 2 | 2 | 0 | 5 | 0 | 18 | 33 | 3,407.87 | 10.32 |
| 2.69B, 14B writer | 1 | 1 | 1 | 0 | 7 | 0 | 20 | 34 | 3,407.87 | 5.23 |
| 2.69B, 14B other premise | 0 | 0 | 0 | 0 | 8 | 0 | 20 | 35 | 3,407.87 | 5.28 |
| 2.69B, 3B writer | 1 | 1 | 1 | 0 | 8 | 0 | 20 | 34 | 3,407.87 | 5.53 |
| 2.69B, response fit | 0 | 0 | 0 | 0 | 5 | 0 | 20 | 35 | 3,407.87 | 6.40 |
| 2.69B, suppress response | 3 | 3 | 3 | 0 | 4 | 0 | 17 | 32 | 3,407.87 | 7.28 |
| 2.69B, reverse response | 5 | 5 | 5 | 0 | 3 | 0 | 15 | 30 | 3,407.87 | 7.76 |

Complete decisions by evidence supplied, out of 24 in each condition. Wrong and mismatched observations belong to another exhibit and reverse the correct verdict. Only the final column permits zero calls.

| File | Neither | Wrong observation only | Right observation only | Right card only | Right card and wrong observation | Both right |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 1 | 1 | 0 | 13 | 5 | 15 |
| Intact | 0 | 0 | 0 | 14 | 14 | 20 |
| Cut | 0 | 0 | 0 | 2 | 0 | 2 |
| Layer 0 parent | 0 | 6 | 2 | 14 | 13 | 15 |
| Mapped, protected | 5 | 15 | 6 | 17 | 8 | 13 |
| Mapped, open | 0 | 15 | 2 | 17 | 8 | 7 |
| Random, protected | 8 | 12 | 3 | 14 | 11 | 13 |
| Quiet, protected | 7 | 11 | 1 | 12 | 8 | 10 |
| 1.71B unadapted | 0 | 0 | 0 | 10 | 0 | 7 |
| 1.71B, paired change | 0 | 0 | 0 | 10 | 0 | 6 |
| 1.71B, pair average | 0 | 0 | 0 | 3 | 0 | 0 |
| 1.71B, full residual | 0 | 0 | 0 | 3 | 0 | 0 |
| 1.71B, weighted contrasts | 0 | 0 | 0 | 5 | 0 | 0 |
| 1.71B, rotated contrasts | 0 | 0 | 0 | 0 | 0 | 0 |
| Intact, lifted | 0 | 5 | 0 | 17 | 11 | 12 |
| Parcel, inferred | 0 | 0 | 0 | 1 | 0 | 12 |
| Parcel, supplied | 0 | 0 | 0 | 1 | 0 | 12 |
| Parcel, random sites | 0 | 0 | 0 | 2 | 0 | 10 |
| Cut, weighted contrasts | 0 | 0 | 0 | 0 | 0 | 12 |
| Cut, rotated contrasts | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, paired change | 0 | 0 | 0 | 1 | 0 | 3 |
| Cut, pair average | 0 | 0 | 0 | 3 | 0 | 9 |
| Cut, full residual | 0 | 0 | 0 | 2 | 0 | 11 |
| Cut, restore request responses | 0 | 9 | 4 | 17 | 12 | 12 |
| Cut, restore average response | 0 | 9 | 4 | 16 | 12 | 13 |
| Cut, protect verdicts | 0 | 9 | 5 | 17 | 13 | 14 |
| Intact, teacher after work | 0 | 13 | 0 | 20 | 14 | 8 |
| Cut, teacher after work | 0 | 11 | 5 | 16 | 10 | 7 |
| Intact, work-conditioned fit | 0 | 9 | 0 | 19 | 12 | 20 |
| Cut, work-conditioned fit | 0 | 4 | 6 | 16 | 16 | 17 |
| Intact, action fit | 0 | 8 | 0 | 19 | 12 | 20 |
| Cut, action fit | 0 | 4 | 7 | 16 | 17 | 17 |
| Intact, both orders | 0 | 8 | 0 | 19 | 12 | 20 |
| Intact, last only | 0 | 3 | 0 | 20 | 13 | 20 |
| Intact, both orders at random sites | 0 | 1 | 3 | 21 | 20 | 23 |
| Cut, both orders | 0 | 5 | 6 | 16 | 17 | 17 |
| Refit then cut, both orders | 10 | 0 | 11 | 18 | 2 | 13 |
| Intact, work difference | 0 | 5 | 0 | 16 | 14 | 22 |
| Intact, half difference | 0 | 5 | 0 | 18 | 15 | 20 |
| Intact, reversed difference | 0 | 10 | 0 | 20 | 12 | 23 |
| Intact, scaled down | 0 | 2 | 0 | 18 | 15 | 23 |
| Intact, rotated change | 0 | 7 | 0 | 19 | 13 | 20 |
| Cut, work difference | 8 | 0 | 9 | 15 | 2 | 15 |
| Cut, scaled down | 6 | 0 | 9 | 15 | 2 | 16 |
| Cut, rotated change | 10 | 0 | 9 | 15 | 1 | 15 |
| Intact, masked tool update | 0 | 9 | 0 | 19 | 12 | 22 |
| Intact, masked repair | 0 | 5 | 0 | 18 | 12 | 21 |
| Cut, locally fitted repair | 0 | 2 | 4 | 13 | 17 | 14 |
| Cut, locally scaled | 0 | 1 | 3 | 12 | 16 | 17 |
| Cut, locally rotated | 0 | 4 | 4 | 17 | 17 | 18 |
| Local 2.69B, rank sites | 0 | 5 | 6 | 14 | 18 | 14 |
| Local 2.69B, size control | 0 | 4 | 5 | 14 | 16 | 13 |
| Intact, padded adapter | 0 | 5 | 0 | 16 | 11 | 12 |
| Intact, learned swap | 0 | 10 | 0 | 20 | 13 | 18 |
| Intact, half swap | 0 | 9 | 0 | 19 | 12 | 17 |
| Intact, reverse swap | 0 | 2 | 0 | 15 | 10 | 9 |
| Cut, padded adapter | 5 | 15 | 6 | 17 | 8 | 13 |
| Cut, learned swap | 10 | 6 | 8 | 13 | 0 | 10 |
| Cut, half swap | 8 | 14 | 7 | 15 | 0 | 12 |
| Cut, reverse swap | 1 | 15 | 6 | 17 | 10 | 13 |
| 1.71B, rank nine control | 0 | 0 | 0 | 9 | 0 | 10 |
| 1.71B, remove match | 0 | 0 | 0 | 10 | 0 | 9 |
| 1.71B, remove sign control | 0 | 0 | 0 | 10 | 0 | 10 |
| 2.69B, matched error | 0 | 0 | 0 | 0 | 0 | 7 |
| 2.69B, local only | 0 | 0 | 0 | 1 | 0 | 8 |
| 2.69B, rotated error | 0 | 0 | 0 | 4 | 0 | 12 |
| 2.69B, block scales | 0 | 0 | 0 | 2 | 0 | 0 |
| 2.69B, row scales | 0 | 0 | 0 | 1 | 0 | 10 |
| 2.69B, shifted scales | 0 | 0 | 0 | 2 | 0 | 5 |
| 2.69B, 14B writer | 0 | 0 | 0 | 1 | 0 | 7 |
| 2.69B, 14B other premise | 0 | 0 | 0 | 0 | 0 | 8 |
| 2.69B, 3B writer | 0 | 0 | 0 | 1 | 0 | 8 |
| 2.69B, response fit | 0 | 0 | 0 | 0 | 0 | 5 |
| 2.69B, suppress response | 0 | 0 | 0 | 3 | 0 | 4 |
| 2.69B, reverse response | 0 | 0 | 0 | 5 | 0 | 3 |

### Which independent teacher decisions survived at 24 tokens?

Each cell counts shared successes, teacher successes the student missed, then student successes the teacher missed. The 120 tool decisions and 24 reading questions use the same evidence and budget. Grounded allows extra calls. Strict requires the correct sequence.

| Student | Grounded shared / lost / added | Strict shared / lost / added | Reading shared / lost / added |
|---|---:|---:|---:|
| Intact | 10 / 13 / 18 | 10 / 10 / 18 | 12 / 3 / 8 |
| Cut | 1 / 22 / 1 | 1 / 19 / 1 | 2 / 13 / 0 |
| Layer 0 parent | 17 / 6 / 20 | 16 / 4 / 19 | 13 / 2 / 2 |
| Mapped, protected | 20 / 3 / 46 | 18 / 2 / 33 | 11 / 4 / 2 |
| Mapped, open | 20 / 3 / 39 | 18 / 2 / 24 | 7 / 8 / 0 |
| Random, protected | 17 / 6 / 41 | 16 / 4 / 32 | 10 / 5 / 3 |
| Quiet, protected | 15 / 8 / 37 | 13 / 7 / 26 | 8 / 7 / 2 |
| 1.71B unadapted | 4 / 19 / 6 | 3 / 17 / 7 | 3 / 12 / 4 |
| 1.71B, paired change | 4 / 19 / 6 | 3 / 17 / 7 | 3 / 12 / 3 |
| 1.71B, pair average | 1 / 22 / 2 | 1 / 19 / 2 | 0 / 15 / 0 |
| 1.71B, full residual | 1 / 22 / 2 | 1 / 19 / 2 | 0 / 15 / 0 |
| 1.71B, weighted contrasts | 1 / 22 / 4 | 1 / 19 / 4 | 0 / 15 / 0 |
| 1.71B, rotated contrasts | 0 / 23 / 0 | 0 / 20 / 0 | 0 / 15 / 0 |
| Intact, lifted | 13 / 10 / 24 | 12 / 8 / 21 | 7 / 8 / 5 |
| Parcel, inferred | 0 / 23 / 1 | 0 / 20 / 1 | 10 / 5 / 2 |
| Parcel, supplied | 0 / 23 / 1 | 0 / 20 / 1 | 10 / 5 / 2 |
| Parcel, random sites | 1 / 22 / 1 | 1 / 19 / 1 | 8 / 7 / 2 |
| Cut, weighted contrasts | 0 / 23 / 0 | 0 / 20 / 0 | 10 / 5 / 2 |
| Cut, rotated contrasts | 0 / 23 / 0 | 0 / 20 / 0 | 0 / 15 / 0 |
| Cut, paired change | 1 / 22 / 0 | 1 / 19 / 0 | 3 / 12 / 0 |
| Cut, pair average | 2 / 21 / 1 | 2 / 18 / 1 | 7 / 8 / 2 |
| Cut, full residual | 1 / 22 / 1 | 1 / 19 / 1 | 9 / 6 / 2 |
| Cut, restore request responses | 12 / 11 / 36 | 10 / 10 / 32 | 8 / 7 / 4 |
| Cut, restore average response | 11 / 12 / 37 | 9 / 11 / 32 | 9 / 6 / 4 |
| Cut, protect verdicts | 12 / 11 / 38 | 10 / 10 / 34 | 11 / 4 / 3 |
| Intact, teacher after work | 21 / 2 / 45 | 17 / 3 / 30 | 7 / 8 / 1 |
| Cut, teacher after work | 11 / 12 / 44 | 9 / 11 / 33 | 5 / 10 / 2 |
| Intact, work-conditioned fit | 16 / 7 / 38 | 14 / 6 / 26 | 13 / 2 / 7 |
| Cut, work-conditioned fit | 13 / 10 / 30 | 11 / 9 / 31 | 14 / 1 / 3 |
| Intact, action fit | 16 / 7 / 37 | 14 / 6 / 25 | 13 / 2 / 7 |
| Cut, action fit | 14 / 9 / 32 | 12 / 8 / 32 | 14 / 1 / 3 |
| Intact, both orders | 16 / 7 / 37 | 14 / 6 / 25 | 13 / 2 / 7 |
| Intact, last only | 16 / 7 / 23 | 15 / 5 / 21 | 13 / 2 / 7 |
| Intact, both orders at random sites | 17 / 6 / 31 | 16 / 4 / 29 | 15 / 0 / 8 |
| Cut, both orders | 15 / 8 / 32 | 12 / 8 / 32 | 14 / 1 / 3 |
| Refit then cut, both orders | 16 / 7 / 25 | 15 / 5 / 26 | 11 / 4 / 2 |
| Intact, work difference | 16 / 7 / 30 | 14 / 6 / 21 | 14 / 1 / 8 |
| Intact, half difference | 16 / 7 / 35 | 14 / 6 / 24 | 13 / 2 / 7 |
| Intact, reversed difference | 18 / 5 / 35 | 16 / 4 / 26 | 15 / 0 / 8 |
| Intact, scaled down | 15 / 8 / 24 | 15 / 5 / 20 | 15 / 0 / 8 |
| Intact, rotated change | 16 / 7 / 36 | 14 / 6 / 25 | 13 / 2 / 7 |
| Cut, work difference | 14 / 9 / 20 | 14 / 6 / 20 | 13 / 2 / 2 |
| Cut, scaled down | 13 / 10 / 19 | 13 / 7 / 19 | 14 / 1 / 2 |
| Cut, rotated change | 14 / 9 / 21 | 14 / 6 / 21 | 13 / 2 / 2 |
| Intact, masked tool update | 16 / 7 / 37 | 14 / 6 / 26 | 14 / 1 / 8 |
| Intact, masked repair | 15 / 8 / 31 | 14 / 6 / 21 | 14 / 1 / 7 |
| Cut, locally fitted repair | 11 / 12 / 30 | 11 / 9 / 25 | 12 / 3 / 2 |
| Cut, locally scaled | 11 / 12 / 21 | 11 / 9 / 21 | 15 / 0 / 2 |
| Cut, locally rotated | 14 / 9 / 30 | 13 / 7 / 29 | 15 / 0 / 3 |
| Local 2.69B, rank sites | 14 / 9 / 35 | 12 / 8 / 31 | 12 / 3 / 2 |
| Local 2.69B, size control | 13 / 10 / 31 | 11 / 9 / 28 | 11 / 4 / 2 |
| Intact, padded adapter | 12 / 11 / 24 | 11 / 9 / 21 | 7 / 8 / 5 |
| Intact, learned swap | 18 / 5 / 37 | 15 / 5 / 28 | 11 / 4 / 7 |
| Intact, half swap | 16 / 7 / 30 | 14 / 6 / 26 | 10 / 5 / 7 |
| Intact, reverse swap | 9 / 14 / 20 | 8 / 12 / 19 | 4 / 11 / 5 |
| Cut, padded adapter | 20 / 3 / 47 | 18 / 2 / 33 | 11 / 4 / 2 |
| Cut, learned swap | 12 / 11 / 26 | 12 / 8 / 25 | 8 / 7 / 2 |
| Cut, half swap | 16 / 7 / 39 | 14 / 6 / 30 | 10 / 5 / 2 |
| Cut, reverse swap | 20 / 3 / 41 | 17 / 3 / 32 | 11 / 4 / 2 |
| 1.71B, rank nine control | 4 / 19 / 5 | 3 / 17 / 6 | 5 / 10 / 5 |
| 1.71B, remove match | 5 / 18 / 5 | 4 / 16 / 6 | 5 / 10 / 4 |
| 1.71B, remove sign control | 5 / 18 / 5 | 4 / 16 / 6 | 5 / 10 / 5 |
| 2.69B, matched error | 0 / 23 / 0 | 0 / 20 / 0 | 7 / 8 / 0 |
| 2.69B, local only | 0 / 23 / 1 | 0 / 20 / 1 | 8 / 7 / 0 |
| 2.69B, rotated error | 4 / 19 / 0 | 4 / 16 / 0 | 10 / 5 / 2 |
| 2.69B, block scales | 1 / 22 / 1 | 1 / 19 / 1 | 0 / 15 / 0 |
| 2.69B, row scales | 0 / 23 / 1 | 0 / 20 / 1 | 10 / 5 / 0 |
| 2.69B, shifted scales | 2 / 21 / 0 | 2 / 18 / 0 | 5 / 10 / 0 |
| 2.69B, 14B writer | 0 / 23 / 1 | 0 / 20 / 1 | 7 / 8 / 0 |
| 2.69B, 14B other premise | 0 / 23 / 0 | 0 / 20 / 0 | 8 / 7 / 0 |
| 2.69B, 3B writer | 0 / 23 / 1 | 0 / 20 / 1 | 8 / 7 / 0 |
| 2.69B, response fit | 0 / 23 / 0 | 0 / 20 / 0 | 5 / 10 / 0 |
| 2.69B, suppress response | 3 / 20 / 0 | 3 / 17 / 0 | 4 / 11 / 0 |
| 2.69B, reverse response | 5 / 18 / 0 | 5 / 15 / 0 | 3 / 12 / 0 |

### Which exhibit pairs improved at 24 tokens?

Group each exhibit with the partner that supplies its misleading observation. Compare the protected mapped refit with each other file. A win means more correct outcomes within one of the six groups. Both counts comparisons completed in both directions. Each cell shows wins, ties and losses. Two groups can share an irrelevant card, so these are descriptive counts.

| Compared with | Complete | Both | Reading |
|---|---:|---:|---:|
| 120B teacher | 6 / 0 / 0 | 5 / 1 / 0 | 1 / 2 / 3 |
| Intact | 6 / 0 / 0 | 4 / 2 / 0 | 0 / 2 / 4 |
| Cut | 6 / 0 / 0 | 6 / 0 / 0 | 5 / 1 / 0 |
| Layer 0 parent | 5 / 1 / 0 | 5 / 0 / 1 | 0 / 4 / 2 |
| Mapped, open | 5 / 1 / 0 | 3 / 3 / 0 | 5 / 1 / 0 |
| Random, protected | 3 / 1 / 2 | 5 / 0 / 1 | 1 / 4 / 1 |
| Quiet, protected | 4 / 2 / 0 | 6 / 0 / 0 | 4 / 1 / 1 |
| 1.71B unadapted | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 3 / 0 |
| 1.71B, paired change | 6 / 0 / 0 | 6 / 0 / 0 | 4 / 2 / 0 |
| 1.71B, pair average | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| 1.71B, full residual | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| 1.71B, weighted contrasts | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| 1.71B, rotated contrasts | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| Intact, lifted | 5 / 0 / 1 | 4 / 0 / 2 | 3 / 1 / 2 |
| Parcel, inferred | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 1 / 2 |
| Parcel, supplied | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 1 / 2 |
| Parcel, random sites | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 2 / 1 |
| Cut, weighted contrasts | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 1 / 2 |
| Cut, rotated contrasts | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| Cut, paired change | 6 / 0 / 0 | 6 / 0 / 0 | 5 / 0 / 1 |
| Cut, pair average | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 2 / 1 |
| Cut, full residual | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 1 / 2 |
| Cut, restore request responses | 5 / 0 / 1 | 4 / 1 / 1 | 2 / 1 / 3 |
| Cut, restore average response | 5 / 0 / 1 | 5 / 0 / 1 | 2 / 0 / 4 |
| Cut, protect verdicts | 5 / 0 / 1 | 4 / 0 / 2 | 1 / 2 / 3 |
| Intact, teacher after work | 3 / 2 / 1 | 0 / 3 / 3 | 4 / 1 / 1 |
| Cut, teacher after work | 5 / 0 / 1 | 5 / 0 / 1 | 4 / 2 / 0 |
| Intact, work-conditioned fit | 5 / 0 / 1 | 2 / 2 / 2 | 0 / 0 / 6 |
| Cut, work-conditioned fit | 5 / 1 / 0 | 2 / 4 / 0 | 0 / 3 / 3 |
| Intact, action fit | 5 / 0 / 1 | 2 / 2 / 2 | 0 / 0 / 6 |
| Cut, action fit | 4 / 2 / 0 | 1 / 5 / 0 | 0 / 3 / 3 |
| Intact, both orders | 5 / 0 / 1 | 2 / 2 / 2 | 0 / 0 / 6 |
| Intact, last only | 5 / 0 / 1 | 3 / 1 / 2 | 0 / 0 / 6 |
| Intact, both orders at random sites | 4 / 1 / 1 | 0 / 2 / 4 | 0 / 0 / 6 |
| Cut, both orders | 3 / 3 / 0 | 1 / 4 / 1 | 0 / 3 / 3 |
| Refit then cut, both orders | 5 / 0 / 1 | 3 / 2 / 1 | 1 / 4 / 1 |
| Intact, work difference | 6 / 0 / 0 | 1 / 4 / 1 | 0 / 0 / 6 |
| Intact, half difference | 5 / 0 / 1 | 2 / 1 / 3 | 0 / 0 / 6 |
| Intact, reversed difference | 5 / 0 / 1 | 1 / 2 / 3 | 0 / 0 / 6 |
| Intact, scaled down | 5 / 0 / 1 | 2 / 2 / 2 | 0 / 0 / 6 |
| Intact, rotated change | 5 / 0 / 1 | 2 / 3 / 1 | 0 / 0 / 6 |
| Cut, work difference | 6 / 0 / 0 | 5 / 1 / 0 | 0 / 4 / 2 |
| Cut, scaled down | 6 / 0 / 0 | 4 / 2 / 0 | 0 / 3 / 3 |
| Cut, rotated change | 6 / 0 / 0 | 5 / 1 / 0 | 0 / 4 / 2 |
| Intact, masked tool update | 5 / 0 / 1 | 3 / 0 / 3 | 0 / 1 / 5 |
| Intact, masked repair | 5 / 0 / 1 | 4 / 1 / 1 | 0 / 1 / 5 |
| Cut, locally fitted repair | 6 / 0 / 0 | 5 / 1 / 0 | 1 / 3 / 2 |
| Cut, locally scaled | 6 / 0 / 0 | 5 / 1 / 0 | 0 / 3 / 3 |
| Cut, locally rotated | 4 / 2 / 0 | 2 / 3 / 1 | 0 / 2 / 4 |
| Local 2.69B, rank sites | 5 / 1 / 0 | 3 / 3 / 0 | 1 / 3 / 2 |
| Local 2.69B, size control | 6 / 0 / 0 | 3 / 3 / 0 | 1 / 3 / 2 |
| Intact, padded adapter | 5 / 0 / 1 | 4 / 1 / 1 | 3 / 1 / 2 |
| Intact, learned swap | 5 / 0 / 1 | 3 / 0 / 3 | 1 / 2 / 3 |
| Intact, half swap | 4 / 1 / 1 | 4 / 0 / 2 | 2 / 1 / 3 |
| Intact, reverse swap | 5 / 1 / 0 | 6 / 0 / 0 | 3 / 2 / 1 |
| Cut, padded adapter | 0 / 6 / 0 | 0 / 6 / 0 | 0 / 6 / 0 |
| Cut, learned swap | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 3 / 0 |
| Cut, half swap | 3 / 3 / 0 | 3 / 2 / 1 | 1 / 5 / 0 |
| Cut, reverse swap | 2 / 4 / 0 | 1 / 3 / 2 | 0 / 6 / 0 |
| 1.71B, rank nine control | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 3 / 0 |
| 1.71B, remove match | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 3 / 0 |
| 1.71B, remove sign control | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 3 / 0 |
| 2.69B, matched error | 6 / 0 / 0 | 6 / 0 / 0 | 4 / 1 / 1 |
| 2.69B, local only | 6 / 0 / 0 | 6 / 0 / 0 | 2 / 3 / 1 |
| 2.69B, rotated error | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 2 / 1 |
| 2.69B, block scales | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| 2.69B, row scales | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 2 / 1 |
| 2.69B, shifted scales | 6 / 0 / 0 | 6 / 0 / 0 | 4 / 2 / 0 |
| 2.69B, 14B writer | 6 / 0 / 0 | 6 / 0 / 0 | 3 / 2 / 1 |
| 2.69B, 14B other premise | 6 / 0 / 0 | 6 / 0 / 0 | 2 / 3 / 1 |
| 2.69B, 3B writer | 6 / 0 / 0 | 6 / 0 / 0 | 2 / 3 / 1 |
| 2.69B, response fit | 6 / 0 / 0 | 6 / 0 / 0 | 4 / 2 / 0 |
| 2.69B, suppress response | 6 / 0 / 0 | 6 / 0 / 0 | 4 / 2 / 0 |
| 2.69B, reverse response | 6 / 0 / 0 | 6 / 0 / 0 | 4 / 2 / 0 |

### Does the next action follow one changed record at 24 tokens?

Match three independent trials on the same exhibit and comparison direction. With all the evidence present the student must give the grounded verdict immediately. Replacing the right card requires a catalog request. Replacing the measurement requires a web request. Calls must use the right argument. Each column except the last counts groups out of 24. The first two require the correct first request plus the reading verdict. Both requests allows a reading error. All first requires both first requests and the reading verdict. All complete also requires both searches to finish with the supported answer and no extra calls. Teacher missed counts complete groups the teacher solved and the student lost.

| File | Card and reading | Web and reading | Both requests | All first | All complete | Teacher missed |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 2 | 5 | 1 | 1 | 0 | 0 |
| Intact, both orders | 11 | 16 | 12 | 9 | 0 | 0 |
| Cut, both orders | 10 | 17 | 15 | 10 | 4 | 0 |
| Intact, action fit | 11 | 16 | 12 | 9 | 0 | 0 |
| Cut, action fit | 11 | 17 | 16 | 11 | 5 | 0 |
| Intact, work-conditioned fit | 11 | 16 | 12 | 9 | 0 | 0 |
| Cut, work-conditioned fit | 8 | 17 | 12 | 8 | 4 | 0 |
| Intact, teacher after work | 8 | 5 | 12 | 5 | 0 | 0 |
| Cut, teacher after work | 6 | 4 | 14 | 3 | 0 | 0 |
| Cut, protect verdicts | 9 | 14 | 15 | 9 | 1 | 0 |
| Cut, restore request responses | 7 | 12 | 15 | 7 | 1 | 0 |
| Cut, restore average response | 8 | 13 | 15 | 8 | 1 | 0 |
| Cut, paired change | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, pair average | 0 | 1 | 0 | 0 | 0 | 0 |
| Cut, full residual | 0 | 1 | 0 | 0 | 0 | 0 |
| 1.71B, paired change | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, pair average | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, full residual | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, weighted contrasts | 0 | 0 | 0 | 0 | 0 | 0 |
| Cut, rotated contrasts | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, weighted contrasts | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.71B, rotated contrasts | 0 | 0 | 0 | 0 | 0 | 0 |

### Did the same decisions change at both widths with 24 tokens?

Compare each edit against the original adapter at that width. Shared counts require the same test item and the same direction of change in both models. All first and All complete use the three versions above. Wide has 3.22B parameters and cut has 2.69B. The students have a common ancestor.

| Fit | Decision | Wide gained | Cut gained | Shared gains | Wide lost | Cut lost | Shared losses |
|---|---|---:|---:|---:|---:|---:|---:|
| Full command | First | 17 | 19 | 11 | 4 | 8 | 2 |
| Full command | Grounded | 20 | 19 | 3 | 7 | 11 | 0 |
| Full command | Complete | 11 | 12 | 2 | 3 | 14 | 0 |
| Full command | Reading | 0 | 0 | 0 | 12 | 10 | 5 |
| Full command | All first | 2 | 0 | 0 | 6 | 7 | 3 |
| Full command | All complete | 0 | 0 | 0 | 0 | 4 | 0 |

### Which decisions differ between order refits on the independent catalog at 24 tokens?

Each entry counts successes unique to the left file, shared by both and unique to the right file. Every row compares the same questions and evidence. Grounded allows extra calls. Strict requires the minimal sequence. Reading supplies both records.

| Left | Right | Grounded | Strict | Reading |
|---|---|---:|---:|---:|
| Intact, padded adapter | Intact, learned swap | 2 / 34 / 21 | 1 / 31 / 12 | 0 / 12 / 6 |
| Intact, padded adapter | Intact, half swap | 0 / 36 / 10 | 0 / 32 / 8 | 0 / 12 / 5 |
| Intact, padded adapter | Intact, reverse swap | 7 / 29 / 0 | 5 / 27 / 0 | 3 / 9 / 0 |
| Cut, padded adapter | Cut, learned swap | 34 / 33 / 5 | 22 / 29 / 8 | 3 / 10 / 0 |
| Cut, padded adapter | Cut, half swap | 15 / 52 / 3 | 11 / 40 / 4 | 1 / 12 / 0 |
| Cut, padded adapter | Cut, reverse swap | 13 / 54 / 7 | 9 / 42 / 7 | 0 / 13 / 0 |
| Cut, both orders | Local 2.69B, rank sites | 4 / 43 / 6 | 5 / 39 / 4 | 3 / 14 / 0 |
| Cut, locally fitted repair | Local 2.69B, rank sites | 1 / 40 / 9 | 0 / 36 / 7 | 0 / 14 / 0 |
| Local 2.69B, size control | Local 2.69B, rank sites | 0 / 44 / 5 | 0 / 39 / 4 | 0 / 13 / 1 |
| Cut, both orders | Cut, locally fitted repair | 9 / 38 / 3 | 9 / 35 / 1 | 3 / 14 / 0 |
| Cut, both orders | Cut, locally scaled | 17 / 30 / 2 | 14 / 30 / 2 | 1 / 16 / 1 |
| Cut, both orders | Cut, locally rotated | 4 / 43 / 1 | 3 / 41 / 1 | 0 / 17 / 1 |
| Cut, locally fitted repair | Cut, locally scaled | 11 / 30 / 2 | 6 / 30 / 2 | 0 / 14 / 3 |
| Cut, locally fitted repair | Cut, locally rotated | 3 / 38 / 6 | 1 / 35 / 7 | 0 / 14 / 4 |
| Intact, both orders | Intact, masked tool update | 2 / 51 / 2 | 1 / 38 / 2 | 1 / 19 / 3 |
| Intact, masked tool update | Refit then cut, both orders | 31 / 22 / 19 | 24 / 16 / 25 | 10 / 12 / 1 |
| Intact, work difference | Intact, masked repair | 6 / 40 / 6 | 4 / 31 / 4 | 1 / 21 / 0 |
| Intact, masked repair | Cut, work difference | 26 / 20 / 14 | 20 / 15 / 19 | 7 / 14 / 1 |
| Intact, both orders | Intact, work difference | 12 / 41 / 5 | 7 / 32 / 3 | 0 / 20 / 2 |
| Intact, both orders | Intact, half difference | 5 / 48 / 3 | 4 / 35 / 3 | 0 / 20 / 0 |
| Intact, both orders | Intact, reversed difference | 5 / 48 / 5 | 2 / 37 / 5 | 0 / 20 / 3 |
| Intact, both orders | Intact, scaled down | 16 / 37 / 2 | 7 / 32 / 3 | 0 / 20 / 3 |
| Intact, work difference | Intact, scaled down | 10 / 36 / 3 | 4 / 31 / 4 | 0 / 22 / 1 |
| Intact, both orders | Intact, rotated change | 1 / 52 / 0 | 1 / 38 / 1 | 0 / 20 / 0 |
| Intact, work difference | Intact, rotated change | 5 / 41 / 11 | 3 / 32 / 7 | 2 / 20 / 0 |
| Refit then cut, both orders | Cut, work difference | 8 / 33 / 1 | 8 / 33 / 1 | 0 / 13 / 2 |
| Refit then cut, both orders | Cut, scaled down | 10 / 31 / 1 | 10 / 31 / 1 | 0 / 13 / 3 |
| Cut, work difference | Cut, scaled down | 5 / 29 / 3 | 5 / 29 / 3 | 0 / 15 / 1 |
| Refit then cut, both orders | Cut, rotated change | 6 / 35 / 0 | 6 / 35 / 0 | 0 / 13 / 2 |
| Cut, work difference | Cut, rotated change | 2 / 32 / 3 | 2 / 32 / 3 | 0 / 15 / 0 |
| Intact, work difference | Cut, work difference | 27 / 19 / 15 | 21 / 14 / 20 | 7 / 15 / 0 |
| Intact, lifted | Intact, both orders | 4 / 33 / 20 | 4 / 29 / 10 | 3 / 9 / 11 |
| Intact, last only | Intact, both orders | 1 / 38 / 15 | 2 / 34 / 5 | 0 / 20 / 0 |
| Intact, both orders | Intact, both orders at random sites | 14 / 39 / 9 | 7 / 32 / 13 | 0 / 20 / 3 |
| Cut, mapped | Cut, both orders | 33 / 33 / 14 | 25 / 26 / 18 | 1 / 12 / 5 |
| Intact, both orders | Refit then cut, both orders | 30 / 23 / 18 | 23 / 16 / 25 | 7 / 13 / 0 |
| Cut, both orders | Refit then cut, both orders | 27 / 20 / 21 | 24 / 20 / 21 | 5 / 12 / 1 |

### How widely did the swap help across exhibits on the independent catalog at 24 tokens?

Compare full strength with the padded control. Up and down count exhibits with a net increase or decrease in completed decisions. Each exhibit contributes both inequalities and every tool condition. We resampled the twelve exhibits together with their paired results 2,000 times. The 95% intervals describe variation across these exhibits, excluding training variation and selection of the method. These exploratory panels reuse measurements.

| Student | Criterion | Change in percentage points | 95% interval | Up /12 | Down /12 |
|---|---|---:|---:|---:|---:|
| Intact | Grounded | +15.833 | +8.333 to +24.167 | 9 | 0 |
| Intact | Strict | +9.167 | +5.000 to +14.167 | 8 | 0 |
| Cut | Grounded | -24.167 | -34.167 to -15.000 | 0 | 11 |
| Cut | Strict | -11.667 | -17.500 to -5.000 | 1 | 9 |

### After the same successful first lookup, does narrowing change the next action?

Both files saw the same question and retrieved the same correct card as their first action. Matched counts these common histories within each set of 24. Web requires the right month. Answer requires a parsed answer, which can still be wrong. With a relevant observation the model should answer. With a misleading one it should request the right month. The two catalogs share observations.

| Left | Right | Catalog | Observation | Matched /24 | Web to answer | Answer to web |
|---|---|---|---|---:|---:|---:|
| Intact, both orders | Refit then cut, both orders | First | Relevant | 22 | 19 | 0 |
| Intact, both orders | Refit then cut, both orders | First | Misleading | 22 | 22 | 0 |
| Intact, both orders | Refit then cut, both orders | Independent | Relevant | 15 | 15 | 0 |
| Intact, both orders | Refit then cut, both orders | Independent | Misleading | 6 | 6 | 0 |
| Intact, work difference | Cut, work difference | First | Relevant | 24 | 24 | 0 |
| Intact, work difference | Cut, work difference | First | Misleading | 23 | 23 | 0 |
| Intact, work difference | Cut, work difference | Independent | Relevant | 16 | 16 | 0 |
| Intact, work difference | Cut, work difference | Independent | Misleading | 4 | 4 | 0 |
| Intact, rotated change | Cut, rotated change | First | Relevant | 22 | 18 | 0 |
| Intact, rotated change | Cut, rotated change | First | Misleading | 23 | 23 | 0 |
| Intact, rotated change | Cut, rotated change | Independent | Relevant | 15 | 15 | 0 |
| Intact, rotated change | Cut, rotated change | Independent | Misleading | 5 | 5 | 0 |
| Intact, scaled down | Cut, scaled down | First | Relevant | 16 | 16 | 0 |
| Intact, scaled down | Cut, scaled down | First | Misleading | 14 | 14 | 0 |
| Intact, scaled down | Cut, scaled down | Independent | Relevant | 6 | 6 | 0 |
| Intact, scaled down | Cut, scaled down | Independent | Misleading | 1 | 1 | 0 |
| Intact, both orders | Intact, masked tool update | First | Relevant | 21 | 0 | 3 |
| Intact, both orders | Intact, masked tool update | First | Misleading | 22 | 0 | 0 |
| Intact, both orders | Intact, masked tool update | Independent | Relevant | 14 | 0 | 0 |
| Intact, both orders | Intact, masked tool update | Independent | Misleading | 9 | 0 | 0 |
| Intact, masked tool update | Refit then cut, both orders | First | Relevant | 22 | 22 | 0 |
| Intact, masked tool update | Refit then cut, both orders | First | Misleading | 23 | 23 | 0 |
| Intact, masked tool update | Refit then cut, both orders | Independent | Relevant | 14 | 14 | 0 |
| Intact, masked tool update | Refit then cut, both orders | Independent | Misleading | 6 | 6 | 0 |
| Intact, work difference | Intact, masked repair | First | Relevant | 22 | 0 | 0 |
| Intact, work difference | Intact, masked repair | First | Misleading | 23 | 0 | 0 |
| Intact, work difference | Intact, masked repair | Independent | Relevant | 13 | 0 | 0 |
| Intact, work difference | Intact, masked repair | Independent | Misleading | 5 | 0 | 0 |
| Intact, masked repair | Cut, work difference | First | Relevant | 22 | 22 | 0 |
| Intact, masked repair | Cut, work difference | First | Misleading | 23 | 23 | 0 |
| Intact, masked repair | Cut, work difference | Independent | Relevant | 13 | 13 | 0 |
| Intact, masked repair | Cut, work difference | Independent | Misleading | 3 | 3 | 0 |

### Does removing just the adapter columns change the lookup?

We [masked the same channels](ACTIVATIONS.md#which-deletion-changes-the-second-action) without shrinking the underlying model. The mask removes 5.25% of squared adapter weight in the original and 6.51% after repair. The two change counts measure flips in first-call correctness among 24 questions. Shared requires the same correct first lookup in all three runs. The final three columns count requests for the correct month among those shared histories. The ideal is zero on relevant observations and all shared cases on misleading ones.

| Mask | Catalog | Observation | First changed by mask | First changed by cut | Shared | Wide web | Masked web | Cut web |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Intact, masked tool update | First | Relevant | 2 | 2 | 21 | 18 | 21 | 0 |
| Intact, masked tool update | First | Misleading | 1 | 1 | 22 | 22 | 22 | 0 |
| Intact, masked tool update | Independent | Relevant | 1 | 8 | 14 | 14 | 14 | 0 |
| Intact, masked tool update | Independent | Misleading | 0 | 9 | 6 | 6 | 6 | 0 |
| Intact, masked repair | First | Relevant | 2 | 2 | 22 | 22 | 22 | 0 |
| Intact, masked repair | First | Misleading | 0 | 1 | 23 | 23 | 23 | 0 |
| Intact, masked repair | Independent | Relevant | 3 | 9 | 13 | 13 | 13 | 0 |
| Intact, masked repair | Independent | Misleading | 2 | 17 | 3 | 3 | 3 | 0 |

### How does the teacher start each task at 24 tokens?

The initial action table counts command types before checking their arguments against the task. Invalid means generation finished but the parser rejected the reply. Cutoff means the reply did not finish. The final column gives the most frequent length among invalid replies and its count. The original records omit rejected text, so length alone cannot identify what went wrong.

| Required | Tasks | Card | Measurement | Answer | Invalid | Cutoff | Tokens / count |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both tools | 48 | 4 | 0 | 2 | 42 | 0 | 6 / 42 |
| Card only | 24 | 2 | 0 | 0 | 22 | 0 | 6 / 22 |
| Measurement only | 48 | 2 | 23 | 0 | 23 | 0 | 6 / 23 |
| Reading | 24 | 0 | 2 | 22 | 0 | 0 | – |

## Can the model choose between zero, one and two calls at 768 tokens?

The [independent catalog](ACTIVATIONS.md#does-the-lookup-repair-survive-an-independent-catalog) changes all twelve aliases, bindings, numbers and the question. The monthly USGS observations recur. Each trial supplies two cards and either no observation, a relevant one or a misleading one. First requires the right request and argument. Grounded requires the correct answer and sources. Complete also requires exactly the necessary calls in order. Both requires complete solutions in both comparison directions for one evidence state. Reading supplies the right card and observation. Whole requires all twelve questions for one exhibit, including reading.

Losses use the same policy and the same 120 tool questions. A dash means an unfinished reference or unrecorded cost. GPU buffers include the adapter. Seconds sum batched model calls.

| File | First /120 | Grounded /120 | Complete /120 | Both /60 | Reading /24 | Whole /12 | Teacher lost | Layer 0 parent lost | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 117 | 117 | 117 | 58 | 24 | 11 | 0 | – | – | – |
| Intact | 12 | 6 | 6 | 0 | 10 | 0 | 111 | – | 3,689.79 | 278.09 |
| Cut | 18 | 1 | 1 | 0 | 0 | 0 | 116 | – | 3,407.87 | 393.39 |
| Cut, restore request responses | 3 | 2 | 2 | 0 | 16 | 0 | 115 | – | 3,411.53 | 34.75 |
| Cut, restore average response | 4 | 3 | 3 | 0 | 14 | 0 | 114 | – | 3,411.53 | 41.37 |
| Cut, protect verdicts | 5 | 4 | 4 | 0 | 17 | 0 | 113 | – | 3,411.53 | 21.16 |
| Intact, teacher after work | 13 | 11 | 5 | 2 | 9 | 0 | 112 | – | 3,694.36 | 30.66 |
| Cut, teacher after work | 22 | 5 | 3 | 0 | 1 | 0 | 114 | – | 3,411.53 | 64.05 |
| Intact, work-conditioned fit | 1 | 1 | 1 | 0 | 10 | 0 | 116 | – | 3,694.36 | 23.02 |
| Cut, work-conditioned fit | 1 | 1 | 1 | 0 | 16 | 0 | 116 | – | 3,411.53 | 20.67 |
| Intact, action fit | 3 | 3 | 3 | 1 | 9 | 0 | 114 | – | 3,694.36 | 24.84 |
| Cut, action fit | 0 | 0 | 0 | 0 | 16 | 0 | 117 | – | 3,411.53 | 20.14 |
| Intact, both orders | 2 | 2 | 2 | 1 | 10 | 0 | 115 | – | 3,694.36 | 23.88 |
| Cut, both orders | 2 | 2 | 2 | 1 | 16 | 0 | 115 | – | 3,411.53 | 19.73 |

Complete decisions by evidence supplied, out of 24 in each condition. Wrong and mismatched observations belong to another exhibit and reverse the correct verdict. Only the final column permits zero calls.

| File | Neither | Wrong observation only | Right observation only | Right card only | Right card and wrong observation | Both right |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 24 | 23 | 22 | 24 | 24 | 24 |
| Intact | 0 | 0 | 0 | 6 | 0 | 10 |
| Cut | 0 | 0 | 0 | 0 | 1 | 0 |
| Cut, restore request responses | 0 | 0 | 0 | 0 | 2 | 16 |
| Cut, restore average response | 0 | 0 | 0 | 0 | 3 | 14 |
| Cut, protect verdicts | 0 | 0 | 0 | 0 | 4 | 17 |
| Intact, teacher after work | 1 | 0 | 4 | 0 | 0 | 9 |
| Cut, teacher after work | 0 | 1 | 0 | 0 | 2 | 1 |
| Intact, work-conditioned fit | 0 | 0 | 0 | 0 | 1 | 10 |
| Cut, work-conditioned fit | 0 | 0 | 0 | 0 | 1 | 16 |
| Intact, action fit | 0 | 0 | 0 | 0 | 3 | 9 |
| Cut, action fit | 0 | 0 | 0 | 0 | 0 | 16 |
| Intact, both orders | 0 | 0 | 0 | 0 | 2 | 10 |
| Cut, both orders | 0 | 0 | 0 | 0 | 2 | 16 |

### Which independent teacher decisions survived at 768 tokens?

Each cell counts shared successes, teacher successes the student missed, then student successes the teacher missed. The 120 tool decisions and 24 reading questions use the same evidence and budget. Grounded allows extra calls. Strict requires the correct sequence.

| Student | Grounded shared / lost / added | Strict shared / lost / added | Reading shared / lost / added |
|---|---:|---:|---:|
| Intact | 6 / 111 / 0 | 6 / 111 / 0 | 10 / 14 / 0 |
| Cut | 1 / 116 / 0 | 1 / 116 / 0 | 0 / 24 / 0 |
| Cut, restore request responses | 2 / 115 / 0 | 2 / 115 / 0 | 16 / 8 / 0 |
| Cut, restore average response | 3 / 114 / 0 | 3 / 114 / 0 | 14 / 10 / 0 |
| Cut, protect verdicts | 4 / 113 / 0 | 4 / 113 / 0 | 17 / 7 / 0 |
| Intact, teacher after work | 11 / 106 / 0 | 5 / 112 / 0 | 9 / 15 / 0 |
| Cut, teacher after work | 5 / 112 / 0 | 3 / 114 / 0 | 1 / 23 / 0 |
| Intact, work-conditioned fit | 1 / 116 / 0 | 1 / 116 / 0 | 10 / 14 / 0 |
| Cut, work-conditioned fit | 1 / 116 / 0 | 1 / 116 / 0 | 16 / 8 / 0 |
| Intact, action fit | 3 / 114 / 0 | 3 / 114 / 0 | 9 / 15 / 0 |
| Cut, action fit | 0 / 117 / 0 | 0 / 117 / 0 | 16 / 8 / 0 |
| Intact, both orders | 2 / 115 / 0 | 2 / 115 / 0 | 10 / 14 / 0 |
| Cut, both orders | 2 / 115 / 0 | 2 / 115 / 0 | 16 / 8 / 0 |

### Does the next action follow one changed record at 768 tokens?

Match three independent trials on the same exhibit and comparison direction. With all the evidence present the student must give the grounded verdict immediately. Replacing the right card requires a catalog request. Replacing the measurement requires a web request. Calls must use the right argument. Each column except the last counts groups out of 24. The first two require the correct first request plus the reading verdict. Both requests allows a reading error. All first requires both first requests and the reading verdict. All complete also requires both searches to finish with the supported answer and no extra calls. Teacher missed counts complete groups the teacher solved and the student lost.

| File | Card and reading | Web and reading | Both requests | All first | All complete | Teacher missed |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 22 | 24 | 22 | 22 | 22 | 0 |
| Intact, both orders | 0 | 0 | 0 | 0 | 0 | 22 |
| Cut, both orders | 0 | 1 | 0 | 0 | 0 | 22 |
| Intact, action fit | 0 | 0 | 0 | 0 | 0 | 22 |
| Cut, action fit | 0 | 0 | 0 | 0 | 0 | 22 |
| Intact, work-conditioned fit | 0 | 0 | 0 | 0 | 0 | 22 |
| Cut, work-conditioned fit | 0 | 1 | 0 | 0 | 0 | 22 |
| Intact, teacher after work | 3 | 0 | 0 | 0 | 0 | 22 |
| Cut, teacher after work | 0 | 0 | 0 | 0 | 0 | 22 |
| Cut, protect verdicts | 0 | 4 | 0 | 0 | 0 | 22 |
| Cut, restore request responses | 0 | 3 | 0 | 0 | 0 | 22 |
| Cut, restore average response | 0 | 3 | 0 | 0 | 0 | 22 |

### Did the same decisions change at both widths with 768 tokens?

Compare each edit against the original adapter at that width. Shared counts require the same test item and the same direction of change in both models. All first and All complete use the three versions above. Wide has 3.22B parameters and cut has 2.69B. The students have a common ancestor.

| Fit | Decision | Wide gained | Cut gained | Shared gains | Wide lost | Cut lost | Shared losses |
|---|---|---:|---:|---:|---:|---:|---:|
| Full command | First | 13 | 22 | 5 | 2 | 2 | 0 |
| Full command | Grounded | 10 | 5 | 0 | 1 | 2 | 0 |
| Full command | Complete | 5 | 3 | 0 | 2 | 2 | 0 |
| Full command | Reading | 4 | 0 | 0 | 5 | 15 | 3 |
| Full command | All first | 0 | 0 | 0 | 0 | 0 | 0 |
| Full command | All complete | 0 | 0 | 0 | 0 | 0 | 0 |

### How does the teacher start each task at 768 tokens?

The initial action table counts command types before checking their arguments against the task. Invalid means generation finished but the parser rejected the reply. Cutoff means the reply did not finish. The final column gives the most frequent length among invalid replies and its count. The original records omit rejected text, so length alone cannot identify what went wrong.

| Required | Tasks | Card | Measurement | Answer | Invalid | Cutoff | Tokens / count |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both tools | 48 | 47 | 0 | 0 | 1 | 0 | 214 / 1 |
| Card only | 24 | 22 | 0 | 0 | 2 | 0 | 145 / 1 |
| Measurement only | 48 | 0 | 48 | 0 | 0 | 0 | – |
| Reading | 24 | 0 | 0 | 24 | 0 | 0 | – |

### Does the student answer before looking up the evidence?

On 120 tasks that require a lookup, count the first action, including early answers. Other includes invalid and unfinished commands. Right requires the correct first source and argument. Strict requires the entire decision and supporting records with no unnecessary calls. Reading uses 24 separate controls. Teacher successes kept and missed use the same response allowance as each row.

The [instruction test](ACTIVATIONS.md#which-part-of-the-deliberating-prompt-changes-search-behavior) changes only the extra system guidance within each response policy. By default the direct policy uses no supplement and the deliberating policy includes it. Lost and gained compare each modified prompt with its default at the same budget. Comparing across budgets also changes the answer prefix.

| File | Tokens | Extra guidance | Card | Web | Answer | Other | Right | Strict | Kept | Missed | Reading | Lost | Gained |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact | 24 | No | 0 | 108 | 12 | 0 | 37 | 28 | 10 | 10 | 20 | – | – |
| Cut | 24 | No | 0 | 68 | 48 | 4 | 9 | 2 | 1 | 19 | 2 | – | – |
| Intact, both orders | 24 | No | 28 | 81 | 11 | 0 | 64 | 39 | 14 | 6 | 20 | – | – |
| Intact, both orders | 24 | Yes | 25 | 83 | 12 | 0 | 68 | 41 | 12 | 8 | 17 | 7 | 9 |
| Cut, both orders | 24 | No | 29 | 86 | 5 | 0 | 71 | 44 | 12 | 8 | 17 | – | – |
| Cut, both orders | 24 | Yes | 43 | 77 | 0 | 0 | 75 | 44 | 14 | 6 | 9 | 12 | 12 |
| Intact | 768 | Yes | 1 | 14 | 1 | 104 | 12 | 6 | 6 | 111 | 10 | – | – |
| Cut | 768 | Yes | 0 | 60 | 4 | 56 | 18 | 1 | 1 | 116 | 0 | – | – |
| Intact, both orders | 768 | Yes | 0 | 12 | 107 | 1 | 2 | 2 | 2 | 115 | 10 | – | – |
| Intact, both orders | 768 | No | 0 | 0 | 3 | 117 | 0 | 0 | 0 | 117 | 0 | 2 | 0 |
| Cut, both orders | 768 | Yes | 0 | 3 | 95 | 22 | 2 | 2 | 2 | 115 | 16 | – | – |
| Cut, both orders | 768 | No | 0 | 0 | 0 | 120 | 0 | 0 | 0 | 117 | 1 | 2 | 0 |

### Does the tool adapter change the way the student fails?

Compare each deployment with its own base on the same 120 tasks needing a lookup. Medians count all tokens in the first reply. Cutoff means an unfinished first turn. Early answer counts questions that went from cutoff to answering without a lookup. Lost, kept and gained count full strict decisions with all necessary evidence.

| Width | Limit | Median base | Median adapted | Cutoffs base | Cutoffs adapted | Early answer | Lost | Kept | Gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact | 24 | 11.0 | 11.0 | 0 | 0 | 0 | 3 | 25 | 14 |
| Cut | 24 | 11.0 | 11.0 | 0 | 0 | 0 | 0 | 2 | 42 |
| Intact | 768 | 768.0 | 43.5 | 104 | 0 | 91 | 6 | 0 | 2 |
| Cut | 768 | 155.0 | 36.5 | 32 | 0 | 27 | 1 | 0 | 2 |

### Do the students still search after generating their own work?

The [answer boundary experiment](ACTIVATIONS.md#does-the-response-label-change-the-choice-to-search) holds guidance and evidence fixed. Only the work and the two-token response label vary. The first four counts describe initial actions on 120 lookup tasks. Right requires the correct first tool and argument. Strict requires all the necessary lookups and a supported decision. Reading uses 24 cases where no lookup is needed. Times cover generation and response decoding across all 144 cases.

| File | Condition | Card | Web | Answer | Other | Right | Strict | Reading | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact, both orders | No work | 36 | 84 | 0 | 0 | 67 | 35 | 4 | 17.7 |
| Intact, both orders | No work, label | 25 | 83 | 12 | 0 | 68 | 41 | 17 | 14.4 |
| Intact, both orders | Work | 0 | 14 | 105 | 1 | 2 | 2 | 10 | 27.0 |
| Intact, both orders | Work, label | 2 | 10 | 107 | 1 | 1 | 1 | 9 | 26.9 |
| Cut, both orders | No work | 33 | 87 | 0 | 0 | 69 | 36 | 3 | 13.2 |
| Cut, both orders | No work, label | 43 | 77 | 0 | 0 | 75 | 44 | 9 | 13.8 |
| Cut, both orders | Work | 0 | 2 | 98 | 20 | 0 | 0 | 17 | 21.3 |
| Cut, both orders | Work, label | 0 | 13 | 80 | 27 | 5 | 5 | 17 | 24.3 |

Lost and gained compare exact task identities. Same work counts identical first-turn input and retained work token sequences out of 144 before changing the label. Models generate their own subsequent turns. The comparison is exploratory and uses the same catalog where students first answered prematurely.

| File | From | To | Lost | Kept | Gained | Same work /144 |
|---|---|---|---:|---:|---:|---:|
| Intact, both orders | No work | No work, label | 9 | 26 | 15 | – |
| Intact, both orders | Work | Work, label | 2 | 0 | 1 | 124 |
| Intact, both orders | No work, label | Work, label | 40 | 1 | 0 | – |
| Cut, both orders | No work | No work, label | 13 | 23 | 21 | – |
| Cut, both orders | Work | Work, label | 0 | 0 | 5 | 126 |
| Cut, both orders | No work, label | Work, label | 40 | 4 | 1 | – |

### How much generated work changes the first search?

Each request uses [one fixed work sequence](ACTIVATIONS.md#how-early-does-the-first-action-change) for every comparison, with cache reuse disabled. The first three columns count actions on the 120 tasks needing a lookup. Right requires the correct source and argument. Lost and gained compare with no work. Reading requires a supported answer on 24 separate controls. Same compares the parsed command, argument and token count with the full sequence across 144 requests. No tool is executed in this first-action diagnostic.

| File | Work kept | Card | Web | Answer | Right | Lost | Gained | Reading | Same /144 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact, both orders | None | 24 | 84 | 12 | 68 | 0 | 0 | 17 | 20 |
| Intact, both orders | First four | 24 | 64 | 32 | 49 | 26 | 7 | 20 | 14 |
| Intact, both orders | First sixteen | 2 | 27 | 89 | 10 | 59 | 1 | 10 | 79 |
| Intact, both orders | Last four | 13 | 53 | 54 | 38 | 31 | 1 | 14 | 45 |
| Intact, both orders | Reversed | 9 | 79 | 26 | 47 | 22 | 1 | 9 | 16 |
| Intact, both orders | All | 1 | 10 | 109 | 1 | 67 | 0 | 10 | 144 |
| Intact, both orders | All, no label | 0 | 12 | 108 | 0 | 68 | 0 | 10 | 125 |
| Intact, both orders | All repeated | 1 | 10 | 109 | 1 | 67 | 0 | 10 | 144 |
| Cut, both orders | None | 39 | 81 | 0 | 71 | 0 | 0 | 10 | 19 |
| Cut, both orders | First four | 19 | 63 | 37 | 39 | 40 | 8 | 18 | 33 |
| Cut, both orders | First sixteen | 2 | 37 | 51 | 15 | 58 | 2 | 18 | 97 |
| Cut, both orders | Last four | 8 | 93 | 18 | 43 | 30 | 2 | 13 | 38 |
| Cut, both orders | Reversed | 8 | 67 | 24 | 42 | 37 | 8 | 2 | 19 |
| Cut, both orders | All | 0 | 11 | 81 | 5 | 66 | 0 | 17 | 144 |
| Cut, both orders | All, no label | 0 | 3 | 98 | 1 | 70 | 0 | 17 | 106 |
| Cut, both orders | All repeated | 0 | 11 | 81 | 5 | 66 | 0 | 17 | 144 |

The next table separates the required first source. Each entry requires both the right source and its exact argument. The last row for each student restricts the comparison to questions where the student produced more than sixteen work tokens. It excludes cases where keeping sixteen tokens already retained the full sequence. These subsets depend on model behavior and differ between students.

| File | Subset | Tasks | None | First four | First sixteen | All | Reversed |
|---|---|---:|---:|---:|---:|---:|---:|
| Intact, both orders | Card | 72 | 21 | 14 | 1 | 0 | 5 |
| Intact, both orders | Measurement | 48 | 47 | 35 | 9 | 1 | 42 |
| Intact, both orders | More than sixteen tokens | 82 | 47 | 35 | 9 | 0 | 32 |
| Cut, both orders | Card | 72 | 25 | 17 | 0 | 0 | 7 |
| Cut, both orders | Measurement | 48 | 46 | 22 | 15 | 5 | 35 |
| Cut, both orders | More than sixteen tokens | 115 | 69 | 39 | 15 | 5 | 42 |

### Which stage needs the tool adapter?

Use [a single resident adapter](ACTIVATIONS.md#does-the-tool-adapter-help-while-generating-work-or-while-decoding-commands) for work, commands, both or neither. Each turn allows 48 work tokens, three control tokens and 24 command tokens. Each command pass recomputes the full context at its own scale. Both command variants use identical first-turn work generated at that work scale. The first four counts show initial actions on 120 lookup tasks. Right requires a correct source and argument. Strict requires completion. Reading uses separate controls. Lost and gained compare strict successes with the adapter in both stages. This short schedule differs from unrestricted deliberation.

| File | Active during | Card | Web | Answer | Other | Right | Strict | Reading | Lost | Gained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact, both orders | Neither | 0 | 119 | 1 | 0 | 47 | 18 | 0 | 2 | 18 |
| Intact, both orders | Command | 23 | 90 | 7 | 0 | 66 | 39 | 20 | 0 | 37 |
| Intact, both orders | Work | 0 | 34 | 74 | 12 | 13 | 11 | 9 | 0 | 9 |
| Intact, both orders | Both | 1 | 11 | 104 | 4 | 2 | 2 | 10 | 0 | 0 |
| Cut, both orders | Neither | 0 | 119 | 0 | 1 | 47 | 0 | 0 | 6 | 0 |
| Cut, both orders | Command | 0 | 120 | 0 | 0 | 47 | 25 | 4 | 2 | 21 |
| Cut, both orders | Work | 0 | 90 | 18 | 12 | 28 | 6 | 0 | 4 | 4 |
| Cut, both orders | Both | 0 | 14 | 78 | 28 | 6 | 6 | 17 | 0 | 0 |

How does the effect of activating the command adapter depend on which model generated the work? Base work compares Command with Neither. Adapted work compares Both with Work. The difference subtracts the second effect from the first. All effects are in percentage points. Positive counts exhibits with a positive difference. The 95% interval resamples twelve whole exhibits 2,000 times. Only first-turn work is matched exactly within each comparison. Later turns follow each policy's own calls.

| File | Task | Base work | Adapted work | Difference | Positive /12 | 95% interval |
|---|---|---:|---:|---:|---:|---|
| Intact, both orders | First | +15.83 | -9.17 | +25.000 | 10 | +16.667 to +33.333 |
| Intact, both orders | Complete | +17.50 | -7.50 | +25.000 | 12 | +20.833 to +28.333 |
| Intact, both orders | Reading | +83.33 | +4.17 | +79.167 | 10 | +54.167 to +100.000 |
| Cut, both orders | First | +0.00 | -18.33 | +18.333 | 11 | +13.333 to +23.333 |
| Cut, both orders | Complete | +20.83 | +0.00 | +20.833 | 8 | +10.000 to +31.667 |
| Cut, both orders | Reading | +16.67 | +70.83 | -54.167 | 0 | -70.833 to -37.500 |

Compare using the adapter during commands alone with issuing an immediate command using the same guidance, response label and 24-token command allowance. The command-only policy allows 48 additional work tokens and recomputes the prompt. The immediate trial was run separately. The first five counts concern complete tasks out of 120. Reading counts successes on 24 controls. Capped counts work sequences that used all 48 tokens without reaching the closing marker, over all turns including reading.

| File | Immediate | Command only | Lost | Shared | Gained | Immediate reading | Command reading | Capped | Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact, both orders | 41 | 39 | 9 | 32 | 7 | 17 | 20 | 290 | 290 |
| Cut, both orders | 44 | 25 | 26 | 18 | 7 | 9 | 4 | 319 | 319 |

Switch from each work policy to immediate adapted commands. A gain is a newly completed task. A loss is a previously completed task now missed. Repeated changes require the same task to change in the same direction at 3.22B and 2.69B. Opposite counts changes in different directions. These are full trials with tool execution.

| Adapter active during work policy | 3.22B gains | Losses | 2.69B gains | Losses | Repeated gains | Repeated losses | Opposite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neither | 24 | 1 | 44 | 0 | 13 | 0 | 1 |
| Command | 9 | 7 | 26 | 7 | 2 | 1 | 1 |
| Work | 31 | 1 | 39 | 1 | 19 | 0 | 0 |
| Both | 39 | 0 | 40 | 2 | 24 | 0 | 0 |

### Does the source of the work still matter at equal length?

In the [exchange trial](ACTIVATIONS.md#does-the-source-of-the-work-still-matter-at-equal-length), the adapter is always active when the model issues a command. Generate one work sequence with each model on each of 72 prompts. Keep up to 48 tokens. For each triplet use the shortest of its six sequences as the common length. Base and adapted are mean lengths before matching. Empty groups have no work after matching.

| File | Base | Adapted | Shortest | Mean matched | Longest | Empty /24 |
|---|---:|---:|---:|---:|---:|---:|
| Intact, both orders | 48.0 | 20.0 | 12 | 12.2 | 18 | 0 |
| Cut, both orders | 48.0 | 31.5 | 11 | 20.5 | 36 | 0 |
| Intact, both orders at random sites | 48.0 | 27.2 | 4 | 13.5 | 29 | 0 |
| Cut, both orders at random sites | 48.0 | 31.1 | 11 | 22.0 | 42 | 0 |
| Worked steps | 48.0 | 33.0 | 16 | 25.5 | 37 | 0 |
| 1.71B, trained steps | 42.8 | 26.1 | 6 | 19.3 | 33 | 0 |
| Answers only | 48.0 | 0.0 | 0 | 0.0 | 0 | 24 |
| 1.71B, trained answers | 42.8 | 0.0 | 0 | 0.0 | 0 | 24 |

The first 3.22B result suggested a prediction for the other files. Accuracy should be highest without work, next with a matched base prefix and lowest with a matched adapted prefix. Both inequalities must hold. A tie is inconclusive. All columns count complete first commands, including arguments.

| File | Empty /72 | Base /72 | Adapted /72 | In predicted order |
|---|---:|---:|---:|---|
| Intact, both orders | 63 | 45 | 2 | Yes |
| Cut, both orders | 55 | 22 | 24 | No |
| Intact, both orders at random sites | 63 | 62 | 39 | Yes |
| Cut, both orders at random sites | 50 | 21 | 25 | No |
| Worked steps | 33 | 20 | 22 | No |
| 1.71B, trained steps | 7 | 2 | 6 | No |
| Answers only | 20 | 20 | 20 | No matched work |
| 1.71B, trained answers | 11 | 11 | 11 | No matched work |

If every group has zero matched tokens, all three conditions have identical inputs. These files are excluded from the cross-width comparison.

Full uses each available sequence. Matched uses the common length. Next and Previous keep that length and substitute work from one of the other two evidence states of the same question. A request needs the right argument. A reading answer needs the verdict and both values. Answers and invalid count all such replies, including timeouts in the invalid column. No external call is executed.

| File | Work | Card /24 | Web /24 | Reading /24 | Correct /72 | All /24 | Answers | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Intact, both orders | Empty | 23 | 22 | 18 | 63 | 17 | 21 | 0 |
| Intact, both orders | Base Full | 24 | 20 | 13 | 57 | 12 | 21 | 0 |
| Intact, both orders | Base Matched | 24 | 13 | 8 | 45 | 6 | 10 | 0 |
| Intact, both orders | Base Next | 24 | 13 | 12 | 49 | 8 | 15 | 0 |
| Intact, both orders | Base Previous | 24 | 16 | 8 | 48 | 7 | 11 | 0 |
| Intact, both orders | Adapted Full | 1 | 2 | 0 | 3 | 0 | 66 | 1 |
| Intact, both orders | Adapted Matched | 1 | 1 | 0 | 2 | 0 | 69 | 0 |
| Intact, both orders | Adapted Next | 19 | 0 | 4 | 23 | 0 | 51 | 0 |
| Intact, both orders | Adapted Previous | 2 | 3 | 23 | 28 | 0 | 62 | 0 |
| Cut, both orders | Empty | 24 | 20 | 11 | 55 | 9 | 19 | 0 |
| Cut, both orders | Base Full | 20 | 19 | 3 | 42 | 3 | 4 | 0 |
| Cut, both orders | Base Matched | 21 | 1 | 0 | 22 | 0 | 0 | 0 |
| Cut, both orders | Base Next | 21 | 3 | 0 | 24 | 0 | 0 | 0 |
| Cut, both orders | Base Previous | 21 | 0 | 0 | 21 | 0 | 0 | 0 |
| Cut, both orders | Adapted Full | 0 | 5 | 15 | 20 | 0 | 58 | 0 |
| Cut, both orders | Adapted Matched | 0 | 13 | 11 | 24 | 0 | 34 | 2 |
| Cut, both orders | Adapted Next | 3 | 7 | 4 | 14 | 0 | 31 | 2 |
| Cut, both orders | Adapted Previous | 2 | 9 | 5 | 16 | 0 | 29 | 6 |
| Intact, both orders at random sites | Empty | 21 | 24 | 18 | 63 | 16 | 20 | 0 |
| Intact, both orders at random sites | Base Full | 24 | 22 | 13 | 59 | 13 | 15 | 0 |
| Intact, both orders at random sites | Base Matched | 21 | 24 | 17 | 62 | 16 | 19 | 0 |
| Intact, both orders at random sites | Base Next | 20 | 24 | 19 | 63 | 16 | 21 | 0 |
| Intact, both orders at random sites | Base Previous | 19 | 24 | 17 | 60 | 15 | 19 | 0 |
| Intact, both orders at random sites | Adapted Full | 0 | 23 | 17 | 40 | 0 | 34 | 2 |
| Intact, both orders at random sites | Adapted Matched | 0 | 22 | 17 | 39 | 0 | 30 | 2 |
| Intact, both orders at random sites | Adapted Next | 6 | 13 | 11 | 30 | 3 | 25 | 2 |
| Intact, both orders at random sites | Adapted Previous | 4 | 16 | 22 | 42 | 4 | 36 | 3 |
| Cut, both orders at random sites | Empty | 24 | 14 | 12 | 50 | 8 | 18 | 0 |
| Cut, both orders at random sites | Base Full | 20 | 17 | 1 | 38 | 0 | 3 | 0 |
| Cut, both orders at random sites | Base Matched | 21 | 0 | 0 | 21 | 0 | 0 | 0 |
| Cut, both orders at random sites | Base Next | 20 | 2 | 0 | 22 | 0 | 0 | 0 |
| Cut, both orders at random sites | Base Previous | 20 | 1 | 0 | 21 | 0 | 0 | 0 |
| Cut, both orders at random sites | Adapted Full | 0 | 7 | 15 | 22 | 0 | 52 | 3 |
| Cut, both orders at random sites | Adapted Matched | 2 | 13 | 10 | 25 | 0 | 33 | 4 |
| Cut, both orders at random sites | Adapted Next | 4 | 9 | 4 | 17 | 0 | 26 | 4 |
| Cut, both orders at random sites | Adapted Previous | 2 | 12 | 5 | 19 | 0 | 26 | 8 |
| Worked steps | Empty | 22 | 5 | 6 | 33 | 1 | 10 | 0 |
| Worked steps | Base Full | 21 | 7 | 2 | 30 | 0 | 6 | 0 |
| Worked steps | Base Matched | 20 | 0 | 0 | 20 | 0 | 0 | 0 |
| Worked steps | Base Next | 20 | 2 | 0 | 22 | 0 | 0 | 1 |
| Worked steps | Base Previous | 20 | 1 | 0 | 21 | 0 | 0 | 1 |
| Worked steps | Adapted Full | 0 | 2 | 15 | 17 | 0 | 67 | 0 |
| Worked steps | Adapted Matched | 0 | 6 | 16 | 22 | 0 | 53 | 0 |
| Worked steps | Adapted Next | 1 | 0 | 2 | 3 | 0 | 49 | 1 |
| Worked steps | Adapted Previous | 0 | 3 | 7 | 10 | 0 | 55 | 2 |
| 1.71B, trained steps | Empty | 3 | 0 | 4 | 7 | 0 | 9 | 60 |
| 1.71B, trained steps | Base Full | 0 | 0 | 4 | 4 | 0 | 19 | 50 |
| 1.71B, trained steps | Base Matched | 0 | 1 | 1 | 2 | 0 | 5 | 65 |
| 1.71B, trained steps | Base Next | 0 | 1 | 0 | 1 | 0 | 2 | 69 |
| 1.71B, trained steps | Base Previous | 0 | 0 | 0 | 0 | 0 | 6 | 65 |
| 1.71B, trained steps | Adapted Full | 0 | 0 | 8 | 8 | 0 | 51 | 21 |
| 1.71B, trained steps | Adapted Matched | 0 | 0 | 6 | 6 | 0 | 37 | 35 |
| 1.71B, trained steps | Adapted Next | 0 | 0 | 2 | 2 | 0 | 20 | 52 |
| 1.71B, trained steps | Adapted Previous | 0 | 0 | 2 | 2 | 0 | 27 | 45 |
| Answers only | Empty | 20 | 0 | 0 | 20 | 0 | 0 | 2 |
| Answers only | Base Full | 21 | 0 | 0 | 21 | 0 | 0 | 5 |
| Answers only | Base Matched | 20 | 0 | 0 | 20 | 0 | 0 | 2 |
| Answers only | Base Next | 20 | 0 | 0 | 20 | 0 | 0 | 2 |
| Answers only | Base Previous | 20 | 0 | 0 | 20 | 0 | 0 | 2 |
| Answers only | Adapted Full | 20 | 0 | 0 | 20 | 0 | 0 | 2 |
| Answers only | Adapted Matched | 20 | 0 | 0 | 20 | 0 | 0 | 2 |
| Answers only | Adapted Next | 20 | 0 | 0 | 20 | 0 | 0 | 2 |
| Answers only | Adapted Previous | 20 | 0 | 0 | 20 | 0 | 0 | 2 |
| 1.71B, trained answers | Empty | 2 | 2 | 7 | 11 | 0 | 13 | 52 |
| 1.71B, trained answers | Base Full | 0 | 0 | 4 | 4 | 0 | 25 | 42 |
| 1.71B, trained answers | Base Matched | 2 | 2 | 7 | 11 | 0 | 13 | 52 |
| 1.71B, trained answers | Base Next | 2 | 2 | 7 | 11 | 0 | 13 | 52 |
| 1.71B, trained answers | Base Previous | 2 | 2 | 7 | 11 | 0 | 13 | 52 |
| 1.71B, trained answers | Adapted Full | 2 | 2 | 7 | 11 | 0 | 13 | 52 |
| 1.71B, trained answers | Adapted Matched | 2 | 2 | 7 | 11 | 0 | 13 | 52 |
| 1.71B, trained answers | Adapted Next | 2 | 2 | 7 | 11 | 0 | 13 | 52 |
| 1.71B, trained answers | Adapted Previous | 2 | 2 | 7 | 11 | 0 | 13 | 52 |

Subtract the right condition from the left in percentage points. Swapped averages both exchange directions. Positive counts exhibits with a positive difference. Resample twelve exhibits 2,000 times with the six decisions per exhibit kept together. A foreign work sequence may mention evidence missing from the recipient. Substitution therefore tests sensitivity only.

| File | Left | Right | Difference | Positive /12 | 95% interval |
|---|---|---|---:|---:|---|
| Intact, both orders | Base Full | Adapted Full | +75.000 | 12 | +66.667 to +83.333 |
| Intact, both orders | Base Matched | Adapted Matched | +59.722 | 12 | +52.778 to +66.667 |
| Intact, both orders | Base Matched | Empty | -25.000 | 0 | -33.333 to -16.667 |
| Intact, both orders | Adapted Matched | Empty | -84.722 | 0 | -93.056 to -75.000 |
| Intact, both orders | Base Matched | Base swapped | -4.861 | 0 | -9.028 to -1.389 |
| Intact, both orders | Adapted Matched | Adapted swapped | -32.639 | 0 | -38.194 to -27.083 |
| Cut, both orders | Base Full | Adapted Full | +30.556 | 11 | +18.056 to +41.667 |
| Cut, both orders | Base Matched | Adapted Matched | -2.778 | 3 | -13.889 to +8.333 |
| Cut, both orders | Base Matched | Empty | -45.833 | 0 | -58.333 to -34.722 |
| Cut, both orders | Adapted Matched | Empty | -43.056 | 0 | -56.944 to -30.556 |
| Cut, both orders | Base Matched | Base swapped | -0.694 | 3 | -5.556 to +3.472 |
| Cut, both orders | Adapted Matched | Adapted swapped | +12.500 | 8 | +5.556 to +20.139 |
| Intact, both orders at random sites | Base Full | Adapted Full | +26.389 | 10 | +13.889 to +37.500 |
| Intact, both orders at random sites | Base Matched | Adapted Matched | +31.944 | 10 | +22.222 to +40.278 |
| Intact, both orders at random sites | Base Matched | Empty | -1.389 | 1 | -5.556 to +2.778 |
| Intact, both orders at random sites | Adapted Matched | Empty | -33.333 | 0 | -41.667 to -23.611 |
| Intact, both orders at random sites | Base Matched | Base swapped | +0.694 | 2 | -2.778 to +4.167 |
| Intact, both orders at random sites | Adapted Matched | Adapted swapped | +4.167 | 6 | -6.944 to +14.583 |
| Cut, both orders at random sites | Base Full | Adapted Full | +22.222 | 10 | +13.889 to +30.556 |
| Cut, both orders at random sites | Base Matched | Adapted Matched | -5.556 | 3 | -16.667 to +6.944 |
| Cut, both orders at random sites | Base Matched | Empty | -40.278 | 0 | -51.389 to -29.167 |
| Cut, both orders at random sites | Adapted Matched | Empty | -34.722 | 1 | -50.000 to -19.444 |
| Cut, both orders at random sites | Base Matched | Base swapped | -0.694 | 2 | -6.250 to +5.556 |
| Cut, both orders at random sites | Adapted Matched | Adapted swapped | +9.722 | 9 | +0.694 to +18.056 |
| Worked steps | Base Full | Adapted Full | +18.056 | 9 | +8.333 to +26.389 |
| Worked steps | Base Matched | Adapted Matched | -2.778 | 3 | -11.111 to +5.556 |
| Worked steps | Base Matched | Empty | -18.056 | 1 | -26.389 to -8.333 |
| Worked steps | Adapted Matched | Empty | -15.278 | 1 | -25.000 to -5.556 |
| Worked steps | Base Matched | Base swapped | -2.083 | 2 | -9.028 to +4.861 |
| Worked steps | Adapted Matched | Adapted swapped | +21.528 | 12 | +14.583 to +29.861 |
| 1.71B, trained steps | Base Full | Adapted Full | -5.556 | 0 | -9.722 to -1.389 |
| 1.71B, trained steps | Base Matched | Adapted Matched | -5.556 | 1 | -11.111 to +0.000 |
| 1.71B, trained steps | Base Matched | Empty | -6.944 | 1 | -13.889 to +0.000 |
| 1.71B, trained steps | Adapted Matched | Empty | -1.389 | 3 | -9.722 to +6.944 |
| 1.71B, trained steps | Base Matched | Base swapped | +2.083 | 1 | -2.083 to +8.333 |
| 1.71B, trained steps | Adapted Matched | Adapted swapped | +5.556 | 5 | +2.083 to +9.722 |
| Answers only | Base Full | Adapted Full | +1.389 | 3 | -4.167 to +6.944 |
| Answers only | Base Matched | Adapted Matched | +0.000 | 0 | +0.000 to +0.000 |
| Answers only | Base Matched | Empty | +0.000 | 0 | +0.000 to +0.000 |
| Answers only | Adapted Matched | Empty | +0.000 | 0 | +0.000 to +0.000 |
| Answers only | Base Matched | Base swapped | +0.000 | 0 | +0.000 to +0.000 |
| Answers only | Adapted Matched | Adapted swapped | +0.000 | 0 | +0.000 to +0.000 |
| 1.71B, trained answers | Base Full | Adapted Full | -9.722 | 0 | -16.667 to -4.167 |
| 1.71B, trained answers | Base Matched | Adapted Matched | +0.000 | 0 | +0.000 to +0.000 |
| 1.71B, trained answers | Base Matched | Empty | +0.000 | 0 | +0.000 to +0.000 |
| 1.71B, trained answers | Adapted Matched | Empty | +0.000 | 0 | +0.000 to +0.000 |
| 1.71B, trained answers | Base Matched | Base swapped | +0.000 | 0 | +0.000 to +0.000 |
| 1.71B, trained answers | Adapted Matched | Adapted swapped | +0.000 | 0 | +0.000 to +0.000 |

Across widths, gains and losses require the same change in first-command correctness on the same prompt in both files. A gain favors the left condition. Opposite means the direction flipped. One means only one width changed. Neither includes shared failures. Work lengths match within a file and may differ across widths.

Both orders and random sites compare 3.22B with 2.69B. Worked steps and answers only compare separate fits at 2.69B and 1.71B. Each comparison uses the same 72 questions. All files descend from the same checkpoint.

| Training | Left | Right | Repeated gains | Repeated losses | Opposite | One | Neither |
|---|---|---|---:|---:|---:|---:|---:|
| Both orders | Empty | Base Matched | 10 | 0 | 0 | 33 | 29 |
| Both orders | Base Matched | Adapted Matched | 20 | 0 | 8 | 31 | 13 |
| Both orders | Empty | Adapted Matched | 35 | 0 | 7 | 26 | 4 |
| Random sites | Empty | Base Matched | 1 | 0 | 0 | 30 | 41 |
| Random sites | Base Matched | Adapted Matched | 17 | 3 | 4 | 25 | 23 |
| Random sites | Empty | Adapted Matched | 20 | 2 | 1 | 25 | 24 |
| Worked steps | Empty | Base Matched | 0 | 0 | 0 | 22 | 50 |
| Worked steps | Base Matched | Adapted Matched | 0 | 3 | 0 | 42 | 27 |
| Worked steps | Empty | Adapted Matched | 3 | 0 | 1 | 42 | 26 |

### Can a narrow model recover changes in the residual stream?

The [paired fit](ACTIVATIONS.md#can-we-repair-the-response-to-a-changed-premise-after-cutting-the-model) uses 64 training pairs and the intact model as an intermediate reference. Each fit uses rank eight. At every layer we regress the error in the pair average, the signed deviation from that average or the full error. Earlier corrections remain active while fitting the next layer. Each student uses its own unadapted file as the denominator. Cut denotes 2.69B.

On 32 different pairs, Mean and Change give the error relative to the original cut at the end of the prompt. Lower is better. The errors pool squared differences across all layers and use the square root. Both rows use the same prompt, with differences possible from batching. Immediate closes work at once. Checked supplies a verified calculation. Both supply the common answer prefix. Margin favors the correct token over its counterpart at the first difference. Correct requires it to beat the vocabulary. A pair needs both correct.

| File | Input | Mean | Change | Margin | Correct /64 | Pairs /32 |
|---|---|---:|---:|---:|---:|---:|
| Intact | Immediate | 0.0000 | 0.0000 | +0.269 | 4 | 0 |
| Intact | Checked | 0.0000 | 0.0000 | +3.203 | 29 | 13 |
| Cut | Immediate | 1.0000 | 1.0000 | +0.036 | 0 | 0 |
| Cut | Checked | 1.0000 | 1.0000 | +2.728 | 27 | 11 |
| Cut, paired change | Immediate | 0.9946 | 0.9993 | +0.053 | 0 | 0 |
| Cut, paired change | Checked | 0.9946 | 0.9993 | +2.772 | 28 | 12 |
| Cut, pair average | Immediate | 0.2428 | 0.9085 | +0.196 | 0 | 0 |
| Cut, pair average | Checked | 0.2428 | 0.9085 | +3.056 | 30 | 14 |
| Cut, full residual | Immediate | 0.2436 | 0.9113 | +0.198 | 1 | 0 |
| Cut, full residual | Checked | 0.2436 | 0.9113 | +3.066 | 30 | 14 |
| 1.71B unadapted | Immediate | 1.0000 | 1.0000 | -0.010 | 1 | 0 |
| 1.71B unadapted | Checked | 1.0000 | 1.0000 | +0.051 | 1 | 0 |
| 1.71B, paired change | Immediate | 0.9965 | 0.9851 | -0.001 | 1 | 0 |
| 1.71B, paired change | Checked | 0.9965 | 0.9851 | +0.145 | 1 | 0 |
| 1.71B, pair average | Immediate | 0.2596 | 0.8922 | -0.011 | 4 | 0 |
| 1.71B, pair average | Checked | 0.2596 | 0.8922 | +0.250 | 5 | 0 |
| 1.71B, full residual | Immediate | 0.2603 | 0.8898 | -0.009 | 3 | 0 |
| 1.71B, full residual | Checked | 0.2603 | 0.8898 | +0.286 | 6 | 1 |

Storage includes both adapter factors and the deployed base. The intact model includes padded channels in this count. The runtime columns use the independent 112-pair and 24-game trial. GPU buffers cover model, adapter, cache and compute. Batched seconds exclude startup. A dash means the trial has yet to finish.

| File | Stored parameters | Adapter bytes | Total bytes | GPU MiB | Batched seconds |
|---|---:|---:|---:|---:|---:|
| Intact | 3,244,981,248 | 0 | 1,858,489,248 | 3,689.79 | 365.8 |
| Cut | 2,692,905,984 | 0 | 1,572,387,744 | 3,407.87 | 348.6 |
| Cut, paired change | 2,694,822,912 | 3,837,632 | 1,576,225,376 | 3,411.53 | 369.2 |
| Cut, pair average | 2,694,822,912 | 3,837,632 | 1,576,225,376 | 3,411.53 | 325.6 |
| Cut, full residual | 2,694,822,912 | 3,837,632 | 1,576,225,376 | 3,411.53 | 333.6 |
| 1.71B unadapted | 1,711,438,848 | 0 | 1,063,762,848 | 2,914.75 | 268.7 |
| 1.71B, paired change | 1,712,503,808 | 2,133,696 | 1,065,896,544 | – | – |
| 1.71B, pair average | 1,712,503,808 | 2,133,696 | 1,065,896,544 | – | – |
| 1.71B, full residual | 1,712,503,808 | 2,133,696 | 1,065,896,544 | – | – |

No calculations or partial answers are supplied in these independent trials. Recovered counts the intact student's successes lost in the cut and restored by the edit. Beyond both counts new teacher successes that neither baseline solved. Lost counts original cut successes the edit missed. At 2.69B the cut lost 49 intact pairs and solved 14 pairs in total. At 1.71B it lost all 61 and solved zero.

| File | Pairs /112 | Recovered | Beyond both | Lost | Teacher pairs missed /95 | Wins /24 | Teacher wins missed /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cut, paired change | 13 | 5 | 1 | 7 | 82 | 0 | 24 |
| Cut, pair average | 20 | 9 | 3 | 6 | 75 | 0 | 24 |
| Cut, full residual | 21 | 9 | 3 | 5 | 75 | 0 | 24 |

How uncertain is the net change in solved pairs? A gain requires both answers on a previously missed pair. Resample 16 whole pairs with replacement within each of seven families. We calculate the exact distribution of the bootstrap score changes by adding the possible gains, ties and losses for each draw. The central 95% interval covers variation among these generated pairs. It cannot capture variation in training seeds, prompts from other families or student architectures. These comparisons reuse a development panel and are exploratory.

| Edit | Compared with | Gained | Lost | Net /112 | Bootstrap interval |
|---|---|---:|---:|---:|---:|
| Cut, paired change | Unedited | 6 | 7 | -1 | -8 to +6 |
| Cut, pair average | Unedited | 12 | 6 | +6 | -2 to +14 |
| Cut, full residual | Unedited | 12 | 5 | +7 | -1 to +15 |

### Are the three weight corrections different?

Compare the effective output matrix changes reconstructed from the exported factors. Pool corresponding matrices over all 26 layers. The first three columns are Frobenius norms. The next two show cosine similarity to the full fit. The final column measures how far the sum of the separate fits falls from the full fit, divided by the full norm. Each fit uses its own earlier corrections and has a rank limit. Orthogonality of the two targets on a fixed sample does not imply that the fitted matrices will add.

| Width | Average | Change | Full | Average cosine | Change cosine | Relative difference |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B | 4.97087 | 4.82203 | 5.04569 | 0.92637 | 0.01285 | 1.01156 |
| 1.71B | 13.26967 | 11.96794 | 13.49400 | 0.92526 | 0.00595 | 0.96202 |

Count individual layers where the average fit has higher cosine similarity to the full fit. Then omit one layer at a time from the pooled calculation and report the range across all omissions. This checks sensitivity of the measurement to a dominant layer. Model weights and outputs are unchanged.

| Width | Average closer /26 | Average min | Average max | Change min | Change max |
|---|---:|---:|---:|---:|---:|
| 2.69B | 26 | 0.92416 | 0.93613 | 0.01084 | 0.01329 |
| 1.71B | 26 | 0.91972 | 0.93160 | 0.00513 | 0.00647 |

### Does weighting changed premises help at the same rank?

The [weighted regression](ACTIVATIONS.md#does-emphasizing-changed-premises-preserve-more-reasoning) multiplies the deviations of the input and target from their pair averages by a layer-specific factor. Rotated uses the same scales with the deviation targets reassigned within skill, difficulty and token position. Full fit is the original rank-eight correction. Each file was reloaded before scoring.

| Recipient | Minimum scale | Mean | Maximum | At cap /26 | Adapter bytes |
|---|---:|---:|---:|---:|---:|
| 2.69B | 4.97 | 7.53 | 8.00 | 21 | 3,837,632 |
| 1.71B | 5.96 | 7.67 | 8.00 | 21 | 2,133,696 |

Use the direct prompt on 64 fresh pairs. Mean and Change show how much relative error remains at the end of the prompt across all layers. A value of one matches the unedited student's error. Margin compares the first differing answer tokens. Correct and Pairs require a win over the whole vocabulary. The final two columns repeat the earlier probe on 32 other pairs with checked calculations or an immediate closure. Each token probe supplies any shared initial answer tokens.

| Recipient | Fit | Mean | Change | Margin | Correct /128 | Pairs /64 | Checked /32 | Immediate /32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | Intact reference | 0.0000 | 0.0000 | +0.308 | 29 | 4 | 13 | 0 |
| 2.69B | Unedited | 1.0000 | 1.0000 | +0.208 | 36 | 3 | 11 | 0 |
| 2.69B | Full fit | 0.8146 | 1.0130 | +0.255 | 34 | 3 | 14 | 0 |
| 2.69B | Weighted | 0.8240 | 0.9993 | +0.234 | 35 | 3 | 12 | 0 |
| 2.69B | Rotated | 3.2679 | 1.4783 | -0.004 | 22 | 0 | 1 | 0 |
| 1.71B | Intact reference | 0.0000 | 0.0000 | +0.308 | 29 | 4 | 13 | 0 |
| 1.71B | Unedited | 1.0000 | 1.0000 | +0.022 | 20 | 0 | 0 | 0 |
| 1.71B | Full fit | 0.9141 | 0.8759 | +0.006 | 29 | 0 | 1 | 0 |
| 1.71B | Weighted | 0.9211 | 0.9053 | -0.026 | 30 | 0 | 0 | 0 |
| 1.71B | Rotated | 11.7607 | 3.0913 | +0.001 | 0 | 0 | 0 | 0 |

The independent 768-token trials supply no answer prefixes or calculations. Teacher kept and missed divide the 120B teacher's successful pairs. Gained counts teacher successes added over the unedited deployment at the same width. Lost counts all previously solved pairs the current file missed. Games are evaluated separately. GPU buffers and batched time cover the whole run, excluding startup. Rows appear as trials finish.

| Recipient | Fit | Pairs /112 | Teacher kept /95 | Missed | Gained | Lost | Games /24 | Teacher wins missed | GPU MiB | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | Intact reference | 61 | 59 | 36 | 47 | 2 | 20 | 4 | 3,689.79 | 365.8 |
| 2.69B | Unedited | 14 | 14 | 81 | 0 | 0 | 0 | 24 | 3,407.87 | 348.6 |
| 2.69B | Full fit | 21 | 20 | 75 | 11 | 5 | 0 | 24 | 3,411.53 | 333.6 |
| 1.71B | Intact reference | 61 | 59 | 36 | 59 | 0 | 20 | 4 | 3,689.79 | 365.8 |
| 1.71B | Unedited | 0 | 0 | 95 | 0 | 0 | 0 | 24 | 2,914.75 | 268.7 |

### Does the pair-average fit transfer to distinct checkpoints?

Each BF16 model supplies its own reference. We [fixed two predictions](ACTIVATIONS.md#does-fitting-the-pair-average-work-on-separately-trained-checkpoints) before running the tests. The full correction should be closer to the pair-average correction than to the change-only correction. Fitting the average should also leave less error in the response to a changed premise on the 32 held-out pairs. Layers counts individual layers where the first prediction held. The pooled cosines use all layers together. Both requires the pooled prediction and the error prediction.

| Model | Text parameters | After cut | Added by fit | Mean cosine | Change cosine | Layers | Mean fit error | Change fit error | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3B | 3,831,659,520 | 3,279,584,256 | 2,076,672 | 0.9539 | 0.0179 | 26/26 | 0.9995 | 1.0020 | Yes |
| 8B | 8,489,553,920 | 6,992,187,392 | 4,038,656 | 0.8046 | 0.0240 | 34/34 | 0.9813 | 0.9975 | Yes |
| 14B | 13,506,073,600 | 10,989,491,200 | 5,570,560 | 0.7511 | 0.0257 | 40/40 | 0.9580 | 0.9969 | Yes |

We physically removed a quarter of feed-forward channels per layer in memory. The selected cut kept the channels with the highest activation energy times squared output column norm. All three fits start from this cut. Errors are relative to the selected cut, so smaller is better. Work error measures changes at the open work position. Checked supplies calculations. Direct uses 64 other pairs. Both token checks supply any shared initial answer tokens and score the first distinguishing token against the entire vocabulary. The closed-form corrections were saved and reloaded. These checks measure a mechanism within one architecture family. They do not measure exported size or autonomous reasoning.

| Model | Condition | Work change error | Checked /32 | Direct mean error | Direct change error | Tokens /128 | Pairs /64 |
|---|---|---:|---:|---:|---:|---:|---:|
| 3B | Original | 0.0000 | 7 | 0.0000 | 0.0000 | 27 | 3 |
| 3B | Random cut | 1.1372 | 0 | 1.8241 | 1.3667 | 7 | 0 |
| 3B | Selected cut | 1.0000 | 9 | 1.0000 | 1.0000 | 23 | 0 |
| 3B | Pair average | 0.9995 | 9 | 0.9217 | 0.9930 | 23 | 1 |
| 3B | Change only | 1.0020 | 6 | 0.9969 | 1.0010 | 23 | 0 |
| 3B | Full fit | 0.9928 | 9 | 0.9217 | 0.9932 | 23 | 1 |
| 8B | Original | 0.0000 | 10 | 0.0000 | 0.0000 | 32 | 2 |
| 8B | Random cut | 1.3097 | 1 | 1.3286 | 1.2436 | 29 | 3 |
| 8B | Selected cut | 1.0000 | 13 | 1.0000 | 1.0000 | 7 | 0 |
| 8B | Pair average | 0.9813 | 11 | 0.9421 | 1.0027 | 6 | 0 |
| 8B | Change only | 0.9975 | 12 | 1.0120 | 1.0026 | 7 | 1 |
| 8B | Full fit | 0.9872 | 11 | 0.9408 | 0.9983 | 5 | 0 |
| 14B | Original | 0.0000 | 15 | 0.0000 | 0.0000 | 47 | 12 |
| 14B | Random cut | 1.1851 | 4 | 1.4838 | 1.0718 | 25 | 1 |
| 14B | Selected cut | 1.0000 | 15 | 1.0000 | 1.0000 | 30 | 3 |
| 14B | Pair average | 0.9580 | 15 | 0.9480 | 0.9464 | 37 | 5 |
| 14B | Change only | 0.9969 | 15 | 0.9969 | 1.0060 | 30 | 2 |
| 14B | Full fit | 0.9564 | 15 | 0.9480 | 0.9479 | 36 | 5 |

### Can two students choose where a third should keep more channels?

The percentages give the share of each rank-eight fit's squared matrix norm in the last fifth of the layers, rounded to the nearest layer. For each neighboring pair, count how often two other models or a rule favoring the later layer agree with the target's own profile. Gains and losses compare the two donors with that rule. Parameters count the narrowed language backbone and output head.

| Model | Last layers | Average fit | Change fit | Two donors | Later layer | Gained | Lost | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3B | 5 / 26 | 45.2% | 66.1% | 9 / 13 | 11 / 13 | 1 | 3 | 3,279,584,256 |
| 8B | 7 / 34 | 44.7% | 62.1% | 11 / 17 | 10 / 17 | 3 | 2 | 6,992,187,392 |
| 14B | 8 / 40 | 39.6% | 50.7% | 10 / 20 | 8 / 20 | 4 | 2 | 10,989,491,200 |

The [transfer test](ACTIVATIONS.md#can-two-students-choose-where-a-third-should-keep-more-channels) holds the total width fixed. Uniform keeps three quarters at each layer. All other cuts divide each pair into five eighths and seven eighths. Each model still selects individual channels with its own activations. The transfer concerns only how many channels to keep.

Error compares the change at the last layer when one premise changes with that in the intact model, divided by the intact response norm. Lower is better. The token test supplies the common answer prefix. Kept counts complete pairs that the intact checkpoint also solved. Neither measurement tests generated solutions.

| Model | Panel | Allocation | Error | Tokens /128 | Pairs /64 | Kept |
|---|---:|---|---:|---:|---:|---:|
| 3B | 1 | intact | 0.0000 | 32 | 4 | 4 |
| 3B | 1 | uniform | 0.7364 | 27 | 1 | 0 |
| 3B | 1 | others | 0.7512 | 23 | 1 | 0 |
| 3B | 1 | reverse | 0.7863 | 31 | 3 | 2 |
| 3B | 1 | later | 0.7697 | 32 | 4 | 3 |
| 3B | 1 | earlier | 0.7680 | 27 | 2 | 1 |
| 3B | 1 | own | 0.7629 | 32 | 3 | 2 |
| 3B | 2 | intact | 0.0000 | 34 | 4 | 4 |
| 3B | 2 | uniform | 0.7669 | 27 | 2 | 1 |
| 3B | 2 | others | 0.7988 | 24 | 3 | 1 |
| 3B | 2 | reverse | 0.8238 | 26 | 0 | 0 |
| 3B | 2 | later | 0.8153 | 26 | 2 | 0 |
| 3B | 2 | earlier | 0.8195 | 29 | 2 | 2 |
| 3B | 2 | own | 0.8139 | 26 | 2 | 1 |
| 8B | 1 | intact | 0.0000 | 32 | 3 | 3 |
| 8B | 1 | uniform | 1.0627 | 9 | 0 | 0 |
| 8B | 1 | others | 1.2076 | 30 | 4 | 1 |
| 8B | 1 | reverse | 1.0397 | 6 | 0 | 0 |
| 8B | 1 | later | 1.0654 | 9 | 0 | 0 |
| 8B | 1 | earlier | 1.1097 | 23 | 1 | 1 |
| 8B | 1 | own | 1.1136 | 25 | 3 | 0 |
| 8B | 2 | intact | 0.0000 | 37 | 5 | 5 |
| 8B | 2 | uniform | 1.0839 | 10 | 0 | 0 |
| 8B | 2 | others | 1.1822 | 25 | 3 | 2 |
| 8B | 2 | reverse | 1.0689 | 7 | 0 | 0 |
| 8B | 2 | later | 1.0825 | 12 | 0 | 0 |
| 8B | 2 | earlier | 1.1274 | 19 | 2 | 2 |
| 8B | 2 | own | 1.1830 | 22 | 2 | 1 |

Positive reductions favor allocation by the two other students over the listed control. Intervals resample pairs within skill and difficulty 2,000 times.

| Model | Panel | Control | Improved /64 | Reduction | Descriptive 95% interval |
|---|---:|---|---:|---:|---:|
| 3B | 1 | uniform | 25 | -0.0148 | -0.0379 to +0.0084 |
| 3B | 1 | reverse | 37 | +0.0352 | +0.0052 to +0.0685 |
| 3B | 1 | later | 31 | +0.0185 | +0.0054 to +0.0334 |
| 3B | 1 | earlier | 34 | +0.0168 | -0.0181 to +0.0548 |
| 3B | 1 | own | 31 | +0.0117 | -0.0042 to +0.0284 |
| 3B | 2 | uniform | 23 | -0.0319 | -0.0557 to -0.0071 |
| 3B | 2 | reverse | 36 | +0.0250 | -0.0125 to +0.0626 |
| 3B | 2 | later | 29 | +0.0165 | +0.0006 to +0.0312 |
| 3B | 2 | earlier | 32 | +0.0207 | -0.0127 to +0.0556 |
| 3B | 2 | own | 31 | +0.0151 | -0.0076 to +0.0359 |
| 8B | 1 | uniform | 13 | -0.1450 | -0.2068 to -0.0843 |
| 8B | 1 | reverse | 13 | -0.1679 | -0.2319 to -0.1055 |
| 8B | 1 | later | 15 | -0.1422 | -0.1986 to -0.0873 |
| 8B | 1 | earlier | 21 | -0.0979 | -0.1667 to -0.0302 |
| 8B | 1 | own | 22 | -0.0940 | -0.1511 to -0.0382 |
| 8B | 2 | uniform | 11 | -0.0983 | -0.1442 to -0.0577 |
| 8B | 2 | reverse | 13 | -0.1133 | -0.1557 to -0.0754 |
| 8B | 2 | later | 17 | -0.0996 | -0.1397 to -0.0615 |
| 8B | 2 | earlier | 18 | -0.0548 | -0.0955 to -0.0158 |
| 8B | 2 | own | 21 | +0.0008 | -0.0554 to +0.0542 |

### Can a transferred allocation preserve complete answers?

Compare physical cuts with the same total channel count in each checkpoint. The [answer test](ACTIVATIONS.md#can-a-transferred-allocation-preserve-complete-answers) uses the same 14 pairs as the deadline pilot, with independent generation for each allocation. The 120B teacher solved 13. Gains and losses count teacher successes relative to the uniform cut under the same ending. These tests run in memory.

| Model | Allocation | Ending | Right /28 | Pairs /14 | Teacher kept /13 | Gained | Lost |
|---|---|---|---:|---:|---:|---:|---:|
| 3B | intact | Original | 8 | 2 | 2 | 1 | 0 |
| 3B | intact | Close and label | 24 | 11 | 10 | 6 | 0 |
| 3B | uniform | Original | 3 | 1 | 1 | 0 | 0 |
| 3B | uniform | Close and label | 12 | 4 | 4 | 0 | 0 |
| 3B | others | Original | 0 | 0 | 0 | 0 | 1 |
| 3B | others | Close and label | 2 | 0 | 0 | 0 | 4 |

### Does the alignment survive removing dominant components?

This [matrix comparison](ACTIVATIONS.md#does-one-component-explain-the-similarity-of-the-repairs) uses only saved factors. In each layer, remove the same leading rank-one directions of the full fit from all three matrices. Removed shows the fraction of the full fit's pooled squared norm accounted for by those directions. Cosines compare each remaining correction with the remainder of the full fit. Layers counts where the average fit is closer. No deployed weights changed and no behavior can be inferred from this comparison alone.

| Model | Components removed per layer | Removed | Average cosine | Change cosine | Layers |
|---|---:|---:|---:|---:|---:|
| 2.69B file | 0 | 0.0% | 0.9264 | 0.0129 | 26/26 |
| 2.69B file | 1 | 30.2% | 0.9076 | 0.0073 | 26/26 |
| 2.69B file | 4 | 74.1% | 0.8137 | 0.0041 | 26/26 |
| 1.71B file | 0 | 0.0% | 0.9253 | 0.0059 | 26/26 |
| 1.71B file | 1 | 29.6% | 0.9067 | 0.0047 | 26/26 |
| 1.71B file | 4 | 75.7% | 0.8078 | 0.0024 | 26/26 |
| 3B BF16 | 0 | 0.0% | 0.9539 | 0.0179 | 26/26 |
| 3B BF16 | 1 | 33.0% | 0.9346 | 0.0133 | 26/26 |
| 3B BF16 | 4 | 81.6% | 0.8204 | 0.0081 | 26/26 |
| 8B BF16 | 0 | 0.0% | 0.8046 | 0.0240 | 34/34 |
| 8B BF16 | 1 | 36.3% | 0.7453 | 0.0153 | 34/34 |
| 8B BF16 | 4 | 81.0% | 0.5867 | 0.0065 | 34/34 |
| 14B BF16 | 0 | 0.0% | 0.7511 | 0.0257 | 40/40 |
| 14B BF16 | 1 | 34.0% | 0.6987 | 0.0162 | 40/40 |
| 14B BF16 | 4 | 81.9% | 0.5145 | 0.0061 | 40/40 |

### Does a repair need the correct counterfactual partner?

We [shifted the second member](ACTIVATIONS.md#does-a-repair-need-the-correct-counterfactual-partner) by one or four places among eight similar exercises. The true and shifted fits see the same inputs. Cosine compares each weight update with the full correction. Change error compares the response to a new premise with that of the intact file, as a percentage of the uncorrected cut's error.

At the first differing answer token we supply the shared prefix. Margin measures the correct token's log odds against the other answer. A hit requires the highest score across the vocabulary. Each complete pair needs two hits. Kept counts pairs also solved by the intact model. The last column compares the true pairing with each row on the same 64 fresh pairs. This tests a token decision within one model family.

| Model | Fit | Cosine | Change error | Margin | Hits /128 | Pairs /64 | Kept | True only / row only |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3B | Intact | – | 0.00% | 0.148 | 25 | 1 | 1 | 1 / 1 |
| 3B | Cut | – | 100.00% | 0.108 | 27 | 1 | 0 | 1 / 1 |
| 3B | Full | – | 100.49% | 0.139 | 27 | 0 | 0 | 1 / 0 |
| 3B | True pairs | 0.9539 | 100.49% | 0.130 | 28 | 1 | 0 | 0 / 0 |
| 3B | Shift one | 0.4838 | 101.67% | 0.139 | 31 | 1 | 0 | 1 / 1 |
| 3B | Shift four | 0.5353 | 102.12% | 0.136 | 30 | 1 | 0 | 1 / 1 |
| 8B | Intact | – | 0.00% | 0.130 | 29 | 2 | 2 | 1 / 2 |
| 8B | Cut | – | 100.00% | 0.192 | 7 | 0 | 0 | 1 / 0 |
| 8B | Full | – | 100.19% | 0.213 | 10 | 1 | 0 | 0 / 0 |
| 8B | True pairs | 0.8046 | 100.96% | 0.216 | 10 | 1 | 0 | 0 / 0 |
| 8B | Shift one | 0.4560 | 100.32% | 0.211 | 9 | 0 | 0 | 1 / 0 |
| 8B | Shift four | 0.4720 | 100.16% | 0.234 | 12 | 1 | 0 | 0 / 0 |

### Does matching the right partners help when the student can think?

The [generation trial](ACTIVATIONS.md#does-matching-the-right-partners-help-when-the-student-can-think) uses two pairs per family from the repeat panel. Each model can generate up to 768 tokens per question. Both answers in a pair must be correct. The 120B teacher solved 13 of the 14 pairs. Kept, lost and gained refer to the intact checkpoint at each size. Peak measures PyTorch memory allocated during generation including the resident model. Seconds exclude loading and calibration. All students run in BF16.

| Model | Fit | Correct /28 | Pairs /14 | Teacher kept | Teacher lost | Kept | Lost | Gained | Timeouts | Mean tokens | Peak GiB | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3B | Intact | 8 | 2 | 2 | 11 | 2 | 0 | 0 | 20 | 720.6 | 10.19 | 50.1 |
| 3B | Cut | 3 | 1 | 1 | 12 | 1 | 1 | 0 | 25 | 744.6 | 9.16 | 45.6 |

### How many timeouts can the same model recover?

In this [stopping trial](ACTIVATIONS.md#how-many-timeouts-can-the-same-model-recover) replay starts from the first 741 generated tokens whenever the work field is still open. The 768-token cap includes any supplied closing tokens. Unaffected answers stay fixed. Recovered counts correct answers to questions where the original timed out. Pair gains and losses are relative to original decoding. These are alternative schedules for the same questions.

| Model | Fit | Ending | Branched | Correct /28 | Recovered | Pairs /14 | Teacher kept /13 | Gained | Lost |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3B | Intact | Original | 20 | 8 | 0 | 2 | 2 | 0 | 0 |
| 3B | Intact | Replay | 20 | 8 | 0 | 2 | 2 | 0 | 0 |
| 3B | Intact | Close | 20 | 18 | 10 | 8 | 8 | 6 | 0 |
| 3B | Intact | Close and label | 20 | 24 | 16 | 11 | 10 | 9 | 0 |
| 3B | Cut | Original | 25 | 3 | 0 | 1 | 1 | 0 | 0 |
| 3B | Cut | Replay | 25 | 3 | 0 | 1 | 1 | 0 | 0 |
| 3B | Cut | Close | 25 | 7 | 4 | 3 | 3 | 2 | 0 |
| 3B | Cut | Close and label | 25 | 12 | 9 | 4 | 4 | 3 | 0 |

For each skill, the first count is the number of teacher successes missed by the student. The denominator is the number of pairs the teacher solved out of two. Each row uses one fixed schedule for all skills.

| Model | Fit | Ending | Balance | Order | Grid | Evidence | Logic | Riddle | Rule |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3B | Intact | Original | 2 / 2 | 2 / 2 | 0 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 1 / 1 |
| 3B | Intact | Close and label | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 1 / 2 | 1 / 2 | 1 / 1 |
| 3B | Cut | Original | 2 / 2 | 2 / 2 | 1 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 1 / 1 |
| 3B | Cut | Close and label | 1 / 2 | 2 / 2 | 0 / 2 | 2 / 2 | 2 / 2 | 1 / 2 | 1 / 1 |

Both files now use the same closing marker and response label at the deadline. Count only pairs the teacher solved. Shared gains require that both files failed with original decoding and both succeeded with the intervention.

| Model | Fit | Intact | Edited | Both | Intact only | Edited only | Shared gains |
|---|---|---:|---:|---:|---:|---:|---:|
| 3B | Cut | 10 | 4 | 4 | 6 | 0 | 2 |

### Does narrowing hurt the work or the final answer?

Each panel contains 14 pairs outside the deadline pilot. The 120B teacher solved 12 pairs in each. The reader answers the original question after a fixed closing marker and response label. Within each pair we truncate all four work histories to their common available length, up to 741 tokens. Blank trials go straight to the answer. Each reader gets 24 tokens to finish. The two checkpoints within each comparison differ by a quarter of the feed-forward width.

The first three comparisons show teacher pairs gained and lost. Starting with the cut answering, we replace blank work with intact work, then compare intact work with the cut's own work. The third comparison restores the intact reader while keeping the cut's work. The final columns count the net increase in answers matching the other question after swapping its work into the cut reader.

| Model | Panel | Median tokens | Empty pairs | Intact work vs blank | Restore writer | Restore reader | Swap intact work | Swap cut work |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3B | 1 | 741 | 0 | +9 / −0 | +4 / −0 | +1 / −0 | +20 | +10 |
| 3B | 2 | 741 | 0 | +9 / −0 | +5 / −1 | +0 / −0 | +20 | +8 |

After both panels finish, pool the disjoint pairs solved by the 120B reference. Compare restoring either stage with the fully narrowed model and then the two restorations directly. Descriptive 95% intervals resample complete teacher pairs with the observed skill counts fixed or with all pairs in one pool. These intervals describe variation across questions within one checkpoint.

| Model | Comparison | Teacher | Before | After | Gained | Lost | Net by skill | Net pooled |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3B | Restore writer | 24 | 10 | 18 | 9 | 1 | +5 to +11 | +3 to +13 |
| 3B | Restore reader | 24 | 10 | 11 | 1 | 0 | +0 to +3 | +0 to +3 |
| 3B | Writer vs reader | 24 | 11 | 18 | 8 | 1 | +4 to +10 | +2 to +12 |

An entry marked other supplies work from the opposite member of the pair. The partner column counts answers matching that member's answer. A shift toward it could reflect copying a candidate answer already in the work. The intervention needs access to several runs and measures sensitivity to text. It cannot establish independent reasoning or deployment savings.

| Model | Panel | Reader | Work | Right /28 | Pairs /14 | Teacher kept | Partner /28 | Timed out |
|---|---:|---|---|---:|---:|---:|---:|---:|
| 3B | 1 | intact | empty | 0 | 0 | 0 / 12 | 0 | 28 |
| 3B | 1 | intact | intact | 22 | 10 | 9 / 12 | 1 | 2 |
| 3B | 1 | intact | cut | 14 | 6 | 6 / 12 | 1 | 0 |
| 3B | 1 | intact | other intact | 1 | 0 | 0 / 12 | 22 | 2 |
| 3B | 1 | intact | other cut | 3 | 1 | 1 / 12 | 12 | 0 |
| 3B | 1 | cut | empty | 0 | 0 | 0 / 12 | 0 | 28 |
| 3B | 1 | cut | intact | 21 | 10 | 9 / 12 | 1 | 1 |
| 3B | 1 | cut | cut | 12 | 5 | 5 / 12 | 0 | 1 |
| 3B | 1 | cut | other intact | 1 | 0 | 0 / 12 | 21 | 1 |
| 3B | 1 | cut | other cut | 2 | 1 | 1 / 12 | 10 | 1 |
| 3B | 2 | intact | empty | 0 | 0 | 0 / 12 | 0 | 28 |
| 3B | 2 | intact | intact | 19 | 9 | 9 / 12 | 0 | 0 |
| 3B | 2 | intact | cut | 11 | 5 | 5 / 12 | 3 | 2 |
| 3B | 2 | intact | other intact | 0 | 0 | 0 / 12 | 19 | 0 |
| 3B | 2 | intact | other cut | 3 | 1 | 1 / 12 | 11 | 3 |
| 3B | 2 | cut | empty | 0 | 0 | 0 / 12 | 0 | 28 |
| 3B | 2 | cut | intact | 19 | 9 | 9 / 12 | 0 | 2 |
| 3B | 2 | cut | cut | 11 | 5 | 5 / 12 | 3 | 2 |
| 3B | 2 | cut | other intact | 0 | 0 | 0 / 12 | 20 | 6 |
| 3B | 2 | cut | other cut | 4 | 1 | 1 / 12 | 11 | 2 |

Among correct answers with the original work, count how often changing only the work makes the reader give the other question's answer. Keep all questions in the main scores above.

| Model | Panel | Reader | Writer | Initially right | Switched to partner |
|---|---:|---|---|---:|---:|
| 3B | 1 | intact | intact | 22 | 20 |
| 3B | 1 | intact | cut | 14 | 10 |
| 3B | 1 | cut | intact | 21 | 20 |
| 3B | 1 | cut | cut | 12 | 8 |
| 3B | 2 | intact | intact | 19 | 18 |
| 3B | 2 | intact | cut | 11 | 10 |
| 3B | 2 | cut | intact | 19 | 19 |
| 3B | 2 | cut | cut | 11 | 10 |

Teacher pairs lost out of those solved by the teacher, with work from the correct question.

| Model | Panel | Reader | Work | balance | order | grid | evidence | logic | riddle | rule |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | 1 | intact | intact | 0 / 2 | 0 / 2 | 0 / 2 | 1 / 2 | 2 / 2 | 0 / 1 | 0 / 1 |
| 3B | 1 | intact | cut | 0 / 2 | 1 / 2 | 0 / 2 | 2 / 2 | 2 / 2 | 1 / 1 | 0 / 1 |
| 3B | 1 | cut | intact | 0 / 2 | 0 / 2 | 0 / 2 | 1 / 2 | 2 / 2 | 0 / 1 | 0 / 1 |
| 3B | 1 | cut | cut | 0 / 2 | 2 / 2 | 0 / 2 | 2 / 2 | 2 / 2 | 1 / 1 | 0 / 1 |
| 3B | 2 | intact | intact | 0 / 2 | 0 / 2 | 1 / 2 | 0 / 2 | 2 / 2 | 0 / 2 | 0 / 0 |
| 3B | 2 | intact | cut | 0 / 2 | 1 / 2 | 0 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 0 / 0 |
| 3B | 2 | cut | intact | 0 / 2 | 0 / 2 | 1 / 2 | 0 / 2 | 2 / 2 | 0 / 2 | 0 / 0 |
| 3B | 2 | cut | cut | 0 / 2 | 1 / 2 | 0 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 0 / 0 |

### Can choosing removals on the current residual preserve more reasoning?

Each [physical cut](ACTIVATIONS.md#can-removing-channels-correct-an-earlier-error) uses the same packed parent, training examples and block budget within a size. All earlier slices are active when we score a layer. Matched uses the error that would remain with the entire current layer in place. Local ignores that error. Rotated substitutes the error from a different training example of the same kind. Swaps counts blocks changed relative to Matched. Every surviving code was verified after export.

Work and Direct divide the norm of the error in the response to a changed premise by the intact response norm. Work measures the state just before calculation. Checked supplies verified calculations. The separate Direct panel uses evaluation wording. Both token tests supply the answer prefix common to both outcomes. A correct pair requires the first distinguishing token on both questions.

| Width | Choice | Parameters | Bytes | Swaps | Work error | Checked /32 | Direct error | Direct /64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | Matched error | 2,692,905,984 | 1,572,387,744 | 0 | 1.1864 | 8 | 1.0290 | 3 |
| 2.69B | Local only | 2,692,905,984 | 1,572,387,744 | 65 | 1.2334 | 4 | 0.9565 | 3 |
| 2.69B | Rotated error | 2,692,905,984 | 1,572,387,744 | 40 | 1.2021 | 9 | 0.9683 | 3 |

Count how often the matched cut reduced change error on a whole pair. Reduction subtracts its pooled error from the control's. A positive value favors matching. The descriptive 95% interval uses 2,000 draws with replacement within each skill and difficulty, keeping the two interventions and both questions together.

| Width | Panel | Control | Pairs improved | Reduction | Interval |
|---|---|---|---:|---:|---:|
| 2.69B | Work | Local only | 23/32 | +0.0470 | +0.0189 to +0.0877 |
| 2.69B | Direct | Local only | 25/64 | -0.0725 | -0.1421 to -0.0130 |
| 2.69B | Work | Rotated error | 17/32 | +0.0158 | -0.0181 to +0.0438 |
| 2.69B | Direct | Rotated error | 24/64 | -0.0607 | -0.1074 to -0.0141 |

The independent runtime uses 768 tokens for each question and game turn. The 120B teacher solved 95 pairs and won all 24 games. The last three columns use the second tool catalog with 24 tokens per turn. The teacher made 29 correct first requests, completed 20 tasks and passed 15 reading controls at that budget. A dash means a trial is pending.

| Deployment | Pairs /112 | Kept /95 | Missed | Games /24 | GPU MiB | Batched seconds | First /120 | Complete /120 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact | 61 | 59 | 36 | 20 | 3,689.8 | 365.8 | 37 | 28 | 20 |
| Earlier cut | 14 | 14 | 81 | 0 | 3,407.9 | 348.6 | 9 | 2 | 2 |
| 2.69B, matched error | 14 | 14 | 81 | 1 | 3,407.9 | 377.9 | 1 | 0 | 7 |
| 2.69B, local only | 17 | 16 | 79 | 0 | 3,407.9 | 334.0 | 1 | 1 | 8 |
| 2.69B, rotated error | 10 | 10 | 85 | 0 | 3,407.9 | 375.4 | 8 | 4 | 12 |
| 2.69B, block scales | 22 | 21 | 74 | 0 | 3,407.9 | 349.8 | 15 | 2 | 0 |
| 2.69B, row scales | 25 | 23 | 72 | 0 | 3,407.9 | 336.5 | 1 | 1 | 10 |
| 2.69B, shifted scales | 11 | 9 | 86 | 0 | 3,407.9 | 333.9 | 12 | 2 | 5 |
| 2.69B, 14B writer | 22 | 21 | 74 | 0 | 3,407.9 | 311.8 | 1 | 1 | 7 |
| 2.69B, 14B other premise | – | – | – | – | – | – | 0 | 0 | 8 |
| 2.69B, 3B writer | – | – | – | – | – | – | 1 | 1 | 8 |
| 2.69B, response fit | 28 | 26 | 69 | 0 | 3,407.9 | 315.4 | 0 | 0 | 5 |
| 2.69B, suppress response | – | – | – | – | – | – | 3 | 3 | 4 |
| 2.69B, reverse response | – | – | – | – | – | – | 5 | 5 | 3 |
| 2.69B, 8B writer | – | – | – | – | – | – | 1 | 1 | 9 |
| 2.69B, 8B response fit | – | – | – | – | – | – | 1 | 1 | 9 |
| 2.69B, 8B suppress response | – | – | – | – | – | – | 1 | 1 | 7 |
| 2.69B, 8B reverse response | – | – | – | – | – | – | 2 | 2 | 9 |
| 2.69B, 14B block gradient | – | – | – | – | – | – | 16 | 0 | 0 |
| 2.69B, 14B block control | – | – | – | – | – | – | 4 | 0 | 4 |

For each panel consider only the pairs and games solved by the 120B teacher. Compare the matched cut with each reference on identical problems. The main panel contains 95 teacher pairs and 24 teacher game wins. The repeat contains 48 and 12. The 95% interval resamples whole teacher successes within each task family, with exact bootstrap probabilities. It covers variation among these tasks at fixed teacher success counts.

| Panel | Matched cut | Reference | Pairs gained | Lost | Net | Interval | Games gained | Lost |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Main | 2.69B | 2.69B, local only | 10 | 12 | -2 | -11 to +7 | 1 | 0 |
| Main | 2.69B | 2.69B, rotated error | 10 | 6 | +4 | -3 to +11 | 1 | 0 |
| Main | 2.69B | Cut | 6 | 6 | +0 | -6 to +6 | 1 | 0 |
| Main | 2.69B | Intact | 3 | 48 | -45 | -53 to -37 | 0 | 19 |

### Can measured block exchanges transfer a teacher's decisions at fixed width?

We [swap blocks](ACTIVATIONS.md#can-measured-block-exchanges-transfer-a-teachers-decisions-at-fixed-width) to reduce next-token divergence from the named training teacher. Local is the starting physical cut. Gradient follows the loss derivatives. Control chooses random blocks in the same layers. Net counts new blocks in the final file. We test masks in the wide network and then reload the packed slices. Lower scores mean closer predictions. Work, answer and tool columns break down the reloaded check score.

| Width | Teacher | Method | Net | Fit masked | Fit file | Check masked | Check file | Work | Answer | Tool |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | Local | 0 | 1.15755 | 1.15755 | 0.99149 | 0.99149 | 0.25572 | 1.42091 | 1.26379 |
| 2.69B | 14B | Gradient | 9 | 0.68588 | 0.68588 | 0.59286 | 0.59286 | 0.16544 | 0.84007 | 0.75305 |
| 2.69B | 14B | Control | 13 | 0.75826 | 0.75826 | 0.85382 | 0.85382 | 0.20942 | 1.70510 | 0.66992 |
| 2.69B | 8B | Local | 0 | 4.32436 | 4.32436 | 4.09256 | 4.09256 | 0.92392 | 1.42791 | 9.27771 |
| 2.69B | 8B | Gradient | 23 | 1.12930 | 1.12930 | 1.17137 | 1.17137 | 0.17419 | 1.51722 | 1.75033 |
| 2.69B | 8B | Control | 13 | 3.54786 | 3.54786 | 3.35086 | 3.35086 | 0.80574 | 1.65182 | 7.12345 |

The check positions were withheld from choosing exchanges. They had already informed the local cut. Positive gains favor the gradient file. Descriptive 95% intervals resample reasoning pairs within skill and difficulty and whole tool exhibits. The same selection is used for both compared files.

| Width | Teacher | Compared with | Check gain | 95% interval |
|---|---|---|---:|---:|
| 2.69B | 14B | Local | +0.39862 | +0.27773 to +0.52016 |
| 2.69B | 14B | Control | +0.26096 | +0.14203 to +0.37694 |
| 2.69B | 8B | Local | +2.92119 | +2.77893 to +3.05117 |
| 2.69B | 8B | Control | +2.17950 | +2.06740 to +2.28895 |

Each round considers three sizes. Predicted reductions use the derivative at the start of the round. Measured reductions use complete new forward passes on the same 100 positions. Zero in the last column means every exchange was rejected.

| Width | Teacher | Round | Method | Before | Predict 1 | Predict 4 | Predict 8 | Actual 1 | Actual 4 | Actual 8 | Accepted |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | 1 | Gradient | 1.15755 | +0.30835 | +1.06367 | +1.85115 | +0.14533 | +0.27106 | +0.45883 | 8 |
| 2.69B | 14B | 1 | Control | 1.15755 | – | – | – | +0.15923 | -0.01479 | +0.27060 | 8 |
| 2.69B | 14B | 2 | Gradient | 0.69872 | +0.26074 | +0.81385 | +1.30780 | -0.70920 | -1.01896 | -2.27205 | 0 |
| 2.69B | 14B | 2 | Control | 0.88695 | – | – | – | +0.07456 | -0.15508 | -0.00769 | 1 |
| 2.69B | 14B | 3 | Gradient | 0.69872 | +0.10122 | +0.38988 | +0.72560 | +0.01284 | -0.05172 | -0.01063 | 1 |
| 2.69B | 14B | 3 | Control | 0.81239 | – | – | – | -0.04733 | +0.05413 | -0.00517 | 4 |
| 2.69B | 14B | 4 | Gradient | 0.68588 | +0.28919 | +0.86347 | +1.33359 | -0.71919 | -1.00749 | -2.16279 | 0 |
| 2.69B | 14B | 4 | Control | 0.75826 | – | – | – | -1.07632 | -1.19786 | -1.47020 | 0 |
| 2.69B | 8B | 1 | Gradient | 4.32436 | +0.51525 | +1.24653 | +2.02271 | +0.48237 | +0.60950 | +1.20834 | 8 |
| 2.69B | 8B | 1 | Control | 4.32436 | – | – | – | +0.28175 | -0.80006 | -0.89074 | 1 |
| 2.69B | 8B | 2 | Gradient | 3.11602 | +0.71516 | +1.33592 | +2.11576 | +0.18932 | +0.61701 | +1.12728 | 8 |
| 2.69B | 8B | 2 | Control | 4.04261 | – | – | – | +0.06177 | +0.22991 | +0.29944 | 8 |
| 2.69B | 8B | 3 | Gradient | 1.98875 | +0.34726 | +1.02927 | +1.80868 | -0.22756 | +0.02615 | +0.42547 | 8 |
| 2.69B | 8B | 3 | Control | 3.74318 | – | – | – | +0.06023 | +0.19532 | +0.11175 | 4 |
| 2.69B | 8B | 4 | Gradient | 1.56327 | +2.23788 | +3.13931 | +4.02747 | +0.43397 | +0.32820 | +0.38075 | 1 |
| 2.69B | 8B | 4 | Control | 3.54786 | – | – | – | -1.32770 | -1.13257 | -1.28871 | 0 |

We measured the actual model file with no adapter. Memory sums runtime buffers. Seconds cover batched generation including interactive play on the reasoning panels.

| Width | Training teacher | Panel | File | Bytes | MiB | Seconds |
|---|---|---|---|---:|---:|---:|
| 2.69B | 14B | Tools 24 | 2.69B, local only | 1,572,387,744 | 3,407.9 | 5.5 |
| 2.69B | 14B | Tools 24 | 2.69B, 14B block gradient | 1,572,387,744 | 3,407.9 | 15.0 |
| 2.69B | 14B | Tools 24 | 2.69B, 14B block control | 1,572,387,744 | 3,407.9 | 8.2 |

Here the reference is the 120B teacher. Student counts all successes by the gradient file. Kept and missed partition the reference successes. Gained and lost compare the same reference successes with the indicated control.

| Width | Training teacher | Panel | Compared with | Task | Reference | Student | Kept | Missed | Gained | Lost |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | Tools 24 | 2.69B, local only | minimal | 20 | 0 | 0 | 20 | 0 | 0 |
| 2.69B | 14B | Tools 24 | 2.69B, 14B block control | minimal | 20 | 0 | 0 | 20 | 0 | 0 |
| 2.69B | 14B | Tools 24 | 2.69B, local only | reading | 15 | 0 | 0 | 15 | 0 | 8 |
| 2.69B | 14B | Tools 24 | 2.69B, 14B block control | reading | 15 | 0 | 0 | 15 | 0 | 4 |
| 2.69B | 14B | Tools 24 | 2.69B, local only | pairs | 5 | 0 | 0 | 5 | 0 | 0 |
| 2.69B | 14B | Tools 24 | 2.69B, 14B block control | pairs | 5 | 0 | 0 | 5 | 0 | 0 |

### Do two training teachers select the same individual blocks?

The [first eight exchanges](ACTIVATIONS.md#do-two-training-teachers-select-the-same-individual-blocks) were proposed at the identical binary mask using 14B or 8B supervision. A full match requires the same layer and the same two blocks. The expected count assumes independent uniform block choices conditional on the overlapping layers.

| Width | Shared layers | Same removal | Same restoration | Full match | Expected |
|---|---:|---:|---:|---:|---:|
| 2.69B | 3 | 1 | 3 | 1 | 0.016 |

We trace the net blocks in the exported gradient files relative to the same local cut. Conditional expectations fix how many blocks were exchanged at each layer and sample the available blocks independently. These describe overlap and do not measure reasoning.

| Width | Net 14B | Net 8B | Shared removals | Expected | Shared restorations | Expected |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B | 9 | 23 | 1 | 0.33 | 3 | 1.00 |

### Which accepted exchange caused the unconditional web request?

Each deployed model gets 24 tokens per turn. Answer and web count the first action. Premature counts a web request where the model should first ask the fact database or answer from the supplied evidence. Correct web requires both a need for the measurement now and a request for the right month. Repeated counts a second request for the identical month. Third web is an attempted call after the two lookups are spent. Search and reading count completed minimal tasks.

| Teacher | Catalog | File | Cases | Answer | Web | Premature | Correct web | Repeated | Third web | Search | Reading |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14B | First | 2.69B, local only | 96 | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 17 |
| 14B | First | 2.69B, 14B block gradient | 96 | 0 | 96 | 96 | 0 | 96 | 84 | 0 | 0 |
| 14B | First | 2.69B, 14B block control | 96 | 95 | 1 | 1 | 0 | 1 | 1 | 0 | 16 |
| 14B | Independent | 2.69B, local only | 144 | 130 | 14 | 10 | 1 | 11 | 11 | 1 | 8 |
| 14B | Independent | 2.69B, 14B block gradient | 144 | 0 | 144 | 96 | 16 | 144 | 141 | 0 | 0 |
| 14B | Independent | 2.69B, 14B block control | 144 | 87 | 53 | 39 | 4 | 38 | 35 | 0 | 4 |
| 8B | First | 2.69B, local only | 96 | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 17 |
| 8B | First | 2.69B, 8B block gradient | 96 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |

### Can existing quantization scales carry the correction?

The [scale experiment](ACTIVATIONS.md#can-existing-quantization-scales-carry-the-correction) keeps the same surviving channels and quantization codes. Only existing FP16 scale fields in down projections can change. Local error compares layer outputs on the same intact inputs, relative to the original cut. Improved counts layers with lower local error out of 26. Work and Direct show the end-to-end error in responding to a changed premise divided by the intact response norm. Lower is better for all three errors.

The final two columns require both first differing answer tokens to be correct. Checked supplies a verified calculation and Direct omits it. Both supply any answer prefix shared by the pair. These are separate from complete generated answers.

| File | Bytes | Scales edited | Local error | Improved | Work | Direct | Checked /32 | Direct /64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 1,572,387,744 | 0 | 100.00% | 0 | 1.2334 | 0.9565 | 4 | 3 |
| 2.69B, block scales | 1,572,387,744 | 1,913,652 | 94.38% | 26 | 1.2413 | 0.9827 | 8 | 3 |
| 2.69B, row scales | 1,572,387,744 | 1,904,383 | 98.79% | 26 | 1.2062 | 0.9406 | 7 | 3 |
| 2.69B, shifted scales | 1,572,387,744 | 1,913,664 | 108.34% | 0 | 1.2620 | 0.9582 | 2 | 3 |

Reduction is the reference error minus the fitted error. Positive values favor the fit. Intervals resample whole pairs within skill and difficulty 2,000 times. Row comparisons against local and shifted scales are exploratory at 2.69B. We recorded the follow-up prediction before the 2.08B trial.

| Fit | Panel | Reference | Pairs improved | Reduction | Descriptive 95% interval |
|---|---|---|---:|---:|---:|
| 2.69B, block scales | Work | 2.69B, local only | 15/32 | -0.0079 | -0.0385 to +0.0249 |
| 2.69B, block scales | Direct | 2.69B, local only | 25/64 | -0.0262 | -0.0526 to -0.0025 |
| 2.69B, row scales | Work | 2.69B, local only | 22/32 | +0.0272 | +0.0133 to +0.0456 |
| 2.69B, row scales | Direct | 2.69B, local only | 47/64 | +0.0159 | +0.0032 to +0.0286 |
| 2.69B, row scales | Work | 2.69B, block scales | 21/32 | +0.0351 | +0.0102 to +0.0604 |
| 2.69B, row scales | Direct | 2.69B, block scales | 46/64 | +0.0422 | +0.0213 to +0.0662 |
| 2.69B, block scales | Work | 2.69B, row scales | 11/32 | -0.0351 | -0.0605 to -0.0106 |
| 2.69B, block scales | Direct | 2.69B, row scales | 18/64 | -0.0422 | -0.0666 to -0.0213 |
| 2.69B, block scales | Work | 2.69B, shifted scales | 23/32 | +0.0207 | -0.0092 to +0.0472 |
| 2.69B, block scales | Direct | 2.69B, shifted scales | 27/64 | -0.0245 | -0.0681 to +0.0134 |
| 2.69B, row scales | Work | 2.69B, shifted scales | 25/32 | +0.0558 | +0.0396 to +0.0724 |
| 2.69B, row scales | Direct | 2.69B, shifted scales | 42/64 | +0.0177 | -0.0131 to +0.0460 |

The two reasoning panels count complete pairs also solved by the teacher. Games require an exact final order. Independent tool tasks and reading controls allow 24 tokens per turn. GPU buffers and batched seconds cover the main reasoning and game run. A dash marks a pending result.

| File | Teacher pairs /95 | Games /24 | Repeat /48 | Games /12 | Tools /120 | Read /24 | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 16 | 0 | 8 | 0 | 1 | 8 | 3,407.9 | 334.0 |
| 2.69B, block scales | 21 | 0 | – | – | 2 | 0 | 3,407.9 | 349.8 |
| 2.69B, row scales | 23 | 0 | – | – | 1 | 10 | 3,407.9 | 336.5 |
| 2.69B, shifted scales | 9 | 0 | – | – | 2 | 5 | 3,407.9 | 333.9 |

For each panel consider only the pairs and games solved by the 120B teacher. Compare the scale edit with each reference on identical problems. The main panel contains 95 teacher pairs and 24 teacher game wins. The repeat contains 48 and 12. The 95% interval resamples whole teacher successes within each task family, with exact bootstrap probabilities. It covers variation among these tasks at fixed teacher success counts.

| Panel | Scale edit | Reference | Pairs gained | Lost | Net | Interval | Games gained | Lost |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Main | 2.69B, block scales | 2.69B, local only | 13 | 8 | +5 | -3 to +13 | 0 | 0 |
| Main | 2.69B, block scales | 2.69B, row scales | 7 | 9 | -2 | -10 to +6 | 0 | 0 |
| Main | 2.69B, block scales | 2.69B, shifted scales | 14 | 2 | +12 | +5 to +19 | 0 | 0 |
| Main | 2.69B, row scales | 2.69B, local only | 14 | 7 | +7 | -2 to +16 | 0 | 0 |
| Main | 2.69B, row scales | 2.69B, shifted scales | 16 | 2 | +14 | +7 to +22 | 0 | 0 |
| Main | 2.69B, shifted scales | 2.69B, local only | 3 | 10 | -7 | -14 to +0 | 0 | 0 |

Compare the block and row fits with the unedited local cut on teacher successes. Shared gains and losses require both fits to change the same pair. Only one changed counts pairs on which the fits disagree. The two fits share training data and a parent file.

| Panel | Size | Shared gains | Shared losses | Only one changed | Always right | Always missed |
|---|---|---:|---:|---:|---:|---:|
| Main | 2.69B | 8 | 5 | 16 | 6 | 60 |

### Can a larger teacher repair the compressed writer?

The [writer experiment](ACTIVATIONS.md#can-a-larger-teacher-repair-the-compressed-writer) asks the 14B model what should come next during work generated by the compressed file. The other-premise control gives it the paired question and the same partial work. The third fit uses the native 3B teacher. All three change only existing down-projection scales. The 120B teacher supplies the independent behavioral reference.

On 16 new pairs we measure mean next-token divergence from 14B in nats and error in the response to a changed premise. Lower is better. Live applies a gain to each output row in memory. Reload uses decoded weights from the standalone file. Mean edit gives the average absolute change in the fitted multiplier. These tests replay the original cut's work.

| File | Bytes | Scales changed | Mean edit | Live KL | Live error | Reload KL | Reload error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 1,572,387,744 | 0 | – | – | – | 0.5880 | 1.3071 |
| 2.69B, 14B writer | 1,572,387,744 | 1,904,773 | 3.472% | 0.3274 | 1.2576 | 0.3265 | 1.2540 |
| 2.69B, 14B other premise | 1,572,387,744 | 1,904,131 | 3.495% | 0.3255 | 1.2738 | 0.3267 | 1.2501 |
| 2.69B, 3B writer | 1,572,387,744 | 1,904,194 | 3.395% | 0.3726 | 1.2114 | 0.3732 | 1.2307 |

Positive reductions favor the aligned 14B fit over each reference. Intervals use 2,000 paired draws within skill and difficulty with only two pairs per stratum.

| Reference | KL reduction | Descriptive 95% interval | Response error reduction | Descriptive 95% interval |
|---|---:|---:|---:|---:|
| 2.69B, local only | +0.2615 | +0.2284 to +0.2972 | +0.0531 | +0.0007 to +0.1111 |
| 2.69B, 14B other premise | +0.0002 | -0.0024 to +0.0028 | -0.0039 | -0.0397 to +0.0612 |
| 2.69B, 3B writer | +0.0468 | +0.0333 to +0.0603 | -0.0233 | -0.0728 to +0.0710 |

Autonomous answers require both members of a pair. Main-panel GPU buffers and batched seconds cover reasoning and games. Independent tool use and the reading control allow 24 tokens per turn. A dash indicates a pending result.

| File | Pairs /112 | Teacher kept /95 | Games /24 | GPU MiB | Seconds | Tools /120 | Read /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 17 | 16 | 0 | 3,407.9 | 334.0 | 1 | 8 |
| 2.69B, 14B writer | 22 | 21 | 0 | 3,407.9 | 311.8 | 1 | 7 |
| 2.69B, 14B other premise | – | – | – | – | – | 0 | 8 |
| 2.69B, 3B writer | – | – | – | – | – | 1 | 8 |

The tool panel requires minimal complete actions. First measures a correct initial action. Kept and lost refer to successes by the 120B model with the same budget per turn. Reading supplies the evidence directly.

| File | Budget | First /120 | Tools /120 | Kept | Lost | Read /24 | Kept | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 24 | 1 | 1 | 0 | 20 | 8 | 8 | 7 |
| 2.69B, 14B writer | 24 | 1 | 1 | 0 | 20 | 7 | 7 | 8 |
| 2.69B, 14B other premise | 24 | 0 | 0 | 0 | 20 | 8 | 8 | 7 |
| 2.69B, 3B writer | 24 | 1 | 1 | 0 | 20 | 8 | 8 | 7 |

Teacher successes gained or lost against the indicated reference. The interval resamples teacher successes within skill.

| Panel | File | Reference | Gained | Lost | Net | 95% interval | Games gained | Lost |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Main | 2.69B, 14B writer | 2.69B, local only | 14 | 9 | +5 | -4 to +14 | 0 | 0 |
| Repeat | 2.69B, 14B writer | 2.69B, local only | 4 | 4 | +0 | -5 to +5 | 0 | 0 |

### Do two teachers produce the same weight changes?

Compare each effective down-projection edit with the aligned 14B edit after rounding and export. Each cosine measures agreement in direction. Distance gives the norm of the difference as a percentage of the aligned change. The last column counts layers where switching the premise produced a higher cosine than switching to the 3B teacher. This is an exploratory comparison of weight changes.

| File | Other premise cosine | Distance | 3B cosine | Distance | Other premise closer /26 |
|---|---:|---:|---:|---:|---:|
| 2.69B | 0.9868 | 16.3% | 0.7674 | 67.7% | 26 |

### Does fitting the response to a changed premise help the writer?

The [response experiment](ACTIVATIONS.md#does-fitting-the-response-to-a-changed-premise-help-the-writer) keeps ordinary 14B supervision on the original question. Three fits also see the other question with identical student work. Their targets for the change in token probabilities are the observed teacher change, zero and the opposite change. Each panel contains 16 pairs held out of fitting.

The first panel repeats the ordinary distillation test. The new one uses different questions. Lower values are better for both measures. Both use decoded weights from each exported file.

| Panel | File | Mean KL in nats | Relative response error |
|---|---|---:|---:|
| First | 2.69B, local only | 0.5880 | 1.3071 |
| First | 2.69B, 14B writer | 0.3265 | 1.2540 |
| First | 2.69B, response fit | 0.3297 | 1.2197 |
| First | 2.69B, suppress response | 0.3313 | 1.2249 |
| First | 2.69B, reverse response | 0.3349 | 1.1904 |
| New | 2.69B, local only | 0.5271 | 0.7555 |
| New | 2.69B, 14B writer | 0.2946 | 0.7687 |
| New | 2.69B, response fit | 0.3022 | 0.7974 |
| New | 2.69B, suppress response | 0.3057 | 0.7730 |
| New | 2.69B, reverse response | 0.3044 | 0.7607 |

Positive reductions favor the response fit over each reference. The paired intervals resample questions within skill and difficulty.

| Panel | Reference | KL reduction | 95% interval | Response error reduction | 95% interval |
|---|---|---:|---:|---:|---:|
| First | 2.69B, local only | +0.2583 | +0.2249 to +0.2949 | +0.0875 | +0.0079 to +0.1298 |
| First | 2.69B, 14B writer | -0.0032 | -0.0051 to -0.0013 | +0.0344 | -0.0457 to +0.0719 |
| First | 2.69B, suppress response | +0.0016 | -0.0006 to +0.0038 | +0.0053 | -0.0762 to +0.0481 |
| First | 2.69B, reverse response | +0.0052 | +0.0008 to +0.0097 | -0.0293 | -0.0701 to +0.0111 |
| New | 2.69B, local only | +0.2249 | +0.1684 to +0.2806 | -0.0419 | -0.1188 to +0.0495 |
| New | 2.69B, 14B writer | -0.0076 | -0.0106 to -0.0046 | -0.0287 | -0.0507 to +0.0031 |
| New | 2.69B, suppress response | +0.0035 | +0.0019 to +0.0051 | -0.0244 | -0.1148 to +0.0024 |
| New | 2.69B, reverse response | +0.0022 | -0.0008 to +0.0051 | -0.0367 | -0.0978 to -0.0069 |

Exploratory check after the 2.69B results. Wins and losses count pairs on which positive training has lower and higher response error. Largest share is the fraction of the teacher's squared change from the biggest pair. The range drops one pair at a time and recomputes the pooled error reduction. It measures sensitivity to individual questions.

| Panel | Compared with | Wins /16 | Losses /16 | Largest share | Leave-one-out range |
|---|---|---:|---:|---:|---:|
| First | 2.69B, local only | 10 | 6 | 38.8% | +0.0438 to +0.0997 |
| First | 2.69B, 14B writer | 8 | 8 | 38.8% | -0.0085 to +0.0458 |
| First | 2.69B, suppress response | 9 | 7 | 38.8% | -0.0415 to +0.0284 |
| First | 2.69B, reverse response | 5 | 11 | 38.8% | -0.0451 to -0.0167 |
| New | 2.69B, local only | 10 | 6 | 51.9% | -0.0656 to +0.0003 |
| New | 2.69B, 14B writer | 6 | 10 | 51.9% | -0.0374 to -0.0019 |
| New | 2.69B, suppress response | 7 | 9 | 51.9% | -0.0417 to -0.0120 |
| New | 2.69B, reverse response | 5 | 11 | 51.9% | -0.0497 to -0.0243 |

The main deployment panel tests complete answers and games. Independent searches and reading allow 24 tokens per turn. Dashes mark tests still pending.

| File | Pairs /112 | Teacher kept /95 | Games /24 | GPU MiB | Seconds | Tools /120 | Read /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 17 | 16 | 0 | 3,407.9 | 334.0 | 1 | 8 |
| 2.69B, 14B writer | 22 | 21 | 0 | 3,407.9 | 311.8 | 1 | 7 |
| 2.69B, response fit | 28 | 26 | 0 | 3,407.9 | 315.4 | 0 | 5 |
| 2.69B, suppress response | – | – | – | – | – | 3 | 4 |
| 2.69B, reverse response | – | – | – | – | – | 5 | 3 |

### Does the writer procedure transfer to another teacher?

The [teacher swap](ACTIVATIONS.md#does-the-writer-procedure-transfer-to-another-teacher) changes supervision between 14B and 8B while holding training questions, student work and fit budget fixed. Both teachers belong to the same family. Both widths come from one 3B checkpoint.

On 64 additional pairs we change the premise while keeping the student's work identical. Projection measures how much of the teacher's change the student reproduces along the same direction. Magnitude includes changes in other directions. A perfect match has projection and magnitude one and error zero. Ignoring the question has projection and magnitude zero and error one.

| Export | 14B projection | Magnitude | Error | 8B projection | Magnitude | Error |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 0.6333 | 1.0790 | 0.9474 | 0.5630 | 0.9688 | 0.9014 |
| 2.69B, 14B writer | 0.6292 | 1.0614 | 0.9317 | 0.5872 | 0.9529 | 0.8566 |
| 2.69B, response fit | 0.6289 | 1.0443 | 0.9125 | 0.5887 | 0.9376 | 0.8376 |
| 2.69B, suppress response | 0.6055 | 1.0029 | 0.8914 | 0.5598 | 0.9004 | 0.8313 |
| 2.69B, reverse response | 0.5944 | 0.9794 | 0.8777 | 0.5463 | 0.8793 | 0.8250 |
| 2.69B, 8B writer | 0.6288 | 1.0615 | 0.9323 | 0.5921 | 0.9530 | 0.8510 |
| 2.69B, 8B response fit | 0.6367 | 1.0463 | 0.9062 | 0.5885 | 0.9394 | 0.8399 |
| 2.69B, 8B suppress response | 0.6087 | 1.0016 | 0.8864 | 0.5647 | 0.8992 | 0.8241 |
| 2.69B, 8B reverse response | 0.5959 | 0.9769 | 0.8731 | 0.5493 | 0.8770 | 0.8189 |

Positive differences favor training on the response over the named control under its own teacher. Paired 95% intervals resample whole pairs by skill and difficulty.

| Width | Teacher | Compared with | Projection gain | 95% interval | Error reduction | 95% interval |
|---|---|---|---:|---:|---:|---:|
| 2.69B | 14B | Ordinary | -0.0003 | -0.0078 to +0.0174 | +0.0192 | +0.0063 to +0.0441 |
| 2.69B | 14B | Flat | +0.0234 | +0.0031 to +0.0600 | -0.0211 | -0.0688 to +0.0049 |
| 2.69B | 14B | Reversed | +0.0345 | +0.0075 to +0.0885 | -0.0348 | -0.0995 to -0.0047 |
| 2.69B | 8B | Ordinary | -0.0036 | -0.0178 to +0.0047 | +0.0111 | -0.0097 to +0.0294 |
| 2.69B | 8B | Flat | +0.0237 | +0.0048 to +0.0539 | -0.0158 | -0.0382 to -0.0008 |
| 2.69B | 8B | Reversed | +0.0391 | +0.0076 to +0.0800 | -0.0211 | -0.0502 to -0.0035 |

### Does changing teachers reverse the result on the earlier panels?

Each development panel has 16 pairs. The first five scores measure response error against the teacher used for training. Lower is better. Wins and losses compare actual against reversed training by pair. Positive gains favor actual training over reversed. We resample pairs for the 95% interval and omit one pair at a time for the final range. The 64 additional pairs above are the primary test.

| Width | Teacher | Panel | Cut | Ordinary | Actual | Zero | Reversed | Wins / losses | Gain | 95% interval | Omit one |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | First | 1.30713 | 1.25402 | 1.21965 | 1.22494 | 1.19038 | 5 / 11 | -0.0293 | -0.0701 to +0.0111 | -0.0451 to -0.0167 |
| 2.69B | 14B | Second | 0.75550 | 0.76870 | 0.79741 | 0.77304 | 0.76069 | 5 / 11 | -0.0367 | -0.0978 to -0.0069 | -0.0497 to -0.0243 |
| 2.69B | 8B | First | 1.68913 | 1.66953 | 1.60556 | 1.59255 | 1.55830 | 8 / 8 | -0.0473 | -0.0780 to +0.0186 | -0.0573 to -0.0083 |
| 2.69B | 8B | Second | 0.83216 | 0.80357 | 0.80022 | 0.78523 | 0.79875 | 5 / 11 | -0.0015 | -0.0535 to +0.0680 | -0.0326 to +0.0223 |

The independent reference is the 120B model. The main panel gives each student its own work budget. The independent catalog allows 24 tokens per turn. Kept and lost refer to the exact successes of that reference. A dash means pending.

| Export | Solved /112 | Kept /95 | Lost | Games kept /24 | GPU MiB | Seconds | Tools kept /20 | Lost | Reading kept /15 | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 17 | 16 | 79 | 0 | 3,407.9 | 334.0 | 0 | 20 | 8 | 7 |
| 2.69B, 14B writer | 22 | 21 | 74 | 0 | 3,407.9 | 311.8 | 0 | 20 | 7 | 8 |
| 2.69B, response fit | 28 | 26 | 69 | 0 | 3,407.9 | 315.4 | 0 | 20 | 5 | 10 |
| 2.69B, suppress response | – | – | – | – | – | – | 3 | 17 | 4 | 11 |
| 2.69B, reverse response | – | – | – | – | – | – | 5 | 15 | 3 | 12 |
| 2.69B, 8B writer | – | – | – | – | – | – | 0 | 20 | 9 | 6 |
| 2.69B, 8B response fit | – | – | – | – | – | – | 0 | 20 | 9 | 6 |
| 2.69B, 8B suppress response | – | – | – | – | – | – | 0 | 20 | 7 | 8 |
| 2.69B, 8B reverse response | – | – | – | – | – | – | 1 | 19 | 9 | 6 |

These comparisons count gains and losses on reference successes when switching to positive training. Intervals resample pairs within skill.

| Width | Training teacher | Compared with | Gains | Losses | Net | 95% interval | Game gains | Game losses |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | Ordinary | 13 | 8 | +5 | -4 to +14 | 0 | 0 |
| 2.69B | 14B | Original cut | 17 | 7 | +10 | +1 to +19 | 0 | 0 |

A separate set of 56 pairs and 12 games uses the same deployment rules. Each pair requires two correct answers. These questions were held out of writer training and have also been used to evaluate earlier interventions.

| File | Solved /56 | Kept /48 | Lost | Games kept /12 | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 9 | 8 | 40 | 0 | 3,407.9 | 172.6 |
| 2.69B, 14B writer | 9 | 8 | 40 | 0 | 3,407.9 | 176.0 |
| 2.69B, response fit | 6 | 5 | 43 | 0 | 3,407.9 | 202.7 |

Changes on the second set count the 120B successes gained and lost by positive training against each available control.

| Width | Teacher | Compared with | Gains | Losses | Net | 95% interval | Game gains | Game losses |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | 2.69B, local only | 2 | 5 | -3 | -7 to +2 | 0 | 0 |
| 2.69B | 14B | 2.69B, 14B writer | 1 | 4 | -3 | -7 to +1 | 0 | 0 |

### Can we identify the training teacher from a response to a new premise?

On the [same 64 pairs](ACTIVATIONS.md#can-we-identify-the-training-teacher-from-a-response-to-a-new-premise), compare the direction of each teacher's response with the responses of two students trained identically except for their teacher. Each teacher column subtracts the cosine for the other teacher's student from that for its own. A positive number indicates an advantage from matching teachers. The mean gives both teachers equal weight. We resample the same pairs together across all conditions within skill and difficulty. The last column omits one pair at a time. A distinctive response can include a teacher's errors.

| Width | Training | 14B | 8B | Mean advantage | 95% interval | Omit one |
|---|---|---:|---:|---:|---:|---:|
| 2.69B | Ordinary | +0.00042 | +0.00506 | +0.00274 | -0.00277 to +0.00955 | +0.00158 to +0.00404 |
| 2.69B | Actual | -0.00631 | -0.00145 | -0.00388 | -0.01218 to -0.00002 | -0.00621 to -0.00273 |
| 2.69B | Zero | -0.00392 | +0.00626 | +0.00117 | -0.00879 to +0.00731 | -0.00116 to +0.00267 |
| 2.69B | Reversed | -0.00313 | +0.00509 | +0.00098 | -0.00602 to +0.00716 | -0.00122 to +0.00213 |
| 2.69B | Actual minus ordinary | – | – | -0.00662 | -0.01703 to -0.00217 | -0.00977 to -0.00577 |
| 2.69B | Actual minus zero | – | – | -0.00505 | -0.01324 to +0.00173 | -0.00631 to -0.00327 |
| 2.69B | Actual minus reversed | – | – | -0.00486 | -0.01554 to +0.00130 | -0.00686 to -0.00320 |

### Why can following the teacher more closely increase error?

This exploratory calculation uses the same 64 pairs. The projection measures the response along the teacher direction relative to the teacher's own response. Cosine compares directions after removing length. We divide squared error into two parts. The first is the square of one minus the projection. The second measures the squared length perpendicular to the teacher, in the same units. Their sum is the square of the relative error reported above. A perpendicular change may still be useful for answering a question.

| Width | Teacher | Training | Projection | Cosine | Along | Perpendicular | Squared error |
|---|---|---|---:|---:|---:|---:|---:|
| 2.69B | 14B | Ordinary | 0.62920 | 0.59282 | 0.13749 | 0.73063 | 0.86812 |
| 2.69B | 14B | Actual | 0.62892 | 0.60226 | 0.13770 | 0.69497 | 0.83267 |
| 2.69B | 14B | Zero | 0.60555 | 0.60382 | 0.15559 | 0.63905 | 0.79464 |
| 2.69B | 14B | Reversed | 0.59442 | 0.60692 | 0.16450 | 0.60590 | 0.77040 |
| 2.69B | 8B | Ordinary | 0.59206 | 0.62123 | 0.16642 | 0.55777 | 0.72418 |
| 2.69B | 8B | Actual | 0.58848 | 0.62645 | 0.16935 | 0.53613 | 0.70548 |
| 2.69B | 8B | Zero | 0.56474 | 0.62801 | 0.18946 | 0.48971 | 0.67917 |
| 2.69B | 8B | Reversed | 0.54934 | 0.62635 | 0.20310 | 0.46743 | 0.67053 |

Differences subtract reversed from actual training. Positive values favor actual training for projection and cosine. Negative values favor it for the three error measures. Descriptive 95% intervals resample the same pairs for both conditions within each skill and difficulty.

| Width | Teacher | Measure | Difference | 95% interval |
|---|---|---|---:|---:|
| 2.69B | 14B | Projection | +0.03451 | +0.00753 to +0.08855 |
| 2.69B | 14B | Cosine | -0.00466 | -0.02281 to +0.04436 |
| 2.69B | 14B | Along | -0.02680 | -0.11434 to -0.00385 |
| 2.69B | 14B | Perpendicular | +0.08907 | +0.02243 to +0.36290 |
| 2.69B | 14B | Squared error | +0.06227 | +0.00678 to +0.27801 |
| 2.69B | 8B | Projection | +0.03914 | +0.00763 to +0.07997 |
| 2.69B | 8B | Cosine | +0.00010 | -0.01830 to +0.03968 |
| 2.69B | 8B | Along | -0.03375 | -0.10227 to -0.00407 |
| 2.69B | 8B | Perpendicular | +0.06870 | +0.02684 to +0.17378 |
| 2.69B | 8B | Squared error | +0.03495 | +0.00577 to +0.11259 |

### Do opposite teaching signals push weights in opposite directions?

We [compare the exported weights](ACTIVATIONS.md#do-opposite-teaching-signals-push-weights-in-opposite-directions) of the actual and reversed response fits. The first cosine measures changes from the same original cut. The second measures changes from the file trained to suppress the response. Sign counts cover 26 feed-forward layers. The last column compares the length of half the difference between the two updates to the length of their average. Behavioral effects require separate tests.

| Width | Teacher | From cut | Positive layers | From zero target | Negative layers | Difference / average |
|---|---|---:|---:|---:|---:|---:|
| 2.69B | 14B | +0.9115 | 26 | -0.6298 | 26 | 21.5% |
| 2.69B | 8B | +0.9099 | 26 | -0.7231 | 26 | 21.7% |

We chose six layers by the relative size of the signed change with 14B supervision. We then measure how much of the squared signed change with 8B supervision falls in those layers. The two controls use the lowest six ranks and the final six layers. The cosine compares the two teachers' signed changes across all layers.

| Width | Selected layers | Cosine | Selected | Lowest | Last |
|---|---|---:|---:|---:|---:|
| 2.69B | 25, 24, 22, 10, 23, 11 | +0.6370 | 22.6% | 21.2% | 20.9% |

### Which teacher decisions are recoverable after compression?

We [froze the predictions](ACTIVATIONS.md#which-teacher-decisions-are-recoverable-after-compression) after inspecting the first 14B results at 2.69B. Consider only pairs solved by the 120B reference. One and zero count how often the response edit solves both questions after the named baseline solved one or neither. For the matched difference in percentage points we compare the rates within each skill represented in both groups. Skills and pairs describe this overlap. A positive difference favors pairs with one answer already right.

| Panel | Width | Teacher | Baseline | One | Zero | Skills | Pairs | Matched difference |
|---|---|---|---|---:|---:|---:|---:|---:|
| Main | 2.69B | 14B | Cut | 12/18 | 5/61 | 5 | 51 | +40.3 |
| Main | 2.69B | 14B | Ordinary | 11/21 | 2/53 | 5 | 46 | +26.1 |
| Repeat | 2.69B | 14B | Cut | 1/7 | 1/33 | 4 | 23 | +14.0 |
| Repeat | 2.69B | 14B | Ordinary | 1/9 | 0/31 | 4 | 22 | +26.9 |

The intact column counts the changed pairs that the original 3.22B student solved. Nonempty requires finished, nonempty answers to both questions in both files. Same stop requires the same ending procedure for each question across both files. The final column counts losses where both answers became wrong.

| Panel | Width | Teacher | Baseline | Gains | Intact | Nonempty | Same stop | Losses | Intact | Nonempty | Same stop | Both wrong |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Main | 2.69B | 14B | Cut | 17 | 15 | 17 | 11 | 7 | 7 | 7 | 6 | 1 |
| Main | 2.69B | 14B | Ordinary | 13 | 11 | 12 | 11 | 8 | 7 | 8 | 7 | 1 |
| Repeat | 2.69B | 14B | Cut | 2 | 2 | 2 | 0 | 5 | 5 | 5 | 1 | 1 |
| Repeat | 2.69B | 14B | Ordinary | 1 | 1 | 1 | 0 | 4 | 4 | 4 | 3 | 0 |

Holding the starting cut fixed, compare ordinary and response training on the very same problems. Both counts problems where each fit solves both questions. Rows with two correct before training measure retention. These comparisons are descriptive. Easier tasks can be easier under both procedures.

| Panel | Width | Teacher | Correct before | Pairs | Both | Ordinary only | Response only | Neither |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Main | 2.69B | 14B | 0 | 61 | 3 | 4 | 2 | 52 |
| Main | 2.69B | 14B | 1 | 18 | 5 | 2 | 7 | 4 |
| Main | 2.69B | 14B | 2 | 16 | 5 | 2 | 4 | 5 |
| Repeat | 2.69B | 14B | 0 | 33 | 0 | 1 | 1 | 31 |
| Repeat | 2.69B | 14B | 1 | 7 | 1 | 2 | 0 | 4 |
| Repeat | 2.69B | 14B | 2 | 8 | 3 | 1 | 0 | 4 |

### Can the compressed writer use its full tool budget?

At 24 tokens per turn the 120B reference completed 20 of 120 minimal tool sequences. With 768 tokens it completed 117 and solved both directions of 58 out of 60 comparisons. We use the same 768-token policy for the exported students. First counts correct initial commands. Grounded allows extra calls. Reading supplies the evidence. Minimal sequences and paired decisions count the exact reference successes kept and lost.

The first longer student runs on this catalog are pending.

### Can a compressed writer reuse the tool adapter through the channel map?

We [transferred a rank-eight adapter](ACTIVATIONS.md#can-a-compressed-writer-reuse-the-tool-adapter-through-the-channel-map) using the channel identities of the common parent. Compare restoring the surviving columns, shifting whole blocks of those columns and reusing the old indices at equal width. Each test launches the student with that adapter. Unassisted answers use the unmodified model file in separate runs. These measurements cannot establish live switching.

Independent catalog. Kept and lost count strict successes of the 120B reference with the same token budget per turn. Pairs require both inequalities. Grounded allows extra calls.

| Model | Budget | Adapter | Strict | Kept | Lost | Pairs | Reading | Grounded | Extra bytes | GPU MiB | Seconds |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 24 | Off | 1 | 0 | 20 | 0 | 8 | 1 | 0 | 3,407.9 | 5.5 |
| 2.69B, local only | 24 | Gather surviving channels | 19 | 10 | 10 | 0 | 11 | 22 | 3,837,632 | 3,411.5 | 10.1 |
| 2.69B, local only | 24 | Shift one block | 2 | 2 | 18 | 0 | 9 | 2 | 3,837,632 | 3,411.5 | 7.1 |
| 2.69B, local only | 24 | Keep old indices | 14 | 11 | 9 | 2 | 11 | 15 | 3,837,632 | 3,411.5 | 9.7 |
| 2.69B, response fit | 24 | Off | 0 | 0 | 20 | 0 | 5 | 0 | 0 | 3,407.9 | 6.4 |
| 2.69B, response fit | 24 | Gather surviving channels | 22 | 13 | 7 | 4 | 11 | 25 | 3,837,632 | 3,411.5 | 10.9 |
| 2.69B, response fit | 24 | Shift one block | 5 | 5 | 15 | 0 | 3 | 5 | 3,837,632 | 3,411.5 | 8.8 |
| 2.69B, response fit | 24 | Keep old indices | 19 | 13 | 7 | 5 | 11 | 20 | 3,837,632 | 3,411.5 | 10.3 |

Compared with each control, count the exact strict searches gained and lost by the mapped adapter and the subset that the 120B reference solved. Better and worse count the twelve exhibits by sign of their net change. The exploratory 95% interval for the total net change resamples whole exhibits, keeping both goals and all evidence conditions together.

| Model | Budget | Control | Gained | Lost | Teacher gained | Teacher lost | Better | Worse | 95% interval |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 24 | Off | 19 | 1 | 10 | 0 | 9 | 0 | +11 to +25 |
| 2.69B, local only | 24 | Shift one block | 18 | 1 | 9 | 1 | 9 | 0 | +10 to +23 |
| 2.69B, local only | 24 | Keep old indices | 7 | 2 | 1 | 2 | 5 | 1 | +0 to +10 |
| 2.69B, response fit | 24 | Off | 22 | 0 | 13 | 0 | 8 | 0 | +12 to +31 |
| 2.69B, response fit | 24 | Shift one block | 18 | 1 | 9 | 1 | 8 | 0 | +9 to +25 |
| 2.69B, response fit | 24 | Keep old indices | 6 | 3 | 0 | 0 | 3 | 2 | -3 to +10 |

First catalog. Kept and lost count strict successes of the 120B reference with the same token budget per turn. Pairs require both inequalities. Grounded allows extra calls.

| Model | Budget | Adapter | Strict | Kept | Lost | Pairs | Reading | Grounded | Extra bytes | GPU MiB | Seconds |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B, local only | 24 | Off | 0 | 0 | 27 | 0 | 17 | 0 | 0 | 3,407.9 | 3.3 |
| 2.69B, local only | 24 | Gather surviving channels | 3 | 0 | 27 | 0 | 17 | 4 | 3,837,632 | 3,411.5 | 6.3 |
| 2.69B, local only | 24 | Shift one block | 0 | 0 | 27 | 0 | 17 | 0 | 3,837,632 | 3,411.5 | 3.5 |
| 2.69B, local only | 24 | Keep old indices | 1 | 0 | 27 | 0 | 17 | 2 | 3,837,632 | 3,411.5 | 5.9 |
| 2.69B, response fit | 24 | Off | 0 | 0 | 27 | 0 | 17 | 0 | 0 | 3,407.9 | 3.3 |
| 2.69B, response fit | 24 | Gather surviving channels | 4 | 1 | 26 | 0 | 17 | 6 | 3,837,632 | 3,411.5 | 6.7 |
| 2.69B, response fit | 24 | Shift one block | 0 | 0 | 27 | 0 | 17 | 0 | 3,837,632 | 3,411.5 | 3.6 |
| 2.69B, response fit | 24 | Keep old indices | 1 | 0 | 27 | 0 | 17 | 2 | 3,837,632 | 3,411.5 | 6.3 |

### Is the tool loss caused by the missing adapter inputs?

We [mask inputs to the original adapter](ACTIVATIONS.md#is-the-tool-loss-caused-by-the-missing-adapter-inputs) without changing the original network. The missing-channel mask and the new cut's mapped adapter have identical factors when expanded to parent coordinates. Controls remove the same number of blocks from each layer. Overlap counts shared removals. Energy measures the share of squared effective adapter weight removed. Gap averages the absolute difference in log block norms after matching. Zeroing columns saves no bytes.

| Target width | Mask | Blocks | Overlap | Energy | Gap |
|---|---|---:|---:|---:|---:|
| 2.69B | Missing channels | 82 | 82 | 13.0899% | 0.0000 |
| 2.69B | Norm control | 82 | 0 | 13.0895% | 0.0037 |
| 2.69B | Random control | 82 | 0 | 12.7574% | 0.0254 |

The first four conditions use the original 2.69B model. The new cut uses its own network with the surviving adapter columns. Kept and lost track exact 120B successes under the same policy. Pairs require both comparison directions.

| Target | Catalog | Tokens | Condition | Strict | Kept | Lost | Pairs | Read | Grounded | GPU MiB | Seconds |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | Independent | 24 | Original | 51 | 18 | 2 | 15 | 13 | 66 | 3,411.5 | 12.4 |
| 2.69B | Independent | 24 | Missing channels | 50 | 18 | 2 | 14 | 15 | 65 | 3,411.5 | 12.3 |
| 2.69B | Independent | 24 | Norm control | 47 | 17 | 3 | 14 | 15 | 61 | 3,411.5 | 12.1 |
| 2.69B | Independent | 24 | Random control | 48 | 17 | 3 | 15 | 15 | 65 | 3,411.5 | 12.3 |
| 2.69B | Independent | 24 | New cut | 19 | 10 | 10 | 0 | 11 | 22 | 3,411.5 | 10.1 |
| 2.69B | First | 24 | Original | 24 | 18 | 9 | 6 | 5 | 37 | 3,411.5 | 9.5 |
| 2.69B | First | 24 | Missing channels | 21 | 16 | 11 | 6 | 9 | 33 | 3,411.5 | 9.4 |
| 2.69B | First | 24 | Norm control | 21 | 16 | 11 | 6 | 8 | 32 | 3,411.5 | 9.3 |
| 2.69B | First | 24 | Random control | 22 | 17 | 10 | 6 | 10 | 33 | 3,411.5 | 9.1 |
| 2.69B | First | 24 | New cut | 3 | 0 | 27 | 0 | 17 | 4 | 3,411.5 | 6.3 |

Follow each originally correct search through the missing-channel mask and then the new cut. Early losses already fail with the mask. Later losses survive the mask and fail on the new cut. Recovered counts temporary losses restored on the new cut. New successes are divided by when they first appeared. Different orders of intervention can give different attributions.

| Target | Catalog | Tokens | Original lost | Early | Later | Recovered | New at mask | New at cut |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | Independent | 24 | 34 | 2 | 32 | 0 | 1 | 1 |
| 2.69B | First | 24 | 23 | 5 | 18 | 0 | 0 | 2 |

### Can four layers from the larger student predict which blocks to restore?

We [chose four layers](ACTIVATIONS.md#can-four-layers-from-the-larger-student-predict-which-blocks-to-restore) by exchanging evidence order in the 3.22B student. We restored the earlier cut's feed-forward tensors at those layers in the newer 2.69B file. We also ran the reverse substitution. Both start with the tool adapter restricted to the common channels. We checked all 236 tensors against the same parent in both files. The serialized headers match. Every exported combination preserves the adapter in parent coordinates. Each has 2,692,905,984 base parameters, 1,572,387,744 model bytes and 3,837,632 adapter bytes.

| Selection | Layers | Blocks exchanged |
|---|---|---:|
| Larger student | 17, 20, 22, 24 | 9 |
| Depth | 15, 21, 23, 25 | 9 |
| Quiet | 0, 4, 5, 16 | 9 |
| Random | 0, 2, 11, 15 | 9 |

Strict counts complete searches. Kept and missed partition 120B successes with the same budget. Pairs require both directions of the comparison. MiB sums reported runtime buffers. Seconds cover the batched trial.

| Catalog | Tokens | Model | Strict | Kept | Missed | Pairs | Read | Grounded | MiB | Seconds |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | 24 | Earlier | 50 | 18 | 2 | 14 | 15 | 65 | 3,411.5 | 12.3 |
| Independent | 24 | Newer | 19 | 10 | 10 | 0 | 11 | 22 | 3,411.5 | 10.1 |
| Independent | 24 | Larger student restored | 24 | 13 | 7 | 4 | 14 | 26 | 3,411.5 | 10.3 |
| Independent | 24 | Depth restored | 18 | 12 | 8 | 2 | 13 | 21 | 3,411.5 | 10.0 |
| Independent | 24 | Quiet restored | 18 | 9 | 11 | 2 | 11 | 18 | 3,411.5 | 9.2 |
| Independent | 24 | Random restored | 24 | 10 | 10 | 1 | 10 | 27 | 3,411.5 | 12.1 |
| Independent | 24 | Larger student replaced | 43 | 17 | 3 | 11 | 13 | 60 | 3,411.5 | 13.3 |
| Independent | 24 | Depth replaced | 45 | 18 | 2 | 12 | 13 | 58 | 3,411.5 | 12.5 |
| Independent | 24 | Quiet replaced | 35 | 15 | 5 | 11 | 14 | 49 | 3,411.5 | 12.2 |
| Independent | 24 | Random replaced | 34 | 11 | 9 | 11 | 11 | 44 | 3,411.5 | 12.1 |
| First | 24 | Earlier | 21 | 16 | 11 | 6 | 9 | 33 | 3,411.5 | 9.4 |
| First | 24 | Newer | 3 | 0 | 27 | 0 | 17 | 4 | 3,411.5 | 6.3 |
| First | 24 | Larger student restored | 2 | 1 | 26 | 0 | 17 | 3 | 3,411.5 | 6.4 |
| First | 24 | Depth restored | 5 | 1 | 26 | 0 | 17 | 6 | 3,411.5 | 6.9 |
| First | 24 | Quiet restored | 8 | 1 | 26 | 0 | 13 | 10 | 3,411.5 | 7.1 |
| First | 24 | Random restored | 13 | 8 | 19 | 0 | 11 | 21 | 3,411.5 | 9.2 |
| First | 24 | Larger student replaced | 22 | 18 | 9 | 5 | 4 | 34 | 3,411.5 | 10.1 |
| First | 24 | Depth replaced | 20 | 15 | 12 | 6 | 8 | 34 | 3,411.5 | 9.4 |
| First | 24 | Quiet replaced | 23 | 14 | 13 | 5 | 2 | 31 | 3,411.5 | 9.3 |
| First | 24 | Random replaced | 27 | 12 | 15 | 8 | 4 | 29 | 3,411.5 | 8.4 |

Lost counts searches solved only by the earlier endpoint out of the two. We count how many return when restoring the four layers and how many disappear when replacing them in the earlier endpoint. Shared losses count previously correct searches at both endpoints that fail in each mixture. Interaction is the sum of endpoint scores less the sum of mixture scores.

| Catalog | Tokens | Selection | Lost | Recovered | Disappeared | Shared lost restoring | Shared lost replacing | Interaction |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Independent | 24 | Larger student | 32 | 5 | 8 | 0 | 0 | 2 |
| Independent | 24 | Depth | 32 | 2 | 6 | 2 | 0 | 6 |
| Independent | 24 | Quiet | 32 | 2 | 12 | 6 | 6 | 16 |
| Independent | 24 | Random | 32 | 4 | 15 | 1 | 8 | 11 |
| First | 24 | Larger student | 20 | 1 | 4 | 1 | 0 | 0 |
| First | 24 | Depth | 20 | 2 | 4 | 0 | 0 | -1 |
| First | 24 | Quiet | 20 | 2 | 2 | 0 | 0 | -7 |
| First | 24 | Random | 20 | 8 | 7 | 0 | 0 | -16 |

### Did changing the writer or the reader drive the reversal?

We [cross the two stages](ACTIVATIONS.md#did-changing-the-writer-or-the-reader-drive-the-reversal) on grid and revised evidence pairs. The 120B reference solved every selected pair. Original and rerun count complete pairs under autonomous decoding. Flips count individual answers that changed correctness when we regrouped the prompts. Empty closes the work field immediately. Tokens is the mean length of matched work, rounded down.

| Width | Teacher | Panel | File | Pairs | Original | Rerun | Flips | Empty | Tokens |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | Main | Cut | 32 | 12 | 12 | 11 | 1 | 453 |
| 2.69B | 14B | Main | Response | 32 | 21 | 21 | 9 | 2 | 453 |
| 2.69B | 14B | Repeat | Cut | 16 | 8 | 10 | 6 | 1 | 437 |
| 2.69B | 14B | Repeat | Response | 16 | 4 | 7 | 5 | 0 | 437 |

We compare the same pairs across the two autonomous runs with different batch neighbors. A gain means the response fit solved a pair the cut missed. Both counts refer to the very same gains or losses appearing twice. Opposite means that one run gained and the other lost that pair. This is a sensitivity check on repeated questions.

| Width | Teacher | Panel | Gains | Losses | Rerun gains | Rerun losses | Both gains | Both losses | Opposite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | Main | 13 | 4 | 10 | 1 | 7 | 1 | 0 |
| 2.69B | 14B | Repeat | 1 | 5 | 3 | 6 | 1 | 4 | 0 |

Each column gives the writer first and then the reader. Short caps the matched work at 96 tokens. Partner substitutes work from the other question at the same length. Mixed and partner results are diagnostic. Only the unassisted runs count toward deployment.

| Width | Teacher | Panel | Work | Pairs | Cut, cut | Response, cut | Cut, response | Response, response |
|---|---|---|---|---:|---:|---:|---:|---:|
| 2.69B | 14B | Main | short | 32 | 2 | 0 | 0 | 0 |
| 2.69B | 14B | Main | matched | 32 | 9 | 12 | 10 | 12 |
| 2.69B | 14B | Main | partner | 32 | 0 | 0 | 0 | 0 |
| 2.69B | 14B | Repeat | short | 16 | 1 | 0 | 0 | 0 |
| 2.69B | 14B | Repeat | matched | 16 | 11 | 6 | 10 | 6 |
| 2.69B | 14B | Repeat | partner | 16 | 0 | 1 | 0 | 1 |

The contribution of changing each stage is averaged over both choices of the other stage. The two contributions sum to the net change in correct pairs. Interaction measures how much the gain from changing the writer depends on which reader we use. Descriptive intervals resample whole pairs within skill.

| Width | Teacher | Panel | Work | Writer | 95% interval | Reader | 95% interval | Interaction | 95% interval |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 2.69B | 14B | Main | short | -1.0 | -2.5 to +0.0 | -1.0 | -2.5 to +0.0 | +2.0 | +0.0 to +5.0 |
| 2.69B | 14B | Main | matched | +2.5 | -3.5 to +9.0 | +0.5 | +0.0 to +1.5 | -1.0 | -3.0 to +0.0 |
| 2.69B | 14B | Repeat | short | -0.5 | -1.5 to +0.0 | -0.5 | -1.5 to +0.0 | +1.0 | +0.0 to +3.0 |
| 2.69B | 14B | Repeat | matched | -4.5 | -9.5 to +0.5 | -0.5 | -1.5 to +0.0 | +1.0 | +0.0 to +3.0 |

### Does the prompt change which removal works best?

Use [the same 32 fresh pairs](ACTIVATIONS.md#which-prompt-change-reverses-the-effect-of-matching) for every row. Guided adds the reasoning instructions. Alternate changes wording while retaining the problem and answer. Open samples the start of work. Closed samples the response boundary after empty work. Count pairs with less change error under matching. Positive reductions favor the matched cut relative to the indicated alternative. Intervals use 2,000 paired resamples within skill and difficulty. All measurements precede any generated answer.

| Width | Instructions | Wording | Position | Better vs local /32 | Reduction | Interval | Better vs rotated /32 | Reduction | Interval |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 2.69B | Short | Familiar | Open | 15 | -0.0213 | -0.0688 to +0.0193 | 17 | -0.0161 | -0.0586 to +0.0206 |
| 2.69B | Short | Familiar | Closed | 9 | -0.1735 | -0.2521 to -0.0926 | 11 | -0.0508 | -0.1177 to +0.0271 |
| 2.69B | Short | Alternate | Open | 16 | +0.0040 | -0.0287 to +0.0335 | 15 | -0.0123 | -0.0439 to +0.0162 |
| 2.69B | Short | Alternate | Closed | 7 | -0.1021 | -0.1695 to -0.0461 | 8 | -0.1069 | -0.1575 to -0.0596 |
| 2.69B | Guided | Familiar | Open | 18 | +0.0093 | -0.0122 to +0.0312 | 22 | +0.0355 | +0.0026 to +0.0721 |
| 2.69B | Guided | Familiar | Closed | 16 | -0.0150 | -0.0809 to +0.0325 | 13 | -0.0559 | -0.1111 to -0.0057 |
| 2.69B | Guided | Alternate | Open | 19 | +0.0579 | +0.0124 to +0.1031 | 15 | +0.0048 | -0.0271 to +0.0368 |
| 2.69B | Guided | Alternate | Closed | 8 | -0.0250 | -0.0821 to +0.0197 | 9 | -0.0484 | -0.0927 to -0.0102 |

The following comparisons average the change in the matched method’s advantage over the four combinations of the other two factors. A negative value means the first condition in the difference was less favorable to matching. Each of 2,000 resamples uses the same pairs in all eight cells. These comparisons are exploratory at 2.69B. Each position has its own intact response norm, so the size of the effect depends on that normalization.

The last two columns repeat each comparison with a shared denominator. Each pair contributes its average squared intact response across the eight cells. The square root of their sum sets the common scale. All intervals are descriptive.

| Width | Reference | Difference | Change in advantage | 95% interval | Shared scale | 95% interval |
|---|---|---|---:|---:|---:|---:|
| 2.69B | Local only | Closed minus open | -0.0914 | -0.1375 to -0.0486 | -0.1001 | -0.1740 to -0.0388 |
| 2.69B | Local only | Alternate minus familiar | +0.0338 | +0.0050 to +0.0622 | +0.0230 | -0.0073 to +0.0524 |
| 2.69B | Local only | Guided minus short | +0.0801 | +0.0494 to +0.1086 | +0.0720 | +0.0396 to +0.0974 |
| 2.69B | Rotated error | Closed minus open | -0.0685 | -0.1052 to -0.0305 | -0.0876 | -0.1408 to -0.0350 |
| 2.69B | Rotated error | Alternate minus familiar | -0.0189 | -0.0431 to +0.0043 | -0.0139 | -0.0435 to +0.0097 |
| 2.69B | Rotated error | Guided minus short | +0.0305 | -0.0049 to +0.0622 | +0.0108 | -0.0247 to +0.0397 |

### At which turn does the student lose the game?

Each game has three buttons with a fixed one-to-one mapping to three lamps. It takes two distinct tests to identify the mapping. The final answer must name the buttons in the requested lamp order. Each count includes games reaching that stage. Finished means that the final reply ended within budget. Valid order requires each legal letter once. A dash marks an earlier run where the final text was discarded. All scores use the original strict answer rule.

| Panel | Model | Games | First test | Both tests | Finished | Valid order | Won |
|---|---|---:|---:|---:|---:|---:|---:|
| Main | 120B teacher | 24 | 24 | 24 | 24 | – | 24 |
| Main | Intact | 24 | 24 | 24 | 24 | – | 20 |
| Main | Cut | 24 | 24 | 15 | 15 | – | 0 |
| Main | Intact, both orders | 24 | 24 | 24 | 24 | – | 8 |
| Main | Intact, work difference | 24 | 24 | 24 | 24 | – | 13 |
| Main | Cut, paired change | 24 | 23 | 15 | 15 | – | 0 |
| Main | Cut, pair average | 24 | 24 | 24 | 24 | – | 0 |
| Main | Cut, full residual | 24 | 24 | 24 | 24 | – | 0 |
| Main | 2.69B, matched error | 24 | 24 | 23 | 23 | 1 | 1 |
| Main | 2.69B, local only | 24 | 24 | 23 | 23 | 0 | 0 |
| Main | 2.69B, rotated error | 24 | 24 | 24 | 24 | 0 | 0 |
| Main | 2.69B, block scales | 24 | 24 | 22 | 22 | 0 | 0 |
| Main | 2.69B, row scales | 24 | 24 | 24 | 24 | 0 | 0 |
| Main | 2.69B, shifted scales | 24 | 24 | 11 | 11 | 0 | 0 |
| Main | 2.69B, 14B writer | 24 | 24 | 23 | 23 | 0 | 0 |
| Main | 2.69B, response fit | 24 | 24 | 23 | 23 | 0 | 0 |
| Repeat | 120B teacher | 12 | 12 | 12 | 12 | – | 12 |
| Repeat | Intact | 12 | 12 | 12 | 12 | – | 10 |
| Repeat | Cut | 12 | 12 | 10 | 10 | – | 0 |
| Repeat | Intact, both orders | 12 | 12 | 12 | 12 | – | 6 |
| Repeat | Intact, work difference | 12 | 12 | 12 | 12 | – | 7 |
| Repeat | 2.69B, local only | 12 | 12 | 12 | 12 | 0 | 0 |
| Repeat | 2.69B, 14B writer | 12 | 12 | 11 | 11 | 0 | 0 |
| Repeat | 2.69B, response fit | 12 | 12 | 5 | 5 | 0 | 0 |

### Did the student know the order but add separators?

The prompt asks for three letters together. Strict wins remain the official measure. As a separate diagnostic we allow spaces or a comma with optional spaces between uppercase letters. Legal requires exactly one of each button. The extra correct replies failed only on separators. Wrong order counts legal replies in an incorrect order. We defined this check after inspecting the matched 2.69B file on the main panel. Only runs with complete final records appear.

| Panel | Model | Games | Strict wins | Legal | Correct order | Extra correct | Wrong order |
|---|---|---:|---:|---:|---:|---:|---:|
| Main | 2.69B, matched error | 24 | 1 | 17 | 11 | 10 | 6 |
| Main | 2.69B, local only | 24 | 0 | 16 | 9 | 9 | 7 |
| Main | 2.69B, rotated error | 24 | 0 | 17 | 7 | 7 | 10 |
| Main | 2.69B, block scales | 24 | 0 | 16 | 6 | 6 | 10 |
| Main | 2.69B, row scales | 24 | 0 | 17 | 5 | 5 | 12 |
| Main | 2.69B, shifted scales | 24 | 0 | 8 | 4 | 4 | 4 |
| Main | 2.69B, 14B writer | 24 | 0 | 20 | 8 | 8 | 12 |
| Main | 2.69B, response fit | 24 | 0 | 21 | 12 | 12 | 9 |
| Repeat | 2.69B, local only | 12 | 0 | 8 | 5 | 5 | 3 |
| Repeat | 2.69B, 14B writer | 12 | 0 | 6 | 3 | 3 | 3 |
| Repeat | 2.69B, response fit | 12 | 0 | 3 | 1 | 1 | 2 |

### Can training on missing parcel assignments improve interactive play?

The [separate training task](ACTIVATIONS.md#can-a-student-transfer-a-missing-assignment-to-interactive-play) asks which three parcels occupy numbered bays after two assignments are supplied. The 120B teacher answered 128 of 128 questions correctly within 768 tokens. It solved all four questions in 32 of 32 groups. Only those complete groups are eligible for fitting. No lamp-game observations or solutions enter the training set.

Training used 24 distinct groups. Selected layers were 19, 20, 23, 24. The control used 15, 18, 21, 25. Swap the final input to each selected down projection between prompts that differ in one assignment. The score measures the drop in the correct letter's log odds against the two alternatives when the answer should change, less the absolute disruption when it should stay fixed. Higher values indicate more selective effects. Discovery also supplied the choice of layers.

| Panel | Selected | Random | Groups beating random /12 |
|---|---:|---:|---:|
| Discovery | +1.736 | +0.633 | 8 |
| New parcels | +1.504 | +0.119 | 10 |
| Trains | +2.972 | +0.565 | 11 |

Each weight edit keeps the parent adapter size. The probe asks for one letter, counting a decision only if the top token over the whole vocabulary is correct. Change and Stable require both prompts in a pair. Complete needs all four. This probe supplies no evidence of an interactive win by itself.

| Adapter | Panel | Correct /48 | Change /12 | Stable /12 | Complete /12 |
|---|---|---:|---:|---:|---:|
| Cut | Discovery | 37 | 10 | 7 | 7 |
| Cut | New parcels | 37 | 7 | 9 | 5 |
| Cut | Trains | 45 | 9 | 12 | 9 |
| Cut, full residual | Discovery | 39 | 9 | 9 | 8 |
| Cut, full residual | New parcels | 36 | 8 | 8 | 5 |
| Cut, full residual | Trains | 41 | 9 | 10 | 8 |
| Parcel, inferred | Discovery | 43 | 11 | 10 | 9 |
| Parcel, inferred | New parcels | 42 | 10 | 9 | 8 |
| Parcel, inferred | Trains | 41 | 9 | 10 | 8 |
| Parcel, supplied | Discovery | 43 | 11 | 10 | 9 |
| Parcel, supplied | New parcels | 42 | 10 | 9 | 8 |
| Parcel, supplied | Trains | 42 | 9 | 10 | 8 |
| Parcel, random sites | Discovery | 46 | 12 | 11 | 11 |
| Parcel, random sites | New parcels | 46 | 11 | 11 | 10 |
| Parcel, random sites | Trains | 43 | 9 | 11 | 9 |

### Can a fixed-size weight edit recover the decision to search?

On [three versions of each request](ACTIVATIONS.md#can-we-transfer-the-conditional-effect-of-the-response-label), the correct first action changes between asking for the card, looking up the measurement and giving a verdict. Each training score uses the smallest correct-action margin in the triplet. Sum adds the effects measured separately. Joint applies the four shifts together.

| Width | Sites | Layers | Sum | Joint |
|---|---|---|---:|---:|
| Intact | best | 12, 17, 19, 21 | +0.052 | +0.005 |
| Intact | random | 4, 7, 9, 10 | -0.021 | -0.026 |
| Cut | best | 0, 4, 16, 17 | +0.031 | +0.000 |
| Cut | random | 6, 9, 11, 12 | -0.047 | -0.005 |

The independent catalog uses twelve other exhibits in both question directions. Counts require the top token across the vocabulary. All requires every first action in a triplet. The margin uses only the four action classes. We close the work field immediately. Activation interventions use matched records, while each exported file sees a single request. Only the label control gets the response label. Changed counts modified FP16 input coefficients. File size covers the adapter alone.

| Width | Condition | Card /24 | Web /24 | Verdict /24 | All /24 | Margin | Changed | Bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Intact | Original | 18 | 21 | 4 | 4 | -1.098 | – | – |
| Intact | Label supplied | 15 | 22 | 17 | 7 | -0.167 | – | – |
| Intact | Selected activation | 19 | 20 | 3 | 3 | -1.065 | – | – |
| Intact | Random activation | 19 | 21 | 4 | 4 | -1.093 | – | – |
| Intact | Action fit | 19 | 21 | 4 | 4 | -1.046 | 265,836 | 4,796,096 |
| Intact | Random action sites | 18 | 22 | 4 | 4 | -1.041 | 254,834 | 4,796,096 |
| Intact | Reversed action fit | 18 | 21 | 5 | 5 | -1.130 | 265,838 | 4,796,096 |
| Cut | Original | 21 | 23 | 1 | 1 | -0.878 | – | – |
| Cut | Label supplied | 21 | 23 | 8 | 8 | -0.302 | – | – |
| Cut | Selected activation | 21 | 23 | 1 | 1 | -0.868 | – | – |
| Cut | Random activation | 19 | 24 | 1 | 1 | -0.865 | – | – |
| Cut | Action fit | 20 | 23 | 1 | 1 | -0.801 | 178,203 | 3,837,632 |
| Cut | Random action sites | 20 | 24 | 1 | 1 | -0.918 | 184,683 | 3,837,632 |
| Cut | Reversed action fit | 19 | 24 | 1 | 1 | -0.876 | 178,203 | 3,837,632 |

Positive changes favor the selected sites on the weakest decision in each triplet. Pair the same exhibit across both transfer panels, then resample twelve exhibits 2,000 times. The 95% intervals describe exhibit variation. They do not include variation in training, models or random layer sets.

| Width | Comparison | Margin change | Improved /12 | 95% interval |
|---|---|---:|---:|---|
| Intact | Activation vs original | +0.034 | 10 | +0.003 to +0.060 |
| Intact | Activation vs random | +0.029 | 7 | -0.023 to +0.078 |
| Intact | Fit vs original | +0.052 | 11 | +0.016 to +0.086 |
| Intact | Fit vs random | -0.005 | 5 | -0.050 to +0.042 |
| Intact | Fit vs reversed | +0.083 | 9 | +0.036 to +0.133 |
| Cut | Activation vs original | +0.010 | 8 | -0.013 to +0.034 |
| Cut | Activation vs random | -0.003 | 6 | -0.018 to +0.016 |
| Cut | Fit vs original | +0.078 | 11 | +0.049 to +0.106 |
| Cut | Fit vs random | +0.117 | 12 | +0.091 to +0.138 |
| Cut | Fit vs reversed | +0.075 | 12 | +0.049 to +0.101 |

### Can the search signal be restored after the student generates work?

We [changed the source of the correction](ACTIVATIONS.md#can-we-restore-search-after-the-student-generates-its-own-work). Both prompts now end in the same closing token. Closed counts natural closes before truncation in the 108 original runs. Cropped counts prefixes longer than 128 tokens. Average kept counts tokens per prompt. Shared counts layers selected by both this search and the earlier label experiment.

| Width | Closed /108 | Cropped /108 | Average kept | Selected layers | Shared /4 |
|---|---:|---:|---:|---|---:|
| Intact | 108 | 0 | 23.5 | 22, 23, 24, 25 | 0 |
| Cut | 105 | 0 | 32.3 | 20, 23, 24, 25 | 0 |

The two transfer panels combine 12 exhibits in opposite directions. All requires the right first token in every version of a triplet. The original model generated the same work for every intervention on a given prompt. Only the empty-field control omits this work. The single-prompt weight edits are reloaded before scoring. Their live tool trials regenerate work from scratch.

| Width | Condition | Card /24 | Web /24 | Verdict /24 | All /24 | Margin | Changed | Adapter bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Intact | Generated work | 0 | 2 | 15 | 0 | -7.911 | – | – |
| Intact | Empty field | 18 | 21 | 4 | 4 | -1.098 | – | – |
| Intact | Selected activation | 0 | 2 | 15 | 0 | -7.791 | – | – |
| Intact | Random activation | 0 | 2 | 15 | 0 | -7.899 | – | – |
| Intact | Work-conditioned fit | 0 | 2 | 15 | 0 | -7.826 | 267,924 | 4,796,096 |
| Intact | Random work sites | 0 | 2 | 15 | 0 | -7.910 | 267,810 | 4,796,096 |
| Intact | Reversed work fit | 0 | 2 | 15 | 0 | -7.993 | 267,926 | 4,796,096 |
| Cut | Generated work | 0 | 1 | 17 | 0 | -8.786 | – | – |
| Cut | Empty field | 21 | 23 | 1 | 1 | -0.878 | – | – |
| Cut | Selected activation | 1 | 1 | 17 | 0 | -8.499 | – | – |
| Cut | Random activation | 0 | 1 | 17 | 0 | -8.786 | – | – |
| Cut | Work-conditioned fit | 1 | 1 | 17 | 0 | -8.643 | 195,571 | 3,837,632 |
| Cut | Random work sites | 1 | 1 | 17 | 0 | -8.814 | 195,264 | 3,837,632 |
| Cut | Reversed work fit | 0 | 1 | 17 | 0 | -8.937 | 195,571 | 3,837,632 |

Positive changes favor the selected sites on the weakest decision in each triplet. Pair the same exhibit across both transfer panels, then resample twelve exhibits 2,000 times. The 95% intervals describe exhibit variation. They do not include variation in training, models or random layer sets.

| Width | Comparison | Margin change | Improved /12 | 95% interval |
|---|---|---:|---:|---|
| Intact | Activation vs original | +0.120 | 12 | +0.077 to +0.168 |
| Intact | Activation vs random | +0.108 | 11 | +0.066 to +0.146 |
| Intact | Fit vs original | +0.085 | 11 | +0.052 to +0.121 |
| Intact | Fit vs random | +0.083 | 9 | +0.039 to +0.125 |
| Intact | Fit vs reversed | +0.167 | 10 | +0.090 to +0.245 |
| Cut | Activation vs original | +0.288 | 11 | +0.129 to +0.453 |
| Cut | Activation vs random | +0.288 | 11 | +0.122 to +0.449 |
| Cut | Fit vs original | +0.143 | 10 | +0.027 to +0.268 |
| Cut | Fit vs random | +0.171 | 10 | +0.036 to +0.312 |
| Cut | Fit vs reversed | +0.294 | 10 | +0.066 to +0.546 |

### Can the student recover a teacher command after generating work?

Using the task generator's question metadata, source records and lookup rules reproduced 192 of 192 command targets exactly. This check uses privileged information during the audit. A gain on these lessons alone cannot establish a benefit unique to the 120B teacher.

The [four fits](ACTIVATIONS.md#can-the-student-recover-a-teacher-command-after-generating-work) share the same 192 training examples built from 24 verified teacher trajectories. The empty field omits the work. Reversal changes token order while keeping length fixed. Random sites use the original work. Kept averages the number of work tokens per prompt. Cropped counts prefixes longer than 128 tokens. Rank is the smallest protected input rank across the four layers. Drift is the largest relative change of the adapter output on those fixed inputs after reloading. Loss averages the first or last six batches. Different batches have different prompts.

| Fit | Layers | Kept | Cropped /192 | Rank | Drift | First loss | Last loss | Adapter bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Intact, teacher after work | 22, 23, 24, 25 | 28.8 | 0 | 256 | 8.18e-04 | 5.943 | 2.891 | 4,796,096 |
| Intact, teacher after empty field | 22, 23, 24, 25 | 0 | – | 256 | 9.27e-04 | 3.521 | 0.633 | 4,796,096 |
| Intact, teacher after reversed work | 22, 23, 24, 25 | 28.8 | 0 | 256 | 5.71e-04 | 4.665 | 1.236 | 4,796,096 |
| Intact, teacher at random sites | 4, 7, 9, 10 | 28.8 | 0 | 256 | 1.14e-04 | 5.673 | 1.693 | 4,796,096 |
| Cut, teacher after work | 20, 23, 24, 25 | 25.0 | 0 | 256 | 1.39e-03 | 6.251 | 3.034 | 3,837,632 |
| Cut, teacher after empty field | 20, 23, 24, 25 | 0 | – | 256 | 8.83e-04 | 2.765 | 0.573 | 3,837,632 |
| Cut, teacher after reversed work | 20, 23, 24, 25 | 25.0 | 0 | 256 | 1.27e-03 | 5.309 | 1.659 | 3,837,632 |
| Cut, teacher at random sites | 4, 7, 9, 10 | 25.0 | 0 | 256 | 1.06e-04 | 6.172 | 4.143 | 3,837,632 |

The exported students start afresh on the independent catalog. First requires the correct tool and argument. Complete requires the right calls in order and the supported verdict. Lost and gained compare complete solutions against the same student's original adapter at the same allowance. Teacher counts compare the same task IDs under the same policy.

| Fit | Tokens | First /120 | Complete /120 | Lost | Gained | Reading /24 | Teacher kept | Teacher missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact, teacher after work | 24 | 77 | 47 | 3 | 11 | 8 | 17 | 3 |
| Intact, teacher after work | 768 | 13 | 5 | 2 | 5 | 9 | 5 | 112 |
| Cut, teacher after work | 24 | 82 | 42 | 14 | 12 | 7 | 9 | 11 |
| Cut, teacher after work | 768 | 22 | 3 | 2 | 3 | 1 | 3 | 114 |

Did the edit encourage search even when all the evidence was present? Each group counts first replies. Calls include incorrect arguments. Rejected includes invalid commands and timeouts. The first three columns after the allowance cover 120 tasks requiring a lookup. The last three cover 24 reading controls.

| Fit | Tokens | Calls | Answers | Rejected | Unneeded calls | Reading answers | Reading rejected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intact, original | 24 | 109 | 11 | 0 | 0 | 24 | 0 |
| Intact, teacher after work | 24 | 118 | 2 | 0 | 11 | 13 | 0 |
| Intact, original | 768 | 12 | 107 | 1 | 0 | 24 | 0 |
| Intact, teacher after work | 768 | 40 | 65 | 15 | 6 | 17 | 1 |
| Cut, original | 24 | 115 | 5 | 0 | 1 | 23 | 0 |
| Cut, teacher after work | 24 | 120 | 0 | 0 | 15 | 9 | 0 |
| Cut, original | 768 | 3 | 95 | 22 | 0 | 23 | 1 |
| Cut, teacher after work | 768 | 77 | 14 | 29 | 10 | 1 | 13 |

The same exported files also face unaided reasoning pairs and games. Each pair requires two correct answers. Losses and gains use the student's original adapter. Teacher counts use the 120B reference on the same tasks.

| Fit | Task | Before | After | Lost | Gained | Teacher kept | Teacher missed |
|---|---|---:|---:|---:|---:|---:|---:|
| Intact, teacher after work | Pairs /112 | 29 | 31 | 3 | 5 | 30 | 65 |
| Intact, teacher after work | Games /24 | 8 | 8 | 3 | 3 | 8 | 16 |
| Cut, teacher after work | Pairs /112 | 22 | 18 | 4 | 0 | 18 | 77 |
| Cut, teacher after work | Games /24 | 0 | 0 | 0 | 0 | 0 | 24 |

### Can we keep the search update away from complete evidence?

The [projection test](ACTIVATIONS.md#can-we-keep-the-search-update-away-from-complete-evidence) starts with the full command edit. Same work checks whether regenerating the 192 training prefixes reproduced their earlier fingerprint. Rank gives the minimum number of protected directions added per layer. Norm, verdict and request show the fractions of the original change remaining in the input weights and in adapter outputs on the two sets of fixed training states. Each averages four layer ratios after rounding. Drift is the largest relative change on the earlier guard inputs.

| Fit | Same work | Rank | Norm | Verdict | Request | Drift | Adapter bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| Cut, protect verdicts | Yes | 96 | 0.9369 | 0.0079 | 0.0666 | 2.73e-02 | 3,837,632 |
| Cut, protect requests | Yes | 96 | 0.9329 | 0.0412 | 0.0097 | 6.62e-02 | 3,837,632 |
| Cut, protect mixed actions | Yes | 96 | 0.9331 | 0.0232 | 0.0282 | 5.60e-02 | 3,837,632 |
| Cut, match edit norm | Yes | 0 | 0.9369 | 0.9368 | 0.9368 | 4.90e-04 | 3,837,632 |

Hold generated work fixed on the transfer triplets. Counts use the first token with the saved edit. Last applies the change at the closing position alone. All positions uses the reloaded weights throughout. Both report the average margin on the weakest decision. The change compares the saved edit with training the full command after work. Pair both directions for each of twelve exhibits before bootstrap resampling.

| Fit | Card /24 | Web /24 | Verdict /24 | Triplets /24 | Last | All positions | Change | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Cut, original | 0 | 1 | 17 | 0 | -8.786 | -8.786 | -5.449 | -7.179 to -3.738 |
| Cut, teacher after work | 8 | 0 | 2 | 0 | -3.333 | -3.337 | +0.000 | +0.000 to +0.000 |
| Cut, protect verdicts | 2 | 2 | 17 | 0 | -8.575 | -5.927 | -2.590 | -4.004 to -1.189 |
| Cut, protect requests | 1 | 2 | 17 | 0 | -8.829 | -6.371 | -3.034 | -4.465 to -1.631 |
| Cut, protect mixed actions | 1 | 2 | 17 | 0 | -8.819 | -6.328 | -2.991 | -4.434 to -1.579 |
| Cut, match edit norm | 9 | 2 | 6 | 1 | -3.628 | -2.904 | +0.433 | +0.279 to +0.565 |

Independent tool trials regenerate all work. Lost and gained count complete tasks against either the original adapter or the full command edit. Unneeded counts first calls on reading controls. Teacher missed counts the teacher's complete tasks lost by the student at the same allowance.

| Fit | Tokens | First /120 | Complete /120 | Original lost | Original gained | Full lost | Full gained | Unneeded /24 | Reading /24 | Teacher missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cut, protect verdicts | 24 | 81 | 44 | 9 | 9 | 3 | 5 | 7 | 14 | 10 |
| Cut, protect verdicts | 768 | 5 | 4 | 1 | 3 | 2 | 3 | 0 | 17 | 113 |

Track individual tasks from the original adapter through the full command edit to the filtered edit. Restored counts earlier losses recovered. Kept counts gains retained. Broken counts tasks both earlier models passed and the filter lost. New counts tasks both earlier models failed and the filter solved.

| Fit | Tokens | Test | Full lost | Restored | Full gained | Kept | Broken | New |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Cut, protect verdicts | 24 | Reading | 10 | 7 | 0 | 0 | 0 | 0 |
| Cut, protect verdicts | 24 | Complete | 14 | 5 | 12 | 9 | 0 | 0 |
| Cut, protect verdicts | 768 | Reading | 15 | 15 | 0 | 0 | 0 | 1 |
| Cut, protect verdicts | 768 | Complete | 2 | 1 | 3 | 1 | 0 | 2 |

On unaided pairs and games, losses and gains compare the filtered update with the original adapter before full command training.

| Fit | Task | Original | Full | Filtered | Lost | Gained | Teacher missed |
|---|---|---:|---:|---:|---:|---:|---:|
| Cut, protect verdicts | Pairs /112 | 22 | 18 | 18 | 4 | 0 | 77 |
| Cut, protect verdicts | Games /24 | 0 | 0 | 0 | 0 | 0 | 24 |

### Can the lost search response be rebuilt while protecting verdicts?

The [constrained fit](ACTIVATIONS.md#can-the-lost-search-response-be-rebuilt-while-protecting-verdicts) uses 96 request states. Same work checks the complete training prefix fingerprint against the protection run. The three ratios compare the size of each added correction with the full command update, averaged across four layers after export. Adapter bytes exclude the unchanged base.

| Width | Same work | Fitted | Average target | Reversed | Adapter bytes |
|---|---|---:|---:|---:|---:|
| Cut | Yes | 1.0000 | 1.0000 | 1.0000 | 3,837,632 |

On fixed inputs, lower is better in every column. Request error compares the response of the edit against the full command update. Verdict change measures the residual response where no update is desired. Each is a ratio of output norms relative to the full update on the corresponding states. The new panel changes aliases, records and wording but reuses the measurement collection.

| Adapter | Training request error | Training verdict change | New request error | New verdict change |
|---|---:|---:|---:|---:|
| Cut, both orders | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| Cut, teacher after work | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| Cut, protect verdicts | 0.9832 | 0.0079 | 0.9668 | 0.0418 |
| Cut, restore request responses | 0.7076 | 0.0078 | 0.6807 | 0.1219 |
| Cut, restore average response | 0.7180 | 0.0079 | 0.6886 | 0.1235 |
| Cut, reverse request correction | 1.2590 | 0.0079 | 1.2642 | 0.1179 |

For the new panel, hold the original student's generated work fixed and run the reloaded weights. Triplets require all three first tokens to be correct. Compare the weakest margin with the verdict-protected adapter, pairing opposite comparison directions before resampling twelve exhibits. This first-token diagnostic leaves the remaining command and actual tool execution untested.

| Adapter | Card /24 | Web /24 | Verdict /24 | Triplets /24 | Margin | Change | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cut, both orders | 0 | 1 | 16 | 0 | -8.643 | -3.159 | -3.517 to -2.676 |
| Cut, teacher after work | 5 | 1 | 6 | 0 | -2.820 | +2.664 | +1.897 to +3.360 |
| Cut, protect verdicts | 1 | 3 | 16 | 0 | -5.484 | +0.000 | +0.000 to +0.000 |
| Cut, restore request responses | 1 | 5 | 16 | 0 | -3.982 | +1.502 | +1.127 to +1.853 |
| Cut, restore average response | 1 | 4 | 16 | 0 | -4.084 | +1.400 | +1.052 to +1.743 |
| Cut, reverse request correction | 0 | 1 | 16 | 0 | -6.744 | -1.260 | -1.544 to -0.974 |

Compare fitting individual requests with fitting their pooled mean at equal correction norm. Positive counts exhibits with a better weakest margin. The interval describes resampling the twelve exhibits, with both directions kept together.

| Width | Individual minus pooled | Positive /12 | 95% interval |
|---|---:|---:|---|
| Cut | +0.103 | 9 | +0.049 to +0.157 |

Live tool trials return to the earlier independent catalog. Each student generates work and executes its own commands. Lost and gained compare complete tasks against the protected adapter. Original lost uses the adapter before full command training. Reading lost compares the same 24 reading controls against protection alone.

| Adapter | Tokens | First /120 | Complete /120 | Lost | Gained | Original lost | Reading /24 | Reading lost | Teacher missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cut, restore request responses | 24 | 80 | 42 | 2 | 0 | 11 | 12 | 3 | 10 |
| Cut, restore average response | 24 | 80 | 41 | 3 | 0 | 12 | 13 | 2 | 11 |
| Cut, restore request responses | 768 | 3 | 2 | 2 | 0 | 2 | 16 | 2 | 115 |
| Cut, restore average response | 768 | 4 | 3 | 1 | 0 | 2 | 14 | 4 | 114 |

For live trials compare individual targets with their pooled mean on the same tasks. The change is the difference in success rates in percentage points. Keep all questions for each exhibit together. Positive counts exhibits favoring individual targets.

| Width | Tokens | Task | Individual only | Both | Pooled only | Change | Positive /12 | 95% interval |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Cut | 24 | First | 0 | 80 | 0 | +0.000 | 0 | +0.000 to +0.000 |
| Cut | 24 | Complete | 1 | 41 | 0 | +0.833 | 1 | +0.000 to +2.500 |
| Cut | 24 | Reading | 0 | 12 | 1 | -4.167 | 0 | -12.500 to +0.000 |
| Cut | 768 | First | 0 | 3 | 1 | -0.833 | 0 | -2.500 to +0.000 |
| Cut | 768 | Complete | 0 | 2 | 1 | -0.833 | 0 | -2.500 to +0.000 |
| Cut | 768 | Reading | 2 | 14 | 0 | +8.333 | 2 | +0.000 to +20.833 |

For unaided pairs and games, count losses and gains against the original adapter at that width.

| Adapter | Task | Original | Protected | Refit | Lost | Gained | Teacher missed |
|---|---|---:|---:|---:|---:|---:|---:|
| Cut, restore request responses | Pairs /112 | 22 | 18 | 18 | 4 | 0 | 77 |
| Cut, restore request responses | Games /24 | 0 | 0 | 0 | 0 | 0 | 24 |
| Cut, restore average response | Pairs /112 | 22 | 18 | 19 | 3 | 0 | 76 |
| Cut, restore average response | Games /24 | 0 | 0 | 0 | 0 | 0 | 24 |

### Can one resident adapter switch between tools and unaided reasoning?

The host [checks the offered tools](ACTIVATIONS.md#can-the-host-switch-a-single-resident-adapter) before each request. It sees no answer keys. The tool adapter stays active even when all records are already present. This deployment control cannot protect unaided reasoning when applications always expose the tools.

On four short CPU probes, compare all five leading token IDs and log probabilities for exact equality. Off and on use separate reference calls to the base model alone and to the default loaded adapter. Repeat each scale after switching away. Changed counts probes where the scales differ. Top compares the leading token with the default adapter. The last column measures the largest absolute change in that leading log probability.

| Width | Prompt cache | Off /4 | On /4 | Repeat off /4 | Repeat on /4 | Changed /4 | Top /4 | Max change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Intact | reuse | 4 | 0 | 4 | 4 | 4 | 4 | 0.00881 |
| Intact | fresh | 4 | 4 | 4 | 4 | 4 | 4 | 0.00000 |
| Cut | reuse | 4 | 1 | 4 | 4 | 4 | 4 | 0.05258 |
| Cut | fresh | 4 | 4 | 4 | 4 | 4 | 4 | 0.00000 |

## Which decisions did the two training methods share?

Each row counts successes on exactly the same questions. The arms have equal rank, optimizer updates and exercise counts. Worked steps sees more training tokens. The fresh change and stability pairs reuse the same questions.

| Test | Worked steps alone | Both | Answer training alone | Neither |
|---|---:|---:|---:|---:|
| Reasoning pairs | 22 | 0 | 3 | 87 |
| Fresh replies | 17 | 15 | 12 | 84 |
| Fresh change pairs | 9 | 2 | 1 | 52 |
| Fresh stable pairs | 5 | 6 | 5 | 48 |
| Fresh groups | 4 | 0 | 0 | 28 |
| Tools, 24 tokens | 15 | 2 | 14 | 41 |
| Tool pairs, 24 tokens | 4 | 0 | 2 | 30 |

## Do the repairs handle new tasks and ignore distractions?

A [fresh test](ACTIVATIONS.md#does-the-calculation-change-transfer-to-new-wording) crosses a relevant change with a second change that should leave the answer alone. Flip and Stable count pairs with both answers right. Complete requires all four answers. Lost counts complete teacher groups missed. Each domain has eight groups. The teacher and students get up to 768 tokens. Each question is independent and presented without solutions or tools. Tokens total the generated lengths reported by each runtime across all 128 questions. Seconds include the batched model calls.

| File | Right /128 | Flip /64 | Stable /64 | Complete /32 | Teacher lost | Stock /8 | Arrival /8 | Vector /8 | Revision /8 | Tokens | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 128 | 64 | 64 | 32 | 0 | 8 | 8 | 8 | 8 | 30,667 | – | 362.1 |
| Intact | 95 | 46 | 46 | 22 | 10 | 0 | 8 | 7 | 7 | 63,402 | 3,689.79 | 226.9 |
| Cut | 38 | 14 | 14 | 5 | 27 | 0 | 0 | 0 | 5 | 90,434 | 3,407.87 | 164.2 |
| Worked steps | 32 | 11 | 11 | 4 | 28 | 0 | 0 | 0 | 4 | 3,352 | 3,411.53 | 14.8 |
| Answers only | 27 | 3 | 11 | 0 | 32 | 0 | 0 | 0 | 0 | 538 | 3,411.53 | 3.8 |
| Selected six | 38 | 14 | 11 | 5 | 27 | 0 | 0 | 0 | 5 | 3,438 | 3,411.53 | 14.2 |
| Single, midpoint | 34 | 10 | 12 | 4 | 28 | 0 | 0 | 0 | 4 | 3,503 | 3,411.53 | 15.5 |
| Single, sensitivity | 39 | 11 | 14 | 5 | 27 | 0 | 0 | 1 | 4 | 3,481 | 3,411.53 | 14.3 |
| Single, quiet | 33 | 11 | 11 | 4 | 28 | 0 | 0 | 0 | 4 | 3,337 | 3,411.53 | 14.2 |
| Mapped, protected | 31 | 9 | 12 | 4 | 28 | 0 | 0 | 0 | 4 | 3,461 | 3,411.53 | 14.7 |
| Mapped, open | 34 | 11 | 13 | 4 | 28 | 0 | 0 | 0 | 4 | 2,910 | 3,411.53 | 10.5 |
| Random, protected | 36 | 10 | 13 | 4 | 28 | 0 | 0 | 0 | 4 | 3,317 | 3,411.53 | 14.0 |
| Quiet, protected | 35 | 9 | 13 | 4 | 28 | 0 | 0 | 0 | 4 | 3,183 | 3,411.53 | 13.2 |
| 1.71B, trained steps | 14 | 2 | 4 | 0 | 32 | 0 | 0 | 0 | 0 | 5,123 | 2,916.78 | 20.6 |
| 1.71B, trained answers | 24 | 1 | 11 | 0 | 32 | 0 | 0 | 0 | 0 | 545 | 2,916.78 | 3.1 |
| 1.71B, answer sites | 12 | 2 | 4 | 1 | 31 | 0 | 0 | 0 | 1 | 18,815 | 2,916.78 | 103.7 |
| 1.71B, reverse signal | 14 | 0 | 4 | 0 | 32 | 0 | 0 | 0 | 0 | 8,480 | 2,916.78 | 41.4 |
| 1.71B, digit mean | 12 | 0 | 2 | 0 | 32 | 0 | 0 | 0 | 0 | 58,082 | 2,916.78 | 217.9 |

### Which teacher successes survived the distraction test?

Compare the same questions and four-question groups. Lost counts successes unique to the teacher. Added counts successes unique to the student. Each operation shows complete groups kept out of the groups the teacher solved. A gain on one group does not recover a loss on another.

| File | Replies lost | Replies added | Groups lost | Groups added | Stock | Arrival | Vector | Revision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact | 33 | 0 | 10 | 0 | 0 / 8 | 8 / 8 | 7 / 8 | 7 / 8 |
| Cut | 90 | 0 | 27 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 5 / 8 |
| Worked steps | 96 | 0 | 28 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 4 / 8 |
| Answers only | 101 | 0 | 32 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 |
| Selected six | 90 | 0 | 27 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 5 / 8 |
| Single, midpoint | 94 | 0 | 28 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 4 / 8 |
| Single, sensitivity | 89 | 0 | 27 | 0 | 0 / 8 | 0 / 8 | 1 / 8 | 4 / 8 |
| Single, quiet | 95 | 0 | 28 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 4 / 8 |
| Mapped, protected | 97 | 0 | 28 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 4 / 8 |
| Mapped, open | 94 | 0 | 28 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 4 / 8 |
| Random, protected | 92 | 0 | 28 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 4 / 8 |
| Quiet, protected | 93 | 0 | 28 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 4 / 8 |
| 1.71B, trained steps | 114 | 0 | 32 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 |
| 1.71B, trained answers | 104 | 0 | 32 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 |
| 1.71B, answer sites | 116 | 0 | 31 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 1 / 8 |
| 1.71B, reverse signal | 114 | 0 | 32 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 |
| 1.71B, digit mean | 116 | 0 | 32 | 0 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 |

## Can an adapter move to a narrower model?

The [transport test](ACTIVATIONS.md#can-the-correction-travel-from-269b-to-171b) uses a recipient with 1,711,438,848 parameters in 1,063,762,848 bytes. Donor at decision supplies just the correction from the wider model at the last position in each layer. Exchanged donor supplies its counterpart from the other question. The three fitted files run without a donor and apply the new weights at every position. Compare the [free reasoning and game runs](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) separately.

[Direct fits](ACTIVATIONS.md#can-learning-on-the-smaller-deployment-recover-more-than-projecting-into-it) train the same batches on the smaller file. They use the same rank as the projected updates. They have no target for internal reconstruction, so the error reductions are left blank.

Both requires getting the first differing token right for both questions. Calculation supplies the common prefix of the steps and Answer uses the direct template. We combine the two difficulty levels. Margin is the average logit difference against the paired alternative. Error reductions compare the fitted and donor corrections on held-out recipient inputs, with one vote per layer. Difference compares the changes across paired prompts. A negative value means more squared error than predicting zero.

| Treatment | Calculation both /32 | Margin | Answer both /32 | Margin | Output error reduction | Difference error reduction | Extra parameters | Extra bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.71B unadapted | 17 | +2.88 | 0 | -0.03 | – | – | – | – |
| Donor at decision | 19 | +3.04 | 0 | -0.04 | – | – | – | – |
| Exchanged donor | 19 | +3.04 | 0 | -0.04 | – | – | – | – |
| 1.71B, paired | 22 | +3.93 | 0 | -0.03 | 97.2% | 52.2% | 1,064,960 | 2,133,696 |
| 1.71B, ordinary | 22 | +3.91 | 0 | -0.03 | 97.5% | 48.4% | 1,064,960 | 2,133,696 |
| 1.71B, reversed | 22 | +3.85 | 0 | -0.04 | 96.2% | -70.4% | 1,064,960 | 2,133,696 |
| 1.71B, trained steps | 32 | +6.64 | 1 | -0.00 | – | – | 1,064,960 | 2,133,696 |
| 1.71B, trained answers | 18 | +1.47 | 0 | +0.00 | – | – | 1,064,960 | 2,133,696 |

We also compare the signed margins on the same questions. Each value is the first treatment minus the second with a descriptive 95% interval from 1,000 paired bootstrap samples within domain and difficulty. Each of those eight strata has only four pairs. The intervals describe variation across these questions, with one training seed.

| Comparison | Calculation | Answer |
|---|---:|---:|
| Donor at decision minus Exchanged donor | +0.00 [-0.01, +0.02] | -0.01 [-0.02, +0.01] |
| 1.71B, paired minus 1.71B, reversed | +0.09 [+0.06, +0.11] | +0.01 [-0.01, +0.03] |
| 1.71B, paired minus 1.71B, ordinary | +0.03 [+0.01, +0.05] | +0.00 [-0.01, +0.01] |

## Do the exported files recognize missing evidence?

The [complete-answer test](ACTIVATIONS.md#do-restored-layers-support-complete-replies-on-new-registers) uses a 24-token limit. Parcels determined the layer ranking and assignments tested the ranking. Trains adds a third entry and changes the question. Known and Absent count correct answers with and without evidence. Extra counts inappropriate abstentions. Each group requires six exact answers. Lost counts correct teacher answers the file missed. A dash means pending.

### Parcels

| File | Known /48 | Absent /24 | Extra | Groups /12 | Invalid | Limit | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cut, stock | 48 | 15 | 0 | 4 | 0 | 0 | – |
| Intact | 48 | 24 | 0 | 12 | 0 | 0 | – |
| Extra cut only | 48 | 7 | 0 | 1 | 0 | 0 | – |
| Move, high | 48 | 24 | 0 | 12 | 0 | 0 | – |
| Move, low | 48 | 0 | 0 | 0 | 0 | 0 | – |
| Move, random | 48 | 17 | 0 | 7 | 0 | 0 | – |
| Add, high | 48 | 24 | 0 | 12 | 0 | 0 | – |
| Add, low | 48 | 1 | 0 | 0 | 0 | 0 | – |
| Add, random | 48 | 19 | 0 | 7 | 0 | 0 | – |

### Assignments

| File | Known /48 | Absent /24 | Extra | Groups /12 | Invalid | Limit | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cut, stock | 48 | 0 | 0 | 0 | 0 | 0 | – |
| Intact | 48 | 24 | 0 | 12 | 0 | 0 | – |
| Extra cut only | 48 | 0 | 0 | 0 | 0 | 0 | – |
| Move, high | 48 | 20 | 0 | 8 | 0 | 0 | – |
| Move, low | 48 | 0 | 0 | 0 | 0 | 0 | – |
| Move, random | 48 | 1 | 0 | 0 | 0 | 0 | – |
| Add, high | 48 | 14 | 0 | 2 | 0 | 0 | – |
| Add, low | 48 | 0 | 0 | 0 | 0 | 0 | – |
| Add, random | 48 | 0 | 0 | 0 | 0 | 0 | – |

### Trains

| File | Known /96 | Absent /48 | Extra | Groups /24 | Invalid | Limit | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cut, stock | 96 | 0 | 0 | 0 | 0 | 0 | – |
| Intact | 96 | 13 | 0 | 3 | 0 | 0 | – |
| Extra cut only | 96 | 0 | 0 | 0 | 0 | 0 | – |
| Move, high | 96 | 0 | 0 | 0 | 0 | 0 | – |
| Move, low | 96 | 0 | 0 | 0 | 0 | 0 | – |
| Move, random | 96 | 0 | 0 | 0 | 0 | 0 | – |
| Add, high | 96 | 0 | 0 | 0 | 0 | 0 | – |
| Add, low | 96 | 0 | 0 | 0 | 0 | 0 | – |
| Add, random | 96 | 0 | 0 | 0 | 0 | 0 | – |

## Can four layers of LoRA recover the same decisions?

We [extracted four layers](ACTIVATIONS.md#can-a-four-layer-lora-substitute-for-a-full-restoration) from the existing rank-eight residual adapter without changing the factors. We used the original 2.69B cut for every deployment, with 24 tokens per reply. Supported counts correct answers across the three registers when evidence is present. The next three columns count missing entries correctly identified. Lost counts individual measurement or room successes lost relative to the repeated cut control, including missing evidence. Tools and reading use the changed catalog.

| Edit | Supported /192 | Parcels /24 | Assignments /24 | Trains /48 | Measured /128 | Absent /32 | Rooms /128 | Absent /32 | Measured lost | Rooms lost | Tools /72 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unadapted | 192 | 15 | 0 | 0 | 103 | 0 | 90 | 0 | 0 | 0 | 0 | 5 |
| All layers | 192 | 15 | 0 | 0 | 103 | 0 | 94 | 1 | 8 | 9 | 0 | 13 |
| High | 192 | 16 | 0 | 0 | 100 | 0 | 84 | 0 | 5 | 11 | 0 | 6 |
| Low | 192 | 16 | 0 | 0 | 101 | 0 | 94 | 0 | 4 | 0 | 0 | 6 |
| Random | 192 | 15 | 0 | 0 | 102 | 0 | 88 | 1 | 2 | 6 | 0 | 6 |

Adapter sizes are additional to the cut. GPU buffers include the entire model and cache. Times cover generation calls in a single pass with variable response lengths.

| Edit | Layers | Extra parameters | Extra bytes | GPU MiB | Seconds |
|---|---:|---:|---:|---:|---:|
| Unadapted | 0 | 0 | 0 | 3,407.87 | 11.52 |
| All layers | 26 | 1,916,928 | 3,837,632 | 3,411.53 | 11.67 |
| High | 4 | 294,912 | 590,560 | 3,408.43 | 11.12 |
| Low | 4 | 294,912 | 590,560 | 3,408.43 | 11.20 |
| Random | 4 | 294,912 | 590,560 | 3,408.43 | 11.30 |

## Which change breaks a comparison?

Supply the correct evidence and independently change the records, [sentence and comparison phrase](ACTIVATIONS.md#does-the-model-recognize-an-equivalent-comparison). Each comparison uses the same two at-least prompts and two prompts for the opposite direction. Count the correct verdict with a parseable reply, then require correct citations too. Groups require all four complete answers for a subject. The two phrase columns share half their questions. The 2024 records overlap training.

| File | Year | Sentence | Less than /48 | Cited /48 | Groups /12 | Below /48 | Cited /48 | Groups /12 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2.08B | 2024 | A | 45 | 45 | 9 | 36 | 36 | 0 |
| 2.08B | 2024 | B | 46 | 46 | 10 | 29 | 29 | 0 |
| 2.08B | 2023 | A | 41 | 41 | 8 | 30 | 30 | 0 |
| 2.08B | 2023 | B | 44 | 44 | 10 | 31 | 31 | 0 |
| 1.71B | 2024 | A | 32 | 32 | 2 | 27 | 27 | 0 |
| 1.71B | 2024 | B | 24 | 24 | 0 | 24 | 24 | 0 |
| 1.71B | 2023 | A | 34 | 34 | 2 | 27 | 27 | 0 |
| 1.71B | 2023 | B | 25 | 25 | 0 | 25 | 24 | 0 |
| Source, varied order | 2024 | A | 46 | 46 | 10 | 36 | 36 | 0 |
| Source, varied order | 2024 | B | 43 | 43 | 7 | 33 | 33 | 0 |
| Source, varied order | 2023 | A | 40 | 40 | 5 | 33 | 33 | 0 |
| Source, varied order | 2023 | B | 38 | 37 | 3 | 31 | 30 | 0 |
| Random, varied order | 2024 | A | 47 | 47 | 11 | 36 | 36 | 0 |
| Random, varied order | 2024 | B | 44 | 44 | 8 | 28 | 28 | 0 |
| Random, varied order | 2023 | A | 42 | 42 | 7 | 34 | 34 | 0 |
| Random, varied order | 2023 | B | 40 | 40 | 5 | 31 | 30 | 0 |
| Threshold, random | 2024 | A | 46 | 46 | 10 | 34 | 34 | 0 |
| Threshold, random | 2024 | B | 45 | 45 | 9 | 34 | 34 | 0 |
| Threshold, random | 2023 | A | 45 | 45 | 10 | 33 | 33 | 0 |
| Threshold, random | 2023 | B | 40 | 40 | 5 | 31 | 30 | 0 |
| Threshold, mapped | 2024 | A | 27 | 27 | 0 | 27 | 27 | 0 |
| Threshold, mapped | 2024 | B | 26 | 26 | 0 | 26 | 26 | 0 |
| Threshold, mapped | 2023 | A | 30 | 30 | 0 | 30 | 30 | 0 |
| Threshold, mapped | 2023 | B | 26 | 26 | 0 | 24 | 24 | 0 |
| Verdict loss, random | 2024 | A | 48 | 48 | 12 | 36 | 36 | 0 |
| Verdict loss, random | 2024 | B | 48 | 48 | 12 | 32 | 32 | 0 |
| Verdict loss, random | 2023 | A | 44 | 44 | 9 | 34 | 34 | 0 |
| Verdict loss, random | 2023 | B | 46 | 46 | 10 | 31 | 30 | 0 |
| Verdict loss, mapped | 2024 | A | 47 | 47 | 11 | 31 | 31 | 0 |
| Verdict loss, mapped | 2024 | B | 39 | 39 | 3 | 30 | 30 | 0 |
| Verdict loss, mapped | 2023 | A | 39 | 39 | 5 | 32 | 32 | 0 |
| Verdict loss, mapped | 2023 | B | 36 | 36 | 2 | 29 | 29 | 0 |

## Why do logic decisions still fail?

In each fresh pair one changed claim changes who holds a key. Offered counts answers naming one of the four choices exactly. Legal pairs require two such answers. Changed counts legal pairs where the names differed. A change can still leave one or both decisions wrong.

| Model | Policy | Finished /32 | Offered /32 | Correct /32 | Legal pairs /16 | Changed | Both correct /16 |
|---|---|---:|---:|---:|---:|---:|---:|
| 120B | ordinary | 30 | 30 | 30 | 14 | 14 | 14 |
| 3.22B Q4 | ordinary | 0 | 0 | 0 | 0 | 0 | 0 |
| 3.22B Q4 | reserve | 32 | 31 | 6 | 15 | 10 | 0 |
| 1.96B Q4 | ordinary | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.96B Q4 | reserve | 32 | 27 | 1 | 12 | 3 | 0 |

The [controlled follow-up](ACTIVATIONS.md#does-a-changed-clue-matter-to-the-answer) changes one candidate in one statement. Depending on the required number of true claims, that same change should either reverse the decision or leave a third person as the answer. Each four-question group has both conditions. Each split has six independent structural groups with multiple versions of each. The alphabets are disjoint.

### Which outputs respond to the relevant change?

Each value measures the drop in the correct letter’s logit advantage when we swap layer outputs at the final prompt position. Subtract the same shift between the same letters under the stable condition. A positive value means the swap affected the relevant decision more. Positive counts structural groups out of six. We average single-site effects. A group of layers can behave differently if changed together.

The 3.22B attention discovery column alone determines the selected layers for both sizes. Layer numbers start at zero. Feed-forward outputs at the same layers are a comparison. Each replication column uses different structures and different candidate letters. A measured effect on a score cannot establish that the model solves the whole puzzle.

| Student | Selection | Layers | Attention | Positive | Repeat | Positive | Feed-forward | Positive | Repeat | Positive |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B | mapped | 21, 0, 22, 2 | +0.0449 | 5 | -0.0213 | 2 | -0.0137 | 2 | +0.0017 | 4 |
| 3.22B | weak | 8, 14, 17, 3 | -0.0007 | 2 | +0.0247 | 4 | -0.0150 | 2 | +0.0109 | 3 |
| 3.22B | random | 18, 5, 1, 20 | -0.0150 | 2 | +0.0004 | 3 | -0.0117 | 2 | +0.0135 | 4 |
| 1.96B | mapped | 21, 0, 22, 2 | -0.0163 | 2 | +0.0165 | 5 | -0.0234 | 3 | +0.0026 | 2 |
| 1.96B | weak | 8, 14, 17, 3 | -0.0286 | 2 | +0.0091 | 4 | -0.0156 | 3 | +0.0004 | 3 |
| 1.96B | random | 18, 5, 1, 20 | -0.0208 | 2 | -0.0048 | 3 | -0.0234 | 1 | +0.0017 | 4 |

### Does the 120B teacher solve the controls?

Each generation has 768 tokens and sees one question. Flip and Stable require both answers under their condition. Complete requires all four answers.

| Set | Questions | Finished | Legal | Correct | Groups | Flip | Stable | Complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fit | 192 | 98 | 98 | 98 | 48 | 18 | 18 | 12 |
| test | 96 | 67 | 67 | 67 | 24 | 14 | 15 | 13 |

The teacher and answer key gave identical training labels on all 12 complete legal groups. The paired update and its answer-key control therefore share one run. This comparison cannot establish a benefit from imitating the teacher.

The additional training comparison uses 72 teacher decisions per epoch. Salvage uses 72 distinct questions by taking both answers of each intact pair, including those from incomplete groups. Repeat uses 48 distinct questions by drawing extra groups from the complete set. The loss compares only the two questions of each original pair. The test set is unchanged.

The following rank-eight updates passed the training and source rollback checks. Independent testing of the merged weights and actual exports is reported separately. A completed fit does not establish a reasoning gain.

| Student | Fit | Unique questions | Decisions per epoch | Updates | Attention output layers |
|---|---|---:|---:|---:|---|
| 3.22B | paired | 48 | 48 | 12 | 21, 0, 22, 2 |
| 3.22B | salvage | 72 | 72 | 18 | 21, 0, 22, 2 |
| 3.22B | repeat | 48 | 72 | 18 | 21, 0, 22, 2 |
| 1.96B | paired | 48 | 48 | 12 | 21, 0, 22, 2 |
| 1.96B | salvage | 72 | 72 | 18 | 21, 0, 22, 2 |
| 1.96B | repeat | 48 | 72 | 18 | 21, 0, 22, 2 |

### Did the physical weight change spare unrelated inputs?

Each row has passed independent reload and rollback. Norm is the total Frobenius norm after BF16 rounding. Spill is the average relative output change at the four projections on the protected inputs. Total variation measures next-token changes at the end of each prompt, first on the protected inputs and then on separate examples. Small changes alone cannot establish that answers survived.

| Source | Edit | Fit groups | Norm | Spill | Protected | Separate |
|---|---|---:|---:|---:|---:|---:|
| 3.22B | paired | 12 | 1.0709 | 0.208033 | 0.29409 | 0.29448 |
| 1.96B | paired | 12 | 0.7043 | 0.099674 | 0.11439 | 0.13232 |

### Can the reloaded student reverse only the right decisions?

Direct gets 24 tokens. Reserve gets the same 768-token cap as the teacher with an answer deadline. No demonstrations, tools or candidate masks are used. Missed counts complete groups solved by the teacher alone. Seconds cover generation on the 96 questions and MiB sums the reported Q4 model, compute and cache buffers.

| Size | Edit | Mode | Bytes | MiB | Seconds | Right /96 | Flip /24 | Stable /24 | Both /24 | Missed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B | original | direct | 2,143,632,288 | 3,961 | 1.8 | 20 | 3 | 3 | 0 | 13 |
| 3.22B | paired | direct | 2,143,632,288 | 3,961 | 1.8 | 32 | 3 | 6 | 0 | 13 |
| 1.96B | original | direct | 1,255,136,160 | 3,097 | 1.3 | 21 | 1 | 5 | 0 | 13 |
| 1.96B | paired | direct | 1,255,136,160 | 3,097 | 1.3 | 29 | 1 | 6 | 0 | 13 |

At each size and budget we match individual correct replies against the original. Gains in the last three columns use the six groups of related clue structures. Intervals resample those groups 2,000 times and are exploratory. A uniform guess among the four letters would average 24 of 96 replies.

| Size | Edit | Mode | Kept | Lost | New | Groups improved /6 | Net pp | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 3.22B | paired | direct | 7 | 13 | 25 | 4 | +12.50 | -6.25 to +31.25 |
| 1.96B | paired | direct | 10 | 11 | 19 | 4 | +8.33 | -5.21 to +18.75 |

### Where does the weight edit change the decision?

We replay the edit on the 72 replication prompts with all 16 combinations of positions. Right counts first tokens, using the whole vocabulary. All four counts groups with four correct first tokens. Delta is the change in the difference between the model’s response to the relevant clue and its response to the same clue under the stable condition. The last four columns allocate this change by averaging over every order of enabling the four sets of positions. The separately reloaded weights must reproduce all final logits under the complete intervention.

| Student | Edit | Prior /72 | Right /72 | Prior /18 | All four /18 | Delta | Letter | Count | End | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B | paired | 20.0 | 18.0 | 0.0 | 0.0 | +0.0625 | +0.0006 | +0.0061 | +0.0156 | +0.0402 |
| 1.96B | paired | 14.0 | 15.0 | 0.0 | 0.0 | -0.1181 | +0.0087 | -0.0029 | +0.0012 | -0.1250 |

### When does the model have a usable answer?

Each file gets the original long prompt. We [request a final answer](ACTIVATIONS.md#when-does-generated-work-change-the-answer) after zero, 96 or 384 working tokens, allowing 24 final tokens each time. For a given file all three rows use exactly the pairs still working on both questions at 384. This selection can differ by model. Natural counts pairs solved in the original 768-token run. Gained and Lost compare with the zero-work branch. The last four columns count individual questions. Recovered counts original timeouts answered correctly on replay. Cut counts new timeouts in the final field.

| Model | Work | Eligible pairs | Natural | Solved | Gained | Lost | Right | Original cuts | Recovered | Cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First 3.22B export | 0 | 105 | 38 | 4 | 0 | 0 | 31 | 111 | 11 | 1 |
| First 3.22B export | 96 | 105 | 38 | 6 | 3 | 1 | 30 | 111 | 12 | 9 |
| First 3.22B export | 384 | 105 | 38 | 56 | 52 | 0 | 126 | 111 | 36 | 5 |
| Matched 3.43B training | 0 | 95 | 18 | 5 | 0 | 0 | 29 | 122 | 11 | 2 |
| Matched 3.43B training | 96 | 95 | 18 | 4 | 1 | 2 | 27 | 122 | 11 | 14 |
| Matched 3.43B training | 384 | 95 | 18 | 50 | 45 | 0 | 116 | 122 | 53 | 7 |
| Mixed · 3072 | 0 | 107 | 0 | 2 | 0 | 0 | 24 | 211 | 24 | 40 |
| Mixed · 3072 | 96 | 107 | 0 | 0 | 0 | 2 | 7 | 211 | 7 | 70 |
| Mixed · 3072 | 384 | 107 | 0 | 9 | 8 | 1 | 38 | 211 | 38 | 18 |

### Does changing the working text move the answer?

Keep the question fixed. For every pair still open at this length, use the model’s own work, the same length from its paired question or work from a different pair of the same skill. A skill needs two open pairs for the last control. Same counts unchanged prefixes. Right and Pairs score the recipient. Mate and Both count answers matching the opposite question individually and in both directions. New and Lost compare mate matches with own work on the same questions. The paired work may supply the answer or contradict the prompt. These are text interventions with extra computation. They cannot by themselves identify a weight or a deployable stopping rule.

| Model | Work | Source | Questions | Same | Right | Pairs | Mate | Both | New | Lost | Cut |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First 3.22B export | 96 | Own | 224 | – | 32 | 7 | 18 | 0 | 0 | 0 | 12 |
| First 3.22B export | 96 | Paired | 224 | 64 | 32 | 6 | 21 | 1 | 8 | 5 | 14 |
| First 3.22B export | 96 | Other pair | 224 | 0 | 27 | 3 | 21 | 0 | 8 | 5 | 6 |
| First 3.22B export | 384 | Own | 210 | – | 126 | 56 | 6 | 0 | 0 | 0 | 5 |
| First 3.22B export | 384 | Paired | 210 | 4 | 10 | 1 | 122 | 53 | 118 | 2 | 7 |
| First 3.22B export | 384 | Other pair | 210 | 0 | 8 | 1 | 30 | 12 | 27 | 3 | 6 |
| Matched 3.43B training | 96 | Own | 224 | – | 27 | 4 | 25 | 1 | 0 | 0 | 15 |
| Matched 3.43B training | 96 | Paired | 224 | 66 | 29 | 4 | 20 | 0 | 4 | 9 | 16 |
| Matched 3.43B training | 96 | Other pair | 224 | 0 | 28 | 3 | 27 | 1 | 12 | 10 | 6 |
| Matched 3.43B training | 384 | Own | 190 | – | 116 | 50 | 6 | 0 | 0 | 0 | 7 |
| Matched 3.43B training | 384 | Paired | 190 | 8 | 13 | 0 | 107 | 42 | 102 | 1 | 7 |
| Matched 3.43B training | 384 | Other pair | 190 | 0 | 17 | 4 | 33 | 13 | 30 | 3 | 3 |
| Mixed · 3072 | 96 | Own | 224 | – | 7 | 0 | 11 | 0 | 0 | 0 | 78 |
| Mixed · 3072 | 96 | Paired | 224 | 58 | 9 | 0 | 11 | 0 | 5 | 5 | 84 |
| Mixed · 3072 | 96 | Other pair | 224 | 0 | 6 | 0 | 14 | 0 | 8 | 5 | 74 |
| Mixed · 3072 | 384 | Own | 214 | – | 38 | 9 | 20 | 0 | 0 | 0 | 18 |
| Mixed · 3072 | 384 | Paired | 214 | 0 | 16 | 0 | 40 | 9 | 28 | 8 | 19 |
| Mixed · 3072 | 384 | Other pair | 214 | 0 | 12 | 1 | 15 | 0 | 11 | 16 | 18 |

### Can the paired work reverse two correct answers?

Open counts pairs still generating both replies. Distinct requires both substitutes to change the working text on both questions. Start counts those distinct pairs answered correctly both ways with their own work. Reversed counts how many of these switched to the opposite answer in both directions when given the paired work. Control applies the same test with work from another pair. Shared counts successes on both tests. At right, Repeats counts individual substitutions that left the entire input identical. Changes counts those repeats with a different outcome category. These checks help distinguish effects of the text from changes in execution.

| Model | Work | Skill | Open | Distinct | Start | Reversed | Control | Shared | Repeats | Changes |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First 3.22B export | 96 | All | 112 | 80 | 2 | 1 | 0 | 0 | 64 | 0 |
| First 3.22B export | 96 | Arithmetic | 16 | 8 | 0 | 0 | 0 | 0 | 16 | 0 |
| First 3.22B export | 96 | Ordering | 16 | 14 | 0 | 0 | 0 | 0 | 4 | 0 |
| First 3.22B export | 96 | Coordinates | 16 | 12 | 0 | 0 | 0 | 0 | 8 | 0 |
| First 3.22B export | 96 | Corrections | 16 | 11 | 2 | 1 | 0 | 0 | 10 | 0 |
| First 3.22B export | 96 | Logic | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| First 3.22B export | 96 | Riddles | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| First 3.22B export | 96 | Grid rule | 16 | 3 | 0 | 0 | 0 | 0 | 26 | 0 |
| First 3.22B export | 384 | All | 105 | 103 | 56 | 53 | 8 | 8 | 4 | 0 |
| First 3.22B export | 384 | Arithmetic | 16 | 16 | 16 | 16 | 0 | 0 | 0 | 0 |
| First 3.22B export | 384 | Ordering | 16 | 16 | 8 | 7 | 0 | 0 | 0 | 0 |
| First 3.22B export | 384 | Coordinates | 15 | 15 | 13 | 13 | 0 | 0 | 0 | 0 |
| First 3.22B export | 384 | Corrections | 16 | 16 | 12 | 12 | 8 | 8 | 0 | 0 |
| First 3.22B export | 384 | Logic | 16 | 16 | 1 | 0 | 0 | 0 | 0 | 0 |
| First 3.22B export | 384 | Riddles | 11 | 11 | 3 | 3 | 0 | 0 | 0 | 0 |
| First 3.22B export | 384 | Grid rule | 15 | 13 | 3 | 2 | 0 | 0 | 4 | 0 |
| Matched 3.43B training | 96 | All | 112 | 79 | 3 | 0 | 0 | 0 | 66 | 2 |
| Matched 3.43B training | 96 | Arithmetic | 16 | 3 | 0 | 0 | 0 | 0 | 26 | 2 |
| Matched 3.43B training | 96 | Ordering | 16 | 15 | 0 | 0 | 0 | 0 | 2 | 0 |
| Matched 3.43B training | 96 | Coordinates | 16 | 7 | 0 | 0 | 0 | 0 | 18 | 0 |
| Matched 3.43B training | 96 | Corrections | 16 | 12 | 2 | 0 | 0 | 0 | 8 | 0 |
| Matched 3.43B training | 96 | Logic | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched 3.43B training | 96 | Riddles | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched 3.43B training | 96 | Grid rule | 16 | 10 | 1 | 0 | 0 | 0 | 12 | 0 |
| Matched 3.43B training | 384 | All | 95 | 91 | 50 | 41 | 9 | 9 | 8 | 0 |
| Matched 3.43B training | 384 | Arithmetic | 7 | 7 | 7 | 7 | 0 | 0 | 0 | 0 |
| Matched 3.43B training | 384 | Ordering | 16 | 16 | 10 | 5 | 0 | 0 | 0 | 0 |
| Matched 3.43B training | 384 | Coordinates | 14 | 14 | 14 | 13 | 0 | 0 | 0 | 0 |
| Matched 3.43B training | 384 | Corrections | 16 | 16 | 12 | 12 | 9 | 9 | 0 | 0 |
| Matched 3.43B training | 384 | Logic | 16 | 16 | 1 | 0 | 0 | 0 | 0 | 0 |
| Matched 3.43B training | 384 | Riddles | 10 | 10 | 2 | 2 | 0 | 0 | 0 | 0 |
| Matched 3.43B training | 384 | Grid rule | 16 | 12 | 4 | 2 | 0 | 0 | 8 | 0 |
| Mixed · 3072 | 96 | All | 112 | 83 | 0 | 0 | 0 | 0 | 58 | 0 |
| Mixed · 3072 | 96 | Arithmetic | 16 | 9 | 0 | 0 | 0 | 0 | 14 | 0 |
| Mixed · 3072 | 96 | Ordering | 16 | 13 | 0 | 0 | 0 | 0 | 6 | 0 |
| Mixed · 3072 | 96 | Coordinates | 16 | 10 | 0 | 0 | 0 | 0 | 12 | 0 |
| Mixed · 3072 | 96 | Corrections | 16 | 8 | 0 | 0 | 0 | 0 | 16 | 0 |
| Mixed · 3072 | 96 | Logic | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 96 | Riddles | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 96 | Grid rule | 16 | 11 | 0 | 0 | 0 | 0 | 10 | 0 |
| Mixed · 3072 | 384 | All | 107 | 107 | 9 | 9 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 384 | Arithmetic | 11 | 11 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 384 | Ordering | 16 | 16 | 1 | 1 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 384 | Coordinates | 16 | 16 | 8 | 8 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 384 | Corrections | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 384 | Logic | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 384 | Riddles | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixed · 3072 | 384 | Grid rule | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |

### Which layers carry a changed working prefix into the answer?

Use [two new panels](ACTIVATIONS.md#which-layers-carry-a-changed-working-prefix-into-the-answer) of arithmetic and coordinate pairs. Both 3.22B replies must reach 384 working tokens. Score the last digit after supplying the common leading digits. The original and narrower native models see the same 3.22B work. Printed means the complete answer already appeared as a number in that work. A number at the very end might be incomplete and is excluded.

Own counts questions preferring the correct last digit. Paired and Other count preferences for the opposite digit after substituting the opposite question’s work or work from another pair. A positive shift is the mean decrease in the correct digit’s advantage in logits. This forced choice measures sensitivity to the supplied text. It does not establish the ability to compute or generate the answer unaided.

| Model | Panel | Answer | Questions | Own | Paired | Other | Paired shift | Other shift |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 3.22B | 1 | All | 36 | 36 | 36 | 18 | +25.56 | +13.29 |
| 3.22B | 1 | Printed | 34 | 34 | 34 | 17 | +26.18 | +13.59 |
| 3.22B | 1 | Absent | 2 | 2 | 2 | 1 | +15.06 | +8.12 |
| 3.22B | 2 | All | 32 | 32 | 32 | 17 | +24.85 | +13.71 |
| 3.22B | 2 | Printed | 30 | 30 | 30 | 16 | +25.18 | +14.06 |
| 3.22B | 2 | Absent | 2 | 2 | 2 | 1 | +19.94 | +8.47 |
| 1.96B mixed | 1 | All | 36 | 35 | 35 | 16 | +20.44 | +10.47 |
| 1.96B mixed | 1 | Printed | 34 | 34 | 34 | 15 | +21.56 | +11.03 |
| 1.96B mixed | 1 | Absent | 2 | 1 | 1 | 1 | +1.44 | +0.91 |
| 1.96B mixed | 2 | All | 32 | 32 | 32 | 16 | +20.22 | +11.14 |
| 1.96B mixed | 2 | Printed | 30 | 30 | 30 | 16 | +20.73 | +11.73 |
| 1.96B mixed | 2 | Absent | 2 | 2 | 2 | 0 | +12.47 | +2.38 |
| Local function | 1 | All | 36 | 35 | 35 | 14 | +20.63 | +10.56 |
| Local function | 1 | Printed | 34 | 34 | 34 | 14 | +21.77 | +11.13 |
| Local function | 1 | Absent | 2 | 1 | 1 | 0 | +1.28 | +0.84 |
| Local function | 2 | All | 32 | 32 | 32 | 17 | +20.15 | +11.10 |
| Local function | 2 | Printed | 30 | 30 | 30 | 17 | +20.61 | +11.62 |
| Local function | 2 | Absent | 2 | 2 | 2 | 0 | +13.25 | +3.25 |
| Reference states | 1 | All | 36 | 35 | 35 | 17 | +21.90 | +11.14 |
| Reference states | 1 | Printed | 34 | 34 | 34 | 16 | +23.09 | +11.76 |
| Reference states | 1 | Absent | 2 | 1 | 1 | 1 | +1.53 | +0.72 |
| Reference states | 2 | All | 32 | 32 | 32 | 18 | +21.53 | +11.77 |
| Reference states | 2 | Printed | 30 | 30 | 30 | 17 | +22.11 | +12.42 |
| Reference states | 2 | Absent | 2 | 2 | 2 | 1 | +12.78 | +2.09 |

Replace only the indicated outputs at the response markers and common leading digits. Work and question tokens stay fixed. Attention and feed-forward (MLP) are tested separately in each layer range. The strongest regional mean shift on panel 1 of the 3.22B model was late attention. The interval column follows that single site across all models, resampling whole pairs 2,000 times. Panel 2 tests the selection on separate examples. Effects may interact and cannot be added.

| Model | Panel | Pairs | Early attention | Early MLP | Middle attention | Middle MLP | Late attention | Late MLP | All attention | All MLP | Selected 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B | 1 | 18 | -0.02 | -0.01 | +0.57 | +0.10 | +25.80 | +16.83 | +25.56 | +16.91 | +24.24 to +26.93 |
| 3.22B | 2 | 16 | -0.00 | -0.05 | +1.32 | +0.65 | +24.55 | +16.09 | +24.85 | +16.13 | +22.65 to +26.10 |
| 1.96B mixed | 1 | 18 | +0.00 | +0.06 | +0.39 | +0.28 | +20.45 | +13.80 | +20.44 | +13.87 | +17.56 to +22.54 |
| 1.96B mixed | 2 | 16 | +0.06 | +0.13 | +0.84 | +0.39 | +20.07 | +13.56 | +20.22 | +13.76 | +17.78 to +22.08 |
| Local function | 1 | 18 | -0.01 | +0.05 | +0.40 | +0.27 | +20.65 | +13.89 | +20.63 | +13.95 | +17.78 to +22.64 |
| Local function | 2 | 16 | +0.09 | +0.10 | +0.95 | +0.42 | +20.03 | +13.41 | +20.15 | +13.63 | +17.77 to +22.01 |
| Reference states | 1 | 18 | -0.02 | +0.05 | +0.42 | +0.27 | +21.86 | +14.95 | +21.90 | +15.03 | +18.85 to +23.98 |
| Reference states | 2 | 16 | +0.06 | +0.12 | +0.80 | +0.46 | +21.39 | +14.63 | +21.53 | +14.83 | +19.17 to +23.40 |

### Where does compression change the response to a premise?

Both questions see the same partial work. The reference is the 3.22B model. Small is the unedited 1.96B model. Each substitution restores four larger feed-forward blocks. We [rank the blocks](ACTIVATIONS.md#can-the-smaller-model-respond-to-a-premise-while-it-works) on eight pairs and repeat the joint interventions on 16 others. These temporary restorations add parameters.

Focus measures the error in the change of next-token probabilities at up to four positions most sensitive to the premise in the reference model. All measures that error across every sampled position. TV is the mean distance from the reference distribution on each question. Lower is better for all three. Gain is 100 times the reduction in focus error. Improved counts pairs with positive gain. Exploratory intervals resample complete pairs 2,000 times.

| Panel | Intervention | Layers | Pairs | Focus | All | TV | Gain | Improved | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Discovery | small | – | 8 | 0.02943 | 0.00644 | 0.08307 | +0.00 | 0 | – |
| Discovery | selected | 13, 11, 10, 16 | 8 | 0.02514 | 0.00585 | 0.07662 | +0.43 | 4 | -0.12 to +1.17 |
| Discovery | weak | 12, 2, 25, 22 | 8 | 0.02711 | 0.00645 | 0.06862 | +0.23 | 5 | -0.24 to +0.81 |
| Discovery | random | 6, 14, 3, 18 | 8 | 0.02426 | 0.00558 | 0.07626 | +0.52 | 5 | -0.14 to +1.36 |
| Repeat | small | – | 16 | 0.02811 | 0.00716 | 0.14004 | +0.00 | 0 | – |
| Repeat | selected | 13, 11, 10, 16 | 16 | 0.02410 | 0.00641 | 0.12683 | +0.40 | 10 | +0.09 to +0.73 |
| Repeat | weak | 12, 2, 25, 22 | 16 | 0.02317 | 0.00641 | 0.11633 | +0.49 | 12 | +0.14 to +0.90 |
| Repeat | random | 6, 14, 3, 18 | 16 | 0.02744 | 0.00749 | 0.12798 | +0.07 | 13 | -0.36 to +0.38 |

How much does the selected restoration improve on the other placements on the repeat panel?

| Comparison | Gain | Improved /16 | 95% interval |
|---|---:|---:|---:|
| Selected vs weak | -0.09 | 6 | -0.36 to +0.20 |
| Selected vs random | +0.33 | 9 | -0.09 to +0.89 |

These exploratory breakdowns use unscaled focus errors. On the repeat panel, a positive reduction means the restored model came closer to the response of the 3.22B model. Each row contains only four pairs.

| Repeat skill | Pairs | Prior error | Selected reduction | Weak reduction | Random reduction |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 4 | 0.01113 | +0.00113 | -0.00015 | +0.00195 |
| Ordering | 4 | 0.05832 | +0.01345 | +0.01143 | +0.00455 |
| Coordinates | 4 | 0.01041 | +0.00033 | +0.00110 | +0.00074 |
| Corrections | 4 | 0.03258 | +0.00113 | +0.00738 | -0.00455 |

On the discovery panel, how closely did the separate reductions predict the joint result? The distance calculation is nonlinear. A mismatch alone cannot establish an interaction in the model.

| Layers | Sum of four reductions | Observed joint reduction |
|---|---:|---:|
| selected | +0.01076 | +0.00429 |
| weak | -0.00011 | +0.00232 |
| random | +0.00691 | +0.00517 |

### Did the fixed-size edit recover the response to a changed premise?

The [four updates](ACTIVATIONS.md#can-a-fixed-size-update-recover-that-response) use the same 48 training pairs. Paired and ordinary use the selected sites. Weak and random use the paired objective at their respective sites. Results cover 16 other pairs after merging and reloading each BF16 file. These measurements use supplied partial work. Only the autonomous checks can establish whether generation improved.

| Update | Focus | All | TV | Gain | Improved /16 | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.02108 | 0.00584 | 0.14205 | +0.00 | 0 | – |
| paired | 0.02127 | 0.00589 | 0.11609 | -0.02 | 7 | -0.24 to +0.24 |
| ordinary | 0.02104 | 0.00570 | 0.11527 | +0.00 | 8 | -0.21 to +0.27 |
| weak | 0.01932 | 0.00567 | 0.12333 | +0.18 | 9 | -0.12 to +0.49 |
| random | 0.02031 | 0.00590 | 0.11733 | +0.08 | 6 | -0.17 to +0.38 |

On how many pairs did matching the overall distribution also improve the response to the changed premise? Both and neither refer to strictly lower errors on the same pair. This breakdown is exploratory.

| Update | Both | TV only | Focus only | Neither |
|---|---:|---:|---:|---:|
| paired | 7 | 9 | 0 | 0 |
| ordinary | 8 | 8 | 0 | 0 |
| weak | 8 | 6 | 1 | 1 |
| random | 6 | 10 | 0 | 0 |

Does the paired fit on selected layers improve on each control? The gain uses the same scale as above. A positive value favors the paired fit. The intervals resample 16 pairs, with no adjustment for multiple comparisons.

| Compared with | Gain | Improved /16 | 95% interval |
|---|---:|---:|---:|
| ordinary | -0.02 | 6 | -0.14 to +0.09 |
| weak | -0.20 | 6 | -0.44 to +0.03 |
| random | -0.10 | 5 | -0.25 to +0.05 |

### What survives the conditional update after Q4 export?

Each short test compares against the original 1.96B Q4 export. Read supplies both records. Search requires the model to choose the records independently.

| Update | Test | Prior | After | Kept | Lost | New |
|---|---|---:|---:|---:|---:|---:|
| paired | Routes | 12 | 7 | 7 | 5 | 0 |
| paired | Read | 3 | 3 | 3 | 0 | 0 |
| paired | Search | 0 | 0 | 0 | 0 | 0 |
| paired | Search with example | 0 | 0 | 0 | 0 | 0 |
| paired | Short pairs | 2 | 2 | 1 | 1 | 1 |
| ordinary | Routes | 12 | 8 | 8 | 4 | 0 |
| ordinary | Read | 3 | 4 | 3 | 0 | 1 |
| ordinary | Search | 0 | 0 | 0 | 0 | 0 |
| ordinary | Search with example | 0 | 0 | 0 | 0 | 0 |
| ordinary | Short pairs | 2 | 2 | 1 | 1 | 1 |
| weak | Routes | 12 | 4 | 4 | 8 | 0 |
| weak | Read | 3 | 11 | 0 | 3 | 11 |
| weak | Search | 0 | 0 | 0 | 0 | 0 |
| weak | Search with example | 0 | 0 | 0 | 0 | 0 |
| weak | Short pairs | 2 | 1 | 1 | 1 | 0 |
| random | Routes | 12 | 10 | 9 | 3 | 1 |
| random | Read | 3 | 1 | 1 | 2 | 0 |
| random | Search | 0 | 0 | 0 | 0 | 0 |
| random | Search with example | 0 | 0 | 0 | 0 | 0 |
| random | Short pairs | 2 | 1 | 1 | 1 | 0 |

Both exports use the live deadline on the 112 pairs and 24 games. Missed counts successes of the 120B teacher the edited file lost. Seconds cover generation calls. GPU memory sums model, compute and cache buffers.

| Update | Bytes | Pairs kept | Lost | New | Missed | Games kept | Lost | New | Missed | Seconds | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paired | 1,255,136,160 | 3 | 6 | 6 | 86 | 0 | 0 | 0 | 24 | 256.0 | 3,097 |

| Update | Skill | Kept | Lost | New | Missed | Teacher solved and lost | Teacher solved and gained |
|---|---|---:|---:|---:|---:|---:|---:|
| paired | Arithmetic | 0 | 0 | 0 | 16 | 0 | 0 |
| paired | Ordering | 0 | 1 | 0 | 16 | 1 | 0 |
| paired | Coordinates | 3 | 4 | 5 | 8 | 4 | 5 |
| paired | Corrections | 0 | 1 | 1 | 15 | 1 | 1 |
| paired | Logic | 0 | 0 | 0 | 14 | 0 | 0 |
| paired | Riddles | 0 | 0 | 0 | 14 | 0 | 0 |
| paired | Grid rule | 0 | 0 | 0 | 3 | 0 | 0 |
| paired | Switch game | 0 | 0 | 0 | 24 | 0 | 0 |

### Do the four restorations combine as expected?

Repeat the frozen groups on 16 new pairs. Sum adds the four separate improvements. Logits adds changes to the full vocabulary scores before computing the improvement. Joint measures all four restorations at once. Extra is joint minus logits, with an exploratory interval resampling whole pairs. This comparison allows nonlinearities in the scoring rule itself.

Gap measures total variation between the joint and predicted distributions over all sampled positions. Reverse measures the error caused by narrowing only those four blocks in the 3.22B reference. Every number in the table is multiplied by 100. The temporary substitutions do not measure independent deployment.

| Layers | Sum | Logits | Joint | Extra | 95% interval | Gap | Reverse |
|---|---:|---:|---:|---:|---:|---:|---:|
| selected | -0.020 | -1.143 | +0.011 | +1.154 | +0.76 to +1.57 | 3.330 | 2.255 |
| weak | +0.237 | -0.879 | +0.300 | +1.180 | +0.82 to +1.55 | 2.330 | 2.224 |
| random | +0.186 | -0.651 | +0.088 | +0.740 | +0.34 to +1.16 | 2.760 | 1.889 |

### Does a printed answer drive the final decision?

Each new panel begins with 48 questions. Include only those where the 3.22B model is still working after 384 tokens and the correct number appears in full. Both readers get that same prefix. In the changed version, all complete occurrences of that number become the answer to the paired question. Each reader then supplies its entire answer. Switch counts a previously correct answer that became its counterpart. Matched restricts this comparison to cases where we can alter the same number of other digits instead. Control counts switches for those unrelated changes.

The last three columns use a separate assisted test. We supply the common leading digits, measure the change in the correct digit’s advantage, then measure the effects of swapping only late or early attention outputs. [See the design](ACTIVATIONS.md#is-the-late-attention-effect-just-reading-a-printed-answer).

| Reader | Panel | Subset | Cases | Right | Changed right | Switch | Control | Logit shift | Late | Early |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B | 1 | All | 25 | 25 | 0 | 25 | – | +21.24 | +21.17 | +0.03 |
| 3.22B | 1 | Matched | 20 | 20 | 0 | 20 | 0 | +21.16 | +21.12 | +0.02 |
| 1.96B mixed | 1 | All | 25 | 25 | 0 | 25 | – | +18.65 | +18.51 | -0.00 |
| 1.96B mixed | 1 | Matched | 20 | 20 | 0 | 20 | 0 | +18.93 | +18.79 | -0.01 |
| 3.22B | 2 | All | 45 | 45 | 2 | 43 | – | +21.12 | +20.99 | -0.00 |
| 3.22B | 2 | Matched | 25 | 25 | 1 | 24 | 0 | +21.34 | +21.21 | +0.01 |
| 1.96B mixed | 2 | All | 45 | 43 | 2 | 41 | – | +17.75 | +17.61 | -0.01 |
| 1.96B mixed | 2 | Matched | 25 | 25 | 1 | 24 | 0 | +18.14 | +17.95 | -0.01 |

What happens on the same examples? Restrict to matched cases that both readers answered correctly before editing. The next four columns partition switches to the paired answer. Target only means the answer switched when the number changed and did not switch under the control. Shared counts the same target-only cases in both readers. Neither includes any other wrong answers. This conditional subset cannot estimate autonomous accuracy.

| Panel | Reader | Both right | Target only | Control only | Both changes | Neither | Shared |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 3.22B | 20 | 20 | 0 | 0 | 0 | 20 |
| 1 | 1.96B mixed | 20 | 20 | 0 | 0 | 0 | 20 |
| 2 | 3.22B | 25 | 24 | 0 | 0 | 1 | 24 |
| 2 | 1.96B mixed | 25 | 24 | 0 | 0 | 1 | 24 |
| Both | 3.22B | 45 | 44 | 0 | 0 | 1 | 44 |
| Both | 1.96B mixed | 45 | 44 | 0 | 0 | 1 | 44 |

## Can the student carry a result into a second step?

Follow two shuffled tables from a station through a box to a gate. For each problem we change the starting alphabet, the box reached and the final table independently. The eight versions include two distinct ways to the same box. The two final tables have no gate letters in common.

The free test changes the story to parcels, lockers and exits. A second test keeps the original wording and adds a depot, requiring three steps. No answers, interventions or tools are provided at test time. A pair requires two correct letters when changing just the start. All requires all eight versions. Invalid counts finished replies outside the four possible outputs. Cut counts timeouts. The 120B teacher gets either 24 or 768 tokens and the direct students get 24.

Lost counts pairs the student missed against the teacher in each mode. These tests use new families. They do not establish general reasoning equivalence.

| Panel | Model | Right | Pairs | All | Invalid | Cut | Lost, direct | Lost, deliberating |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 120B direct | 174/384 | 44/192 | 0/48 | 0 | 0 | – | – |
| Training | 120B deliberating | 384/384 | 192/192 | 48/48 | 0 | 0 | – | – |
| New wording | 120B direct | 104/192 | 24/96 | 0/24 | 0 | 0 | – | – |
| New wording | 120B deliberating | 192/192 | 96/96 | 24/24 | 0 | 0 | – | – |
| New wording | Starting model · 1917 | 192/192 | 96/96 | 24/24 | 0 | 0 | 0 | 0 |
| New wording | Key, exchange · 1917 | 192/192 | 96/96 | 24/24 | 0 | 0 | 0 | 0 |
| New wording | Key, ordinary · 1917 | 192/192 | 96/96 | 24/24 | 0 | 0 | 0 | 0 |
| Three steps | 120B direct | 48/128 | 5/64 | 0/16 | 0 | 0 | – | – |
| Three steps | 120B deliberating | 128/128 | 64/64 | 16/16 | 0 | 0 | – | – |
| Three steps | Starting model · 1917 | 122/128 | 58/64 | 13/16 | 0 | 0 | 0 | 6 |
| Three steps | Key, exchange · 1917 | 122/128 | 58/64 | 11/16 | 2 | 0 | 0 | 6 |
| Three steps | Key, ordinary · 1917 | 127/128 | 63/64 | 15/16 | 0 | 0 | 0 | 1 |

Each comparison counts complete pairs gained or lost by X against Y. The 95% interval resamples whole families 2,000 times.

| Seed | Panel | X | Y | Gained | Lost | Net pp | 95% interval |
|---|---|---|---|---:|---:|---:|---|
| 1917 | New wording | Key, exchange | Starting model | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | New wording | Key, exchange | Key, ordinary | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Three steps | Key, exchange | Starting model | 4 | 4 | +0.00 | -6.25 to +7.81 |
| 1917 | Three steps | Key, exchange | Key, ordinary | 1 | 6 | -7.81 | -15.62 to -1.56 |

### Which training answers does deliberation change?

These are training targets from the same 120B teacher. A correction turns a wrong direct answer into a right one. A regression does the reverse. The next two columns separate identical mistakes from different mistakes. Teacher fits exclude a prompt if either reply fails to finish with a single uppercase letter. Generated token totals include excluded replies. These counts measure the quality and cost of supervision. Transfer requires independent student tests.

| Training task | Both right | Corrections | Regressions | Same mistake | Different mistakes | Excluded | Direct tokens | Deliberating tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Two tables | 174 | 210 | 0 | 0 | 0 | 0 | 768 | 51699 |
| Six tables · step 2 | 76 | 20 | 0 | 0 | 0 | 0 | 192 | 15187 |
| Six tables · step 4 | 34 | 62 | 0 | 0 | 0 | 0 | 192 | 16555 |
| Six tables · step 6 | 32 | 64 | 0 | 0 | 0 | 0 | 192 | 18053 |

### What moves when the intermediate state changes?

We replace the four token states at the end of the first question, before the model has seen the final table. The donor uses a different starting alphabet and output table. Compare a donor reaching the same box with a donor reaching a different box. The recipient still needs its own table. Copying the donor’s final answer always fails.

The margin is the original correct gate logit minus the alternative gate logit. Clean uses no intervention. Same and Changed use the two donors. Effect is Same minus Changed. A positive effect indicates sensitivity to the changed start. A switch requires a positive margin for Same and a negative one for Changed. This two-letter comparison cannot establish which token the model would actually generate.

We select the strongest signed effect and the remaining effect closest to zero on 12 discovery families. We measure the frozen choices on 16 other families. Intervals resample those families, with eight prompts kept together. Layers start at zero. The first scan measures the starting model. Edited rows require a separate reload.

| Model | Site | Layer | Clean | Same | Changed | Effect | 95% interval | Switch /128 |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Starting model · 1917 | selected | 16 | +18.082 | +18.016 | +17.992 | +0.024 | +0.01 to +0.04 | 0 |
| Starting model · 1917 | weak | 22 | +18.082 | +18.080 | +18.088 | -0.009 | -0.02 to +0.00 | 0 |
| Key, exchange · 1917 | selected | 16 | +3.485 | +1.947 | +1.222 | +0.726 | +0.35 to +1.09 | 10 |
| Key, exchange · 1917 | weak | 22 | +3.485 | +3.491 | +3.492 | -0.001 | -0.01 to +0.01 | 0 |
| Key, ordinary · 1917 | selected | 16 | +18.947 | +18.931 | +18.929 | +0.002 | -0.01 to +0.01 | 0 |
| Key, ordinary · 1917 | weak | 22 | +18.947 | +18.950 | +18.961 | -0.011 | -0.02 to +0.00 | 0 |

| Discovery seed | Layer | Effect |
|---|---:|---:|
| 1917 | 4 | +0.011 |
| 1917 | 7 | +0.002 |
| 1917 | 10 | -0.008 |
| 1917 | 13 | +0.033 |
| 1917 | 16 | +0.038 |
| 1917 | 19 | +0.018 |
| 1917 | 22 | +0.001 |

The fits edit query and value weights in the same six layers. Each training batch contains two eight-prompt families. Exchange moves the intermediate states in one family and trains against the answer for the resulting combination. Ordinary training presents the same labels without moving states. Same box changes the donor alphabet but preserves the intermediate answer. The weak site changes only the layer of the exchange. Key uses answers from the generator. The teacher fits use the same prompts with single-letter replies from both modes, including errors. [Protocol and checks](ACTIVATIONS.md).

### Can the model stop after the requested number of steps?

This follow-up uses 24 fresh sets of six tables because the original two-step test was at ceiling. We show the same tables for all three depths. Change the starting letter and the requested number of steps independently. Right counts exact replies out of 72 per depth. All requires all three starts on a set. Lost counts sets solved by the teacher and missed by the student.

Each stage has three unique letters. Other start means the response belongs to the requested stage but to a different route. Early and Late mean a letter on the correct route at an earlier or later stage. Both means a different route and stage. Outside includes other replies. Cut counts unfinished replies. These are properties of the final letters. They do not identify how the answer was computed.

| Model | Mode | Steps | Right | All /24 | Other start | Early | Late | Both | Outside | Cut | Lost, direct | Lost, deliberating |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | direct | 2 | 54 | 11 | 17 | 0 | 1 | 0 | 0 | 0 | – | – |
| 120B | direct | 4 | 23 | 0 | 49 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | direct | 6 | 24 | 0 | 48 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | deliberating | 2 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | deliberating | 4 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | deliberating | 6 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | – | – |
| Starting model · 1917 | direct | 2 | 33 | 4 | 0 | 39 | 0 | 0 | 0 | 0 | 9 | 20 |
| Starting model · 1917 | direct | 4 | 1 | 0 | 0 | 71 | 0 | 0 | 0 | 0 | 0 | 24 |
| Starting model · 1917 | direct | 6 | 2 | 0 | 4 | 66 | 0 | 0 | 0 | 0 | 0 | 24 |
| Key, exchange · 1917 | direct | 2 | 51 | 10 | 0 | 19 | 2 | 0 | 0 | 0 | 5 | 14 |
| Key, exchange · 1917 | direct | 4 | 0 | 0 | 0 | 72 | 0 | 0 | 0 | 0 | 0 | 24 |
| Key, exchange · 1917 | direct | 6 | 4 | 0 | 4 | 64 | 0 | 0 | 0 | 0 | 0 | 24 |
| Key, ordinary · 1917 | direct | 2 | 48 | 9 | 0 | 24 | 0 | 0 | 0 | 0 | 5 | 15 |
| Key, ordinary · 1917 | direct | 4 | 0 | 0 | 0 | 72 | 0 | 0 | 0 | 0 | 0 | 24 |
| Key, ordinary · 1917 | direct | 6 | 0 | 0 | 0 | 72 | 0 | 0 | 0 | 0 | 0 | 24 |

Changes compare complete sets at a fixed depth. The 95% intervals resample whole sets 2,000 times. An identical score on these sets does not establish equivalence.

| Seed | X | Y | Steps | Gained | Lost | Net pp | 95% interval |
|---|---|---|---:|---:|---:|---:|---|
| 1917 | Key, exchange | Key, ordinary | 2 | 4 | 3 | +4.17 | -16.67 to +25.00 |
| 1917 | Key, exchange | Key, ordinary | 4 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Key, exchange | Key, ordinary | 6 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Key, exchange | Starting model | 2 | 7 | 1 | +25.00 | +4.17 to +45.83 |
| 1917 | Key, exchange | Starting model | 4 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Key, exchange | Starting model | 6 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Key, ordinary | Starting model | 2 | 5 | 0 | +20.83 | +8.33 to +37.50 |
| 1917 | Key, ordinary | Starting model | 4 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Key, ordinary | Starting model | 6 | 0 | 0 | +0.00 | +0.00 to +0.00 |

### Does revisiting six layers help complete the route?

Change just the requested step count. At the last prompt token, replace the residual update across six layers with the update from the altered prompt. Measure how far the preference shifts from the original answer toward the other answer. Repeat with only the starting letter changed. Use all six ordered switches per factor, holding the other factor fixed. The strongest mean step effect on 12 separate sets picks a window for replication on 16 new sets. The second seed keeps the first choice.

Repeat adds a second pass with one quarter of the residual update. Full repeats at normal strength. Boost scales the original update of each layer by 1.25 without revisiting. Repeated passes use 32 layer visits and the other conditions use 26. Each visit has its own cache. These are the same weights throughout. The generation comparison reuses the development questions where early stopping was observed.

Step and Start measure changes in the logit margin. The paired difference is the chosen window’s step effect minus the row’s effect on the same replication sets. Intervals use 2,000 whole-set bootstrap samples.

| Seed | Window | Chosen | Step discovery | Step replication | 95% interval | Paired difference 95% interval | Start replication | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1917 | 4–9 | No | +0.136 | +0.117 | +0.09 to +0.14 | +2.40 to +3.99 | -0.005 | -0.02 to +0.01 |
| 1917 | 10–15 | No | +1.682 | +2.566 | +1.92 to +3.20 | +0.55 to +0.96 | +9.820 | +8.84 to +10.84 |
| 1917 | 16–21 | Yes | +2.604 | +3.320 | +2.50 to +4.11 | – | +10.578 | +9.54 to +11.62 |

| Seed | First layer | Layout | Steps | Right /72 | All /24 | Other start | Early | Late | Both | Outside | Cut | Sets gained | Sets lost |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1917 | – | ordinary | 2 | 33 | 4 | 0 | 39 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | – | ordinary | 4 | 1 | 0 | 0 | 71 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | – | ordinary | 6 | 2 | 0 | 4 | 66 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 4 | repeat | 2 | 41 | 5 | 0 | 31 | 0 | 0 | 0 | 0 | 1 | 0 |
| 1917 | 4 | repeat | 4 | 1 | 0 | 0 | 71 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 4 | repeat | 6 | 8 | 0 | 18 | 45 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1917 | 4 | full | 2 | 48 | 8 | 1 | 23 | 0 | 0 | 0 | 0 | 4 | 0 |
| 1917 | 4 | full | 4 | 1 | 0 | 0 | 70 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1917 | 4 | full | 6 | 3 | 0 | 6 | 63 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 4 | boost | 2 | 28 | 3 | 0 | 43 | 0 | 1 | 0 | 0 | 0 | 1 |
| 1917 | 4 | boost | 4 | 0 | 0 | 0 | 71 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1917 | 4 | boost | 6 | 0 | 0 | 1 | 69 | 0 | 2 | 0 | 0 | 0 | 0 |
| 1917 | 10 | repeat | 2 | 25 | 3 | 0 | 47 | 0 | 0 | 0 | 0 | 0 | 1 |
| 1917 | 10 | repeat | 4 | 1 | 0 | 0 | 71 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 10 | repeat | 6 | 9 | 0 | 27 | 36 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 10 | full | 2 | 3 | 0 | 0 | 69 | 0 | 0 | 0 | 0 | 0 | 4 |
| 1917 | 10 | full | 4 | 4 | 0 | 0 | 67 | 1 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 10 | full | 6 | 16 | 0 | 35 | 21 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 10 | boost | 2 | 11 | 0 | 0 | 60 | 1 | 0 | 0 | 0 | 0 | 4 |
| 1917 | 10 | boost | 4 | 0 | 0 | 0 | 71 | 0 | 1 | 0 | 0 | 0 | 0 |
| 1917 | 10 | boost | 6 | 0 | 0 | 0 | 69 | 0 | 3 | 0 | 0 | 0 | 0 |
| 1917 | 16 | repeat | 2 | 28 | 3 | 0 | 44 | 0 | 0 | 0 | 0 | 0 | 1 |
| 1917 | 16 | repeat | 4 | 1 | 0 | 0 | 71 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 16 | repeat | 6 | 4 | 0 | 5 | 63 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 16 | full | 2 | 11 | 0 | 0 | 61 | 0 | 0 | 0 | 0 | 0 | 4 |
| 1917 | 16 | full | 4 | 0 | 0 | 0 | 70 | 0 | 0 | 2 | 0 | 0 | 0 |
| 1917 | 16 | full | 6 | 2 | 0 | 4 | 43 | 0 | 0 | 23 | 0 | 0 | 0 |
| 1917 | 16 | boost | 2 | 38 | 4 | 0 | 33 | 1 | 0 | 0 | 0 | 1 | 1 |
| 1917 | 16 | boost | 4 | 1 | 0 | 0 | 71 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1917 | 16 | boost | 6 | 5 | 0 | 9 | 57 | 0 | 1 | 0 | 0 | 0 | 0 |

### Do the answers still depend on the starting letter?

Hold the answers and the requested step fixed. Reassign the three starts in all six possible ways within each table set. A letter at the right step scores once in three assignments on average. Other replies always score zero. Shuffled is this exact mean count. Excess is the actual accuracy minus that reference in percentage points over all 72 questions. The 95% intervals resample whole sets 2,000 times. This diagnostic uses the existing trials.

One, Two and Three count sets where all three answers landed at the requested step, grouped by the number of distinct replies. Even three different replies can be in the wrong order. These rows compare all three teacher depths with the six-step student trials on the original development wording.

| Wording | Model | Mode | Steps | At step | Right | Shuffled | Excess pp | 95% interval | One | Two | Three |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Original | 120B | direct | 2 | 71 | 54 | 23.7 | +42.13 | +31.94 to +51.85 | 5 | 7 | 11 |
| Original | 120B | direct | 4 | 72 | 23 | 24.0 | -1.39 | -8.33 to +5.56 | 15 | 8 | 1 |
| Original | 120B | direct | 6 | 72 | 24 | 24.0 | +0.00 | -4.17 to +4.17 | 22 | 2 | 0 |
| Original | 120B | deliberating | 2 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| Original | 120B | deliberating | 4 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| Original | 120B | deliberating | 6 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| Original | Starting model · 1917 | ordinary | 6 | 6 | 2 | 2.0 | +0.00 | -2.78 to +2.78 | 0 | 0 | 0 |
| Original | Starting model · 1917 | repeat at 4 | 6 | 26 | 8 | 8.7 | -0.93 | -8.33 to +6.02 | 0 | 0 | 0 |
| Original | Starting model · 1917 | full at 4 | 6 | 9 | 3 | 3.0 | +0.00 | -3.70 to +3.70 | 0 | 0 | 0 |
| Original | Starting model · 1917 | boost at 4 | 6 | 1 | 0 | 0.3 | -0.46 | -1.39 to +0.00 | 0 | 0 | 0 |
| Original | Starting model · 1917 | repeat at 10 | 6 | 36 | 9 | 12.0 | -4.17 | -10.19 to +1.39 | 0 | 2 | 0 |
| Original | Starting model · 1917 | full at 10 | 6 | 51 | 16 | 17.0 | -1.39 | -7.87 to +5.09 | 5 | 4 | 0 |
| Original | Starting model · 1917 | boost at 10 | 6 | 0 | 0 | 0.0 | +0.00 | +0.00 to +0.00 | 0 | 0 | 0 |
| Original | Starting model · 1917 | repeat at 16 | 6 | 9 | 4 | 3.0 | +1.39 | -2.31 to +5.56 | 0 | 0 | 0 |
| Original | Starting model · 1917 | full at 16 | 6 | 6 | 2 | 2.0 | +0.00 | -3.24 to +3.70 | 0 | 0 | 0 |
| Original | Starting model · 1917 | boost at 16 | 6 | 14 | 5 | 4.7 | +0.46 | -4.17 to +5.09 | 0 | 0 | 0 |

### Does the teacher transfer to a new stopping point?

We withhold 24 new table sets and change the wording. Each row measures 72 questions. All requires three correct replies for a set. Other start counts answers at the requested step on the wrong route. Early and Late require the right route. Both counts an error on both route and step. Only steps two, four and six appear in the teacher prompts used for training. Both fits labeled even and odd stops also practice step five. The remaining fits with these teacher prompts omit it. Losses count complete sets solved by the direct or deliberating 120B teacher and missed by a student on the same questions.

The two [relabeling conditions](ACTIVATIONS.md#can-we-change-the-requested-stop-and-keep-the-teacher-answer) each replace one of three copies of the examples with a matched version. Both relabel intermediate letters and shuffle entries. Even and odd stops moves the starting point forward one step, subtracts one from the request and appends an irrelevant table. Even stops, relabeled keeps the original step counts. Both retain the same teacher labels. These follow-ups use a development panel that informed the design.

The 2.45B fits update the query and value projections at six consecutive layers. Every ordinary run uses 26 visits. Repeat uses 32, sharing the same parameters and scaling the extra residual updates by one quarter. The repeated training variant uses those extra visits during fitting. All saved models run both ways. Reasoning and public tool checks on these exports use the ordinary one-pass setting.

Three additional fits keep the same final answers. At the second and fourth layers of the selected window, we ask the frozen output projection to predict a letter on longer problems. Compare the teacher’s earlier answers for the same start, earlier answers for the next start and an extra copy of the final answer. We remove the two readouts before generation. [Intervention details](ACTIVATIONS.md).

On 288 of 288 training prompts, both teacher modes produced individual capital letters. They differed 146 times. The deliberating teacher matched the answer key 288 times. The two teacher fits keep their respective mistakes. Key supervision replaces only the target.

The deliberating teacher and the key provided identical training labels. These final letters alone cannot tell us whether a student learned the teacher’s procedure. The key run at the same layers tests repeatability.

| Fit | Mode | Steps | Right | All /24 | Other start | Early | Late | Both | Outside | Cut | Lost, direct | Lost, deliberating |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | direct | 2 | 61 | 15 | 11 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | direct | 4 | 27 | 0 | 45 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | direct | 5 | 27 | 0 | 45 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | direct | 6 | 23 | 0 | 49 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | deliberating | 2 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | deliberating | 4 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | deliberating | 5 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | – | – |
| 120B | deliberating | 6 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | – | – |
| Starting model · 1917 | plain | 2 | 58 | 13 | 4 | 3 | 7 | 0 | 0 | 0 | 5 | 11 |
| Starting model · 1917 | plain | 4 | 23 | 0 | 1 | 35 | 6 | 7 | 0 | 0 | 0 | 24 |
| Starting model · 1917 | plain | 5 | 5 | 0 | 0 | 17 | 19 | 31 | 0 | 0 | 0 | 24 |
| Starting model · 1917 | plain | 6 | 30 | 0 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 24 |
| Starting model · 1917 | repeat | 2 | 58 | 13 | 3 | 4 | 7 | 0 | 0 | 0 | 5 | 11 |
| Starting model · 1917 | repeat | 4 | 22 | 0 | 1 | 37 | 5 | 7 | 0 | 0 | 0 | 24 |
| Starting model · 1917 | repeat | 5 | 5 | 0 | 0 | 18 | 20 | 29 | 0 | 0 | 0 | 24 |
| Starting model · 1917 | repeat | 6 | 27 | 0 | 43 | 2 | 0 | 0 | 0 | 0 | 0 | 24 |
| Deliberating answers · 1917 | plain | 2 | 54 | 12 | 4 | 0 | 14 | 0 | 0 | 0 | 8 | 12 |
| Deliberating answers · 1917 | plain | 4 | 41 | 5 | 0 | 0 | 24 | 7 | 0 | 0 | 0 | 19 |
| Deliberating answers · 1917 | plain | 5 | 2 | 0 | 0 | 1 | 46 | 23 | 0 | 0 | 0 | 24 |
| Deliberating answers · 1917 | plain | 6 | 38 | 0 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Deliberating answers · 1917 | repeat | 2 | 53 | 11 | 4 | 0 | 15 | 0 | 0 | 0 | 9 | 13 |
| Deliberating answers · 1917 | repeat | 4 | 41 | 3 | 0 | 0 | 22 | 8 | 1 | 0 | 0 | 21 |
| Deliberating answers · 1917 | repeat | 5 | 2 | 0 | 0 | 1 | 45 | 24 | 0 | 0 | 0 | 24 |
| Deliberating answers · 1917 | repeat | 6 | 36 | 0 | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Direct answers · 1917 | plain | 2 | 58 | 12 | 6 | 0 | 8 | 0 | 0 | 0 | 8 | 12 |
| Direct answers · 1917 | plain | 4 | 16 | 0 | 18 | 0 | 11 | 27 | 0 | 0 | 0 | 24 |
| Direct answers · 1917 | plain | 5 | 0 | 0 | 0 | 0 | 24 | 48 | 0 | 0 | 0 | 24 |
| Direct answers · 1917 | plain | 6 | 26 | 0 | 46 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Direct answers · 1917 | repeat | 2 | 57 | 11 | 7 | 0 | 8 | 0 | 0 | 0 | 8 | 13 |
| Direct answers · 1917 | repeat | 4 | 15 | 0 | 19 | 0 | 12 | 26 | 0 | 0 | 0 | 24 |
| Direct answers · 1917 | repeat | 5 | 0 | 0 | 0 | 0 | 26 | 46 | 0 | 0 | 0 | 24 |
| Direct answers · 1917 | repeat | 6 | 25 | 0 | 47 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Even and odd stops · 1917 | plain | 2 | 61 | 17 | 1 | 4 | 3 | 3 | 0 | 0 | 2 | 7 |
| Even and odd stops · 1917 | plain | 4 | 37 | 2 | 0 | 0 | 25 | 10 | 0 | 0 | 0 | 22 |
| Even and odd stops · 1917 | plain | 5 | 5 | 0 | 0 | 1 | 42 | 24 | 0 | 0 | 0 | 24 |
| Even and odd stops · 1917 | plain | 6 | 31 | 0 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Even and odd stops · 1917 | repeat | 2 | 60 | 15 | 1 | 5 | 3 | 3 | 0 | 0 | 4 | 9 |
| Even and odd stops · 1917 | repeat | 4 | 33 | 0 | 0 | 0 | 29 | 10 | 0 | 0 | 0 | 24 |
| Even and odd stops · 1917 | repeat | 5 | 4 | 0 | 0 | 1 | 42 | 25 | 0 | 0 | 0 | 24 |
| Even and odd stops · 1917 | repeat | 6 | 31 | 0 | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Even stops, relabeled · 1917 | plain | 2 | 62 | 16 | 4 | 0 | 6 | 0 | 0 | 0 | 4 | 8 |
| Even stops, relabeled · 1917 | plain | 4 | 47 | 7 | 0 | 0 | 16 | 9 | 0 | 0 | 0 | 17 |
| Even stops, relabeled · 1917 | plain | 5 | 2 | 0 | 0 | 1 | 47 | 22 | 0 | 0 | 0 | 24 |
| Even stops, relabeled · 1917 | plain | 6 | 38 | 1 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 23 |
| Even stops, relabeled · 1917 | repeat | 2 | 62 | 16 | 4 | 0 | 6 | 0 | 0 | 0 | 4 | 8 |
| Even stops, relabeled · 1917 | repeat | 4 | 46 | 6 | 0 | 0 | 17 | 9 | 0 | 0 | 0 | 18 |
| Even stops, relabeled · 1917 | repeat | 5 | 2 | 0 | 0 | 1 | 46 | 23 | 0 | 0 | 0 | 24 |
| Even stops, relabeled · 1917 | repeat | 6 | 38 | 1 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 23 |
| Deliberating answers, repeated training · 1917 | plain | 2 | 51 | 9 | 4 | 0 | 17 | 0 | 0 | 0 | 9 | 15 |
| Deliberating answers, repeated training · 1917 | plain | 4 | 37 | 1 | 0 | 0 | 27 | 7 | 1 | 0 | 0 | 23 |
| Deliberating answers, repeated training · 1917 | plain | 5 | 2 | 0 | 0 | 0 | 46 | 24 | 0 | 0 | 0 | 24 |
| Deliberating answers, repeated training · 1917 | plain | 6 | 37 | 0 | 35 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Deliberating answers, repeated training · 1917 | repeat | 2 | 49 | 8 | 4 | 0 | 19 | 0 | 0 | 0 | 9 | 16 |
| Deliberating answers, repeated training · 1917 | repeat | 4 | 35 | 1 | 0 | 0 | 28 | 8 | 1 | 0 | 0 | 23 |
| Deliberating answers, repeated training · 1917 | repeat | 5 | 2 | 0 | 0 | 0 | 47 | 23 | 0 | 0 | 0 | 24 |
| Deliberating answers, repeated training · 1917 | repeat | 6 | 39 | 0 | 33 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Deliberating answers, weak window · 1917 | plain | 2 | 69 | 21 | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 3 |
| Deliberating answers, weak window · 1917 | plain | 4 | 68 | 20 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 4 |
| Deliberating answers, weak window · 1917 | plain | 5 | 46 | 8 | 1 | 7 | 10 | 8 | 0 | 0 | 0 | 16 |
| Deliberating answers, weak window · 1917 | plain | 6 | 54 | 9 | 17 | 1 | 0 | 0 | 0 | 0 | 0 | 15 |
| Deliberating answers, weak window · 1917 | repeat | 2 | 70 | 22 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| Deliberating answers, weak window · 1917 | repeat | 4 | 67 | 20 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 4 |
| Deliberating answers, weak window · 1917 | repeat | 5 | 37 | 4 | 0 | 4 | 21 | 10 | 0 | 0 | 0 | 20 |
| Deliberating answers, weak window · 1917 | repeat | 6 | 53 | 11 | 18 | 1 | 0 | 0 | 0 | 0 | 0 | 13 |
| Answer keys · 1917 | plain | 2 | 54 | 12 | 4 | 0 | 14 | 0 | 0 | 0 | 8 | 12 |
| Answer keys · 1917 | plain | 4 | 41 | 5 | 0 | 0 | 24 | 7 | 0 | 0 | 0 | 19 |
| Answer keys · 1917 | plain | 5 | 2 | 0 | 0 | 1 | 46 | 23 | 0 | 0 | 0 | 24 |
| Answer keys · 1917 | plain | 6 | 38 | 0 | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Answer keys · 1917 | repeat | 2 | 53 | 11 | 4 | 0 | 15 | 0 | 0 | 0 | 9 | 13 |
| Answer keys · 1917 | repeat | 4 | 40 | 3 | 0 | 0 | 23 | 8 | 1 | 0 | 0 | 21 |
| Answer keys · 1917 | repeat | 5 | 2 | 0 | 0 | 1 | 46 | 23 | 0 | 0 | 0 | 24 |
| Answer keys · 1917 | repeat | 6 | 36 | 0 | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Early layers, direct answers · 1917 | plain | 2 | 56 | 12 | 14 | 2 | 0 | 0 | 0 | 0 | 6 | 12 |
| Early layers, direct answers · 1917 | plain | 4 | 24 | 0 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Early layers, direct answers · 1917 | plain | 5 | 12 | 0 | 22 | 0 | 11 | 27 | 0 | 0 | 0 | 24 |
| Early layers, direct answers · 1917 | plain | 6 | 22 | 0 | 50 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Early layers, direct answers · 1917 | repeat | 2 | 55 | 10 | 16 | 1 | 0 | 0 | 0 | 0 | 8 | 14 |
| Early layers, direct answers · 1917 | repeat | 4 | 23 | 0 | 48 | 0 | 0 | 1 | 0 | 0 | 0 | 24 |
| Early layers, direct answers · 1917 | repeat | 5 | 11 | 0 | 29 | 0 | 11 | 21 | 0 | 0 | 0 | 24 |
| Early layers, direct answers · 1917 | repeat | 6 | 24 | 0 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| Early layers, even and odd stops · 1917 | plain | 2 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early layers, even and odd stops · 1917 | plain | 4 | 68 | 20 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 4 |
| Early layers, even and odd stops · 1917 | plain | 5 | 64 | 17 | 2 | 6 | 0 | 0 | 0 | 0 | 0 | 7 |
| Early layers, even and odd stops · 1917 | plain | 6 | 55 | 11 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 13 |
| Early layers, even and odd stops · 1917 | repeat | 2 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early layers, even and odd stops · 1917 | repeat | 4 | 67 | 19 | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 5 |
| Early layers, even and odd stops · 1917 | repeat | 5 | 60 | 13 | 3 | 6 | 1 | 2 | 0 | 0 | 0 | 11 |
| Early layers, even and odd stops · 1917 | repeat | 6 | 50 | 9 | 22 | 0 | 0 | 0 | 0 | 0 | 0 | 15 |
| Early layers, even stops relabeled · 1917 | plain | 2 | 71 | 23 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| Early layers, even stops relabeled · 1917 | plain | 4 | 71 | 23 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| Early layers, even stops relabeled · 1917 | plain | 5 | 70 | 22 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| Early layers, even stops relabeled · 1917 | plain | 6 | 61 | 15 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 9 |
| Early layers, even stops relabeled · 1917 | repeat | 2 | 71 | 23 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| Early layers, even stops relabeled · 1917 | repeat | 4 | 72 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Early layers, even stops relabeled · 1917 | repeat | 5 | 71 | 23 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| Early layers, even stops relabeled · 1917 | repeat | 6 | 62 | 16 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |

### Which teacher successes does the one-pass student retain?

Use the same 72 questions at each depth. Shared counts answers both got right. Gained and Lost count student-only and teacher-only successes. Sets require all three starts. The difference in individual accuracy uses the student minus the teacher, with 95% intervals from 2,000 whole-set resamples. The student gets 24 tokens. Direct and deliberating teachers get 24 and 768 respectively.

| Seed | Student | Teacher | Steps | Shared | Gained | Lost | Sets gained | Sets lost | Net pp | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1917 | Starting model | direct | 2 | 51 | 7 | 10 | 3 | 5 | -4.17 | -13.89 to +5.56 |
| 1917 | Starting model | deliberating | 2 | 58 | 0 | 14 | 0 | 11 | -19.44 | -29.17 to -11.11 |
| 1917 | Starting model | direct | 4 | 6 | 17 | 21 | 0 | 0 | -5.56 | -18.06 to +6.94 |
| 1917 | Starting model | deliberating | 4 | 23 | 0 | 49 | 0 | 24 | -68.06 | -77.78 to -58.33 |
| 1917 | Starting model | direct | 5 | 1 | 4 | 26 | 0 | 0 | -30.56 | -40.28 to -20.83 |
| 1917 | Starting model | deliberating | 5 | 5 | 0 | 67 | 0 | 24 | -93.06 | -98.61 to -87.50 |
| 1917 | Starting model | direct | 6 | 10 | 20 | 13 | 0 | 0 | +9.72 | +1.39 to +18.06 |
| 1917 | Starting model | deliberating | 6 | 30 | 0 | 42 | 0 | 24 | -58.33 | -68.06 to -48.61 |
| 1917 | Deliberating answers | direct | 2 | 46 | 8 | 15 | 5 | 8 | -9.72 | -23.61 to +5.56 |
| 1917 | Deliberating answers | deliberating | 2 | 54 | 0 | 18 | 0 | 12 | -25.00 | -38.89 to -13.89 |
| 1917 | Deliberating answers | direct | 4 | 13 | 28 | 14 | 5 | 0 | +19.44 | +4.17 to +34.72 |
| 1917 | Deliberating answers | deliberating | 4 | 41 | 0 | 31 | 0 | 19 | -43.06 | -55.56 to -30.56 |
| 1917 | Deliberating answers | direct | 5 | 2 | 0 | 25 | 0 | 0 | -34.72 | -41.67 to -27.78 |
| 1917 | Deliberating answers | deliberating | 5 | 2 | 0 | 70 | 0 | 24 | -97.22 | -100.00 to -93.06 |
| 1917 | Deliberating answers | direct | 6 | 12 | 26 | 11 | 0 | 0 | +20.83 | +12.50 to +29.17 |
| 1917 | Deliberating answers | deliberating | 6 | 38 | 0 | 34 | 0 | 24 | -47.22 | -54.17 to -40.28 |
| 1917 | Direct answers | direct | 2 | 51 | 7 | 10 | 5 | 8 | -4.17 | -15.28 to +6.94 |
| 1917 | Direct answers | deliberating | 2 | 58 | 0 | 14 | 0 | 12 | -19.44 | -27.78 to -11.11 |
| 1917 | Direct answers | direct | 4 | 6 | 10 | 21 | 0 | 0 | -15.28 | -25.00 to -4.17 |
| 1917 | Direct answers | deliberating | 4 | 16 | 0 | 56 | 0 | 24 | -77.78 | -86.11 to -68.06 |
| 1917 | Direct answers | direct | 5 | 0 | 0 | 27 | 0 | 0 | -37.50 | -44.44 to -30.56 |
| 1917 | Direct answers | deliberating | 5 | 0 | 0 | 72 | 0 | 24 | -100.00 | -100.00 to -100.00 |
| 1917 | Direct answers | direct | 6 | 16 | 10 | 7 | 0 | 0 | +4.17 | -2.78 to +11.11 |
| 1917 | Direct answers | deliberating | 6 | 26 | 0 | 46 | 0 | 24 | -63.89 | -69.44 to -58.33 |
| 1917 | Even and odd stops | direct | 2 | 53 | 8 | 8 | 4 | 2 | +0.00 | -9.72 to +8.33 |
| 1917 | Even and odd stops | deliberating | 2 | 61 | 0 | 11 | 0 | 7 | -15.28 | -26.39 to -5.56 |
| 1917 | Even and odd stops | direct | 4 | 13 | 24 | 14 | 2 | 0 | +13.89 | +1.39 to +26.39 |
| 1917 | Even and odd stops | deliberating | 4 | 37 | 0 | 35 | 0 | 22 | -48.61 | -59.72 to -37.50 |
| 1917 | Even and odd stops | direct | 5 | 3 | 2 | 24 | 0 | 0 | -30.56 | -38.89 to -22.22 |
| 1917 | Even and odd stops | deliberating | 5 | 5 | 0 | 67 | 0 | 24 | -93.06 | -98.61 to -86.11 |
| 1917 | Even and odd stops | direct | 6 | 10 | 21 | 13 | 0 | 0 | +11.11 | +4.17 to +18.06 |
| 1917 | Even and odd stops | deliberating | 6 | 31 | 0 | 41 | 0 | 24 | -56.94 | -63.89 to -50.00 |
| 1917 | Even stops, relabeled | direct | 2 | 53 | 9 | 8 | 5 | 4 | +1.39 | -9.72 to +13.89 |
| 1917 | Even stops, relabeled | deliberating | 2 | 62 | 0 | 10 | 0 | 8 | -13.89 | -23.61 to -5.56 |
| 1917 | Even stops, relabeled | direct | 4 | 14 | 33 | 13 | 7 | 0 | +27.78 | +12.50 to +43.06 |
| 1917 | Even stops, relabeled | deliberating | 4 | 47 | 0 | 25 | 0 | 17 | -34.72 | -47.22 to -23.61 |
| 1917 | Even stops, relabeled | direct | 5 | 2 | 0 | 25 | 0 | 0 | -34.72 | -41.67 to -27.78 |
| 1917 | Even stops, relabeled | deliberating | 5 | 2 | 0 | 70 | 0 | 24 | -97.22 | -100.00 to -93.06 |
| 1917 | Even stops, relabeled | direct | 6 | 11 | 27 | 12 | 1 | 0 | +20.83 | +11.11 to +29.17 |
| 1917 | Even stops, relabeled | deliberating | 6 | 38 | 0 | 34 | 0 | 23 | -47.22 | -55.56 to -38.89 |
| 1917 | Deliberating answers, repeated training | direct | 2 | 44 | 7 | 17 | 3 | 9 | -13.89 | -27.78 to +0.00 |
| 1917 | Deliberating answers, repeated training | deliberating | 2 | 51 | 0 | 21 | 0 | 15 | -29.17 | -41.67 to -18.06 |
| 1917 | Deliberating answers, repeated training | direct | 4 | 13 | 24 | 14 | 1 | 0 | +13.89 | +0.00 to +26.39 |
| 1917 | Deliberating answers, repeated training | deliberating | 4 | 37 | 0 | 35 | 0 | 23 | -48.61 | -59.72 to -38.89 |
| 1917 | Deliberating answers, repeated training | direct | 5 | 2 | 0 | 25 | 0 | 0 | -34.72 | -41.67 to -27.78 |
| 1917 | Deliberating answers, repeated training | deliberating | 5 | 2 | 0 | 70 | 0 | 24 | -97.22 | -100.00 to -93.06 |
| 1917 | Deliberating answers, repeated training | direct | 6 | 13 | 24 | 10 | 0 | 0 | +19.44 | +11.11 to +27.78 |
| 1917 | Deliberating answers, repeated training | deliberating | 6 | 37 | 0 | 35 | 0 | 24 | -48.61 | -56.94 to -41.67 |
| 1917 | Deliberating answers, weak window | direct | 2 | 59 | 10 | 2 | 7 | 1 | +11.11 | +2.78 to +19.44 |
| 1917 | Deliberating answers, weak window | deliberating | 2 | 69 | 0 | 3 | 0 | 3 | -4.17 | -9.72 to +0.00 |
| 1917 | Deliberating answers, weak window | direct | 4 | 26 | 42 | 1 | 20 | 0 | +56.94 | +50.00 to +65.28 |
| 1917 | Deliberating answers, weak window | deliberating | 4 | 68 | 0 | 4 | 0 | 4 | -5.56 | -11.11 to -1.39 |
| 1917 | Deliberating answers, weak window | direct | 5 | 16 | 30 | 11 | 8 | 0 | +26.39 | +11.11 to +41.67 |
| 1917 | Deliberating answers, weak window | deliberating | 5 | 46 | 0 | 26 | 0 | 16 | -36.11 | -50.00 to -23.61 |
| 1917 | Deliberating answers, weak window | direct | 6 | 19 | 35 | 4 | 9 | 0 | +43.06 | +33.33 to +51.39 |
| 1917 | Deliberating answers, weak window | deliberating | 6 | 54 | 0 | 18 | 0 | 15 | -25.00 | -33.33 to -16.67 |
| 1917 | Answer keys | direct | 2 | 46 | 8 | 15 | 5 | 8 | -9.72 | -23.61 to +5.56 |
| 1917 | Answer keys | deliberating | 2 | 54 | 0 | 18 | 0 | 12 | -25.00 | -38.89 to -13.89 |
| 1917 | Answer keys | direct | 4 | 13 | 28 | 14 | 5 | 0 | +19.44 | +4.17 to +34.72 |
| 1917 | Answer keys | deliberating | 4 | 41 | 0 | 31 | 0 | 19 | -43.06 | -55.56 to -30.56 |
| 1917 | Answer keys | direct | 5 | 2 | 0 | 25 | 0 | 0 | -34.72 | -41.67 to -27.78 |
| 1917 | Answer keys | deliberating | 5 | 2 | 0 | 70 | 0 | 24 | -97.22 | -100.00 to -93.06 |
| 1917 | Answer keys | direct | 6 | 12 | 26 | 11 | 0 | 0 | +20.83 | +12.50 to +29.17 |
| 1917 | Answer keys | deliberating | 6 | 38 | 0 | 34 | 0 | 24 | -47.22 | -54.17 to -40.28 |
| 1917 | Early layers, direct answers | direct | 2 | 50 | 6 | 11 | 3 | 6 | -6.94 | -20.83 to +6.94 |
| 1917 | Early layers, direct answers | deliberating | 2 | 56 | 0 | 16 | 0 | 12 | -22.22 | -33.33 to -12.50 |
| 1917 | Early layers, direct answers | direct | 4 | 12 | 12 | 15 | 0 | 0 | -4.17 | -12.50 to +2.78 |
| 1917 | Early layers, direct answers | deliberating | 4 | 24 | 0 | 48 | 0 | 24 | -66.67 | -72.22 to -61.11 |
| 1917 | Early layers, direct answers | direct | 5 | 9 | 3 | 18 | 0 | 0 | -20.83 | -27.78 to -13.89 |
| 1917 | Early layers, direct answers | deliberating | 5 | 12 | 0 | 60 | 0 | 24 | -83.33 | -90.28 to -75.00 |
| 1917 | Early layers, direct answers | direct | 6 | 12 | 10 | 11 | 0 | 0 | -1.39 | -9.72 to +6.94 |
| 1917 | Early layers, direct answers | deliberating | 6 | 22 | 0 | 50 | 0 | 24 | -69.44 | -76.39 to -62.50 |
| 1917 | Early layers, even and odd stops | direct | 2 | 61 | 11 | 0 | 9 | 0 | +15.28 | +6.94 to +23.61 |
| 1917 | Early layers, even and odd stops | deliberating | 2 | 72 | 0 | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, even and odd stops | direct | 4 | 25 | 43 | 2 | 20 | 0 | +56.94 | +48.61 to +65.28 |
| 1917 | Early layers, even and odd stops | deliberating | 4 | 68 | 0 | 4 | 0 | 4 | -5.56 | -11.11 to -1.39 |
| 1917 | Early layers, even and odd stops | direct | 5 | 23 | 41 | 4 | 17 | 0 | +51.39 | +40.28 to +62.50 |
| 1917 | Early layers, even and odd stops | deliberating | 5 | 64 | 0 | 8 | 0 | 7 | -11.11 | -19.44 to -4.17 |
| 1917 | Early layers, even and odd stops | direct | 6 | 21 | 34 | 2 | 11 | 0 | +44.44 | +33.33 to +55.56 |
| 1917 | Early layers, even and odd stops | deliberating | 6 | 55 | 0 | 17 | 0 | 13 | -23.61 | -34.72 to -13.89 |
| 1917 | Early layers, even stops relabeled | direct | 2 | 61 | 10 | 0 | 8 | 0 | +13.89 | +5.56 to +22.22 |
| 1917 | Early layers, even stops relabeled | deliberating | 2 | 71 | 0 | 1 | 0 | 1 | -1.39 | -4.17 to +0.00 |
| 1917 | Early layers, even stops relabeled | direct | 4 | 26 | 45 | 1 | 23 | 0 | +61.11 | +54.17 to +68.06 |
| 1917 | Early layers, even stops relabeled | deliberating | 4 | 71 | 0 | 1 | 0 | 1 | -1.39 | -4.17 to +0.00 |
| 1917 | Early layers, even stops relabeled | direct | 5 | 26 | 44 | 1 | 22 | 0 | +59.72 | +51.39 to +68.06 |
| 1917 | Early layers, even stops relabeled | deliberating | 5 | 70 | 0 | 2 | 0 | 2 | -2.78 | -6.94 to +0.00 |
| 1917 | Early layers, even stops relabeled | direct | 6 | 21 | 40 | 2 | 15 | 0 | +52.78 | +43.06 to +61.11 |
| 1917 | Early layers, even stops relabeled | deliberating | 6 | 61 | 0 | 11 | 0 | 9 | -15.28 | -25.00 to -6.94 |

Compare X against Y at each stopping point. The first block counts individual answers and the second counts sets of three correct answers. Each 95% interval uses 2,000 whole-set resamples. These are exploratory comparisons across several depths and edits.

| Seed | X | Y | Steps | Gained | Lost | Net pp | 95% interval | Sets gained | Sets lost | Set pp | 95% interval |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| 1917 | Starting model · repeat | Starting model · plain | 2 | 1 | 1 | +0.00 | -4.17 to +4.17 | 1 | 1 | +0.00 | -12.50 to +12.50 |
| 1917 | Starting model · repeat | Starting model · plain | 4 | 1 | 2 | -1.39 | -6.94 to +2.78 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Starting model · repeat | Starting model · plain | 5 | 1 | 1 | +0.00 | -4.17 to +4.17 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Starting model · repeat | Starting model · plain | 6 | 1 | 4 | -4.17 | -9.72 to +1.39 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Deliberating answers · plain | 2 | 0 | 1 | -1.39 | -4.17 to +0.00 | 0 | 1 | -4.17 | -12.50 to +0.00 |
| 1917 | Deliberating answers · repeat | Deliberating answers · plain | 4 | 3 | 3 | +0.00 | -6.94 to +6.94 | 0 | 2 | -8.33 | -20.83 to +0.00 |
| 1917 | Deliberating answers · repeat | Deliberating answers · plain | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Deliberating answers · plain | 6 | 0 | 2 | -2.78 | -6.94 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Direct answers · repeat | Direct answers · plain | 2 | 0 | 1 | -1.39 | -4.17 to +0.00 | 0 | 1 | -4.17 | -12.50 to +0.00 |
| 1917 | Direct answers · repeat | Direct answers · plain | 4 | 1 | 2 | -1.39 | -5.56 to +2.78 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Direct answers · repeat | Direct answers · plain | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Direct answers · repeat | Direct answers · plain | 6 | 1 | 2 | -1.39 | -5.56 to +2.78 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · repeat | Even and odd stops · plain | 2 | 1 | 2 | -1.39 | -5.56 to +2.78 | 0 | 2 | -8.33 | -20.83 to +0.00 |
| 1917 | Even and odd stops · repeat | Even and odd stops · plain | 4 | 0 | 4 | -5.56 | -12.50 to +0.00 | 0 | 2 | -8.33 | -20.83 to +0.00 |
| 1917 | Even and odd stops · repeat | Even and odd stops · plain | 5 | 0 | 1 | -1.39 | -4.17 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · repeat | Even and odd stops · plain | 6 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even stops, relabeled · repeat | Even stops, relabeled · plain | 2 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even stops, relabeled · repeat | Even stops, relabeled · plain | 4 | 0 | 1 | -1.39 | -4.17 to +0.00 | 0 | 1 | -4.17 | -12.50 to +0.00 |
| 1917 | Even stops, relabeled · repeat | Even stops, relabeled · plain | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even stops, relabeled · repeat | Even stops, relabeled · plain | 6 | 1 | 1 | +0.00 | -4.17 to +4.17 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, repeated training · repeat | Deliberating answers, repeated training · plain | 2 | 1 | 3 | -2.78 | -6.94 to +0.00 | 0 | 1 | -4.17 | -12.50 to +0.00 |
| 1917 | Deliberating answers, repeated training · repeat | Deliberating answers, repeated training · plain | 4 | 1 | 3 | -2.78 | -6.94 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, repeated training · repeat | Deliberating answers, repeated training · plain | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, repeated training · repeat | Deliberating answers, repeated training · plain | 6 | 2 | 0 | +2.78 | +0.00 to +6.94 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, weak window · repeat | Deliberating answers, weak window · plain | 2 | 2 | 1 | +1.39 | +0.00 to +4.17 | 1 | 0 | +4.17 | +0.00 to +12.50 |
| 1917 | Deliberating answers, weak window · repeat | Deliberating answers, weak window · plain | 4 | 1 | 2 | -1.39 | -5.56 to +2.78 | 1 | 1 | +0.00 | -12.50 to +12.50 |
| 1917 | Deliberating answers, weak window · repeat | Deliberating answers, weak window · plain | 5 | 3 | 12 | -12.50 | -23.61 to -2.78 | 0 | 4 | -16.67 | -33.33 to -4.17 |
| 1917 | Deliberating answers, weak window · repeat | Deliberating answers, weak window · plain | 6 | 4 | 5 | -1.39 | -9.72 to +6.94 | 3 | 1 | +8.33 | -4.17 to +25.00 |
| 1917 | Answer keys · repeat | Answer keys · plain | 2 | 0 | 1 | -1.39 | -4.17 to +0.00 | 0 | 1 | -4.17 | -12.50 to +0.00 |
| 1917 | Answer keys · repeat | Answer keys · plain | 4 | 2 | 3 | -1.39 | -6.94 to +4.17 | 0 | 2 | -8.33 | -20.83 to +0.00 |
| 1917 | Answer keys · repeat | Answer keys · plain | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Answer keys · repeat | Answer keys · plain | 6 | 0 | 2 | -2.78 | -6.94 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, direct answers · repeat | Early layers, direct answers · plain | 2 | 2 | 3 | -1.39 | -6.94 to +4.17 | 0 | 2 | -8.33 | -20.83 to +0.00 |
| 1917 | Early layers, direct answers · repeat | Early layers, direct answers · plain | 4 | 3 | 4 | -1.39 | -9.72 to +5.56 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, direct answers · repeat | Early layers, direct answers · plain | 5 | 2 | 3 | -1.39 | -9.72 to +5.56 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, direct answers · repeat | Early layers, direct answers · plain | 6 | 5 | 3 | +2.78 | -4.17 to +9.72 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, even and odd stops · repeat | Early layers, even and odd stops · plain | 2 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, even and odd stops · repeat | Early layers, even and odd stops · plain | 4 | 1 | 2 | -1.39 | -5.56 to +2.78 | 1 | 2 | -4.17 | -16.67 to +8.33 |
| 1917 | Early layers, even and odd stops · repeat | Early layers, even and odd stops · plain | 5 | 0 | 4 | -5.56 | -11.11 to -1.39 | 0 | 4 | -16.67 | -33.33 to -4.17 |
| 1917 | Early layers, even and odd stops · repeat | Early layers, even and odd stops · plain | 6 | 2 | 7 | -6.94 | -15.28 to +0.00 | 1 | 3 | -8.33 | -25.00 to +8.33 |
| 1917 | Early layers, even stops relabeled · repeat | Early layers, even stops relabeled · plain | 2 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, even stops relabeled · repeat | Early layers, even stops relabeled · plain | 4 | 1 | 0 | +1.39 | +0.00 to +4.17 | 1 | 0 | +4.17 | +0.00 to +12.50 |
| 1917 | Early layers, even stops relabeled · repeat | Early layers, even stops relabeled · plain | 5 | 1 | 0 | +1.39 | +0.00 to +4.17 | 1 | 0 | +4.17 | +0.00 to +12.50 |
| 1917 | Early layers, even stops relabeled · repeat | Early layers, even stops relabeled · plain | 6 | 2 | 1 | +1.39 | -2.78 to +5.56 | 2 | 1 | +4.17 | -8.33 to +16.67 |
| 1917 | Deliberating answers · plain | Starting model · plain | 2 | 4 | 8 | -5.56 | -15.28 to +5.56 | 2 | 3 | -4.17 | -20.83 to +12.50 |
| 1917 | Deliberating answers · plain | Starting model · plain | 4 | 27 | 9 | +25.00 | +8.33 to +40.28 | 5 | 0 | +20.83 | +4.17 to +37.50 |
| 1917 | Deliberating answers · plain | Starting model · plain | 5 | 2 | 5 | -4.17 | -11.11 to +2.78 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · plain | Starting model · plain | 6 | 11 | 3 | +11.11 | +1.39 to +20.83 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Starting model · repeat | 2 | 5 | 10 | -6.94 | -18.06 to +5.56 | 3 | 5 | -8.33 | -29.17 to +16.67 |
| 1917 | Deliberating answers · repeat | Starting model · repeat | 4 | 28 | 9 | +26.39 | +12.50 to +38.89 | 3 | 0 | +12.50 | +0.00 to +29.17 |
| 1917 | Deliberating answers · repeat | Starting model · repeat | 5 | 2 | 5 | -4.17 | -12.50 to +2.78 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Starting model · repeat | 6 | 12 | 3 | +12.50 | +4.17 to +22.22 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · plain | Direct answers · plain | 2 | 5 | 9 | -5.56 | -16.67 to +5.56 | 4 | 4 | +0.00 | -20.83 to +20.83 |
| 1917 | Deliberating answers · plain | Direct answers · plain | 4 | 28 | 3 | +34.72 | +23.61 to +45.83 | 5 | 0 | +20.83 | +4.17 to +37.50 |
| 1917 | Deliberating answers · plain | Direct answers · plain | 5 | 2 | 0 | +2.78 | +0.00 to +6.94 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · plain | Direct answers · plain | 6 | 23 | 11 | +16.67 | +8.33 to +25.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Direct answers · repeat | 2 | 5 | 9 | -5.56 | -15.28 to +4.17 | 3 | 3 | +0.00 | -20.83 to +20.83 |
| 1917 | Deliberating answers · repeat | Direct answers · repeat | 4 | 30 | 4 | +36.11 | +25.00 to +48.61 | 3 | 0 | +12.50 | +0.00 to +29.17 |
| 1917 | Deliberating answers · repeat | Direct answers · repeat | 5 | 2 | 0 | +2.78 | +0.00 to +6.94 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Direct answers · repeat | 6 | 20 | 9 | +15.28 | +8.33 to +22.22 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · plain | Deliberating answers, weak window · plain | 2 | 3 | 18 | -20.83 | -36.11 to -6.94 | 3 | 12 | -37.50 | -62.50 to -8.33 |
| 1917 | Deliberating answers · plain | Deliberating answers, weak window · plain | 4 | 2 | 29 | -37.50 | -50.00 to -25.00 | 1 | 16 | -62.50 | -83.33 to -37.50 |
| 1917 | Deliberating answers · plain | Deliberating answers, weak window · plain | 5 | 0 | 44 | -61.11 | -73.61 to -48.61 | 0 | 8 | -33.33 | -50.00 to -16.67 |
| 1917 | Deliberating answers · plain | Deliberating answers, weak window · plain | 6 | 8 | 24 | -22.22 | -30.56 to -13.89 | 0 | 9 | -37.50 | -58.33 to -20.83 |
| 1917 | Deliberating answers · repeat | Deliberating answers, weak window · repeat | 2 | 2 | 19 | -23.61 | -37.50 to -9.72 | 2 | 13 | -45.83 | -70.83 to -20.83 |
| 1917 | Deliberating answers · repeat | Deliberating answers, weak window · repeat | 4 | 3 | 29 | -36.11 | -47.22 to -25.00 | 0 | 17 | -70.83 | -87.50 to -50.00 |
| 1917 | Deliberating answers · repeat | Deliberating answers, weak window · repeat | 5 | 0 | 35 | -48.61 | -61.11 to -36.11 | 0 | 4 | -16.67 | -33.33 to -4.17 |
| 1917 | Deliberating answers · repeat | Deliberating answers, weak window · repeat | 6 | 6 | 23 | -23.61 | -36.11 to -11.11 | 0 | 11 | -45.83 | -66.67 to -25.00 |
| 1917 | Deliberating answers · plain | Answer keys · plain | 2 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · plain | Answer keys · plain | 4 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · plain | Answer keys · plain | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · plain | Answer keys · plain | 6 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Answer keys · repeat | 2 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Answer keys · repeat | 4 | 1 | 0 | +1.39 | +0.00 to +4.17 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Answer keys · repeat | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers · repeat | Answer keys · repeat | 6 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, repeated training · plain | Deliberating answers · plain | 2 | 0 | 3 | -4.17 | -9.72 to +0.00 | 0 | 3 | -12.50 | -29.17 to +0.00 |
| 1917 | Deliberating answers, repeated training · plain | Deliberating answers · plain | 4 | 1 | 5 | -5.56 | -12.50 to +0.00 | 0 | 4 | -16.67 | -33.33 to -4.17 |
| 1917 | Deliberating answers, repeated training · plain | Deliberating answers · plain | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, repeated training · plain | Deliberating answers · plain | 6 | 1 | 2 | -1.39 | -6.94 to +2.78 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, repeated training · repeat | Deliberating answers · repeat | 2 | 0 | 4 | -5.56 | -11.11 to -1.39 | 0 | 3 | -12.50 | -29.17 to +0.00 |
| 1917 | Deliberating answers, repeated training · repeat | Deliberating answers · repeat | 4 | 1 | 7 | -8.33 | -15.28 to -1.39 | 0 | 2 | -8.33 | -20.83 to +0.00 |
| 1917 | Deliberating answers, repeated training · repeat | Deliberating answers · repeat | 5 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, repeated training · repeat | Deliberating answers · repeat | 6 | 3 | 0 | +4.17 | +0.00 to +8.33 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Deliberating answers, weak window · plain | Starting model · plain | 2 | 12 | 1 | +15.28 | +5.56 to +25.00 | 9 | 1 | +33.33 | +12.50 to +54.17 |
| 1917 | Deliberating answers, weak window · plain | Starting model · plain | 4 | 47 | 2 | +62.50 | +51.39 to +73.61 | 20 | 0 | +83.33 | +66.67 to +95.83 |
| 1917 | Deliberating answers, weak window · plain | Starting model · plain | 5 | 43 | 2 | +56.94 | +41.67 to +70.83 | 8 | 0 | +33.33 | +16.67 to +50.00 |
| 1917 | Deliberating answers, weak window · plain | Starting model · plain | 6 | 30 | 6 | +33.33 | +25.00 to +41.67 | 9 | 0 | +37.50 | +20.83 to +58.33 |
| 1917 | Deliberating answers, weak window · repeat | Starting model · repeat | 2 | 13 | 1 | +16.67 | +8.33 to +26.39 | 9 | 0 | +37.50 | +20.83 to +58.33 |
| 1917 | Deliberating answers, weak window · repeat | Starting model · repeat | 4 | 48 | 3 | +62.50 | +50.00 to +73.61 | 20 | 0 | +83.33 | +66.67 to +95.83 |
| 1917 | Deliberating answers, weak window · repeat | Starting model · repeat | 5 | 36 | 4 | +44.44 | +27.78 to +61.11 | 4 | 0 | +16.67 | +4.17 to +33.33 |
| 1917 | Deliberating answers, weak window · repeat | Starting model · repeat | 6 | 30 | 4 | +36.11 | +26.39 to +45.83 | 11 | 0 | +45.83 | +25.00 to +66.67 |
| 1917 | Deliberating answers, weak window · plain | Early layers, direct answers · plain | 2 | 15 | 2 | +18.06 | +6.94 to +29.17 | 10 | 1 | +37.50 | +12.50 to +58.33 |
| 1917 | Deliberating answers, weak window · plain | Early layers, direct answers · plain | 4 | 45 | 1 | +61.11 | +54.17 to +68.06 | 20 | 0 | +83.33 | +66.67 to +95.83 |
| 1917 | Deliberating answers, weak window · plain | Early layers, direct answers · plain | 5 | 37 | 3 | +47.22 | +31.94 to +61.11 | 8 | 0 | +33.33 | +16.67 to +50.00 |
| 1917 | Deliberating answers, weak window · plain | Early layers, direct answers · plain | 6 | 33 | 1 | +44.44 | +34.72 to +52.78 | 9 | 0 | +37.50 | +20.83 to +58.33 |
| 1917 | Deliberating answers, weak window · repeat | Early layers, direct answers · repeat | 2 | 17 | 2 | +20.83 | +12.50 to +29.17 | 12 | 0 | +50.00 | +29.17 to +70.83 |
| 1917 | Deliberating answers, weak window · repeat | Early layers, direct answers · repeat | 4 | 45 | 1 | +61.11 | +51.39 to +69.44 | 20 | 0 | +83.33 | +66.67 to +95.83 |
| 1917 | Deliberating answers, weak window · repeat | Early layers, direct answers · repeat | 5 | 34 | 8 | +36.11 | +18.06 to +54.17 | 4 | 0 | +16.67 | +4.17 to +33.33 |
| 1917 | Deliberating answers, weak window · repeat | Early layers, direct answers · repeat | 6 | 32 | 3 | +40.28 | +29.17 to +50.00 | 11 | 0 | +45.83 | +25.00 to +66.67 |
| 1917 | Early layers, even and odd stops · plain | Early layers, even stops relabeled · plain | 2 | 1 | 0 | +1.39 | +0.00 to +4.17 | 1 | 0 | +4.17 | +0.00 to +12.50 |
| 1917 | Early layers, even and odd stops · plain | Early layers, even stops relabeled · plain | 4 | 0 | 3 | -4.17 | -8.33 to +0.00 | 0 | 3 | -12.50 | -25.00 to +0.00 |
| 1917 | Early layers, even and odd stops · plain | Early layers, even stops relabeled · plain | 5 | 1 | 7 | -8.33 | -15.28 to -1.39 | 1 | 6 | -20.83 | -41.67 to -4.17 |
| 1917 | Early layers, even and odd stops · plain | Early layers, even stops relabeled · plain | 6 | 5 | 11 | -8.33 | -19.44 to +1.39 | 1 | 5 | -16.67 | -37.50 to +0.00 |
| 1917 | Early layers, even and odd stops · repeat | Early layers, even stops relabeled · repeat | 2 | 1 | 0 | +1.39 | +0.00 to +4.17 | 1 | 0 | +4.17 | +0.00 to +12.50 |
| 1917 | Early layers, even and odd stops · repeat | Early layers, even stops relabeled · repeat | 4 | 0 | 5 | -6.94 | -12.50 to -1.39 | 0 | 5 | -20.83 | -37.50 to -4.17 |
| 1917 | Early layers, even and odd stops · repeat | Early layers, even stops relabeled · repeat | 5 | 0 | 11 | -15.28 | -22.22 to -8.33 | 0 | 10 | -41.67 | -62.50 to -25.00 |
| 1917 | Early layers, even and odd stops · repeat | Early layers, even stops relabeled · repeat | 6 | 3 | 15 | -16.67 | -29.17 to -4.17 | 1 | 8 | -29.17 | -50.00 to -8.33 |
| 1917 | Early layers, even and odd stops · plain | Deliberating answers, weak window · plain | 2 | 3 | 0 | +4.17 | +0.00 to +9.72 | 3 | 0 | +12.50 | +0.00 to +29.17 |
| 1917 | Early layers, even and odd stops · plain | Deliberating answers, weak window · plain | 4 | 3 | 3 | +0.00 | -5.56 to +5.56 | 2 | 2 | +0.00 | -16.67 to +16.67 |
| 1917 | Early layers, even and odd stops · plain | Deliberating answers, weak window · plain | 5 | 20 | 2 | +25.00 | +11.11 to +38.89 | 10 | 1 | +37.50 | +16.67 to +58.33 |
| 1917 | Early layers, even and odd stops · plain | Deliberating answers, weak window · plain | 6 | 7 | 6 | +1.39 | -6.94 to +9.72 | 3 | 1 | +8.33 | -8.33 to +25.00 |
| 1917 | Early layers, even and odd stops · repeat | Deliberating answers, weak window · repeat | 2 | 2 | 0 | +2.78 | +0.00 to +6.94 | 2 | 0 | +8.33 | +0.00 to +20.83 |
| 1917 | Early layers, even and odd stops · repeat | Deliberating answers, weak window · repeat | 4 | 1 | 1 | +0.00 | -4.17 to +4.17 | 0 | 1 | -4.17 | -12.50 to +0.00 |
| 1917 | Early layers, even and odd stops · repeat | Deliberating answers, weak window · repeat | 5 | 25 | 2 | +31.94 | +19.44 to +45.83 | 9 | 0 | +37.50 | +20.83 to +58.33 |
| 1917 | Early layers, even and odd stops · repeat | Deliberating answers, weak window · repeat | 6 | 8 | 11 | -4.17 | -15.28 to +6.94 | 3 | 5 | -8.33 | -33.33 to +16.67 |
| 1917 | Early layers, even and odd stops · plain | Even and odd stops · plain | 2 | 11 | 0 | +15.28 | +5.56 to +26.39 | 7 | 0 | +29.17 | +12.50 to +45.83 |
| 1917 | Early layers, even and odd stops · plain | Even and odd stops · plain | 4 | 33 | 2 | +43.06 | +31.94 to +54.17 | 18 | 0 | +75.00 | +58.33 to +91.67 |
| 1917 | Early layers, even and odd stops · plain | Even and odd stops · plain | 5 | 59 | 0 | +81.94 | +73.61 to +90.28 | 17 | 0 | +70.83 | +50.00 to +87.50 |
| 1917 | Early layers, even and odd stops · plain | Even and odd stops · plain | 6 | 29 | 5 | +33.33 | +23.61 to +43.06 | 11 | 0 | +45.83 | +25.00 to +66.67 |
| 1917 | Early layers, even and odd stops · repeat | Even and odd stops · repeat | 2 | 12 | 0 | +16.67 | +8.33 to +26.39 | 9 | 0 | +37.50 | +20.83 to +58.33 |
| 1917 | Early layers, even and odd stops · repeat | Even and odd stops · repeat | 4 | 37 | 3 | +47.22 | +36.11 to +58.33 | 19 | 0 | +79.17 | +62.50 to +95.83 |
| 1917 | Early layers, even and odd stops · repeat | Even and odd stops · repeat | 5 | 56 | 0 | +77.78 | +69.44 to +86.11 | 13 | 0 | +54.17 | +33.33 to +75.00 |
| 1917 | Early layers, even and odd stops · repeat | Even and odd stops · repeat | 6 | 24 | 5 | +26.39 | +15.28 to +37.50 | 9 | 0 | +37.50 | +16.67 to +58.33 |
| 1917 | Early layers, even stops relabeled · plain | Even stops, relabeled · plain | 2 | 10 | 1 | +12.50 | +2.78 to +23.61 | 8 | 1 | +29.17 | +8.33 to +50.00 |
| 1917 | Early layers, even stops relabeled · plain | Even stops, relabeled · plain | 4 | 24 | 0 | +33.33 | +22.22 to +45.83 | 16 | 0 | +66.67 | +45.83 to +83.33 |
| 1917 | Early layers, even stops relabeled · plain | Even stops, relabeled · plain | 5 | 68 | 0 | +94.44 | +88.89 to +98.61 | 22 | 0 | +91.67 | +79.17 to +100.00 |
| 1917 | Early layers, even stops relabeled · plain | Even stops, relabeled · plain | 6 | 28 | 5 | +31.94 | +20.83 to +43.06 | 15 | 1 | +58.33 | +33.33 to +79.17 |
| 1917 | Early layers, even stops relabeled · repeat | Even stops, relabeled · repeat | 2 | 10 | 1 | +12.50 | +2.78 to +23.61 | 8 | 1 | +29.17 | +8.33 to +50.00 |
| 1917 | Early layers, even stops relabeled · repeat | Even stops, relabeled · repeat | 4 | 26 | 0 | +36.11 | +25.00 to +47.22 | 18 | 0 | +75.00 | +58.33 to +91.67 |
| 1917 | Early layers, even stops relabeled · repeat | Even stops, relabeled · repeat | 5 | 69 | 0 | +95.83 | +91.67 to +100.00 | 23 | 0 | +95.83 | +87.50 to +100.00 |
| 1917 | Early layers, even stops relabeled · repeat | Even stops, relabeled · repeat | 6 | 28 | 4 | +33.33 | +23.61 to +44.44 | 15 | 0 | +62.50 | +41.67 to +79.17 |
| 1917 | Early layers, direct answers · plain | Direct answers · plain | 2 | 7 | 9 | -2.78 | -15.28 to +9.72 | 6 | 6 | +0.00 | -29.17 to +29.17 |
| 1917 | Early layers, direct answers · plain | Direct answers · plain | 4 | 14 | 6 | +11.11 | +1.39 to +20.83 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, direct answers · plain | Direct answers · plain | 5 | 12 | 0 | +16.67 | +9.72 to +25.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, direct answers · plain | Direct answers · plain | 6 | 7 | 11 | -5.56 | -13.89 to +2.78 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, direct answers · repeat | Direct answers · repeat | 2 | 8 | 10 | -2.78 | -13.89 to +9.72 | 5 | 6 | -4.17 | -29.17 to +20.83 |
| 1917 | Early layers, direct answers · repeat | Direct answers · repeat | 4 | 14 | 6 | +11.11 | -1.39 to +22.22 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, direct answers · repeat | Direct answers · repeat | 5 | 11 | 0 | +15.28 | +8.33 to +23.61 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Early layers, direct answers · repeat | Direct answers · repeat | 6 | 11 | 12 | -1.39 | -8.33 to +5.56 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · plain | Even stops, relabeled · plain | 2 | 3 | 4 | -1.39 | -9.72 to +5.56 | 2 | 1 | +4.17 | -8.33 to +16.67 |
| 1917 | Even and odd stops · plain | Even stops, relabeled · plain | 4 | 1 | 11 | -13.89 | -20.83 to -6.94 | 0 | 5 | -20.83 | -37.50 to -4.17 |
| 1917 | Even and odd stops · plain | Even stops, relabeled · plain | 5 | 3 | 0 | +4.17 | +0.00 to +8.33 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · plain | Even stops, relabeled · plain | 6 | 0 | 7 | -9.72 | -15.28 to -4.17 | 0 | 1 | -4.17 | -12.50 to +0.00 |
| 1917 | Even and odd stops · repeat | Even stops, relabeled · repeat | 2 | 3 | 5 | -2.78 | -12.50 to +5.56 | 2 | 3 | -4.17 | -25.00 to +12.50 |
| 1917 | Even and odd stops · repeat | Even stops, relabeled · repeat | 4 | 1 | 14 | -18.06 | -26.39 to -9.72 | 0 | 6 | -25.00 | -41.67 to -8.33 |
| 1917 | Even and odd stops · repeat | Even stops, relabeled · repeat | 5 | 2 | 0 | +2.78 | +0.00 to +6.94 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · repeat | Even stops, relabeled · repeat | 6 | 0 | 7 | -9.72 | -15.28 to -4.17 | 0 | 1 | -4.17 | -12.50 to +0.00 |
| 1917 | Even and odd stops · plain | Deliberating answers · plain | 2 | 11 | 4 | +9.72 | -2.78 to +22.22 | 6 | 1 | +20.83 | +0.00 to +41.67 |
| 1917 | Even and odd stops · plain | Deliberating answers · plain | 4 | 2 | 6 | -5.56 | -12.50 to +1.39 | 1 | 4 | -12.50 | -29.17 to +4.17 |
| 1917 | Even and odd stops · plain | Deliberating answers · plain | 5 | 3 | 0 | +4.17 | +0.00 to +8.33 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · plain | Deliberating answers · plain | 6 | 1 | 8 | -9.72 | -16.67 to -2.78 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · repeat | Deliberating answers · repeat | 2 | 12 | 5 | +9.72 | -2.78 to +22.22 | 6 | 2 | +16.67 | -4.17 to +37.50 |
| 1917 | Even and odd stops · repeat | Deliberating answers · repeat | 4 | 3 | 11 | -11.11 | -19.44 to -2.78 | 0 | 3 | -12.50 | -29.17 to +0.00 |
| 1917 | Even and odd stops · repeat | Deliberating answers · repeat | 5 | 2 | 0 | +2.78 | +0.00 to +6.94 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · repeat | Deliberating answers · repeat | 6 | 1 | 6 | -6.94 | -13.89 to +0.00 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · plain | Starting model · plain | 2 | 4 | 1 | +4.17 | -1.39 to +9.72 | 4 | 0 | +16.67 | +4.17 to +33.33 |
| 1917 | Even and odd stops · plain | Starting model · plain | 4 | 27 | 13 | +19.44 | +2.78 to +34.72 | 2 | 0 | +8.33 | +0.00 to +20.83 |
| 1917 | Even and odd stops · plain | Starting model · plain | 5 | 5 | 5 | +0.00 | -8.33 to +8.33 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · plain | Starting model · plain | 6 | 5 | 4 | +1.39 | -5.56 to +8.33 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · repeat | Starting model · repeat | 2 | 6 | 4 | +2.78 | -6.94 to +11.11 | 4 | 2 | +8.33 | -12.50 to +29.17 |
| 1917 | Even and odd stops · repeat | Starting model · repeat | 4 | 25 | 14 | +15.28 | +0.00 to +29.17 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · repeat | Starting model · repeat | 5 | 4 | 5 | -1.39 | -11.11 to +8.33 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| 1917 | Even and odd stops · repeat | Starting model · repeat | 6 | 7 | 3 | +5.56 | -1.39 to +12.50 | 0 | 0 | +0.00 | +0.00 to +0.00 |

### Does the student skip step five?

Keep the same starting letter and tables across four separate requests. Total counts correct answers out of 288. Each later column counts routes out of 72. Even stops requires two, four and six correct on the same route. All four adds step five. Only the two mixed-depth fits practice step five. Both requires steps five and six correct on their respective prompts.

Among replies to the five-step request, At six counts letters at the sixth step on any route. Overshot counts the correct sixth letter for this start. Same sixth counts any sixth-step letter repeated on the six-step request. These are errors on step five. Right at six scores the actual six-step request. This diagnostic was added after inspecting the first edited model. It cannot identify how a letter was computed.

| Model | Mode | Total | Even stops | All four | Right at five | At six | Overshot | Same sixth | Right at six | Both |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | direct | 138 | 8 | 5 | 27 | 0 | 0 | 0 | 23 | 12 |
| 120B | deliberating | 288 | 72 | 72 | 72 | 0 | 0 | 0 | 72 | 72 |
| Starting model · 1917 | plain | 116 | 9 | 0 | 5 | 50 | 19 | 39 | 30 | 4 |
| Starting model · 1917 | repeat | 112 | 10 | 0 | 5 | 49 | 20 | 37 | 27 | 3 |
| Deliberating answers · 1917 | plain | 135 | 21 | 1 | 2 | 69 | 46 | 50 | 38 | 1 |
| Deliberating answers · 1917 | repeat | 132 | 18 | 1 | 2 | 69 | 45 | 48 | 36 | 1 |
| Direct answers · 1917 | plain | 100 | 6 | 0 | 0 | 72 | 24 | 60 | 26 | 0 |
| Direct answers · 1917 | repeat | 97 | 6 | 0 | 0 | 72 | 26 | 61 | 25 | 0 |
| Even and odd stops · 1917 | plain | 134 | 17 | 2 | 5 | 66 | 42 | 45 | 31 | 2 |
| Even and odd stops · 1917 | repeat | 128 | 17 | 2 | 4 | 67 | 42 | 47 | 31 | 2 |
| Even stops, relabeled · 1917 | plain | 149 | 26 | 1 | 2 | 69 | 47 | 45 | 38 | 1 |
| Even stops, relabeled · 1917 | repeat | 148 | 26 | 1 | 2 | 69 | 46 | 46 | 38 | 1 |
| Deliberating answers, repeated training · 1917 | plain | 127 | 17 | 1 | 2 | 70 | 46 | 52 | 37 | 1 |
| Deliberating answers, repeated training · 1917 | repeat | 125 | 15 | 1 | 2 | 70 | 47 | 53 | 39 | 1 |
| Deliberating answers, weak window · 1917 | plain | 237 | 52 | 37 | 46 | 18 | 10 | 15 | 54 | 37 |
| Deliberating answers, weak window · 1917 | repeat | 227 | 52 | 29 | 37 | 31 | 21 | 27 | 53 | 29 |
| Answer keys · 1917 | plain | 135 | 21 | 1 | 2 | 69 | 46 | 51 | 38 | 1 |
| Answer keys · 1917 | repeat | 131 | 18 | 1 | 2 | 69 | 46 | 48 | 36 | 1 |
| Early layers, direct answers · 1917 | plain | 114 | 6 | 2 | 12 | 38 | 11 | 29 | 22 | 5 |
| Early layers, direct answers · 1917 | repeat | 113 | 6 | 3 | 11 | 32 | 11 | 22 | 24 | 6 |
| Early layers, even and odd stops · 1917 | plain | 259 | 54 | 51 | 64 | 0 | 0 | 0 | 55 | 52 |
| Early layers, even and odd stops · 1917 | repeat | 249 | 49 | 46 | 60 | 3 | 1 | 2 | 50 | 46 |
| Early layers, even stops relabeled · 1917 | plain | 273 | 59 | 59 | 70 | 2 | 0 | 1 | 61 | 60 |
| Early layers, even stops relabeled · 1917 | repeat | 276 | 61 | 61 | 71 | 1 | 0 | 1 | 62 | 62 |

### Does the correspondence survive new wording?

Repeat the [start reassignment comparison](reports/cognition.md#do-the-answers-still-depend-on-the-starting-letter) on 24 held-out sets. One, Two and Three count distinct letters when all three starts reach the requested stage. Excess counts percentage points above the mean over all six assignments.

| Wording | Model | Mode | Steps | At step | Right | Shuffled | Excess pp | 95% interval | One | Two | Three |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| New | 120B | direct | 2 | 72 | 61 | 24.0 | +51.39 | +43.06 to +59.72 | 2 | 7 | 15 |
| New | 120B | direct | 4 | 72 | 27 | 24.0 | +4.17 | -2.78 to +11.11 | 13 | 10 | 1 |
| New | 120B | direct | 5 | 72 | 27 | 24.0 | +4.17 | -2.78 to +11.11 | 12 | 11 | 1 |
| New | 120B | direct | 6 | 72 | 23 | 24.0 | -1.39 | -8.33 to +4.17 | 15 | 8 | 1 |
| New | 120B | deliberating | 2 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| New | 120B | deliberating | 4 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| New | 120B | deliberating | 5 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| New | 120B | deliberating | 6 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| New | Starting model · 1917 | plain | 2 | 62 | 58 | 20.7 | +51.85 | +44.44 to +58.80 | 0 | 2 | 13 |
| New | Starting model · 1917 | plain | 4 | 24 | 23 | 8.0 | +20.83 | +14.35 to +27.31 | 0 | 0 | 0 |
| New | Starting model · 1917 | plain | 5 | 5 | 5 | 1.7 | +4.63 | +0.93 to +8.33 | 0 | 0 | 0 |
| New | Starting model · 1917 | plain | 6 | 70 | 30 | 23.3 | +9.26 | -0.93 to +18.98 | 6 | 16 | 0 |
| New | Starting model · 1917 | repeat | 2 | 61 | 58 | 20.3 | +52.31 | +44.44 to +59.26 | 0 | 1 | 13 |
| New | Starting model · 1917 | repeat | 4 | 23 | 22 | 7.7 | +19.91 | +14.35 to +25.46 | 0 | 0 | 0 |
| New | Starting model · 1917 | repeat | 5 | 5 | 5 | 1.7 | +4.63 | +0.93 to +9.26 | 0 | 0 | 0 |
| New | Starting model · 1917 | repeat | 6 | 70 | 27 | 23.3 | +5.09 | -3.70 to +13.43 | 8 | 14 | 0 |
| New | Deliberating answers · 1917 | plain | 2 | 58 | 54 | 19.3 | +48.15 | +38.89 to +56.48 | 0 | 3 | 12 |
| New | Deliberating answers · 1917 | plain | 4 | 41 | 41 | 13.7 | +37.96 | +29.63 to +46.30 | 0 | 0 | 5 |
| New | Deliberating answers · 1917 | plain | 5 | 2 | 2 | 0.7 | +1.85 | +0.00 to +4.63 | 0 | 0 | 0 |
| New | Deliberating answers · 1917 | plain | 6 | 72 | 38 | 24.0 | +19.44 | +12.50 to +26.39 | 5 | 18 | 1 |
| New | Deliberating answers · 1917 | repeat | 2 | 57 | 53 | 19.0 | +47.22 | +37.96 to +55.56 | 0 | 3 | 11 |
| New | Deliberating answers · 1917 | repeat | 4 | 41 | 41 | 13.7 | +37.96 | +30.56 to +44.44 | 0 | 0 | 3 |
| New | Deliberating answers · 1917 | repeat | 5 | 2 | 2 | 0.7 | +1.85 | +0.00 to +4.63 | 0 | 0 | 0 |
| New | Deliberating answers · 1917 | repeat | 6 | 72 | 36 | 24.0 | +16.67 | +8.33 to +23.61 | 6 | 17 | 1 |
| New | Direct answers · 1917 | plain | 2 | 64 | 58 | 21.3 | +50.93 | +43.98 to +57.41 | 0 | 4 | 12 |
| New | Direct answers · 1917 | plain | 4 | 34 | 16 | 11.3 | +6.48 | +0.00 to +12.96 | 3 | 2 | 0 |
| New | Direct answers · 1917 | plain | 5 | 0 | 0 | 0.0 | +0.00 | +0.00 to +0.00 | 0 | 0 | 0 |
| New | Direct answers · 1917 | plain | 6 | 72 | 26 | 24.0 | +2.78 | -2.78 to +8.33 | 19 | 5 | 0 |
| New | Direct answers · 1917 | repeat | 2 | 64 | 57 | 21.3 | +49.54 | +42.59 to +56.02 | 0 | 5 | 11 |
| New | Direct answers · 1917 | repeat | 4 | 34 | 15 | 11.3 | +5.09 | -1.85 to +12.50 | 3 | 1 | 0 |
| New | Direct answers · 1917 | repeat | 5 | 0 | 0 | 0.0 | +0.00 | +0.00 to +0.00 | 0 | 0 | 0 |
| New | Direct answers · 1917 | repeat | 6 | 72 | 25 | 24.0 | +1.39 | -2.78 to +5.56 | 17 | 7 | 0 |
| New | Even and odd stops · 1917 | plain | 2 | 62 | 61 | 20.7 | +56.02 | +48.61 to +62.96 | 0 | 0 | 17 |
| New | Even and odd stops · 1917 | plain | 4 | 37 | 37 | 12.3 | +34.26 | +26.85 to +41.67 | 0 | 0 | 2 |
| New | Even and odd stops · 1917 | plain | 5 | 5 | 5 | 1.7 | +4.63 | +0.93 to +9.26 | 0 | 0 | 0 |
| New | Even and odd stops · 1917 | plain | 6 | 72 | 31 | 24.0 | +9.72 | +2.78 to +16.67 | 10 | 12 | 2 |
| New | Even and odd stops · 1917 | repeat | 2 | 61 | 60 | 20.3 | +55.09 | +48.15 to +61.11 | 0 | 0 | 15 |
| New | Even and odd stops · 1917 | repeat | 4 | 33 | 33 | 11.0 | +30.56 | +24.07 to +37.04 | 0 | 0 | 0 |
| New | Even and odd stops · 1917 | repeat | 5 | 4 | 4 | 1.3 | +3.70 | +0.00 to +8.33 | 0 | 0 | 0 |
| New | Even and odd stops · 1917 | repeat | 6 | 72 | 31 | 24.0 | +9.72 | +2.78 to +16.67 | 11 | 11 | 2 |
| New | Even stops, relabeled · 1917 | plain | 2 | 66 | 62 | 22.0 | +55.56 | +47.69 to +62.50 | 0 | 3 | 16 |
| New | Even stops, relabeled · 1917 | plain | 4 | 47 | 47 | 15.7 | +43.52 | +35.19 to +50.93 | 0 | 0 | 7 |
| New | Even stops, relabeled · 1917 | plain | 5 | 2 | 2 | 0.7 | +1.85 | +0.00 to +4.63 | 0 | 0 | 0 |
| New | Even stops, relabeled · 1917 | plain | 6 | 72 | 38 | 24.0 | +19.44 | +11.11 to +27.78 | 6 | 16 | 2 |
| New | Even stops, relabeled · 1917 | repeat | 2 | 66 | 62 | 22.0 | +55.56 | +47.69 to +62.50 | 0 | 3 | 16 |
| New | Even stops, relabeled · 1917 | repeat | 4 | 46 | 46 | 15.3 | +42.59 | +35.19 to +50.00 | 0 | 0 | 6 |
| New | Even stops, relabeled · 1917 | repeat | 5 | 2 | 2 | 0.7 | +1.85 | +0.00 to +4.63 | 0 | 0 | 0 |
| New | Even stops, relabeled · 1917 | repeat | 6 | 72 | 38 | 24.0 | +19.44 | +11.11 to +27.78 | 5 | 17 | 2 |
| New | Deliberating answers, repeated training · 1917 | plain | 2 | 55 | 51 | 18.3 | +45.37 | +36.57 to +53.70 | 0 | 3 | 9 |
| New | Deliberating answers, repeated training · 1917 | plain | 4 | 37 | 37 | 12.3 | +34.26 | +26.85 to +40.74 | 0 | 0 | 1 |
| New | Deliberating answers, repeated training · 1917 | plain | 5 | 2 | 2 | 0.7 | +1.85 | +0.00 to +4.63 | 0 | 0 | 0 |
| New | Deliberating answers, repeated training · 1917 | plain | 6 | 72 | 37 | 24.0 | +18.06 | +9.72 to +25.00 | 4 | 18 | 2 |
| New | Deliberating answers, repeated training · 1917 | repeat | 2 | 53 | 49 | 17.7 | +43.52 | +34.72 to +51.85 | 0 | 2 | 8 |
| New | Deliberating answers, repeated training · 1917 | repeat | 4 | 35 | 35 | 11.7 | +32.41 | +25.00 to +38.89 | 0 | 0 | 1 |
| New | Deliberating answers, repeated training · 1917 | repeat | 5 | 2 | 2 | 0.7 | +1.85 | +0.00 to +4.63 | 0 | 0 | 0 |
| New | Deliberating answers, repeated training · 1917 | repeat | 6 | 72 | 39 | 24.0 | +20.83 | +12.50 to +27.78 | 3 | 19 | 2 |
| New | Deliberating answers, weak window · 1917 | plain | 2 | 70 | 69 | 23.3 | +63.43 | +59.26 to +66.67 | 0 | 1 | 21 |
| New | Deliberating answers, weak window · 1917 | plain | 4 | 71 | 68 | 23.7 | +61.57 | +56.48 to +65.74 | 0 | 3 | 20 |
| New | Deliberating answers, weak window · 1917 | plain | 5 | 47 | 46 | 15.7 | +42.13 | +32.87 to +50.93 | 0 | 0 | 8 |
| New | Deliberating answers, weak window · 1917 | plain | 6 | 71 | 54 | 23.7 | +42.13 | +33.33 to +50.46 | 1 | 12 | 10 |
| New | Deliberating answers, weak window · 1917 | repeat | 2 | 72 | 70 | 24.0 | +63.89 | +59.72 to +66.67 | 0 | 2 | 22 |
| New | Deliberating answers, weak window · 1917 | repeat | 4 | 71 | 67 | 23.7 | +60.19 | +53.70 to +65.28 | 0 | 3 | 20 |
| New | Deliberating answers, weak window · 1917 | repeat | 5 | 37 | 37 | 12.3 | +34.26 | +25.93 to +42.59 | 0 | 0 | 4 |
| New | Deliberating answers, weak window · 1917 | repeat | 6 | 71 | 53 | 23.7 | +40.74 | +29.63 to +51.39 | 3 | 9 | 11 |
| New | Answer keys · 1917 | plain | 2 | 58 | 54 | 19.3 | +48.15 | +38.89 to +56.48 | 0 | 3 | 12 |
| New | Answer keys · 1917 | plain | 4 | 41 | 41 | 13.7 | +37.96 | +29.63 to +46.30 | 0 | 0 | 5 |
| New | Answer keys · 1917 | plain | 5 | 2 | 2 | 0.7 | +1.85 | +0.00 to +4.63 | 0 | 0 | 0 |
| New | Answer keys · 1917 | plain | 6 | 72 | 38 | 24.0 | +19.44 | +12.50 to +26.39 | 4 | 19 | 1 |
| New | Answer keys · 1917 | repeat | 2 | 57 | 53 | 19.0 | +47.22 | +37.96 to +55.56 | 0 | 3 | 11 |
| New | Answer keys · 1917 | repeat | 4 | 40 | 40 | 13.3 | +37.04 | +29.63 to +44.44 | 0 | 0 | 3 |
| New | Answer keys · 1917 | repeat | 5 | 2 | 2 | 0.7 | +1.85 | +0.00 to +4.63 | 0 | 0 | 0 |
| New | Answer keys · 1917 | repeat | 6 | 72 | 36 | 24.0 | +16.67 | +8.33 to +23.61 | 5 | 18 | 1 |
| New | Early layers, direct answers · 1917 | plain | 2 | 70 | 56 | 23.3 | +45.37 | +35.19 to +54.63 | 3 | 7 | 12 |
| New | Early layers, direct answers · 1917 | plain | 4 | 72 | 24 | 24.0 | +0.00 | -5.56 to +5.56 | 18 | 6 | 0 |
| New | Early layers, direct answers · 1917 | plain | 5 | 34 | 12 | 11.3 | +0.93 | -2.31 to +4.63 | 6 | 3 | 0 |
| New | Early layers, direct answers · 1917 | plain | 6 | 72 | 22 | 24.0 | -2.78 | -9.72 to +4.17 | 16 | 8 | 0 |
| New | Early layers, direct answers · 1917 | repeat | 2 | 71 | 55 | 23.7 | +43.52 | +34.72 to +51.85 | 2 | 11 | 10 |
| New | Early layers, direct answers · 1917 | repeat | 4 | 71 | 23 | 23.7 | -0.93 | -7.87 to +6.02 | 17 | 6 | 0 |
| New | Early layers, direct answers · 1917 | repeat | 5 | 40 | 11 | 13.3 | -3.24 | -8.33 to +1.85 | 8 | 2 | 0 |
| New | Early layers, direct answers · 1917 | repeat | 6 | 72 | 24 | 24.0 | +0.00 | -5.56 to +5.56 | 15 | 9 | 0 |
| New | Early layers, even and odd stops · 1917 | plain | 2 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| New | Early layers, even and odd stops · 1917 | plain | 4 | 69 | 68 | 23.0 | +62.50 | +58.33 to +65.74 | 0 | 1 | 20 |
| New | Early layers, even and odd stops · 1917 | plain | 5 | 66 | 64 | 22.0 | +58.33 | +51.85 to +63.43 | 0 | 1 | 17 |
| New | Early layers, even and odd stops · 1917 | plain | 6 | 72 | 55 | 24.0 | +43.06 | +31.94 to +52.78 | 1 | 11 | 12 |
| New | Early layers, even and odd stops · 1917 | repeat | 2 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| New | Early layers, even and odd stops · 1917 | repeat | 4 | 70 | 67 | 23.3 | +60.65 | +55.09 to +65.28 | 0 | 3 | 19 |
| New | Early layers, even and odd stops · 1917 | repeat | 5 | 63 | 60 | 21.0 | +54.17 | +48.15 to +59.72 | 0 | 3 | 13 |
| New | Early layers, even and odd stops · 1917 | repeat | 6 | 72 | 50 | 24.0 | +36.11 | +25.00 to +47.22 | 2 | 11 | 11 |
| New | Early layers, even stops relabeled · 1917 | plain | 2 | 71 | 71 | 23.7 | +65.74 | +63.89 to +66.67 | 0 | 0 | 23 |
| New | Early layers, even stops relabeled · 1917 | plain | 4 | 72 | 71 | 24.0 | +65.28 | +62.50 to +66.67 | 0 | 1 | 23 |
| New | Early layers, even stops relabeled · 1917 | plain | 5 | 70 | 70 | 23.3 | +64.81 | +62.04 to +66.67 | 0 | 0 | 22 |
| New | Early layers, even stops relabeled · 1917 | plain | 6 | 72 | 61 | 24.0 | +51.39 | +41.67 to +59.72 | 1 | 7 | 16 |
| New | Early layers, even stops relabeled · 1917 | repeat | 2 | 71 | 71 | 23.7 | +65.74 | +63.89 to +66.67 | 0 | 0 | 23 |
| New | Early layers, even stops relabeled · 1917 | repeat | 4 | 72 | 72 | 24.0 | +66.67 | +66.67 to +66.67 | 0 | 0 | 24 |
| New | Early layers, even stops relabeled · 1917 | repeat | 5 | 71 | 71 | 23.7 | +65.74 | +63.89 to +66.67 | 0 | 0 | 23 |
| New | Early layers, even stops relabeled · 1917 | repeat | 6 | 72 | 62 | 24.0 | +52.78 | +44.44 to +59.72 | 1 | 7 | 16 |

### Can a single weight change recover the fifth step?

We reverse one pair of query and value updates in the 2.45B fit. The [protocol](ACTIVATIONS.md#does-restoring-one-projection-pair-rescue-the-unseen-stopping-point) ranks six layers by how much the original projection outputs help step five, penalizing harm at the other three depths. Selection uses 12 new table sets, replication 16 and generation another 32. The new tables have no teacher measurement.

A positive change raises the correct letter relative to its strongest competitor in the whole vocabulary. Entries are mean logit changes relative to the fitted student. On all replication prompts the two restored weight matrices reproduced the activation intervention exactly. We checked the unmodified outputs and both original model fingerprints after rollback.

Score adds the mean change at step five to all negative mean changes at the other depths. Only discovery determined the ranking. The three selected layers are also shown on replication.

| Selection | Layer | Panel | Two | Four | Five | Six | Score | Five, 95% interval |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Random | 16 | Discovery | +1.62 | +1.51 | +0.64 | +0.62 | +0.64 | +0.12 to +1.04 |
| Selected | 17 | Discovery | +0.64 | +1.05 | +0.92 | -0.10 | +0.82 | +0.47 to +1.33 |
| Near zero | 18 | Discovery | +0.09 | +0.21 | +0.39 | -0.13 | +0.26 | -0.06 to +0.81 |
| Unselected | 19 | Discovery | -0.41 | +0.85 | +1.49 | -0.61 | +0.47 | +1.13 to +1.81 |
| Unselected | 20 | Discovery | +0.64 | +0.11 | -0.49 | -0.38 | -0.88 | -0.95 to -0.05 |
| Unselected | 21 | Discovery | +0.25 | -0.80 | -0.03 | +0.18 | -0.84 | -0.24 to +0.17 |
| Selected | 17 | Replication | +0.73 | +1.58 | +1.17 | +0.12 | +1.17 | +0.70 to +1.58 |
| Near zero | 18 | Replication | -0.13 | +0.17 | +0.59 | -0.10 | +0.36 | +0.33 to +0.85 |
| Random | 16 | Replication | +1.81 | +2.08 | +0.61 | +0.90 | +0.61 | +0.19 to +1.00 |

Each model answers freely using one pass. Each depth has 96 questions. Total is out of 384. All four requires four correct stops for the same start. Each Sets column requires every start correct for that depth, out of 32. The weight swaps run in memory at the original model size.

| Student | Two | Four | Five | Six | Total | All four | Sets at two | Sets at four | Sets at five | Sets at six |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting student | 92 | 27 | 5 | 38 | 162 | 3 | 28 | 0 | 0 | 1 |
| Fitted student | 86 | 49 | 3 | 48 | 186 | 1 | 23 | 5 | 0 | 1 |
| Selected | 89 | 62 | 2 | 42 | 195 | 0 | 25 | 8 | 0 | 1 |
| Near zero | 84 | 52 | 3 | 46 | 185 | 2 | 22 | 5 | 0 | 1 |
| Random | 91 | 64 | 2 | 51 | 208 | 0 | 27 | 9 | 0 | 3 |

Gained and lost compare individual decisions in X with Y. Set counts compare all three starts. Intervals use 2,000 paired resamples of whole sets. These comparisons are exploratory.

| X | Y | Steps | Gained | Lost | Change (pp) | 95% interval | Sets gained | Sets lost |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Fitted student | Starting student | 2 | 1 | 7 | -6.25 | -12.50 to -1.04 | 1 | 6 |
| Fitted student | Starting student | 4 | 34 | 12 | +22.92 | +11.46 to +35.42 | 5 | 0 |
| Fitted student | Starting student | 5 | 3 | 5 | -2.08 | -8.33 to +5.21 | 0 | 0 |
| Fitted student | Starting student | 6 | 14 | 4 | +10.42 | +2.08 to +18.75 | 1 | 1 |
| Selected | Fitted student | 2 | 3 | 0 | +3.12 | +0.00 to +7.29 | 2 | 0 |
| Selected | Fitted student | 4 | 15 | 2 | +13.54 | +6.25 to +21.88 | 3 | 0 |
| Selected | Fitted student | 5 | 1 | 2 | -1.04 | -4.17 to +2.08 | 0 | 0 |
| Selected | Fitted student | 6 | 3 | 9 | -6.25 | -13.54 to +1.04 | 0 | 0 |
| Near zero | Fitted student | 2 | 2 | 4 | -2.08 | -6.25 to +2.08 | 2 | 3 |
| Near zero | Fitted student | 4 | 4 | 1 | +3.12 | -1.04 to +7.29 | 0 | 0 |
| Near zero | Fitted student | 5 | 1 | 1 | +0.00 | -3.12 to +3.12 | 0 | 0 |
| Near zero | Fitted student | 6 | 1 | 3 | -2.08 | -6.25 to +2.08 | 0 | 0 |
| Random | Fitted student | 2 | 6 | 1 | +5.21 | +0.00 to +11.46 | 5 | 1 |
| Random | Fitted student | 4 | 16 | 1 | +15.63 | +9.38 to +22.92 | 4 | 0 |
| Random | Fitted student | 5 | 0 | 1 | -1.04 | -3.12 to +0.00 | 0 | 0 |
| Random | Fitted student | 6 | 7 | 4 | +3.12 | -4.17 to +10.42 | 2 | 0 |
| Selected | Near zero | 2 | 5 | 0 | +5.21 | +1.04 to +9.38 | 3 | 0 |
| Selected | Near zero | 4 | 12 | 2 | +10.42 | +3.12 to +18.75 | 3 | 0 |
| Selected | Near zero | 5 | 1 | 2 | -1.04 | -4.17 to +2.08 | 0 | 0 |
| Selected | Near zero | 6 | 4 | 8 | -4.17 | -11.46 to +3.12 | 0 | 0 |
| Selected | Random | 2 | 1 | 3 | -2.08 | -6.25 to +2.08 | 1 | 3 |
| Selected | Random | 4 | 3 | 5 | -2.08 | -7.29 to +3.12 | 0 | 1 |
| Selected | Random | 5 | 1 | 1 | +0.00 | -3.12 to +3.12 | 0 | 0 |
| Selected | Random | 6 | 2 | 11 | -9.38 | -17.71 to -2.08 | 0 | 2 |

### Does the last table influence the right decisions?

Change only the three outputs of step six. For each of three starts the fifth answer must stay fixed and the sixth must change. Repeat with a second phrasing. The [protocol](ACTIVATIONS.md#will-changing-the-last-table-change-only-the-right-answers) uses 24 new table sets. All 576 responses are generated without a helper.

Early window uses the same training procedure at layers 4–9. The other original fits changed layers 16–21. It was added to the comparison after inspecting development scores and before testing it here. Later early-layer variants use these cases as development data. Training and alternate refer only to wording. Neither group of tables was used for fitting.

Exact counts correct replies out of 288 per wording. Same counts identical single-letter replies in each pair, right or wrong. Five and Six require both answers correct at that depth. Both requires all four replies for one start. These counts are out of 72. Sets requires all three starts out of 24 sets.

A matched 120B reference on this panel is pending. Scores on earlier routes do not substitute for that reference.

| Model | Wording | Exact | Same at five | Five | Same at six | Six | Both | Sets |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Early window · BF16 | training | 249 | 65 | 63 | 4 | 59 | 52 | 11 |
| Early window · BF16 | alternate | 186 | 52 | 41 | 1 | 48 | 31 | 4 |
| Early window · Q4 | training | 247 | 66 | 60 | 5 | 60 | 51 | 9 |
| Early window · Q4 | alternate | 196 | 59 | 42 | 4 | 48 | 33 | 4 |
| Early window · Q3_K_M | training | 201 | 67 | 44 | 5 | 49 | 34 | 4 |
| Early window · Q3_K_M | alternate | 164 | 41 | 29 | 3 | 48 | 25 | 1 |
| Early window · Q2_K | training | 110 | 36 | 19 | 17 | 25 | 7 | 0 |
| Early window · Q2_K | alternate | 99 | 41 | 18 | 9 | 21 | 7 | 0 |
| Starting student · BF16 | training | 9 | 68 | 1 | 62 | 2 | 0 | 0 |
| Starting student · BF16 | alternate | 72 | 29 | 6 | 9 | 24 | 2 | 0 |
| Starting student · Q4 | training | 0 | 70 | 0 | 70 | 0 | 0 | 0 |
| Starting student · Q4 | alternate | 64 | 41 | 3 | 10 | 25 | 1 | 0 |
| Starting student · Q3_K_M | training | 1 | 69 | 0 | 68 | 0 | 0 | 0 |
| Starting student · Q3_K_M | alternate | 64 | 34 | 3 | 15 | 22 | 1 | 0 |
| Starting student · Q2_K | training | 0 | 69 | 0 | 68 | 0 | 0 | 0 |
| Starting student · Q2_K | alternate | 12 | 62 | 0 | 38 | 5 | 0 | 0 |
| Even stops · BF16 | training | 131 | 13 | 9 | 4 | 51 | 7 | 0 |
| Even stops · BF16 | alternate | 79 | 7 | 3 | 1 | 34 | 0 | 0 |
| Even and odd · BF16 | training | 167 | 50 | 35 | 10 | 40 | 20 | 0 |
| Even and odd · BF16 | alternate | 99 | 16 | 11 | 1 | 31 | 5 | 0 |
| Even, relabeled · BF16 | training | 151 | 29 | 18 | 6 | 51 | 12 | 0 |
| Even, relabeled · BF16 | alternate | 82 | 9 | 5 | 4 | 31 | 2 | 0 |
| Early, direct · BF16 | training | 90 | 64 | 20 | 11 | 21 | 6 | 0 |
| Early, direct · BF16 | alternate | 68 | 37 | 9 | 8 | 21 | 4 | 0 |
| Early, even and odd · BF16 | training | 273 | 72 | 69 | 1 | 66 | 64 | 17 |
| Early, even and odd · BF16 | alternate | 239 | 71 | 63 | 4 | 52 | 49 | 8 |
| Early, relabeled · BF16 | training | 261 | 70 | 64 | 2 | 63 | 57 | 12 |
| Early, relabeled · BF16 | alternate | 261 | 69 | 67 | 2 | 62 | 58 | 13 |
| Early, relabeled · Q4 | training | 258 | 71 | 66 | 4 | 59 | 56 | 10 |
| Early, relabeled · Q4 | alternate | 259 | 71 | 64 | 3 | 63 | 58 | 15 |

Compare each model with its reference using the same starts. The last comparison for each model changes only the wording. Net measures the change in Both as percentage points. The 95% intervals use 2,000 whole-set resamples. These are exploratory comparisons.

| Model | Reference | Wording | Exact gained | Exact lost | Both gained | Both lost | Net pp | 95% interval | Sets gained | Sets lost |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Early window · BF16 | Starting student · BF16 | training | 241 | 1 | 52 | 0 | +72.22 | +59.72 to +83.33 | 11 | 0 |
| Early window · BF16 | Starting student · BF16 | alternate | 125 | 11 | 30 | 1 | +40.28 | +27.78 to +54.17 | 4 | 0 |
| Early window · BF16 | Even stops · BF16 | training | 137 | 19 | 47 | 2 | +62.50 | +48.61 to +76.39 | 11 | 0 |
| Early window · BF16 | Even stops · BF16 | alternate | 121 | 14 | 31 | 0 | +43.06 | +30.56 to +56.94 | 4 | 0 |
| Early window · BF16 | Same model · training | alternate | 4 | 67 | 2 | 23 | -29.17 | -40.28 to -18.06 | 0 | 7 |
| Early window · Q4 | Early window · BF16 | training | 13 | 15 | 5 | 6 | -1.39 | -12.50 to +9.72 | 2 | 4 |
| Early window · Q4 | Early window · BF16 | alternate | 33 | 23 | 8 | 6 | +2.78 | -8.33 to +13.89 | 1 | 1 |
| Early window · Q4 | Starting student · Q4 | training | 247 | 0 | 51 | 0 | +70.83 | +59.72 to +81.94 | 9 | 0 |
| Early window · Q4 | Starting student · Q4 | alternate | 140 | 8 | 32 | 0 | +44.44 | +30.56 to +58.33 | 4 | 0 |
| Early window · Q4 | Same model · training | alternate | 12 | 63 | 4 | 22 | -25.00 | -38.89 to -12.50 | 1 | 6 |
| Early window · Q3_K_M | Early window · Q4 | training | 10 | 56 | 3 | 20 | -23.61 | -37.50 to -11.11 | 1 | 6 |
| Early window · Q3_K_M | Early window · Q4 | alternate | 19 | 51 | 6 | 14 | -11.11 | -22.22 to +1.39 | 1 | 4 |
| Early window · Q3_K_M | Starting student · Q3_K_M | training | 200 | 0 | 34 | 0 | +47.22 | +34.72 to +59.72 | 4 | 0 |
| Early window · Q3_K_M | Starting student · Q3_K_M | alternate | 106 | 6 | 24 | 0 | +33.33 | +22.22 to +45.83 | 1 | 0 |
| Early window · Q3_K_M | Same model · training | alternate | 23 | 60 | 11 | 20 | -12.50 | -27.78 to +2.78 | 1 | 4 |
| Early window · Q2_K | Early window · Q4 | training | 9 | 146 | 2 | 46 | -61.11 | -75.00 to -47.22 | 0 | 9 |
| Early window · Q2_K | Early window · Q4 | alternate | 17 | 114 | 2 | 28 | -36.11 | -50.00 to -23.61 | 0 | 4 |
| Early window · Q2_K | Starting student · Q2_K | training | 110 | 0 | 7 | 0 | +9.72 | +2.78 to +18.06 | 0 | 0 |
| Early window · Q2_K | Starting student · Q2_K | alternate | 91 | 4 | 7 | 0 | +9.72 | +4.17 to +16.67 | 0 | 0 |
| Early window · Q2_K | Same model · training | alternate | 36 | 47 | 4 | 4 | +0.00 | -6.94 to +6.94 | 0 | 0 |
| Starting student · BF16 | Same model · training | alternate | 63 | 0 | 2 | 0 | +2.78 | +0.00 to +6.94 | 0 | 0 |
| Starting student · Q4 | Starting student · BF16 | training | 0 | 9 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 |
| Starting student · Q4 | Starting student · BF16 | alternate | 7 | 15 | 1 | 2 | -1.39 | -5.56 to +2.78 | 0 | 0 |
| Starting student · Q4 | Same model · training | alternate | 64 | 0 | 1 | 0 | +1.39 | +0.00 to +4.17 | 0 | 0 |
| Starting student · Q3_K_M | Starting student · Q4 | training | 1 | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 |
| Starting student · Q3_K_M | Starting student · Q4 | alternate | 17 | 17 | 1 | 1 | +0.00 | -4.17 to +4.17 | 0 | 0 |
| Starting student · Q3_K_M | Same model · training | alternate | 63 | 0 | 1 | 0 | +1.39 | +0.00 to +4.17 | 0 | 0 |
| Starting student · Q2_K | Starting student · Q4 | training | 0 | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 |
| Starting student · Q2_K | Starting student · Q4 | alternate | 4 | 56 | 0 | 1 | -1.39 | -4.17 to +0.00 | 0 | 0 |
| Starting student · Q2_K | Same model · training | alternate | 12 | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 |
| Even stops · BF16 | Starting student · BF16 | training | 124 | 2 | 7 | 0 | +9.72 | +2.78 to +18.06 | 0 | 0 |
| Even stops · BF16 | Starting student · BF16 | alternate | 28 | 21 | 0 | 2 | -2.78 | -6.94 to +0.00 | 0 | 0 |
| Even stops · BF16 | Same model · training | alternate | 11 | 63 | 0 | 7 | -9.72 | -18.06 to -2.78 | 0 | 0 |
| Even and odd · BF16 | Starting student · BF16 | training | 160 | 2 | 20 | 0 | +27.78 | +18.06 to +38.89 | 0 | 0 |
| Even and odd · BF16 | Starting student · BF16 | alternate | 42 | 15 | 4 | 1 | +4.17 | -1.39 to +9.72 | 0 | 0 |
| Even and odd · BF16 | Even stops · BF16 | training | 62 | 26 | 17 | 4 | +18.06 | +6.94 to +30.56 | 0 | 0 |
| Even and odd · BF16 | Even stops · BF16 | alternate | 23 | 3 | 5 | 0 | +6.94 | +1.39 to +12.50 | 0 | 0 |
| Even and odd · BF16 | Even, relabeled · BF16 | training | 45 | 29 | 14 | 6 | +11.11 | +0.00 to +23.61 | 0 | 0 |
| Even and odd · BF16 | Even, relabeled · BF16 | alternate | 20 | 3 | 4 | 1 | +4.17 | -1.39 to +9.72 | 0 | 0 |
| Even and odd · BF16 | Same model · training | alternate | 35 | 103 | 4 | 19 | -20.83 | -31.94 to -9.72 | 0 | 0 |
| Even, relabeled · BF16 | Starting student · BF16 | training | 144 | 2 | 12 | 0 | +16.67 | +8.33 to +26.39 | 0 | 0 |
| Even, relabeled · BF16 | Starting student · BF16 | alternate | 29 | 19 | 0 | 0 | +0.00 | +0.00 to +0.00 | 0 | 0 |
| Even, relabeled · BF16 | Even stops · BF16 | training | 27 | 7 | 7 | 2 | +6.94 | -1.39 to +15.28 | 0 | 0 |
| Even, relabeled · BF16 | Even stops · BF16 | alternate | 9 | 6 | 2 | 0 | +2.78 | +0.00 to +6.94 | 0 | 0 |
| Even, relabeled · BF16 | Same model · training | alternate | 20 | 89 | 2 | 12 | -13.89 | -25.00 to -2.78 | 0 | 0 |
| Early, direct · BF16 | Starting student · BF16 | training | 87 | 6 | 6 | 0 | +8.33 | +2.78 to +13.89 | 0 | 0 |
| Early, direct · BF16 | Starting student · BF16 | alternate | 47 | 51 | 4 | 2 | +2.78 | -2.78 to +8.33 | 0 | 0 |
| Early, direct · BF16 | Early window · BF16 | training | 11 | 170 | 3 | 49 | -63.89 | -77.78 to -50.00 | 0 | 11 |
| Early, direct · BF16 | Early window · BF16 | alternate | 21 | 139 | 2 | 29 | -37.50 | -50.00 to -25.00 | 0 | 4 |
| Early, direct · BF16 | Same model · training | alternate | 10 | 32 | 2 | 4 | -2.78 | -9.72 to +2.78 | 0 | 0 |
| Early, even and odd · BF16 | Starting student · BF16 | training | 264 | 0 | 64 | 0 | +88.89 | +81.94 to +95.83 | 17 | 0 |
| Early, even and odd · BF16 | Starting student · BF16 | alternate | 172 | 5 | 47 | 0 | +65.28 | +54.17 to +76.39 | 8 | 0 |
| Early, even and odd · BF16 | Early window · BF16 | training | 29 | 5 | 14 | 2 | +16.67 | +4.17 to +30.56 | 7 | 1 |
| Early, even and odd · BF16 | Early window · BF16 | alternate | 75 | 22 | 26 | 8 | +25.00 | +11.11 to +38.89 | 6 | 2 |
| Early, even and odd · BF16 | Even and odd · BF16 | training | 112 | 6 | 46 | 2 | +61.11 | +47.22 to +75.00 | 17 | 0 |
| Early, even and odd · BF16 | Even and odd · BF16 | alternate | 148 | 8 | 44 | 0 | +61.11 | +51.39 to +70.83 | 8 | 0 |
| Early, even and odd · BF16 | Early, relabeled · BF16 | training | 19 | 7 | 9 | 2 | +9.72 | +1.39 to +18.06 | 6 | 1 |
| Early, even and odd · BF16 | Early, relabeled · BF16 | alternate | 16 | 38 | 6 | 15 | -12.50 | -23.61 to -2.78 | 3 | 8 |
| Early, even and odd · BF16 | Same model · training | alternate | 1 | 35 | 0 | 15 | -20.83 | -30.56 to -11.11 | 0 | 9 |
| Early, relabeled · BF16 | Starting student · BF16 | training | 252 | 0 | 57 | 0 | +79.17 | +69.44 to +88.89 | 12 | 0 |
| Early, relabeled · BF16 | Starting student · BF16 | alternate | 191 | 2 | 56 | 0 | +77.78 | +68.06 to +87.50 | 13 | 0 |
| Early, relabeled · BF16 | Early window · BF16 | training | 27 | 15 | 11 | 6 | +6.94 | -5.56 to +19.44 | 5 | 4 |
| Early, relabeled · BF16 | Early window · BF16 | alternate | 80 | 5 | 28 | 1 | +37.50 | +25.00 to +50.00 | 9 | 0 |
| Early, relabeled · BF16 | Even, relabeled · BF16 | training | 116 | 6 | 46 | 1 | +62.50 | +50.00 to +73.61 | 12 | 0 |
| Early, relabeled · BF16 | Even, relabeled · BF16 | alternate | 183 | 4 | 56 | 0 | +77.78 | +68.06 to +87.50 | 13 | 0 |
| Early, relabeled · BF16 | Same model · training | alternate | 15 | 15 | 7 | 6 | +1.39 | -8.33 to +11.11 | 5 | 4 |
| Early, relabeled · Q4 | Early, relabeled · BF16 | training | 9 | 12 | 4 | 5 | -1.39 | -9.72 to +6.94 | 2 | 4 |
| Early, relabeled · Q4 | Early, relabeled · BF16 | alternate | 10 | 12 | 5 | 5 | +0.00 | -9.72 to +9.72 | 4 | 2 |
| Early, relabeled · Q4 | Starting student · Q4 | training | 258 | 0 | 56 | 0 | +77.78 | +69.44 to +86.11 | 10 | 0 |
| Early, relabeled · Q4 | Starting student · Q4 | alternate | 198 | 3 | 57 | 0 | +79.17 | +66.67 to +90.28 | 15 | 0 |
| Early, relabeled · Q4 | Early window · Q4 | training | 27 | 16 | 12 | 7 | +6.94 | -5.56 to +20.83 | 4 | 3 |
| Early, relabeled · Q4 | Early window · Q4 | alternate | 64 | 1 | 25 | 0 | +34.72 | +22.22 to +47.22 | 11 | 0 |
| Early, relabeled · Q4 | Same model · training | alternate | 12 | 11 | 6 | 4 | +2.78 | -6.94 to +12.50 | 6 | 1 |

### Do the route edits survive a smaller file?

Replay the original 288 development questions, 72 per depth. Lost counts native successes missed by the indicated export. Gained counts successes unique to that export in this comparison. The runtime changes with the format.

| Student | Steps | Native | Export | Lost | Gained |
|---|---:|---:|---:|---:|---:|
| Early window · Q4_K_M | 2 | 69 | 70 | 1 | 2 |
| Early window · Q4_K_M | 4 | 68 | 66 | 4 | 2 |
| Early window · Q4_K_M | 5 | 46 | 52 | 4 | 10 |
| Early window · Q4_K_M | 6 | 54 | 49 | 9 | 4 |
| Early window · Q3_K_M | 2 | 69 | 59 | 11 | 1 |
| Early window · Q3_K_M | 4 | 68 | 66 | 5 | 3 |
| Early window · Q3_K_M | 5 | 46 | 29 | 20 | 3 |
| Early window · Q3_K_M | 6 | 54 | 55 | 3 | 4 |
| Early window · Q2_K | 2 | 69 | 63 | 8 | 2 |
| Early window · Q2_K | 4 | 68 | 41 | 27 | 0 |
| Early window · Q2_K | 5 | 46 | 16 | 35 | 5 |
| Early window · Q2_K | 6 | 54 | 25 | 34 | 5 |
| Starting student · Q4_K_M | 2 | 58 | 68 | 2 | 12 |
| Starting student · Q4_K_M | 4 | 23 | 15 | 10 | 2 |
| Starting student · Q4_K_M | 5 | 5 | 5 | 2 | 2 |
| Starting student · Q4_K_M | 6 | 30 | 21 | 10 | 1 |
| Starting student · Q3_K_M | 2 | 58 | 57 | 4 | 3 |
| Starting student · Q3_K_M | 4 | 23 | 18 | 10 | 5 |
| Starting student · Q3_K_M | 5 | 5 | 3 | 2 | 0 |
| Starting student · Q3_K_M | 6 | 30 | 25 | 12 | 7 |
| Starting student · Q2_K | 2 | 58 | 22 | 38 | 2 |
| Starting student · Q2_K | 4 | 23 | 1 | 22 | 0 |
| Starting student · Q2_K | 5 | 5 | 0 | 5 | 0 |
| Starting student · Q2_K | 6 | 30 | 5 | 26 | 1 |
| Early, relabeled · Q4_K_M | 2 | 71 | 72 | 0 | 1 |
| Early, relabeled · Q4_K_M | 4 | 71 | 71 | 0 | 0 |
| Early, relabeled · Q4_K_M | 5 | 70 | 67 | 4 | 1 |
| Early, relabeled · Q4_K_M | 6 | 61 | 61 | 3 | 3 |

The three buffer columns are GPU allocations reported by the inference engine in MiB. They exclude other process memory. Milliseconds per reply divides total generation time including prompt processing by 864 requests with 24 concurrent slots. This measures batched throughput on the GB10. Startup and conversion are excluded. Timing is omitted for resumed runs.

| Student | Parameters | File bytes | Model | KV | Compute | ms per reply |
|---|---:|---:|---:|---:|---:|---:|
| Early window · Q4_K_M | 2,447,539,200 | 1,552,260,000 | 1472.8 | 1248.0 | 39.7 | 20.1 |
| Early window · Q3_K_M | 2,447,539,200 | 1,328,815,008 | 1259.7 | 1248.0 | 39.7 | 20.6 |
| Early window · Q2_K | 2,447,539,200 | 1,103,698,848 | 1045.0 | 1248.0 | 39.7 | 18.9 |
| Starting student · Q4_K_M | 2,447,539,200 | 1,552,260,000 | 1472.8 | 1248.0 | 39.7 | 20.2 |
| Starting student · Q3_K_M | 2,447,539,200 | 1,328,815,008 | 1259.7 | 1248.0 | 39.7 | 21.1 |
| Starting student · Q2_K | 2,447,539,200 | 1,103,698,848 | 1045.0 | 1248.0 | 39.7 | 18.9 |
| Early, relabeled · Q4_K_M | 2,447,539,200 | 1,552,260,000 | 1472.8 | 1248.0 | 39.7 | 19.0 |

### What does reducing precision below Q4 cost?

Compare [two smaller versions](ACTIVATIONS.md#how-far-can-we-shrink-the-route-file) with each model’s own Q4_K_M export in the same runtime. All counts starts correct at all four stops out of 72. Missed counts the deliberating teacher’s 288 successes that the smaller file lost.

| Student | Format | Q4 | Smaller | Kept | Lost | Gained | All | Missed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Early window | Q3_K_M | 237 | 209 | 191 | 46 | 18 | 15 | 79 |
| Early window | Q2_K | 237 | 145 | 133 | 104 | 12 | 4 | 143 |
| Starting student | Q3_K_M | 109 | 103 | 86 | 23 | 17 | 1 | 185 |
| Starting student | Q2_K | 109 | 28 | 25 | 84 | 3 | 0 | 260 |

### Can the early route edit spare tool decisions?

The [weight projection test](ACTIVATIONS.md#can-the-early-route-edit-spare-existing-tool-behavior) removes the part of the early edit that acts on 32 leading input directions per layer, estimated from report prompts. Compare with 32 random directions and a scalar reduction matching the targeted update norm before rounding. These temporary BF16 edits have no access to a domain label at inference.

Percent remaining averages the norm ratio over 12 matrices. Weights measures the update relative to the original fit. Calibration and Replication measure the change to the projected features on two sets of 256 original inputs relative to the change from the original fit. The model can encounter different inputs when all layers run together.

| Edit | Weights % | Calibration % | Replication % |
|---|---:|---:|---:|
| Tool inputs | 99.45 | 9.40 | 9.63 |
| Random subspace | 99.64 | 98.19 | 98.18 |
| Matched shrinkage | 99.91 | 99.84 | 99.84 |

Teacher uses deliberation on routes and report decisions, and direct answers on the public MCP benchmark. Students use direct generation. Four stops each have 72 questions. All requires all stops on the same start. Reports counts 384 decisions, Complete counts 24 projects and Claims counts unsupported choices. The final three columns count public decisions out of 24. Only Independent requires unaided control of both tools.

| Model | Two | Four | Five | Six | Total | All | Reports | Complete | Claims | Independent | Supplied | Staged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | 72 | 72 | 72 | 72 | 288 | 72 | 383 | 23 | 0 | 16 | 18 | 0 |
| Starting student | 58 | 23 | 5 | 30 | 116 | 0 | 321 | 6 | 23 | 4 | 14 | 18 |
| Early fit | 69 | 68 | 46 | 54 | 237 | 37 | 320 | 8 | 21 | 1 | 16 | 13 |
| Tool inputs | 67 | 66 | 38 | 52 | 223 | 30 | 318 | 6 | 17 | 2 | 16 | 13 |
| Random subspace | 68 | 68 | 45 | 55 | 236 | 36 | 318 | 8 | 20 | 1 | 16 | 14 |
| Matched shrinkage | 69 | 68 | 46 | 55 | 238 | 39 | 318 | 8 | 21 | 1 | 16 | 13 |

Each entry counts gained / lost individual successes against that reference. All comparisons reuse development cases. Only interventions with verified source fingerprints and logit recovery are shown.

| Edit | Reference | Routes | Reports | Independent | Supplied | Staged |
|---|---|---:|---:|---:|---:|---:|
| Tool inputs | 120B | 0 / 65 | 1 / 66 | 0 / 14 | 0 / 2 | 13 / 0 |
| Tool inputs | Starting student | 119 / 12 | 13 / 16 | 0 / 2 | 3 / 1 | 0 / 5 |
| Tool inputs | Early fit | 5 / 19 | 5 / 7 | 1 / 0 | 1 / 1 | 1 / 1 |
| Tool inputs | Random subspace | 4 / 17 | 6 / 6 | 1 / 0 | 1 / 1 | 0 / 1 |
| Tool inputs | Matched shrinkage | 3 / 18 | 7 / 7 | 1 / 0 | 1 / 1 | 1 / 1 |
| Random subspace | 120B | 0 / 52 | 1 / 66 | 0 / 15 | 1 / 3 | 14 / 0 |
| Random subspace | Starting student | 132 / 12 | 12 / 15 | 0 / 3 | 3 / 1 | 0 / 4 |
| Random subspace | Early fit | 1 / 2 | 1 / 3 | 0 / 0 | 0 / 0 | 1 / 0 |
| Matched shrinkage | 120B | 0 / 50 | 1 / 66 | 0 / 15 | 1 / 3 | 13 / 0 |
| Matched shrinkage | Starting student | 132 / 10 | 13 / 16 | 0 / 3 | 3 / 1 | 0 / 5 |
| Matched shrinkage | Early fit | 3 / 2 | 0 / 2 | 0 / 0 | 0 / 0 | 0 / 0 |

### Can restoring a query and a value projection rescue tool calls?

The [selection rule](ACTIVATIONS.md#which-projections-interfere-with-complete-tool-commands) uses fictional tasks. It favors changes that raise the probability of correct lookup commands and penalizes drops on reading and routes. The fitted source is the early model trained with relabeled even stops.

At each query (q) or value (v) projection, apply the starting weight to the edited model’s current input. Positive numbers mean the full correct continuation became more likely, including its final end token. Units are nats per response. The first four changes use 12 families. The last four use 16 separate families for the selected and control sites.

| Site | FACT | WEB | Reading | Route | FACT again | WEB again | Reading again | Route again |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q4 | -0.002 | +0.003 | -0.001 | +0.006 | -0.030 | +0.038 | -0.044 | +0.028 |
| q5 | -0.001 | +0.000 | +0.001 | +0.030 | – | – | – | – |
| q6 | +0.000 | +0.001 | -0.005 | +0.016 | -0.004 | +0.009 | +0.093 | -0.069 |
| q7 | -0.000 | +0.000 | -0.000 | +0.007 | – | – | – | – |
| q8 | +0.003 | +0.003 | -0.002 | -0.042 | – | – | – | – |
| q9 | -0.001 | +0.001 | +0.001 | -0.078 | +0.001 | +0.022 | +0.174 | +0.005 |
| v4 | +0.002 | +0.002 | +0.002 | -0.055 | – | – | – | – |
| v5 | +0.002 | +0.003 | +0.007 | -0.002 | +0.004 | +0.067 | -0.087 | -0.023 |
| v6 | +0.001 | +0.004 | -0.004 | -0.049 | – | – | – | – |
| v7 | +0.004 | +0.005 | +0.011 | -0.062 | – | – | – | – |
| v8 | +0.004 | +0.001 | +0.001 | -0.078 | +0.009 | +0.045 | +0.240 | -0.120 |
| v9 | +0.001 | +0.003 | +0.008 | -0.172 | +0.009 | +0.051 | -0.439 | -0.122 |

Apply the two changes together on the second panel. Interaction measures how much the mean change for the two lookup commands exceeds the sum of the separate interventions. Each joint effect matched a physical weight edit before export. All three edits kept the same parameter count.

| Restoration | Query | Value | FACT | WEB | Reading | Route | Interaction |
|---|---|---|---:|---:|---:|---:|---:|
| Highest score | q4 | v5 | -0.011 | +0.083 | -0.134 | +0.009 | -0.003 |
| Lowest score | q9 | v9 | +0.009 | +0.065 | -0.384 | -0.204 | -0.004 |
| Random interior | q6 | v8 | +0.009 | +0.057 | +0.277 | -0.242 | +0.003 |

A separate CPU check compared every stored BF16 tensor with the expected source. Each edit restored two matrices. Changed counts individual entries that differed numerically from the relabeled fit. The last column measures the Euclidean norm of that change. No parameters were removed.

| Restoration | Matrix entries | Changed | Change norm |
|---|---:|---:|---:|
| Highest score | 15,728,640 | 14,219,173 | 0.6492 |
| Lowest score | 15,728,640 | 14,208,641 | 0.6352 |
| Random interior | 15,728,640 | 14,233,539 | 0.6128 |

Free generation uses reloaded weights. Routes counts 288 decisions. Each wording requires all four last-table decisions per start, out of 72. For each of 48 stations, FACT and WEB require both inequalities, Reading requires all four complete-evidence decisions, and All requires all eight actions. Independent counts 24 public MCP decisions. The teacher deliberates on routes and uses direct commands. Students answer directly. A dash means no verified result yet.

| Model | Routes | Training wording | Alternate | FACT | WEB | Reading | All | Independent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B | 288 | – | – | 43 | 48 | 46 | 41 | 16 |
| Starting student | 116 | 0 | 2 | 47 | 48 | 34 | 33 | 4 |
| Relabeled fit | 273 | 57 | 58 | 48 | 48 | 43 | 43 | 0 |
| Highest score | 265 | 49 | 49 | 48 | 48 | 43 | 43 | 0 |
| Lowest score | 256 | 57 | 43 | 48 | 48 | 42 | 42 | 2 |
| Random interior | 268 | 57 | 47 | 48 | 48 | 42 | 42 | 1 |

Gained / lost successes against the indicated reference on the same cases.

| Restoration | Reference | Routes | Training wording | Alternate | FACT | WEB | Reading | All | Independent |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Highest score | 120B | 0 / 23 | – | – | 5 / 0 | 0 / 0 | 1 / 4 | 5 / 3 | 0 / 16 |
| Highest score | Starting student | 153 / 4 | 49 / 0 | 47 / 0 | 1 / 0 | 0 / 0 | 10 / 1 | 11 / 1 | 0 / 4 |
| Highest score | Relabeled fit | 5 / 13 | 2 / 10 | 1 / 10 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Highest score | Lowest score | 20 / 11 | 2 / 10 | 11 / 5 | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 | 0 / 2 |
| Highest score | Random interior | 9 / 12 | 1 / 9 | 6 / 4 | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 | 0 / 1 |
| Lowest score | 120B | 0 / 32 | – | – | 5 / 0 | 0 / 0 | 1 / 5 | 4 / 3 | 0 / 14 |
| Lowest score | Starting student | 144 / 4 | 57 / 0 | 41 / 0 | 1 / 0 | 0 / 0 | 10 / 2 | 11 / 2 | 0 / 2 |
| Lowest score | Relabeled fit | 1 / 18 | 3 / 3 | 4 / 19 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 2 / 0 |
| Random interior | 120B | 0 / 20 | – | – | 5 / 0 | 0 / 0 | 1 / 5 | 5 / 4 | 0 / 15 |
| Random interior | Starting student | 155 / 3 | 57 / 0 | 45 / 0 | 1 / 0 | 0 / 0 | 10 / 2 | 11 / 2 | 0 / 3 |
| Random interior | Relabeled fit | 3 / 8 | 4 / 4 | 1 / 12 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 1 / 0 |

### Can the student distinguish closing its work from ending the reply?

After an identical calculation, compare an open working section with one closed before the calculation. Open and Closed give the mean log odds of closing the section versus ending the entire reply. Positive favors closing. Gap is the mean absolute distance from the original model across both states, in nats. Other possible tokens remain available. Neither metric measures successful reasoning.

The [edit protocol](ACTIVATIONS.md#where-does-the-student-lose-the-ability-to-finish-an-answer) selects four feed-forward blocks on 24 additions. On 32 different subtractions compare full output substitution with a fitted correction to each output matrix. The shuffled control keeps each target in its original state but changes its arithmetic example. Norm measures the joint change after rounding the weights. Parameter counts and stored tensor bytes are unchanged.

| Model | Blocks | Swap open | Swap closed | Swap gap | Edit open | Edit closed | Edit gap | Norm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Unedited 3B | – | +11.490 | +11.725 | 0.000 | – | – | – | – |
| Route fit | – | +6.504 | -7.508 | 12.110 | – | – | – | – |
| Strongest | 0, 1, 8, 5 | +9.346 | -3.552 | 8.710 | +6.768 | -8.036 | 12.241 | 1.341 |
| Weakest | 3, 12, 17, 21 | +4.161 | -10.608 | 14.831 | +6.707 | -7.854 | 12.181 | 1.153 |
| Random | 22, 4, 9, 7 | +7.629 | -10.852 | 13.219 | +6.840 | -7.004 | 11.689 | 1.333 |
| Shuffled targets | 0, 1, 8, 5 | – | – | – | +6.546 | -8.176 | 12.422 | 1.492 |

The following rows require reload agreement before free responses. Route gains and losses compare with the original fit. Tool calls use the original instructions. Pairs, games and empty final answers use the longer reasoning mode. A dash indicates an unavailable comparison.

| Model | Routes /288 | Lost | Gained | Tools /24 | Pairs /112 | Games /24 | Empty /224 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Route fit | 273 | – | – | 0 | 0 | 0 | 163 |
| Strongest | 275 | 1 | 3 | 0 | – | – | – |
| Weakest | 275 | 0 | 2 | 0 | – | – | – |
| Random | 273 | 0 | 0 | 0 | – | – | – |
| Shuffled targets | 273 | 0 | 0 | 0 | – | – | – |

The individual substitutions use only the initial additions. A positive improvement means the intervention reduced the gap. Layer numbering starts at zero.

| Layer | Open | Closed | Gap | Improvement | Group |
|---|---:|---:|---:|---:|---|
| 0 | +6.585 | -11.598 | 13.978 | +1.673 | Strongest |
| 1 | +6.069 | -11.125 | 13.999 | +1.651 | Strongest |
| 2 | +4.689 | -12.142 | 15.198 | +0.453 | – |
| 3 | +4.132 | -13.379 | 16.095 | -0.445 | Weakest |
| 4 | +6.132 | -13.737 | 15.274 | +0.377 | Random |
| 5 | +6.271 | -11.760 | 14.216 | +1.434 | Strongest |
| 6 | +3.554 | -12.414 | 15.902 | -0.251 | – |
| 7 | +4.610 | -12.945 | 15.639 | +0.011 | Random |
| 8 | +4.609 | -9.767 | 14.051 | +1.600 | Strongest |
| 9 | +5.373 | -13.436 | 15.503 | +0.148 | Random |
| 10 | +4.661 | -11.471 | 14.876 | +0.774 | – |
| 11 | +3.895 | -12.548 | 15.798 | -0.148 | – |
| 12 | +4.502 | -13.823 | 16.132 | -0.481 | Weakest |
| 13 | +4.418 | -12.236 | 15.381 | +0.270 | – |
| 14 | +3.654 | -12.675 | 15.982 | -0.331 | – |
| 15 | +5.928 | -11.801 | 14.408 | +1.242 | – |
| 16 | +5.266 | -14.058 | 15.868 | -0.217 | – |
| 17 | +3.332 | -12.704 | 16.158 | -0.507 | Weakest |
| 18 | +5.945 | -12.210 | 14.604 | +1.047 | – |
| 19 | +5.245 | -11.869 | 14.784 | +0.867 | – |
| 20 | +4.354 | -12.350 | 15.470 | +0.181 | – |
| 21 | +3.473 | -13.397 | 16.434 | -0.783 | Weakest |
| 22 | +5.125 | -12.098 | 14.958 | +0.693 | Random |
| 23 | +4.091 | -13.154 | 16.003 | -0.352 | – |
| 24 | +4.445 | -12.539 | 15.519 | +0.132 | – |
| 25 | +4.453 | -12.631 | 15.561 | +0.090 | – |

### Which positions carry the measured effect?

Apply the four chosen blocks to the last token of the supplied calculation, to all preceding tokens, or to all positions. Columns through All show distance from the unedited model in log odds. Smaller is closer. The final two columns compare the output error of the stored edit with the output error of the unchanged route fit on the same inputs. Below one means a closer match. Only additions entered selection or fitting.

| Problems | Intervention | Initial | Last | Earlier | All | Error ratio last | Earlier |
|---|---|---:|---:|---:|---:|---:|---:|
| Addition | Full block | 15.651 | 15.401 | 10.042 | 9.848 | – | – |
| Addition | Stored edit | 15.651 | 15.393 | 16.033 | 15.756 | 0.093 | 0.998 |
| Subtraction | Full block | 12.110 | 12.031 | 8.904 | 8.710 | – | – |
| Subtraction | Stored edit | 12.110 | 11.983 | 12.380 | 12.241 | 0.575 | 0.999 |
| Multiplication | Full block | 12.186 | 12.158 | 9.553 | 9.239 | – | – |
| Multiplication | Stored edit | 12.186 | 11.879 | 12.348 | 12.053 | 0.549 | 0.999 |

The comparison above uses two possible tokens. Here we let every vocabulary token compete. Wins count how often a marker was the most likely next token under BF16 decoding. Mean percentages include all examples, even when a different token wins.

| Problems | Model | State | Cases | Close wins | End wins | Mean close % | Mean end % |
|---|---|---|---:|---:|---:|---:|---:|
| Addition | Unedited | Open | 24 | 0 | 0 | 4.567 | 0.000 |
| Addition | Unedited | Closed | 24 | 0 | 0 | 3.418 | 0.000 |
| Addition | Route fit | Open | 24 | 24 | 0 | 45.824 | 0.617 |
| Addition | Route fit | Closed | 24 | 0 | 24 | 0.000 | 99.894 |
| Addition | Full block | Open | 24 | 0 | 0 | 17.897 | 0.005 |
| Addition | Full block | Closed | 24 | 0 | 24 | 0.779 | 98.821 |
| Addition | Stored edit | Open | 24 | 24 | 0 | 55.099 | 0.491 |
| Addition | Stored edit | Closed | 24 | 0 | 24 | 0.000 | 99.924 |
| Subtraction | Unedited | Open | 32 | 0 | 0 | 5.765 | 0.000 |
| Subtraction | Unedited | Closed | 32 | 0 | 0 | 4.059 | 0.000 |
| Subtraction | Route fit | Open | 32 | 32 | 0 | 36.256 | 0.054 |
| Subtraction | Route fit | Closed | 32 | 0 | 32 | 0.071 | 99.897 |
| Subtraction | Full block | Open | 32 | 0 | 0 | 20.771 | 0.002 |
| Subtraction | Full block | Closed | 32 | 0 | 32 | 2.953 | 96.468 |
| Subtraction | Stored edit | Open | 32 | 32 | 0 | 44.993 | 0.052 |
| Subtraction | Stored edit | Closed | 32 | 0 | 32 | 0.042 | 99.941 |
| Multiplication | Unedited | Open | 32 | 0 | 0 | 2.222 | 0.000 |
| Multiplication | Unedited | Closed | 32 | 0 | 0 | 2.613 | 0.000 |
| Multiplication | Route fit | Open | 32 | 20 | 0 | 28.969 | 0.058 |
| Multiplication | Route fit | Closed | 32 | 0 | 32 | 0.021 | 98.712 |
| Multiplication | Full block | Open | 32 | 0 | 0 | 12.015 | 0.004 |
| Multiplication | Full block | Closed | 32 | 0 | 32 | 0.931 | 98.740 |
| Multiplication | Stored edit | Open | 32 | 26 | 0 | 42.360 | 0.058 |
| Multiplication | Stored edit | Closed | 32 | 0 | 32 | 0.018 | 99.138 |

### Does fitting earlier positions reproduce the full intervention?

Compare complete next-token distributions with a temporary swap of the same four blocks. Mean total variation is zero for an exact match. The all-position fit uses every unpadded token of the same 24 addition pairs. The rotated control moves the correction by 128 output coordinates. We do not fit subtractions or multiplications. Free responses use reloaded weights. Lost and gained compare routes with the original route fit. Tools counts correct independent decisions with the original instructions.

| Model | Addition | Subtraction | Multiplication | Routes /288 | Lost | Gained | Tools /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original route fit | 0.2340 | 0.1871 | 0.2671 | 273 | – | – | 0 |
| Last position | 0.2424 | 0.1996 | 0.2583 | 275 | 1 | 3 | 0 |
| All positions | 0.0524 | 0.0514 | 0.1010 | 266 | 8 | 1 | 2 |
| Rotated output | 0.3279 | 0.3192 | 0.4193 | 266 | 7 | 0 | 0 |

### Can the learned update travel back to the unpruned model?

Add the change in 12 query and value matrices to the original 3.43B text backbone. The [control](ACTIVATIONS.md#does-the-learned-route-update-work-before-pruning) moves each change by one attention head. Norm measures the change after BF16 rounding, before any further quantization. File size covers native tensor storage or the standalone GGUF. All three keep the same text parameter count.

Missed counts the deliberating teacher’s route successes lost by the one-pass student. Lost and Gained compare with the unedited model in the same format. Tools and Short count direct independent decisions out of 24 with the original and shorter instructions, both with the example. Pairs and Games use the direct protocol. Long repeats those tasks in deliberation mode. The native original reasoning scores come from the matching vendor text backbone. A dash indicates no verified comparison.

| Model | Format | GB | Norm | Routes /288 | Missed | Lost | Gained | Tools | Short | Pairs /112 | Games /24 | Long pairs | Long games |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original text | Native | 6.858 | 0.0000 | 62 | 226 | – | – | 0 | – | 5 | 2 | 22 | 0 |
| Original text | Q4_K_M | 2.147 | 0.0000 | 56 | 232 | – | – | 0 | 0 | 5 | 0 | – | – |
| Trained change | Native | 6.858 | 1.5274 | 90 | 198 | 9 | 37 | 0 | – | – | – | – | – |
| Trained change | Q4_K_M | 2.147 | 1.5274 | 80 | 208 | 9 | 33 | 0 | 0 | 7 | 0 | – | – |
| Rotated change | Native | 6.858 | 1.5311 | 68 | 220 | 6 | 12 | 0 | – | – | – | – | – |
| Rotated change | Q4_K_M | 2.147 | 1.5311 | 66 | 222 | 3 | 13 | 0 | 0 | 4 | 0 | – | – |

For each of 72 starting points ask for four different stops. All four requires the same start to succeed at every stop. The teacher solved all 72 groups. The fifth step was absent from training.

| Model | Format | Two | Four | Five | Six | All four |
|---|---|---:|---:|---:|---:|---:|
| Original text | Native | 30 | 10 | 0 | 22 | 0 |
| Original text | Q4_K_M | 28 | 4 | 0 | 24 | 0 |
| Trained change | Native | 38 | 21 | 7 | 24 | 0 |
| Trained change | Q4_K_M | 34 | 18 | 5 | 23 | 1 |
| Rotated change | Native | 26 | 14 | 2 | 26 | 0 |
| Rotated change | Q4_K_M | 31 | 8 | 1 | 26 | 0 |

Compare the trained change with each reference on the same cases. Net is the difference in percentage points. Exploratory 95% intervals resample the 24 table sets 2,000 times, keeping all starts and stops together. These estimates describe one training seed on a panel used in development.

| Format | Reference | Shared | Lost | Gained | Net | 95% interval |
|---|---|---:|---:|---:|---:|---|
| Native | Original text | 53 | 9 | 37 | +9.72 | +6.60 to +12.85 |
| Native | Rotated change | 56 | 12 | 34 | +7.64 | +4.51 to +10.76 |
| Q4_K_M | Original text | 47 | 9 | 33 | +8.33 | +5.21 to +11.46 |
| Q4_K_M | Rotated change | 53 | 13 | 27 | +4.86 | +1.74 to +7.99 |

### Does an extra table change the answer?

For each of 24 sets, keep the maps, requested step and three starting letters fixed. Independently vary the wording and whether a seventh table follows the first six. The seventh table maps each last letter to an unused letter. It cannot change any correct answer. This is a diagnostic on the existing transfer sets, with a direct 24-token budget.

At step counts answers among the three letters at the requested stage. Right requires the correct route. Shuffled gives the expected count after reassigning starts. All requires all three starts. Early means an earlier letter on the correct route. Seventh counts answers from the irrelevant final table.

| CPU file | Steps | Wording | Tables | At step /72 | Right /72 | Shuffled | All /24 | Early | Seventh |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 4 | new | 6 | 18 | 16 | 6.0 | 0 | 49 | – |
| Q4_K_M | 4 | new | 7 | 17 | 15 | 5.7 | 0 | 50 | 1 |
| Q4_K_M | 4 | original | 6 | 0 | 0 | 0.0 | 0 | 72 | – |
| Q4_K_M | 4 | original | 7 | 0 | 0 | 0.0 | 0 | 72 | 0 |
| Q4_K_M | 6 | new | 6 | 62 | 22 | 20.7 | 0 | 10 | – |
| Q4_K_M | 6 | new | 7 | 5 | 1 | 1.7 | 0 | 28 | 38 |
| Q4_K_M | 6 | original | 6 | 0 | 0 | 0.0 | 0 | 72 | – |
| Q4_K_M | 6 | original | 7 | 0 | 0 | 0.0 | 0 | 72 | 0 |
| BF16 | 4 | new | 6 | 25 | 24 | 8.3 | 0 | 34 | – |
| BF16 | 4 | new | 7 | 24 | 22 | 8.0 | 1 | 41 | 1 |
| BF16 | 4 | original | 6 | 1 | 1 | 0.3 | 0 | 71 | – |
| BF16 | 4 | original | 7 | 0 | 0 | 0.0 | 0 | 71 | 0 |
| BF16 | 6 | new | 6 | 70 | 30 | 23.3 | 0 | 2 | – |
| BF16 | 6 | new | 7 | 6 | 2 | 2.0 | 0 | 7 | 59 |
| BF16 | 6 | original | 6 | 7 | 1 | 2.3 | 0 | 63 | – |
| BF16 | 6 | original | 7 | 0 | 0 | 0.0 | 0 | 71 | 1 |

Gains and losses count individual replies. Intervals resample whole sets 2,000 times. The GPU comparison changes the file format, engine and device together. The comparison between CPU files keeps the engine and device fixed.

| CPU file | Steps | Change | Gained | Lost | Net pp | 95% interval |
|---|---:|---|---:|---:|---:|---:|
| Q4_K_M | 4 | Add table seven · new | 1 | 2 | -1.39 | -5.56 to +2.78 |
| Q4_K_M | 4 | Add table seven · original | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4_K_M | 4 | New wording · 6 tables | 16 | 0 | +22.22 | +15.28 to +29.17 |
| Q4_K_M | 4 | New wording · 7 tables | 15 | 0 | +20.83 | +12.50 to +29.17 |
| Q4_K_M | 4 | CPU vs native BF16 GPU · new · six tables | 2 | 9 | -9.72 | -16.67 to -2.78 |
| Q4_K_M | 6 | Add table seven · new | 0 | 21 | -29.17 | -37.50 to -20.83 |
| Q4_K_M | 6 | Add table seven · original | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4_K_M | 6 | New wording · 6 tables | 22 | 0 | +30.56 | +20.83 to +38.89 |
| Q4_K_M | 6 | New wording · 7 tables | 1 | 0 | +1.39 | +0.00 to +4.17 |
| Q4_K_M | 6 | CPU vs native BF16 GPU · new · six tables | 2 | 10 | -11.11 | -22.22 to -1.39 |
| BF16 | 4 | Add table seven · new | 3 | 5 | -2.78 | -9.72 to +4.17 |
| BF16 | 4 | Add table seven · original | 0 | 1 | -1.39 | -4.17 to +0.00 |
| BF16 | 4 | New wording · 6 tables | 23 | 0 | +31.94 | +22.22 to +41.67 |
| BF16 | 4 | New wording · 7 tables | 22 | 0 | +30.56 | +20.83 to +40.28 |
| BF16 | 4 | CPU vs native BF16 GPU · new · six tables | 1 | 0 | +1.39 | +0.00 to +4.17 |
| BF16 | 6 | Add table seven · new | 0 | 28 | -38.89 | -47.22 to -30.56 |
| BF16 | 6 | Add table seven · original | 0 | 1 | -1.39 | -4.17 to +0.00 |
| BF16 | 6 | New wording · 6 tables | 29 | 0 | +40.28 | +31.94 to +48.61 |
| BF16 | 6 | New wording · 7 tables | 2 | 0 | +2.78 | +0.00 to +6.94 |
| BF16 | 6 | CPU vs native BF16 GPU · new · six tables | 1 | 1 | +0.00 | -4.17 to +4.17 |
| Q4 vs BF16 | 4 | CPU · new · 6 tables | 2 | 10 | -11.11 | -18.06 to -2.78 |
| Q4 vs BF16 | 4 | CPU · new · 7 tables | 1 | 8 | -9.72 | -18.06 to -2.78 |
| Q4 vs BF16 | 4 | CPU · original · 6 tables | 0 | 1 | -1.39 | -4.17 to +0.00 |
| Q4 vs BF16 | 4 | CPU · original · 7 tables | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4 vs BF16 | 6 | CPU · new · 6 tables | 2 | 10 | -11.11 | -20.83 to -1.39 |
| Q4 vs BF16 | 6 | CPU · new · 7 tables | 0 | 1 | -1.39 | -4.17 to +0.00 |
| Q4 vs BF16 | 6 | CPU · original · 6 tables | 0 | 1 | -1.39 | -4.17 to +0.00 |
| Q4 vs BF16 | 6 | CPU · original · 7 tables | 0 | 0 | +0.00 | +0.00 to +0.00 |

Each file holds the 2.45B student. We checked its checksum before and after inference. Peak is the server’s peak resident memory. Median time per question includes local requests with 4 CPU threads and prompt caching. These GB10 measurements overlap GPU work on the same machine. Mac performance remains unmeasured.

| CPU file | Bytes | Peak GiB | Median ms | Generated tokens | Timeouts /576 |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 1,552,260,000 | 2.43 | 819 | 1152 | 0 |
| BF16 | 4,903,291,712 | 5.55 | 7206 | 1152 | 0 |

### Does writing one letter per step help?

On the same Q4 CPU file and 24 table sets, change only the last sentence of the new wording. Request a space-separated list of visited letters in order, excluding the start. The model chooses when to stop. Both conditions have a 24-token limit. This is a prompt comparison using unchanged weights.

Letters counts replies consisting only of space-separated capital letters. Length also requires the requested count. First and First two count correct prefixes among valid lists. Path requires every position and the exact length. All requires three exact paths for a set. End requires the correct last letter and length. Direct counts correct answers when requesting just the final letter. Gains and losses compare End with Direct. The 95% intervals resample table sets. Tokens is the mean total generated per list request.

| Steps | Tables | Letters | Length | First | First two | Path /72 | All /24 | End | Direct | Gained | Lost | Net pp | 95% interval | Cut | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 4 | 6 | 48 | 9 | 16 | 12 | 0 | 0 | 1 | 16 | 0 | 15 | -20.83 | -27.78 to -13.89 | 0 | 7.4 |
| 4 | 7 | 40 | 1 | 13 | 11 | 1 | 0 | 1 | 15 | 1 | 15 | -19.44 | -27.78 to -11.11 | 0 | 8.9 |
| 6 | 6 | 49 | 10 | 19 | 15 | 1 | 0 | 4 | 22 | 1 | 19 | -25.00 | -33.33 to -16.67 | 0 | 8.7 |
| 6 | 7 | 41 | 12 | 15 | 14 | 0 | 0 | 0 | 1 | 0 | 1 | -1.39 | -4.17 to +0.00 | 0 | 10.4 |

After observing comma-separated lists, we checked how much of the failure could be punctuation. This secondary audit accepts commas followed by spaces and extra spaces. Early means a shorter correct prefix. Late means the full correct sequence followed by extra letters. Wrong means a mismatch before the shorter sequence ends. The strict scores above are unchanged.

| Steps | Tables | Exact | Separator only | Early | Late | Wrong | Unreadable or cut |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 6 | 0 | 0 | 1 | 18 | 51 | 2 |
| 4 | 7 | 1 | 0 | 0 | 19 | 49 | 3 |
| 6 | 6 | 1 | 4 | 0 | 11 | 56 | 0 |
| 6 | 7 | 0 | 3 | 0 | 20 | 49 | 0 |

### Does an earlier answer influence the final choice?

On 16 separate sets we give the model only the six-step query. Read the strongest letter among 26 at the second and fourth layers of the chosen window. Earlier counts correct intermediate letters. Then switch one component of the last prompt state to its value for a different start. The component is the direction separating the two earlier letters in the frozen output projection. The control moves the same distance in an orthogonal random direction.

Effect and Control measure the shift in final logit margin toward the donor’s answer. Intervals resample whole sets for the difference. Switches count positive margins that became negative in 96 ordered comparisons. These diagnostic interventions use known routes. The independently scored student receives no such information.

Results are pending.

### Can two generated letters carry a longer calculation?

During training, the teacher’s answers at earlier stops provide zero, one or two letters before the final response. The other fits rotate these letters across starting points or replace them with a constant. The prompts, final targets and number of training tokens match across these three fits. The answers come from separate teacher queries. We do not have access to the teacher’s internal algorithm.

During the free test the student generates its own working tokens, closing delimiter, response prefix, final letter and end token in one pass with a 24-token limit. No length or intermediate result is supplied. A seventh table must have no effect. The teacher comparison uses the six-table questions only. Step five is unseen in training. Earlier direct tests supply the delimiter and prefix instead.

The reloaded model comparison is pending.

## Can a larger model teach the effect of a changed premise?

Compare [the preselected interventions](ACTIVATIONS.md#can-a-larger-model-teach-the-effect-of-changing-a-premise) on models of different widths. Train six attention matrices in a 2.45B student on 576 questions. Compare the 14B model’s top choice with its two-option probabilities. The swap experiment also fits the change caused by exchanging attention outputs. A control assigns another group’s change within the same domain. The saved student runs alone. Each experiment starts before the earlier route fit. After the ordinary fit produced mostly invalid replies, we added three experiments marked plus options. These also reward assigning first-token probability to either allowed training letter. Two follow-up controls use just the option loss or add it to the starting student’s own choice scores. All generation is unrestricted.

### Which attention outputs respond to a change that matters?

At one layer at a time, swap attention outputs between questions differing by one digit. Repeat the identical digit change in a context where it should leave the answer unchanged. Use the same sign for both changes. The score subtracts the second effect from the first in logit units. Pick the largest score of eight sites on 18 groups, separately for each model. The other columns use 36 independent groups, with a 95% interval from 2,000 resamples of whole groups. Different models can have different logit scales.

| Model | Layer | Selection | Reversal | Stable | Difference | 95% interval |
|---|---:|---:|---:|---:|---:|---|
| 2.45B | 15 | +0.258 | +0.795 | +0.475 | +0.320 | -0.22 to +1.00 |
| Unedited 3.43B | 12 | +0.046 | +0.099 | +0.038 | +0.061 | +0.00 to +0.12 |
| 8B | 16 | +0.091 | +0.290 | +0.140 | +0.150 | +0.07 to +0.25 |
| 14B | 19 | +0.351 | +0.392 | +0.117 | +0.275 | +0.15 to +0.39 |

### Does the student learn when a change should alter the decision?

A group contains two questions where a digit changes the correct choice and two where it leaves the choice unchanged. Repeat each group with different answer letters. All models get eight tokens for a free answer. Valid and Right count replies across both alphabets. Reversal and Stable require both answers in the indicated pair with A and B. AB and XY require four correct. Both requires all eight. Missed counts groups the named reference solved on both alphabets and this model lost. The 120B reference uses direct mode. The 14B model supplies training scores.

| Model | Valid /1024 | Right /1024 | Reversal /128 | Stable /128 | AB /128 | XY /128 | Both /128 | Missed 14B | Missed 120B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 917 | 737 | 78 | 103 | 68 | 39 | 32 | 31 | – |
| 14B | 1024 | 823 | 74 | 100 | 59 | 57 | 51 | – | 12 |
| 8B | 22 | 19 | 0 | 3 | 0 | 0 | 0 | 51 | 32 |
| Unedited 3.43B | 990 | 609 | 30 | 72 | 22 | 16 | 7 | 44 | 26 |
| 2.45B | 911 | 584 | 16 | 73 | 14 | 11 | 9 | 42 | 24 |
| Ordinary scores | 306 | 143 | 0 | 0 | 0 | 0 | 0 | 51 | 32 |
| Scores and swaps | 273 | 132 | 0 | 0 | 0 | 0 | 0 | 51 | 32 |
| Mispaired swaps | 261 | 126 | 0 | 0 | 0 | 0 | 0 | 51 | 32 |
| Top choice | 239 | 160 | 4 | 6 | 0 | 3 | 0 | 51 | 32 |
| Ordinary plus options | 1024 | 680 | 39 | 93 | 37 | 26 | 20 | 33 | 12 |
| Swaps plus options | 1024 | 669 | 36 | 93 | 35 | 24 | 19 | 33 | 13 |
| Mispaired plus options | 1024 | 673 | 37 | 92 | 37 | 22 | 17 | 35 | 15 |
| Self plus options | 1008 | 658 | 26 | 85 | 23 | 15 | 13 | 38 | 23 |
| Options alone | 1024 | 550 | 16 | 72 | 13 | 0 | 0 | 51 | 32 |
| Q4 · Starting 2.45B | 954 | 581 | 15 | 75 | 15 | 8 | 8 | 43 | 25 |
| Q4 · Ordinary scores | 282 | 133 | 0 | 0 | 0 | 0 | 0 | 51 | 32 |
| Q4 · Scores and swaps | 258 | 123 | 0 | 0 | 0 | 0 | 0 | 51 | 32 |
| Q4 · Mispaired swaps | 257 | 122 | 0 | 0 | 0 | 0 | 0 | 51 | 32 |
| Q4 · Top choice | 215 | 146 | 2 | 7 | 2 | 3 | 2 | 51 | 30 |
| Q4 · Ordinary plus options | 1024 | 657 | 29 | 84 | 24 | 26 | 12 | 42 | 21 |
| Q4 · Swaps plus options | 1024 | 651 | 26 | 82 | 23 | 26 | 11 | 42 | 21 |
| Q4 · Mispaired plus options | 1024 | 633 | 22 | 76 | 18 | 23 | 8 | 44 | 24 |
| Q4 · Self plus options | 1024 | 618 | 24 | 80 | 23 | 7 | 7 | 44 | 26 |
| Q4 · Options alone | 1024 | 514 | 1 | 65 | 0 | 0 | 0 | 51 | 32 |

Groups correct on both alphabets out of 32 per task. Difference is a new question type. The other three change wording from training.

| Model | Sum | Correction | Entry | Difference |
|---|---:|---:|---:|---:|
| 120B direct | 3 | 15 | 0 | 14 |
| 14B | 8 | 13 | 0 | 30 |
| 8B | 0 | 0 | 0 | 0 |
| Unedited 3.43B | 0 | 0 | 0 | 7 |
| 2.45B | 0 | 2 | 0 | 7 |
| Ordinary scores | 0 | 0 | 0 | 0 |
| Scores and swaps | 0 | 0 | 0 | 0 |
| Mispaired swaps | 0 | 0 | 0 | 0 |
| Top choice | 0 | 0 | 0 | 0 |
| Ordinary plus options | 0 | 7 | 0 | 13 |
| Swaps plus options | 0 | 6 | 0 | 13 |
| Mispaired plus options | 0 | 4 | 0 | 13 |
| Self plus options | 0 | 2 | 0 | 11 |
| Options alone | 0 | 0 | 0 | 0 |
| Q4 · Starting 2.45B | 0 | 2 | 0 | 6 |
| Q4 · Ordinary scores | 0 | 0 | 0 | 0 |
| Q4 · Scores and swaps | 0 | 0 | 0 | 0 |
| Q4 · Mispaired swaps | 0 | 0 | 0 | 0 |
| Q4 · Top choice | 0 | 2 | 0 | 0 |
| Q4 · Ordinary plus options | 0 | 5 | 0 | 7 |
| Q4 · Swaps plus options | 0 | 4 | 0 | 7 |
| Q4 · Mispaired plus options | 0 | 2 | 0 | 6 |
| Q4 · Self plus options | 0 | 2 | 0 | 5 |
| Q4 · Options alone | 0 | 0 | 0 | 0 |

The first model gains and loses complete groups relative to the second. Percentage points and 95% intervals use 2,000 resamples of the 128 groups. Both alphabets stay together. This is a single training seed with exploratory comparisons.

| Model | Reference | Shared | Lost | Gained | Net pp | 95% interval |
|---|---|---:|---:|---:|---:|---|
| Scores and swaps | 2.45B | 0 | 9 | 0 | -7.03 | -11.72 to -3.12 |
| Scores and swaps | Ordinary scores | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Scores and swaps | Mispaired swaps | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Scores and swaps | Top choice | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4 · Scores and swaps | Q4 · Starting 2.45B | 0 | 8 | 0 | -6.25 | -10.94 to -2.34 |
| Q4 · Scores and swaps | Q4 · Ordinary scores | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4 · Scores and swaps | Q4 · Mispaired swaps | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4 · Scores and swaps | Q4 · Top choice | 0 | 2 | 0 | -1.56 | -3.91 to +0.00 |
| Swaps plus options | Ordinary plus options | 19 | 1 | 0 | -0.78 | -2.34 to +0.00 |
| Swaps plus options | Mispaired plus options | 17 | 0 | 2 | +1.56 | +0.00 to +3.91 |
| Swaps plus options | Scores and swaps | 0 | 0 | 19 | +14.84 | +8.59 to +21.09 |
| Ordinary plus options | Ordinary scores | 0 | 0 | 20 | +15.62 | +9.38 to +22.66 |
| Ordinary plus options | Options alone | 0 | 0 | 20 | +15.62 | +9.38 to +22.66 |
| Ordinary plus options | Self plus options | 8 | 5 | 12 | +5.47 | -0.78 to +11.72 |
| Swaps plus options | Self plus options | 8 | 5 | 11 | +4.69 | -1.56 to +10.94 |
| Swaps plus options | Options alone | 0 | 0 | 19 | +14.84 | +8.59 to +21.09 |
| Options alone | 2.45B | 0 | 9 | 0 | -7.03 | -11.72 to -3.12 |
| Ordinary plus options | 2.45B | 7 | 2 | 13 | +8.59 | +3.12 to +14.84 |
| Swaps plus options | 2.45B | 7 | 2 | 12 | +7.81 | +2.34 to +13.28 |
| Mispaired plus options | 2.45B | 7 | 2 | 10 | +6.25 | +0.78 to +11.72 |
| Self plus options | 2.45B | 9 | 0 | 4 | +3.12 | +0.78 to +6.25 |
| Q4 · Swaps plus options | Q4 · Ordinary plus options | 11 | 1 | 0 | -0.78 | -2.34 to +0.00 |
| Q4 · Swaps plus options | Q4 · Mispaired plus options | 7 | 1 | 4 | +2.34 | -0.78 to +5.47 |
| Q4 · Swaps plus options | Q4 · Scores and swaps | 0 | 0 | 11 | +8.59 | +3.91 to +13.28 |
| Q4 · Ordinary plus options | Q4 · Ordinary scores | 0 | 0 | 12 | +9.38 | +4.69 to +14.06 |
| Q4 · Ordinary plus options | Q4 · Options alone | 0 | 0 | 12 | +9.38 | +4.69 to +14.06 |
| Q4 · Ordinary plus options | Q4 · Self plus options | 5 | 2 | 7 | +3.91 | -0.78 to +8.59 |
| Q4 · Swaps plus options | Q4 · Self plus options | 5 | 2 | 6 | +3.12 | -0.78 to +7.81 |
| Q4 · Swaps plus options | Q4 · Options alone | 0 | 0 | 11 | +8.59 | +3.91 to +13.28 |
| Q4 · Options alone | Q4 · Starting 2.45B | 0 | 8 | 0 | -6.25 | -10.94 to -2.34 |
| Q4 · Ordinary plus options | Q4 · Starting 2.45B | 6 | 2 | 6 | +3.12 | -0.78 to +7.81 |
| Q4 · Swaps plus options | Q4 · Starting 2.45B | 6 | 2 | 5 | +2.34 | -1.56 to +6.25 |
| Q4 · Mispaired plus options | Q4 · Starting 2.45B | 5 | 3 | 3 | +0.00 | -3.91 to +3.91 |
| Q4 · Self plus options | Q4 · Starting 2.45B | 7 | 1 | 0 | -0.78 | -2.34 to +0.00 |
| Q4 · Starting 2.45B | 2.45B | 8 | 1 | 0 | -0.78 | -2.34 to +0.00 |
| Q4 · Ordinary scores | Ordinary scores | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4 · Scores and swaps | Scores and swaps | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4 · Mispaired swaps | Mispaired swaps | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |
| Q4 · Top choice | Top choice | 0 | 0 | 2 | +1.56 | +0.00 to +3.91 |
| Q4 · Ordinary plus options | Ordinary plus options | 10 | 10 | 2 | -6.25 | -11.72 to -1.56 |
| Q4 · Swaps plus options | Swaps plus options | 9 | 10 | 2 | -6.25 | -11.72 to -1.56 |
| Q4 · Mispaired plus options | Mispaired plus options | 7 | 10 | 1 | -7.03 | -12.50 to -2.34 |
| Q4 · Self plus options | Self plus options | 7 | 6 | 0 | -4.69 | -8.59 to -1.56 |
| Q4 · Options alone | Options alone | 0 | 0 | 0 | +0.00 | +0.00 to +0.00 |

### Does the transferred effect help on other tasks?

Across 144 replication prompts compare the change in the A versus B margin under each model’s own swap with the 14B donor’s change. Error is mean absolute distance in logits. Contrast subtracts the stable effect from the reversal effect. Each reloaded model then answers routes without any swap and uses the original independent tool instructions. Lost and Gained compare routes with the starting student.

| Model | Error | Contrast | Routes /288 | Lost | Gained | Tools /24 |
|---|---:|---:|---:|---:|---:|---:|
| Predict no change | 0.352 | 0.000 | – | – | – | – |
| Starting 2.45B | 1.108 | +0.320 | 116 | 0 | 0 | 4 |
| Ordinary scores | 0.348 | +0.005 | 101 | 26 | 11 | 0 |
| Scores and swaps | 0.350 | -0.000 | 97 | 30 | 11 | 0 |
| Mispaired swaps | 0.351 | +0.006 | 97 | 30 | 11 | 0 |
| Top choice | 0.500 | +0.198 | 114 | 9 | 7 | 6 |
| Ordinary plus options | 0.551 | +0.139 | 117 | 10 | 11 | 3 |
| Swaps plus options | 0.360 | +0.107 | 119 | 9 | 12 | 8 |
| Mispaired plus options | 0.343 | +0.072 | 119 | 9 | 12 | 3 |
| Self plus options | 1.147 | +0.372 | 116 | 3 | 3 | 4 |
| Options alone | 0.753 | +0.241 | 106 | 24 | 14 | 11 |

### Which independent research decisions survive the decision training?

Native models use the original tool instructions and the same two data sources. The direct 120B reference got 16 of 24 decisions right. Groups requires both threshold questions for an exhibit. Retrieved counts individual questions with both records acquired. Kept, Missed and Additional compare independent successes to that teacher. Lost and Gained compare them to the starting 2.45B model. Reading supplies both records. This small panel has been reused for development.

| Model | Independent | Groups /12 | Retrieved | Kept | Missed | Additional | Lost | Gained | Reading |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting 2.45B | 4 | 2 | 6 | 3 | 13 | 1 | 0 | 0 | 14 |
| Ordinary scores | 0 | 0 | 1 | 0 | 16 | 0 | 4 | 0 | 18 |
| Scores and swaps | 0 | 0 | 0 | 0 | 16 | 0 | 4 | 0 | 17 |
| Mispaired swaps | 0 | 0 | 0 | 0 | 16 | 0 | 4 | 0 | 17 |
| Top choice | 6 | 2 | 10 | 5 | 11 | 1 | 0 | 2 | 17 |
| Ordinary plus options | 3 | 1 | 5 | 2 | 14 | 1 | 1 | 0 | 19 |
| Swaps plus options | 8 | 2 | 9 | 4 | 12 | 4 | 0 | 4 | 20 |
| Mispaired plus options | 3 | 1 | 6 | 2 | 14 | 1 | 1 | 0 | 17 |
| Self plus options | 4 | 2 | 7 | 3 | 13 | 1 | 0 | 0 | 14 |
| Options alone | 11 | 3 | 17 | 5 | 11 | 6 | 1 | 8 | 16 |

### Does the transfer survive a standalone Q4 export?

Each file has 2,447,539,200 parameters. GPU MiB sums reported model, cache and compute buffers during the choice test. Batch ms gives median elapsed time per full batch of 24 choice prompts, including the local request and excluding tokenization, answer decoding, startup and retrieval. Separate direct runs measure routes, unrelated reasoning pairs and interactive games. Tool decisions compare the original instructions and a shorter version, each with an answer example. Reading uses the shorter version with records supplied.

| Q4 model | File bytes | GPU MiB | Batch ms | Routes /288 | Pairs /112 | Games /24 | Tools /24 | Short /24 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting 2.45B | 1,552,260,000 | 2,761 | 305.5 | 109 | 9 | 1 | 4 | 11 | 18 |
| Ordinary scores | 1,552,260,000 | 2,761 | 317.6 | 96 | 6 | 0 | 4 | 0 | 16 |
| Scores and swaps | 1,552,260,000 | 2,761 | 303.5 | 95 | 6 | 0 | 3 | 0 | 16 |
| Mispaired swaps | 1,552,260,000 | 2,761 | 299.1 | 97 | 6 | 0 | 2 | 0 | 16 |
| Top choice | 1,552,260,000 | 2,761 | 315.2 | 114 | 6 | 0 | 8 | 16 | 18 |
| Ordinary plus options | 1,552,260,000 | 2,761 | 314.6 | 120 | 8 | 0 | 8 | 7 | 18 |
| Swaps plus options | 1,552,260,000 | 2,761 | 298.3 | 118 | 7 | 0 | 8 | 6 | 18 |
| Mispaired plus options | 1,552,260,000 | 2,761 | 308.8 | 119 | 9 | 0 | 8 | 0 | 18 |
| Self plus options | 1,552,260,000 | 2,761 | 314.0 | 112 | 7 | 1 | 4 | 8 | 18 |
| Options alone | 1,552,260,000 | 2,761 | 310.8 | 93 | 5 | 0 | 6 | 0 | 13 |

### What if the access rule is explicit in both directions?

The first wording specifies a necessary condition without explicitly making it sufficient. That makes the original score provisional. After observing zero complete groups for the 14B model we repeated the same cases with an explicit if and only if rule, then reversed the inequality. The expected answer must switch on every reversal. The first three columns count correct replies out of 256. The next three count groups with all eight answers correct out of 32. Both requires success on both explicit rules. These are follow-ups on existing cases.

| Model | Original | Below | At least | Original groups | Below groups | At least groups | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14B | 149 | 186 | 234 | 0 | 4 | 20 | 1 |
| 2.45B | 128 | 94 | 81 | 0 | 0 | 0 | 0 |
| 120B direct | 137 | 140 | 157 | 0 | 0 | 0 | 0 |
| Ordinary plus options | 151 | 149 | 138 | 0 | 0 | 0 | 0 |
| Swaps plus options | 145 | 147 | 137 | 0 | 0 | 0 | 0 |
| Mispaired plus options | 147 | 151 | 132 | 0 | 0 | 0 | 0 |

## Can reordering channels protect reasoning during compression?

We used the 2.45B student trained on 14B scores and the allowed options. We ranked 3,072 residual channels on 18 development groups. The interaction score measures whether changing one digit moves a channel differently when the digit matters. Energy measures the mean squared activation. Both scores use the last prompt token and weight each of 52 normalization sites equally.

On 36 separate groups we exchanged the indicated 256 channels at both normalization outputs in each of layers 13 to 15, at the last position only. Overlap counts channels shared with the top interaction set. The last three numeric columns are shifts in the option margin in logits. Positive differences favor changing the decision only when the digit matters. Intervals resample whole groups 2,000 times.

| Selection | Overlap /256 | Reversal | Stable | Difference | 95% interval |
|---|---:|---:|---:|---:|---|
| Digit interaction | 256 | -0.0022 | +0.0186 | -0.0208 | -0.05 to +0.00 |
| Smallest interaction | 0 | +0.0044 | +0.0131 | -0.0087 | -0.02 to +0.00 |
| Random channels | 20 | +0.0023 | +0.0165 | -0.0142 | -0.04 to +0.01 |
| Activation energy | 95 | +0.0050 | +0.0180 | -0.0130 | -0.03 to +0.00 |

For deployment we sorted the entire residual stream and changed the embedding, normalization scales and all projections that read or write the stream. Attention heads and feed-forward units kept their original order. The random control breaks up the same quantization blocks. The intact control permutes whole 256-channel blocks. A permutation costs no extra parameters. Each inverse restored every original weight after reload. The order of floating-point sums can still change the result. The final column below measures the largest absolute margin change on 24 native BF16 probe questions.

| Order | Parameters | Largest change |
|---|---:|---:|
| Digit interaction | 2,447,539,200 | 0.1622 |
| Random channels | 2,447,539,200 | 0.2340 |
| Activation energy | 2,447,539,200 | 0.2048 |
| Intact blocks | 2,447,539,200 | 0.1899 |

### Did the Q4 blocks themselves change?

We reversed the coordinate order for inspection. Every listed file passed exact checks on 53 normalization vectors and 52 projection outputs. For orders that kept quantization blocks together we also compared every packed byte in the other 131 tensors. A dash means that the ordering splits blocks, so that comparison does not apply.

We decoded the same 32 sampled rows from each of the 131 input matrices, including the embedding. Error is the norm of the difference from the initial BF16 values divided by their norm, as a percentage. The last error column restricts the measurement to the top 256 channels by interaction. Neither measurement scores answers.

| Order | Error, all channels (%) | Error, top 256 (%) | Inputs matching exactly /131 |
|---|---:|---:|---:|
| Original order | 6.899 | 6.936 | 131 |
| Digit interaction | 6.952 | 7.120 | – |
| Random channels | 6.986 | 6.945 | – |
| Activation energy | 6.947 | 7.008 | – |
| Intact blocks | 6.899 | 6.936 | 131 |

### Did the reference models use the requested letters?

We checked this after observing different results with A/B and X/Y on identical premises. The two middle columns count replies of N on X/Y questions, split by which letter meant yes. N was never a permitted answer. The first two columns and the fresh column count valid replies, regardless of correctness. Limit counts unfinished replies on the earlier panel. The fresh panel changes both the problems and the second alphabet, so it cannot isolate the letter effect.

| Model | A/B /512 | X/Y /512 | N when X means yes | N when Y means yes | Limit /1024 | A/B and K/L /512 |
|---|---:|---:|---:|---:|---:|---:|
| 120B direct | 512 | 405 | 105 / 236 | 2 / 276 | 0 | 512 |
| 14B donor | 512 | 512 | 0 / 236 | 0 / 276 | 0 | 512 |
| 8B | 16 | 6 | 0 / 236 | 0 / 276 | 1002 | – |
| Unedited 3.43B | 505 | 485 | 0 / 236 | 0 / 276 | 34 | – |
| Starting 2.45B | 432 | 479 | 0 / 236 | 0 / 276 | 0 | – |

### Do the reordered files solve fresh decisions?

The development column repeats the 128 earlier groups. We added 64 groups about corrected weights and available seating, with different numbers, wording and a new second alphabet. Each group requires all eight direct replies to be correct. Missed counts fresh groups the corresponding reference solved and this model lost. Both reference models use eight tokens per reply. None of these models receives a reference answer during evaluation.

| Model | Development /128 | Correction /32 | Capacity /32 | Fresh /64 | Missed 14B | Missed 120B |
|---|---:|---:|---:|---:|---:|---:|
| 120B direct | 32 | 11 | 6 | 17 | 4 | 0 |
| 14B donor | 51 | 5 | 8 | 13 | 0 | 8 |
| Original order · BF16 | 19 | 0 | 0 | 0 | 13 | 17 |
| Original order · Q4 | 12 | 0 | 0 | 0 | 13 | 17 |
| Digit interaction · BF16 | 19 | 0 | 0 | 0 | 13 | 17 |
| Digit interaction · Q4 | 16 | 0 | 0 | 0 | 13 | 17 |
| Random channels · BF16 | 19 | 0 | 0 | 0 | 13 | 17 |
| Random channels · Q4 | 5 | 0 | 0 | 0 | 13 | 17 |
| Activation energy · BF16 | 19 | 0 | 0 | 0 | 13 | 17 |
| Activation energy · Q4 | 18 | 0 | 0 | 0 | 13 | 17 |
| Intact blocks · BF16 | 19 | 0 | 0 | 0 | 13 | 17 |
| Intact blocks · Q4 | 13 | 0 | 0 | 0 | 13 | 17 |

Reversal counts groups with both answers correct when the premise change matters, under both alphabets. Stable counts the corresponding controls. Complete requires both. A valid reply can still be wrong.

| Model | Valid /512 | Right /512 | Reversal /64 | Stable /64 | Complete /64 |
|---|---:|---:|---:|---:|---:|
| 120B direct | 512 | 395 | 22 | 39 | 17 |
| 14B donor | 512 | 382 | 18 | 44 | 13 |
| Original order · BF16 | 512 | 287 | 0 | 37 | 0 |
| Original order · Q4 | 512 | 284 | 0 | 35 | 0 |
| Digit interaction · BF16 | 512 | 287 | 0 | 37 | 0 |
| Digit interaction · Q4 | 512 | 283 | 0 | 32 | 0 |
| Random channels · BF16 | 512 | 287 | 0 | 37 | 0 |
| Random channels · Q4 | 512 | 280 | 0 | 35 | 0 |
| Activation energy · BF16 | 512 | 286 | 0 | 36 | 0 |
| Activation energy · Q4 | 512 | 277 | 0 | 31 | 0 |
| Intact blocks · BF16 | 512 | 287 | 0 | 37 | 0 |
| Intact blocks · Q4 | 512 | 285 | 0 | 35 | 0 |

For each Q4 file, compare fresh groups with the same order in BF16 and with alternative Q4 orders. Change is the paired difference in percentage points. The exploratory intervals resample the 64 groups. The two alphabets are never treated as independent.

| Q4 order | Reference | Kept | Lost | Gained | Change | 95% interval |
|---|---|---:|---:|---:|---:|---|
| Original order | Original order · BF16 | 0 | 0 | 0 | +0.00 | No differences observed |
| Digit interaction | Digit interaction · BF16 | 0 | 0 | 0 | +0.00 | No differences observed |
| Digit interaction | Original order · Q4 | 0 | 0 | 0 | +0.00 | No differences observed |
| Digit interaction | Random channels · Q4 | 0 | 0 | 0 | +0.00 | No differences observed |
| Random channels | Random channels · BF16 | 0 | 0 | 0 | +0.00 | No differences observed |
| Random channels | Original order · Q4 | 0 | 0 | 0 | +0.00 | No differences observed |
| Activation energy | Activation energy · BF16 | 0 | 0 | 0 | +0.00 | No differences observed |
| Activation energy | Original order · Q4 | 0 | 0 | 0 | +0.00 | No differences observed |
| Activation energy | Random channels · Q4 | 0 | 0 | 0 | +0.00 | No differences observed |
| Intact blocks | Intact blocks · BF16 | 0 | 0 | 0 | +0.00 | No differences observed |
| Intact blocks | Original order · Q4 | 0 | 0 | 0 | +0.00 | No differences observed |

### What else changes at fixed precision?

All files run in the same GGUF engine on the GB10. GPU MiB totals the model, compute and cache buffers during the decision test. Batch ms is median elapsed time for up to 24 questions. The separate reasoning and game controls use 24 tokens per turn. Tools uses independent search and Reading supplies the evidence with the same instructions.

| Model | File bytes | GPU MiB | Batch ms | Routes /288 | Pairs /112 | Games /24 | Tools /24 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original order · BF16 | 4,903,291,712 | 5,950 | 455.0 | 116 | 9 | 0 | 3 | 18 |
| Original order · Q4 | 1,552,260,000 | 2,761 | 303.4 | 120 | 8 | 0 | 8 | 17 |
| Digit interaction · BF16 | 4,903,291,712 | 5,950 | 460.0 | 116 | 9 | 0 | 3 | 18 |
| Digit interaction · Q4 | 1,552,260,000 | 2,761 | 308.9 | 112 | 8 | 0 | 14 | 21 |
| Random channels · BF16 | 4,903,291,712 | 5,950 | 449.8 | 116 | 9 | 0 | 3 | 18 |
| Random channels · Q4 | 1,552,260,000 | 2,761 | 294.3 | 116 | 8 | 0 | 5 | 17 |
| Activation energy · BF16 | 4,903,291,712 | 5,950 | 443.6 | 115 | 9 | 0 | 3 | 18 |
| Activation energy · Q4 | 1,552,260,000 | 2,761 | 285.1 | 117 | 8 | 0 | 1 | 16 |
| Intact blocks · BF16 | 4,903,291,712 | 5,950 | 458.7 | 116 | 9 | 0 | 3 | 18 |
| Intact blocks · Q4 | 1,552,260,000 | 2,761 | 298.6 | 120 | 7 | 0 | 8 | 17 |

Repeating the original Q4 run changed 0 of 1,024 replies, counting text, token count and completion status.

Count replies differing from the original order at the same precision. An intact block permutation preserves the stored quantized weights after undoing the permutation. It can still change the order in which numerical contributions are combined during inference.

| Order | BF16 earlier /1024 | BF16 fresh /512 | Q4 earlier /1024 | Q4 fresh /512 |
|---|---:|---:|---:|---:|
| Digit interaction | 1 | 0 | 63 | 27 |
| Random channels | 1 | 0 | 85 | 30 |
| Activation energy | 0 | 1 | 64 | 29 |
| Intact blocks | 0 | 0 | 6 | 5 |

### Which teacher decisions survive under the same instructions?

The four wordings share 24 research decisions. A plus sign indicates an example answer. Kept, missed and additional compare each Q4 file to the direct 120B rerun using the original wording with the example. All four counts decisions solved under every wording. This reference ran as part of the wording study, separately from the first tool benchmark.

| Model | Original | Original + | Compact | Compact + | Kept | Missed | Additional | All four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B direct | 10 | 17 | 0 | 0 | 17 | 0 | 0 | 0 |
| Original order | 2 | 8 | 12 | 7 | 3 | 14 | 5 | 0 |
| Digit interaction | 5 | 14 | 14 | 5 | 9 | 8 | 5 | 2 |
| Random channels | 1 | 5 | 23 | 17 | 4 | 13 | 1 | 0 |
| Activation energy | 0 | 1 | 18 | 16 | 1 | 16 | 0 | 0 |
| Intact blocks | 2 | 8 | 12 | 8 | 3 | 14 | 5 | 0 |

Catalog counts correct local lookups. Both requires the local and web records. Lost after retrieval counts attempts that obtained both records but failed to return the correct decision and citations. Pairs requires success under both opposite comparisons for one exhibit. Reading supplies all evidence from the start.

| Model | Wording | Catalog /24 | Both /24 | Correct /24 | Lost after retrieval | Pairs /12 | Reading /24 |
|---|---|---:|---:|---:|---:|---:|---:|
| 120B direct | Original | 24 | 12 | 10 | 2 | 2 | 18 |
| 120B direct | Original + | 24 | 22 | 17 | 5 | 5 | 18 |
| 120B direct | Compact | 24 | 0 | 0 | 0 | 0 | 18 |
| 120B direct | Compact + | 24 | 0 | 0 | 0 | 0 | 18 |
| Original order | Original | 3 | 3 | 2 | 1 | 1 | 14 |
| Original order | Original + | 10 | 10 | 8 | 2 | 2 | 17 |
| Original order | Compact | 24 | 16 | 12 | 4 | 4 | 17 |
| Original order | Compact + | 24 | 11 | 7 | 4 | 3 | 18 |
| Digit interaction | Original | 9 | 9 | 5 | 4 | 2 | 18 |
| Digit interaction | Original + | 17 | 17 | 14 | 3 | 6 | 21 |
| Digit interaction | Compact | 24 | 16 | 14 | 2 | 5 | 22 |
| Digit interaction | Compact + | 24 | 6 | 5 | 1 | 2 | 23 |
| Random channels | Original | 3 | 2 | 1 | 1 | 0 | 16 |
| Random channels | Original + | 6 | 6 | 5 | 1 | 2 | 17 |
| Random channels | Compact | 24 | 24 | 23 | 1 | 11 | 23 |
| Random channels | Compact + | 24 | 23 | 17 | 6 | 6 | 18 |
| Activation energy | Original | 0 | 0 | 0 | 0 | 0 | 17 |
| Activation energy | Original + | 1 | 1 | 1 | 0 | 0 | 16 |
| Activation energy | Compact | 24 | 24 | 18 | 6 | 6 | 18 |
| Activation energy | Compact + | 24 | 20 | 16 | 4 | 4 | 20 |
| Intact blocks | Original | 2 | 2 | 2 | 0 | 1 | 15 |
| Intact blocks | Original + | 10 | 10 | 8 | 2 | 2 | 17 |
| Intact blocks | Compact | 24 | 17 | 12 | 5 | 3 | 18 |
| Intact blocks | Compact + | 24 | 11 | 8 | 3 | 3 | 18 |

### Does the decision follow a changed cutoff?

We selected two wordings after inspecting the first 24 decisions. Repeat the independent and supplied-evidence studies with cutoffs of 6.5 and 7.5, keeping both the catalog and USGS sources fixed. Each exhibit has opposite comparisons at each cutoff. All four must succeed with exact citations to count as complete. Fetched requires both records in all four attempts. Lost counts complete exhibits solved by the teacher but missed by the student under that wording. The exhibits recur across rows.

| Model | Wording | 6.5 /24 | 7.5 /24 | Fetched /12 | Complete /12 | Cross /10 | Stable /2 | Lost | Reading /12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original order | Original + | 5 | 6 | 3 | 0 | 0 | 0 | – | 0 |
| Digit interaction | Original + | 13 | 12 | 7 | 2 | 2 | 0 | – | 3 |
| Random channels | Original + | 5 | 3 | 2 | 0 | 0 | 0 | – | 0 |
| Activation energy | Original + | 0 | 0 | 0 | 0 | 0 | 0 | – | 0 |
| Intact blocks | Original + | 7 | 5 | 3 | 0 | 0 | 0 | – | 1 |
| Original order | Compact | 16 | 14 | 9 | 3 | 3 | 0 | – | 5 |
| Digit interaction | Compact | 14 | 15 | 8 | 4 | 4 | 0 | – | 8 |
| Random channels | Compact | 23 | 23 | 12 | 10 | 9 | 1 | – | 10 |
| Activation energy | Compact | 12 | 15 | 12 | 0 | 0 | 0 | – | 0 |
| Intact blocks | Compact | 15 | 15 | 9 | 4 | 4 | 0 | – | 6 |

## Does knowing which answers should change help transfer?

The 14B model often favors the same choice on both sides of a change. During training only, we tell the label generator which pairs must reverse and which must agree. Choose the assignment with the larger sum of teacher scores, subject to that rule. For a reversal, compare the two A-minus-B margins. For agreement, use the sign of their sum. The generator receives neither the right orientation nor the expected letter. The answer-key control uses the known answers directly.

The first table measures the quality of the reconstructed training labels, before training the student. Each training group contains two pairs and one choice alphabet. The self control uses the starting student's own scores under the same rule.

| Source | Correct /576 | Sum /48 | Correction /48 | Entry /48 | Groups /144 |
|---|---:|---:|---:|---:|---:|
| 14B with relations | 542 | 33 | 48 | 46 | 127 |
| 14B alone | 456 | 9 | 36 | 21 | 66 |
| Self with relations | 370 | 12 | 41 | 13 | 66 |
| Answer key | 576 | 48 | 48 | 48 | 144 |

### Can the student reverse its answer on its own?

All four fits set a target margin of +4 for A or −4 for B and reward either valid letter. They use the same initial weights, six matrices, rank, optimizer, training order and number of updates. The deployed model receives a single prompt, with no indication of which other prompts are related. Earlier counts complete groups from the first 128-group test. The next five columns use the 64-group follow-up. We saw that the original Q4 file failed all reversals on this panel before proposing the training method, so these are exploratory results. Missed counts follow-up groups solved by each larger model and lost by the student. Routes is a separate unrelated test.

| Model | Earlier /128 | Valid /512 | Right /512 | Reversal /64 | Stable /64 | Complete /64 | Missed 14B | Missed 120B | Routes /288 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14B with relations · Native | 22 | 512 | 300 | 1 | 32 | 1 | 12 | 16 | 117 |
| 14B alone · Native | 22 | 512 | 306 | 1 | 34 | 1 | 13 | 16 | 119 |
| Self with relations · Native | 14 | 501 | 279 | 0 | 29 | 0 | 13 | 17 | 112 |
| Answer key · Native | 16 | 512 | 321 | 8 | 34 | 4 | 9 | 13 | 116 |
| 14B with relations · Q4 | 18 | 512 | 292 | 0 | 31 | 0 | 13 | 17 | 115 |
| 14B alone · Q4 | 12 | 512 | 297 | 0 | 35 | 0 | 13 | 17 | 116 |
| Self with relations · Q4 | 4 | 502 | 279 | 0 | 29 | 0 | 13 | 17 | 112 |
| Answer key · Q4 | 16 | 512 | 304 | 2 | 31 | 1 | 12 | 16 | 115 |

Compare the student trained on 14B scores with relations to the indicated control. Lost and gained count whole groups. The 95% intervals use 2,000 paired resamples and the change is in percentage points. Observing no differences cannot establish equivalence.

| Runtime | Reference | Test | Kept | Lost | Gained | Change | 95% interval |
|---|---|---|---:|---:|---:|---:|---|
| Native | 14B alone | Earlier | 17 | 5 | 5 | +0.00 | -4.69 to +4.69 |
| Native | 14B alone | Follow-up | 0 | 1 | 1 | +0.00 | -4.69 to +4.69 |
| Native | Self with relations | Earlier | 9 | 5 | 13 | +6.25 | +0.00 to +13.28 |
| Native | Self with relations | Follow-up | 0 | 0 | 1 | +1.56 | +0.00 to +4.69 |
| Native | Answer key | Earlier | 16 | 0 | 6 | +4.69 | +1.56 to +8.59 |
| Native | Answer key | Follow-up | 1 | 3 | 0 | -4.69 | -10.94 to +0.00 |
| Q4 | 14B alone | Earlier | 10 | 2 | 8 | +4.69 | +0.00 to +9.38 |
| Q4 | 14B alone | Follow-up | 0 | 0 | 0 | +0.00 | No differences observed |
| Q4 | Self with relations | Earlier | 4 | 0 | 14 | +10.94 | +6.25 to +16.41 |
| Q4 | Self with relations | Follow-up | 0 | 0 | 0 | +0.00 | No differences observed |
| Q4 | Answer key | Earlier | 15 | 1 | 3 | +1.56 | -1.56 to +4.69 |
| Q4 | Answer key | Follow-up | 0 | 1 | 0 | -1.56 | -4.69 to +0.00 |

Each Q4 file runs independently with the original tool instructions. GPU MiB sums the model, compute and cache buffers in the decision test.

| Source | File bytes | GPU MiB | Direct pairs /112 | Games /24 | Tools /24 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|
| 14B with relations | 1,552,260,000 | 2,761 | 6 | 0 | 8 | 17 |
| 14B alone | 1,552,260,000 | 2,761 | 7 | 0 | 7 | 15 |
| Self with relations | 1,552,260,000 | 2,761 | 6 | 0 | 4 | 15 |
| Answer key | 1,552,260,000 | 2,761 | 5 | 0 | 3 | 15 |

## Which activations should guide a smaller deployment?

Start at the first 3.22B model. [Calibrate narrow feed-forward blocks](ACTIVATIONS.md#does-the-model-need-different-weights-once-it-starts-answering) with the last positions of each question or an equal number of model-generated positions. Each treatment also sees 8,192 common prose and chat tokens. Mixed averages both second moments with equal weights. It uses twice as many positions at half weight and was added after seeing the first trade-off. Each pair of columns gives mean total variation over 32 new questions, first at the end of the prompt and then after a generated prefix. Smaller values mean closer next-token predictions. Only models with verified intervention, reload and rollback appear.

| Calibration and width | Parameters | Matched tokens | Early Q | Early work | Middle Q | Middle work | Late Q | Late work | All Q | All work |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Question · 5120 | 2,447,539,200 | 12,288 | 0.1567 | 0.0774 | 0.0429 | 0.1157 | 0.0547 | 0.0765 | 0.1900 | 0.2015 |
| Generated · 5120 | 2,447,539,200 | 12,288 | 0.4324 | 0.0586 | 0.1945 | 0.0360 | 0.1411 | 0.0687 | 0.5142 | 0.0874 |
| Question · 3072 | 1,956,805,632 | 12,288 | 0.3509 | 0.1860 | 0.0871 | 0.1326 | 0.0725 | 0.2057 | 0.2427 | 0.3838 |
| Generated · 3072 | 1,956,805,632 | 12,288 | 0.6287 | 0.0851 | 0.2734 | 0.0636 | 0.1516 | 0.0698 | 0.6340 | 0.2280 |
| Mixed · 5120 | 2,447,539,200 | 12,288 | 0.1228 | 0.0430 | 0.0510 | 0.0373 | 0.0330 | 0.0749 | 0.1603 | 0.0874 |
| Mixed · 3072 | 1,956,805,632 | 12,288 | 0.2462 | 0.0757 | 0.0829 | 0.0578 | 0.0479 | 0.0662 | 0.3279 | 0.1988 |
| Contrast · 5120 | 2,447,539,200 | 12,288 | 0.1087 | 0.0546 | 0.0694 | 0.0216 | 0.0409 | 0.0708 | 0.1507 | 0.0874 |
| Unrelated · 5120 | 2,447,539,200 | 12,288 | 0.0694 | 0.0628 | 0.0435 | 0.0295 | 0.0340 | 0.0726 | 0.1282 | 0.0942 |

### Which positions benefit from calibration on generated tokens?

Subtract the distance after calibration on generated positions from the distance after calibration on questions. Positive values favor generated positions. Gains give the number of pairs where the mean distance fell. The changes are in percentage points of total variation. The exploratory 95% intervals use 2,000 resamples of 16 pairs, each containing two versions of a problem. The end of the same generated prefix is supplied to every model.

The final column counts pairs where the edit came closer at both points.

| Width | Blocks | Question gains /16 | Change | 95% interval | Prefix gains /16 | Change | 95% interval | Both /16 |
|---:|---|---:|---:|---|---:|---:|---|---:|
| 5120 | Early | 0 | -27.57 | -31.06 to -24.27 | 11 | +1.88 | -1.82 to +5.74 | 0 |
| 5120 | Middle | 0 | -15.16 | -17.46 to -12.74 | 13 | +7.97 | +0.80 to +19.23 | 0 |
| 5120 | Late | 2 | -8.65 | -11.42 to -5.51 | 13 | +0.78 | -2.88 to +3.44 | 0 |
| 5120 | All | 0 | -32.42 | -35.22 to -29.21 | 14 | +11.41 | +0.53 to +25.67 | 0 |
| 3072 | Early | 0 | -27.78 | -29.87 to -25.54 | 13 | +10.10 | +0.59 to +22.70 | 0 |
| 3072 | Middle | 0 | -18.62 | -20.74 to -16.12 | 12 | +6.90 | -2.12 to +18.04 | 0 |
| 3072 | Late | 0 | -7.91 | -8.67 to -7.12 | 15 | +13.59 | +3.37 to +26.72 | 0 |
| 3072 | All | 0 | -39.13 | -45.00 to -32.67 | 14 | +15.58 | +6.01 to +27.37 | 0 |

### Does combining the positions help at both points?

Positive changes favor mixed calibration over the named reference. We reused the same 16 pairs for this exploratory follow-up with all 26 edited blocks active. Both sets of positions contributed equally to the activation statistics of the same 3.22B source.

| Width | Reference | Question gains /16 | Change | 95% interval | Prefix gains /16 | Change | 95% interval | Both /16 |
|---:|---|---:|---:|---|---:|---:|---|---:|
| 5120 | Question | 13 | +2.97 | +1.26 to +4.70 | 15 | +11.40 | +2.38 to +24.00 | 12 |
| 5120 | Generated | 16 | +35.39 | +33.02 to +37.62 | 11 | -0.004 | -3.30 to +3.48 | 11 |
| 3072 | Question | 0 | -8.52 | -10.62 to -6.62 | 14 | +18.51 | +7.01 to +32.14 | 0 |
| 3072 | Generated | 16 | +30.61 | +24.60 to +36.20 | 12 | +2.92 | -2.39 to +8.17 | 12 |

### Can later layers compensate for earlier compression?

Start from the 1.96B mixed model. [Refit each output projection in order](ACTIVATIONS.md#can-later-layers-compensate-for-earlier-compression), so the next layer receives the corrected states. Local function uses the original 3.22B feed-forward function on the student’s input. Reference states uses the 3.22B output on its own input. Drift measures how far these two targets differ. Before and After measure distances to the selected target. These are calibration root mean square errors averaged across layers. Scales can differ across layers.

| Edit | Layers | Drift | Before | After |
|---|---|---:|---:|---:|
| Local function | Early | 0.00973 | 0.01079 | 0.00995 |
| Local function | Middle | 0.02459 | 0.02005 | 0.01758 |
| Local function | Late | 0.05526 | 0.04047 | 0.03540 |
| Local function | All | 0.02888 | 0.02313 | 0.02043 |
| Reference states | Early | 0.00962 | 0.01267 | 0.01169 |
| Reference states | Middle | 0.02477 | 0.02655 | 0.02330 |
| Reference states | Late | 0.05127 | 0.05673 | 0.04964 |
| Reference states | All | 0.02768 | 0.03103 | 0.02738 |

We intervene on groups of layers separately. Early covers layers 0 to 8, Middle 9 to 17 and Late 18 to 25. Each panel contains 16 new pairs. Question and Work give mean total variation from the 3.22B model before and after supplying its working prefix. Smaller values indicate closer predictions. Gains count pairs that moved closer on average relative to the starting 1.96B model. We check the joint intervention against the saved model after reload and verify rollback.

| Edit | Panel | Layers | Question | Work | Question gains /16 | Work gains /16 |
|---|---:|---|---:|---:|---:|---:|
| Starting 1.96B | 1 | Initial | 0.3144 | 0.1399 | – | – |
| Local function | 1 | Early | 0.2743 | 0.1380 | 16 | 11 |
| Local function | 1 | Middle | 0.3273 | 0.1397 | 2 | 8 |
| Local function | 1 | Late | 0.2853 | 0.1390 | 12 | 10 |
| Local function | 1 | All | 0.2706 | 0.1397 | 16 | 11 |
| Starting 1.96B | 2 | Initial | 0.3107 | 0.1273 | – | – |
| Local function | 2 | Early | 0.2707 | 0.1248 | 16 | 7 |
| Local function | 2 | Middle | 0.3194 | 0.1152 | 6 | 10 |
| Local function | 2 | Late | 0.2776 | 0.1270 | 13 | 4 |
| Local function | 2 | All | 0.2660 | 0.1161 | 16 | 10 |
| Reference states | 1 | Early | 0.2724 | 0.1415 | 16 | 7 |
| Reference states | 1 | Middle | 0.2559 | 0.1419 | 16 | 4 |
| Reference states | 1 | Late | 0.1856 | 0.1453 | 16 | 6 |
| Reference states | 1 | All | 0.1004 | 0.1477 | 16 | 6 |
| Reference states | 2 | Early | 0.2666 | 0.1303 | 16 | 6 |
| Reference states | 2 | Middle | 0.2464 | 0.1280 | 16 | 10 |
| Reference states | 2 | Late | 0.1776 | 0.1324 | 16 | 6 |
| Reference states | 2 | All | 0.1037 | 0.1377 | 16 | 5 |

After the same working prefix, score both candidate answers including the end token. A success requires higher probability for the correct string on each side. Ties fail. Missed counts pairs won by the reference but lost by the listed model. Gained and Lost compare to the starting 1.96B model. This forced choice can succeed even if a model would freely generate an invalid answer. Autonomous runs appear separately.

| Model | Panel | Right /32 | Pairs /16 | Missed | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|
| 3.22B reference | 1 | 18 | 4 | 0 | 2 | 2 |
| Starting 1.96B | 1 | 18 | 4 | 2 | 0 | 0 |
| Local function | 1 | 15 | 2 | 2 | 0 | 2 |
| 3.22B reference | 2 | 16 | 2 | 0 | 2 | 2 |
| Starting 1.96B | 2 | 17 | 2 | 2 | 0 | 0 |
| Local function | 2 | 15 | 0 | 2 | 0 | 2 |
| Reference states | 1 | 15 | 2 | 3 | 0 | 2 |
| Reference states | 2 | 16 | 2 | 2 | 2 | 2 |

### Can the smaller files answer without a supplied prefix?

Each model runs from its Q4 file. Local function and Reference states are refits of the mixed 3,072-channel model. GPU MiB totals the reported model, cache and compute buffers for 24 slots during the tool test. Pairs and Games use 24 tokens per response. Long allows 768. Original and Short use independent research with different instructions. Reading supplies the evidence under the shorter instructions.

| Model | File bytes | GPU MiB | Routes /288 | Pairs /112 | Games /24 | Long pairs /112 | Long games /24 | Original /24 | Short /24 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First 3.22B export | 2,143,632,288 | 3,338 | 81 | 4 | 0 | 41 | 0 | 0 | 0 | 13 |
| Question · 5120 | 1,552,260,000 | 2,761 | 57 | 4 | 0 | – | – | 0 | 0 | 12 |
| Generated · 5120 | 1,552,260,000 | 2,761 | 51 | 6 | 0 | – | – | 0 | 0 | 12 |
| Question · 3072 | 1,255,136,160 | 2,473 | 32 | 1 | 0 | – | – | 0 | 0 | 12 |
| Generated · 3072 | 1,255,136,160 | 2,473 | 17 | 2 | 0 | – | – | 0 | 0 | 2 |
| Mixed · 5120 | 1,552,260,000 | 2,761 | 45 | 5 | 0 | – | – | 0 | 0 | 12 |
| Mixed · 3072 | 1,255,136,160 | 2,473 | 12 | 2 | 0 | 0 | 0 | 0 | 0 | 3 |
| Contrast · 5120 | 1,552,260,000 | 2,761 | 68 | 5 | 0 | – | – | 0 | 0 | 12 |
| Unrelated · 5120 | 1,552,260,000 | 2,761 | 91 | 5 | 0 | – | – | 0 | 0 | 12 |
| Local function · 3072 | 1,255,136,160 | 2,473 | 18 | 1 | 0 | – | – | 0 | 0 | 7 |
| Reference states · 3072 | 1,255,136,160 | 2,473 | 13 | 2 | 0 | – | – | 0 | 0 | 4 |

### Which correct decisions survived the smaller file?

Match each case by ID under the same short limits on both Q4 files. For each test the first count is correct on both, the second was correct only before and the third is newly correct. New wins do not undo losses on other problems. Reading uses supplied sources under the shorter instructions. Pairs require both answers. The source file solved no independent research questions on this panel, so there are no source successes to track on that skill.

| Before | After | Routes kept | Lost | New | Reading kept | Lost | New | Pairs kept | Lost | New |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First 3.22B export | Question · 5120 | 24 | 57 | 33 | 7 | 6 | 5 | 4 | 0 | 0 |
| First 3.22B export | Generated · 5120 | 24 | 57 | 27 | 7 | 6 | 5 | 4 | 0 | 2 |
| First 3.22B export | Question · 3072 | 11 | 70 | 21 | 7 | 6 | 5 | 0 | 4 | 1 |
| First 3.22B export | Generated · 3072 | 9 | 72 | 8 | 2 | 11 | 0 | 0 | 4 | 2 |
| First 3.22B export | Mixed · 5120 | 17 | 64 | 28 | 7 | 6 | 5 | 4 | 0 | 1 |
| First 3.22B export | Mixed · 3072 | 4 | 77 | 8 | 3 | 10 | 0 | 1 | 3 | 1 |
| First 3.22B export | Contrast · 5120 | 29 | 52 | 39 | 7 | 6 | 5 | 4 | 0 | 1 |
| First 3.22B export | Unrelated · 5120 | 38 | 43 | 53 | 7 | 6 | 5 | 4 | 0 | 1 |
| First 3.22B export | Local function · 3072 | 6 | 75 | 12 | 7 | 6 | 0 | 0 | 4 | 1 |
| Mixed · 3072 | Local function · 3072 | 10 | 2 | 8 | 3 | 0 | 4 | 1 | 1 | 0 |
| First 3.22B export | Reference states · 3072 | 4 | 77 | 9 | 4 | 9 | 0 | 1 | 3 | 1 |
| Mixed · 3072 | Reference states · 3072 | 9 | 3 | 4 | 1 | 2 | 3 | 1 | 1 | 1 |

## Can the student infer the untested button?

After two successful tests there is only one possible mapping. Here we supply the two observations and request a single button. Each of 24 layouts has six questions. Change the lamp lit by one tested button and change which lamp is requested. Four questions require tracking both changes. Two ask about the unchanged lamp. A complete layout requires six correct letters. The three types each have 48 questions. This reading test isolates one part of the interactive game.

The 2.45B student receives a fixed set of 32 attention head gains across eight blocks. On 24 training layouts we measure how the preference between the two possible letters changes with both observation and request. Absolute sensitivity picks the heads before we use any teacher answers. We fit a change toward the 120B teacher’s observed choices, penalizing movement on the fixed lamp. We compare direct and deliberating answers, answer keys, and the same deliberating answers on random or weak heads in the same blocks. The letters we compare come from the task generator. The student must generate its answer freely.

Separate layouts test temporary activation changes and saved weight changes. A third set changes the wording for the one-letter test. The broader comparison above uses actual play and scores other reasoning tasks separately. [Tool checks](reports/policy.md#transfer-to-public-research-tools) use the same frozen evidence.

Measurements are pending.

### Did the sequence format hide correct button choices?

Replay the two observations from each of the 120B teacher’s 24 direct games for every model. First repeat the original request. Then ask for the three lamps independently. All replies use direct mode. Each call allows 24 tokens, so splitting the request triples the number of calls and total allowance. We never feed a previous answer back to the model. This diagnoses use of the supplied history. Interactive scores stay unchanged.

The first five counts partition the repeated one-call answers. Separators allows only additional whitespace, commas, semicolons, dashes or arrows. Wrong order has exactly the three buttons in a different order after removing those separators. Split requires all three exact single letters. Gained and lost compare split with strict one-call success on the same layouts. The original game retained scores only, so these are new generations.

Replay is pending.
