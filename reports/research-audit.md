# Can the local model find its own evidence?

The trained student answered 45 of 50 fictional book questions with both records supplied. It produced just 8 supported answers when asked to find the records itself. The starting model produced 16, so the arithmetic training coincided with worse search performance. A simple change to the second query recovered many of these cases. On real questions it helped little.

The earlier gallery test supplies a first record and a specific clue. Here the model starts with the question alone in both search conditions. We used the same archive of 21,250 passages and the same original pilot questions for the 120B teacher, the starting student GGUF and the 120B-trained GGUF. Each model has a 48-token limit per call. The first two tables use each model’s own searches.

Each section has 50 questions. The reading control supplies both reference passages. Optional search lets the model decide when to issue a SEARCH command. The two-query condition instructs it to generate two keyword queries followed by a final answer. In each search condition the model must choose its own keywords. SQLite BM25 returns at most two records per query.

## Two-hop MuSiQue questions

| Model | Read correctly | Used optional search | Optional supported | Two queries completed | Found both | Answer correct | Both and correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 29 | 0 | 0 | 50 | 13 | 18 | 8 |
| Starting GGUF | 20 | 1 | 0 | 49 | 12 | 8 | 3 |
| Trained GGUF | 20 | 0 | 0 | 49 | 12 | 9 | 5 |

## Fictional books and authors

| Model | Read correctly | Used optional search | Optional supported | Two queries completed | Found both | Answer correct | Both and correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 50 | 0 | 0 | 50 | 50 | 49 | 49 |
| Starting GGUF | 42 | 0 | 0 | 50 | 21 | 16 | 16 |
| Trained GGUF | 45 | 0 | 0 | 50 | 11 | 8 | 8 |

The last four columns describe the two-query condition. A supported answer needs both designated passages and an exact normalized answer. This can miss alternative valid evidence. It does not prove that the model used the passages. A staged query can retrieve both documents while the final computation still fails. Neither the trained student nor the teacher issued a valid optional search command on any of the 100 questions. The command format and short generation budget may contribute. This protocol cannot establish whether either model would use a different tool interface effectively.

## Which part of the search failed?

For a fictional book, the first lookup should yield a catalog entry containing a pen name. The second lookup needs to find the registry entry for that name. The table counts when the first search found the catalog and when the second query mentioned the correct alias. A copied miss is a query pair that included the alias in the second query but still missed a supporting record. Each row covers 50 books.

| Model | Catalog first | Alias in query | Copied miss | Both originally | Both after cleanup |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 50 | 50 | 0 | 50 | 50 |
| Starting GGUF | 50 | 49 | 28 | 21 | 47 |
| Trained GGUF | 50 | 47 | 36 | 11 | 46 |

Cleanup is a fixed rule from the earlier pilot. When the second query has exactly one new alphabetic word copied from a first-round passage, search for just that word. Otherwise keep the query. The rule never sees the answer key. On the real questions, the copied word may be a poor search term.

## Does fixing retrieval fix the answer?

The same trained GGUF read the records again in a fixed task order. We compared its own original selections, its selections after cleanup, and the records selected by the 120B teacher. The final prompt contains records and the question, without either model’s search strings or the teacher’s answer. This last condition measures the effect of giving the student a better selection of records. It requires the teacher’s saved actions and is excluded from local capability scores. Incomplete searches count as failures.

| Questions | Record selection | Both found | Correct | Both and correct | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|
| MuSiQue | Student | 12 | 10 | 6 | 0 | 0 |
| MuSiQue | Student plus cleanup | 13 | 11 | 7 | 1 | 0 |
| MuSiQue | Teacher | 13 | 17 | 6 | 4 | 4 |
| Fictional books | Student | 11 | 8 | 8 | 0 | 0 |
| Fictional books | Student plus cleanup | 46 | 35 | 35 | 27 | 0 |
| Fictional books | Teacher | 50 | 46 | 46 | 38 | 0 |

Gains and losses compare supported answers against the student’s original selections in this replay. The original replay uses new batches so it can differ from the full search run above. This pilot is useful for diagnosing a failure. Confirm the rule on a new collection before adopting it as the default.

These questions were previously used in the [pilot](RESULTS.md). This is a regression check on an existing benchmark. The teacher scores are reused from that run. The small models were evaluated in llama.cpp with matched instructions, search budgets and scoring for each condition. The earlier 3B training included related synthetic search tasks. Neither this benchmark nor the arithmetic suite measures whether a model can weigh conflicting research and defend a decision. See the [research objective](MISSION.md).
