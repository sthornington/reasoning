# Can JEPA teach a small model what to look up?

26 December 2026 · Research proposal and CPU replay of the [local pilot](RESULTS.md)

**Test whether the student can predict what a search will add.** For an author-age question the useful prediction is that a search for the pen name will find a birth record. The actual birth date should come from the archive. A joint embedding predictive architecture (JEPA) offers a way to train that distinction. The published results below leave open whether it transfers to new collections, survives pruning or saves memory.

## What the student already knows

I replayed the student’s two staged queries against the same SQLite index. On the 50 fictional questions, the first query retrieved the catalog entry every time. The second query contained the correct pen name **47 times**. In nine of those cases, extra terms such as the publication date pushed the registry entry out of the top two. A failed retrieval can conceal a correct choice of entity.

A cheap rule recovers all nine. Find the alphabetic words in the second query that appeared in the first results and were absent from the question and first query. If exactly one qualifies, search for just that word. Otherwise keep the full query. This uses only data available to the student.

| Staged search | Both records originally | With rule | Gained | Lost |
|---|---:|---:|---:|---:|
| Fiction, standard | 38/50 | 47/50 | 9 | 0 |
| Fiction, optimized kernels | 36/50 | 47/50 | 11 | 0 |
| MuSiQue, standard | 13/50 | 13/50 | 0 | 0 |
| MuSiQue, optimized kernels | 15/50 | 15/50 | 0 | 0 |

Run `python3 retrieval_probe.py` to reproduce with [the saved-query replay](retrieval_probe.py). Both versions use up to two queries and two results per call. A truncated real case remains a miss. The rule was developed on these examples, and the two backends saw the same questions. This measures retrieval only. On the original fictional run, 15 of the 38 questions with both records still had wrong answers. On all 50, the optional search prompt produced zero calls. Choosing to search, formulating a query, ranking records and using the results need separate scores.

## What the evidence supports

- **Predict outcomes in representation space.** [I-JEPA](https://arxiv.org/abs/2301.08243) predicts representations of hidden image regions from visible context. [V-JEPA 2](https://arxiv.org/abs/2506.09985) extends this principle to action-conditioned prediction for robot planning. For our purposes, a proposed query is the action and the newly retrieved evidence is the outcome. An embedding can still encode arbitrary facts. The target and the tests determine which details are useful.
- **Keep language supervision.** [LLM-JEPA, Tables 5 and 10](https://arxiv.org/html/2509.14252v2) adds a predictive objective to language-model training. Its two small reasoning models gained 0.68 and 1.17 percentage points on GSM8K. In a regex generation ablation, removing the token loss yielded empty output. [An independent audit](https://arxiv.org/abs/2605.15394) found that representation changes in a related regex setting often failed to improve decoded answers after accounting for multiple comparisons.
- **Use a real executor.** [Language-Reasoning JEPA](https://arxiv.org/html/2612.35332v1) plans over candidate deductions and arithmetic steps. Its main environments supply admissible actions and an exact executor. One planning variant also receives the solved goal state. Our searchable archive can execute actions cheaply during training, but the model must propose queries without seeing the solution.
- **Compare to ordinary retrieval.** [Rabtriever](https://arxiv.org/html/2604.23336v3) distills a reranker’s contextual representations and scoring behavior into a cheaper retriever. That task starts with available candidate documents. Our harder decision precedes lookup. [Multi-hop dense retrieval](https://arxiv.org/abs/2009.12756) supplies a useful alternative if the limitation proves to be lexical matching.
- **Separate speed from accuracy.** [StepJEPA, Tables 2 and 3](https://arxiv.org/html/2611.40377v3) reports a 2.4–2.9× speedup against explicit reasoning for a 124M model on an A100, with GSM8K accuracy dropping from 48.5% to 45.4%. For its 1B model the accuracy gap widened to 62.0% versus 46.7%. These are different models, runtimes and workloads from the local pilot.

## One small controlled experiment

First test **which second query to issue**. Give every arm the same first retrieval and the same small candidate set drawn from visible text. Include the model’s full query, the single-word rule, an alternative entity from a distractor and a repeat of the first query. Deduplicate and shuffle candidates. During training only, execute each candidate against the archive to find which bring back a missing supporting passage. Report how often at least one candidate succeeds, since no ranker can fix a missing proposal.

1. Generate 2,000 training questions and 250 validation questions from fresh fictional archives. Mix authors, performers and inventors, with repeated surnames, aliases and conflicting dates. Reserve 500 test questions with fresh names, templates and an unseen relation family. Keep all versions of one case in a single split. Keep the original pilot out of training and treat MuSiQue as a transfer diagnostic.
2. Freeze Ministral. Cache one hidden vector after the visible context and each proposed query. Separately encode only the newly returned passages, replacing names, dates, IDs and answer values with typed placeholders while preserving relations. Use a fixed marker for no new results. Freeze these target vectors. A compact predictor can learn that a search tends to return a registry entry or an irrelevant review, while the reader still sees exact retrieved text. No teacher or target encoder is needed at deployment.
3. Train a small shared hidden layer with a score for **each** candidate that predicts whether it retrieves the missing support. Use binary cross-entropy so several actions can be valid. Compare score supervision alone, score plus explicit record-type labels, score plus cosine loss against the predicted outcome embedding, and the same embedding loss with targets shuffled across examples. Keep capacity, examples, seeds and updates matched. Include the cheap rule and the unmodified model as baselines. This frozen-encoder probe borrows the JEPA objective and leaves the checkpoint intact.
4. At test time choose one query before executing it. Pass its actual results to the unchanged reader. Score both-record recall and supported exact answers at the original budget. Track added encoding time, peak memory and seconds per correct answer. Bootstrap paired differences by underlying problem. Repeat with three training seeds. A ranking gain that costs more than a direct lookup must justify that expense.

**Failure tests.** A low embedding loss can reflect a nearly constant predictor when several continuations are plausible, a risk examined in [The JEPA Paradox in Language](https://arxiv.org/abs/2607.23531). Compare with a constant mean target and inspect held-out prediction variance and effective rank. Randomly swap dates while holding entities and relations fixed. Search choices should remain stable and answers should change. Swap aliases instead and the next query should follow the new clue. Exclude gold IDs, unseen aliases, future passages and teacher answers from all candidate inputs.

**Decision.** Advance only if the embedding objective beats the best simpler control on held-out supported answers with a positive paired 95% interval, with a useful speed or quality tradeoff. If it ties the explicit labels, keep the labels. If all methods fail to propose useful queries, improve candidate generation. If the records are present and answers still fail, work on reading and computation.

If it succeeds, distill the winning choices into the student’s ordinary search actions and measure performance after removing the predictor. Separately test whether to search using a mix of fully specified, missing-evidence and lookup-required tasks. Preserve language, copying and abstention checks during later weight edits. Any memory reduction must be measured after exporting the smaller model and counting its required index.
