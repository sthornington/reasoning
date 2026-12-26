# First local pilot

26 December 2026 · NVIDIA GB10 · development data

**Keep the study local.** A change to search helped on invented records. The first attempt to isolate factual recall failed its controls, and every physically compressed model lost substantial capability. We have no evidence yet that a larger parent yields a better compressed model.

## Can we selectively weaken recall?

I used [paired questions](localize.py) about 24 countries to identify 92 feed-forward channels per layer in the 3B model with higher relative contribution during recall than when the answer was supplied. I muted them throughout the prompt and tested on 24 different countries. Each appeared twice with the answer choices reversed. The stricter score requires getting both orders right. Three control sets used the same number of channels from each layer and contribution decile.

| Intervention | Recall, both orders /24 | Supplied, both orders /24 | Recall, individual prompts /48 | Supplied, individual prompts /48 |
|---|---:|---:|---:|---:|
| Original | 13 | 24 | 37 | 48 |
| Mute recall candidates | 10 | 22 | 34 | 46 |
| Mute opposite preference | 7 | 21 | 31 | 45 |
| Three matched control sets, range | 9–14 | 23–24 | 33–38 | 47–48 |
| Restore higher-ranked half | 12 | 23 | 36 | 47 |
| Restore random half | 13 | 24 | 37 | 48 |
| Full restoration | 13 | 24 | 37 | 48 |

The effect on recall fell inside the range of controls. Mean correct-minus-incorrect logit margins fell from 1.861 to 1.470 for recall and from 1.684 to 1.098 with evidence. The evidence condition took the larger hit. Removing the hooks restored every margin exactly. The original model passed both answer orders on only 1/24 arithmetic questions and 0/24 deliberately contradictory atlas entries. This A/B format is too fragile to assess the preservation of those skills. The [weight-space analysis](WEIGHT_SPACE.md) lays out other tests of specificity.

### Testing predictions of the actual answer

The [second test](layer_probe.py) presented no answer options. It measured the probability ranking of the first token distinguishing the correct continuation from an alternative. For addition this often supplied a shared leading digit. For all geographic prompts the test started at the first answer token. Copying tests used a name already present in a search example. This is a narrower skill than deciding what to retrieve.

On the 24 discovery countries I suppressed each of 26 feed-forward blocks in turn. Ranking by recall-margin reduction minus the average absolute change on the other tasks selected layer 0. On the other 24 countries, fully suppressing that block reduced top-token hits to **zero on every task**, including arithmetic and copying. Half suppression left recall at 23/24 and changed-record performance went from 5/24 to 3/24. Reject this ranking. Predictions can collapse toward a flat distribution and still earn a large score when the starting recall margins are large. Require absolute competence on each control before comparing margins.

There was a separate lead. Suppressing layer 12, one of the three middle-ranked controls, raised top-token accuracy for contradictory records from 5 to 11 of 24 on the second set. On discovery questions the largest change of that kind was at layer 6, from 5 to 20 of 24, with recall going from 22 to 21. I picked layer 6 for a new test. All layer numbers use zero-based indexing. Removing the hooks restored every margin.

### Does it use evidence better or copy it more readily?

The [new test](follow_records.py) uses 24 additional country capitals and 24 book authors. Each fact has four prompts. The last two show exactly the same false record and ask either what it says or what is true after ignoring it. I checked whether the expected **full name** would begin the continuation, requiring the correct token to rank first at every position of the name. This allows extra text after the name. Alternate spellings can fail. Each column is out of 48 except passage loss.

| Feed-forward intervention | Recall | True record | Report false record | Ignore false record | Pass both instructions | Nats/token ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Original | 36 | 48 | 37 | 46 | 35 | 2.435 |
| Halve layer 6 output | 37 | 48 | 40 | 46 | 38 | 2.457 |
| Mute layer 6 | 33 | 48 | 46 | 39 | 37 | 2.532 |
| Mute layer 9 | 33 | 48 | 39 | 44 | 35 | 2.511 |
| Mute layer 12 | 34 | 48 | 41 | 45 | 38 | 2.473 |
| Mute layer 22 | 14 | 46 | 40 | 31 | 24 | 2.744 |
| Restored | 36 | 48 | 37 | 46 | 35 | 2.435 |

**Layer 6 is a lead for studying reliance on context.** Fully muting it led to nine new successes when asked to report the false entry, with no losses. When asked to ignore it, eight regressed and one improved. Passing both instructions improved on ten cases and regressed on eight. The net gain of two cases has a paired 95% bootstrap interval of −12.5 to +20.8 percentage points. It also hides opposing trends across domains. Passing both rose from 17 to 22 on capitals and fell from 18 to 15 on authors. Half suppression improved three capital pairs with no losses, with no net gain on books. All measurements, including token loss, returned to baseline when the hooks were removed.

Only layer 6 was the primary candidate here. The other blocks are exploratory. A change in reliance on context could reflect weaker recall, greater copying, or different interpretation of instructions. Whole-block suppression does not identify individual weights, reduce file size or demonstrate factual erasure. Next, test small channel groups within layers 6 and 12 against matched random groups, include credible and discredited records, and demand replication on new relations, open answers, language and actual search.

## What ordinary compression cost

The [compression controls](surgery.py) sliced out the same fraction of feed-forward width in each of 26 layers of the 3B text model. Activity ranking retained channels with higher mean squared output contribution on 1,024 synthetic prose tokens. Refit used ridge regression to reproduce the unmodified layer outputs from the surviving features. Each pair used exactly the same channels, with one calibration seed. The recall candidates above played no role in these cuts.

| Width removed | Text weights removed | Selection | Refit | Correct /208 | Truncated /208 | Language loss, nats/token ↓ |
|---|---:|---|---|---:|---:|---:|
| 0% | 0% | Original | — | 101 | 52 | 2.435 |
| 12.5% | 8.05% | Random | No | 29 | 84 | 2.880 |
| 12.5% | 8.05% | Random | Yes | 11 | 116 | 2.897 |
| 12.5% | 8.05% | Activity | No | 17 | 127 | 2.843 |
| 12.5% | 8.05% | Activity | Yes | 21 | 133 | 2.855 |
| 25% | 16.10% | Random | No | 0 | 202 | 3.548 |
| 25% | 16.10% | Random | Yes | 0 | 205 | 3.564 |
| 25% | 16.10% | Activity | No | 15 | 175 | 3.308 |
| 25% | 16.10% | Activity | Yes | 11 | 166 | 3.339 |

The 208 probes include 32 each for arithmetic, ordering, supplied records, changed records, missing evidence and follow-up search, plus 16 capitals. The 16-token limit penalized unfinished responses, including 31/32 searches and 15/32 arithmetic responses from the original. These are stress tests. In a separate check independent of stopping behavior, next-token loss also worsened on eight 256-token blocks of held-out passage text. A small, repetitive calibration sample omitted chat formatting, which may have contributed to the damage.

The final refitted copy went from 3,429,006,336 to 2,876,931,072 text parameters. Its 5,753,889,512-byte BF16 weight file reloaded with identical parameter values and matching logits on a test prefix. **Reject it for use.** Serialization worked, but this level of compression failed the [retention criteria](PLAN.md). The original checkpoints remain intact.

## Comparing the intact dense models

All three Ministral models use BF16, the same kernels, groups of 16, 48 tokens per call and the same archive. These runs use a short response prefix with the thinking block closed. They measure performance under this protocol. Each model had 50 questions per domain. The standard 3B numbers below use a different backend and ordering.

The 8B preflight stopped before scoring because one of two known answers occurred in a longer response that reached the 32-token smoke limit. All three checkpoints have identical chat templates. I changed the direct-mode preflight to require both expected answers and warn about incomplete responses. Scored examples still require a finished, exact response. Any difference in truncation rates limits conclusions about underlying ability.

| Outcome out of 50 | 3B | 8B | 14B |
|---|---:|---:|---:|
| Self-contained date arithmetic | 44 | 43 | 47 |
| Fictional records supplied | 36 | 18 | 48 |
| Original and changed dates both correct | 28 | 10 | 47 |
| Both correct when a finished equation is also accepted | 28 | 28 | 47 |
| Correct abstention with a missing date | 49 | 0 | 0 |
| Fictional staged search, both records found | 36 | 1 | 34 |
| Fictional staged search, supported exact answers | 23 | 0 | 32 |
| Fictional staged search, truncated | 0 | 49 | 11 |
| MuSiQue supplied | 20 | 21 | 27 |
| MuSiQue staged search, supported exact answers | 8 | 0 | 7 |
| MuSiQue staged search, truncated | 1 | 50 | 9 |

The 8B model hit the token limit in 212/550 direct outcomes and 99/100 staged outcomes. Its search scores largely reflect this protocol failure. In the supplied condition, 27 completed responses gave an equation in place of the required number. Of those, 18 gave the right age and nine were one year too high. The [exploratory scoring check](scale_report.py) accepts a completed subtraction equation with the correct result and an optional age label or identical repeated number. It leaves the original metric intact. With this change the 8B model goes from 18 to 36 supplied successes and from 10 to 28 paired successes. Use `python3 scale_report.py --equations` to reproduce. Re-evaluate with a suitable answer format before using 8B as a matched-size benchmark.

The 14B model answered **47 of 50** fictional questions correctly in both the original and date-shifted versions when given the two relevant records. With only the first record, it guessed a number all 50 times. The most frequent guess was 33, on 26 occasions. The 3B model answered both versions correctly 28 times and abstained 49 times with the birth date missing. The instruction to give an integer competes with the instruction to return UNKNOWN. Rerun with a single explicit choice between an age and UNKNOWN before drawing conclusions about uncertainty.

All 28 paired successes of the 3B model also passed on 14B. The larger model added 19. The difference in success on both dates was +38 percentage points, with an exploratory paired 95% bootstrap interval of +26 to +52 points. Both models had the facts in the prompt. This is a reason to test transfer of evidence use from the larger model. The corresponding difference in supported answers with required search was +18 points, with a much wider interval of −4 to +40. Run `python3 scale_report.py --reference 3B` for the matched comparison.

For the 14B model, requiring two searches yielded both designated records on 34 fictional questions. It then got 32 of those right. Eleven of 50 attempts hit the token limit, including multiple lines of suggested search terms. On MuSiQue, seven of its 13 exact answers with staged search included both designated records. Score retrieval and evidence use separately. Any teacher demonstrations should be checked for the evidence available at each step.

## Unmodified Ministral 3 3B Reasoning

**The small model can often write a useful query once asked to do so.** On fictional records, it found both passages on 38 of 50 tasks when required to search twice. It answered 23 of those 38 correctly. With optional search, it never issued a query. Its single correct answer in that condition was unsupported.

These are greedy short-answer runs with the standard PyTorch backend. Each cell reports exact matches out of 50. Both search protocols allow up to four returned passages. The staged protocol changes the prompt, removes the integer-only instruction when generating queries and requires two calls. It was added after observing poor optional search and is exploratory.

| Task | Closed book | Both records supplied | Original question as query | Optional search | Staged search |
|---|---:|---:|---:|---:|---:|
| Fictional author ages | 0 | 38 | 0 | 1 | 23 |
| Two-hop MuSiQue | 1 | 20 | 8 | 1 | 10 |

- For fictional books, querying the question verbatim returned the catalog entry in the top two on all 50 questions. It never returned both facts in the top four. The student has to use the retrieved alias to find the author record.
- Of the 15 fictional cases where staged search found both passages and the answer was wrong, the student solved eight when supplied just the two records. Record ordering or distraction may matter. The remaining seven were also missed with minimal evidence.
- On the real tasks, staged search retrieved both designated passages 13 times. The student answered 9 of those correctly and one further question without both passages. Equivalent evidence can appear elsewhere.
- The student solved 43 of 50 self-contained date calculations. With supplied fictional evidence, it solved 35 of 50 after a date change and 28 of 50 in both versions. It returned UNKNOWN in 49 of 50 cases where the birth record was missing.
- In a paired control, all 50 optional-search responses guessed a number with the integer-only instruction. Omitting that instruction yielded 29 abstentions and 17 truncated outputs. Neither variant made a valid search call. Wording affected guesses, yet changing it alone failed to elicit tool use.
- The cost of unnecessary searches still needs a separate control. These frozen-model scores cannot tell us how much of intelligence is stored in factual memory.

### Longer generation

An initial 24-case attempt omitted the checkpoint's reasoning instructions and produced no extractable final answers. I excluded it, appended the bundled instructions to the system prompt and required two known answers before scoring. The rerun used the first ten questions per domain, with at most 1,024 generated tokens per call. It took 407.2 s. Of 110 outcomes, 74 hit the token limit, including 19 of 20 optional-search cases. The student completed nine of ten arithmetic controls correctly. The truncation rate prevents a reliable comparison of reasoning ability. This run measures the cost of using this budget and prompt.

## What the larger comparison model did

The local Nemotron 3 Super NVFP4 run completed 550 direct and 100 staged outcomes. It used a different architecture and quantization from Ministral. This is a comparison of behavior. Only the same-family dense trials can address the proposed size comparison.

| Task | Closed | Supplied | Original query | Optional search | Staged search | Both supports in staged |
|---|---:|---:|---:|---:|---:|---:|
| Fiction, teacher | 1 | 50 | 0 | 0 | 49 | 50 |
| Fiction, student | 0 | 38 | 0 | 1 | 23 | 38 |
| MuSiQue, teacher | 7 | 29 | 14 | 5 | 18 | 13 |
| MuSiQue, student | 1 | 20 | 8 | 1 | 10 | 13 |

Each entry is out of 50. The teacher also scored 50/50 each on date arithmetic, changed dates and missing records. It never issued a valid optional query in either domain. On MuSiQue, eight of its 18 staged successes included both designated passages, versus nine of the student's ten. Alternative passages, recall and unsupported answers may all contribute, so the extra exact matches need evidence checks. Of the 49 fictional questions the teacher solved with staged search, the student solved 38 with ideal evidence and 22 with its own staged searches. Those 16 cases of net difference motivate search and evidence selection experiments.

## Asking the right question and getting the wrong record

The student copied the correct pen name into 47 second queries. Nine of those still failed to retrieve the author's registry entry. [Replaying the searches](retrieval_probe.py) with a rule that keeps a single new clue copied from the first records raised both-record recall from 38 to 47 on the fictional questions. On MuSiQue, it stayed at 13. This result motivated the [JEPA proposal](JEPA.md). The rule was devised on these cases, so it needs testing on fresh tasks.

I then generated answers again with the original and revised records side by side in the same batches. The standard student went from **22 to 29 correct out of 50** on fictional questions. Of nine changed record sets, seven fixed the answer and two remained incorrect. On real questions, four record sets changed and scores stayed at 10/49. One real question without two completed queries was excluded. The rebatched original score differs from the initial 23/50, so the paired replay is the relevant comparison.

With the additional GPU kernels, the independent paired run went from 25 to 32 correct on the same fictional tasks and stayed at 11/49 on real ones. This checks sensitivity to the backend. It does not establish that the rule generalizes to new problems.

## Speed of the short-answer experiment

| Configuration | Time for 550 outcomes | Correct | Truncated |
|---|---:|---:|---:|
| Standard PyTorch, original order | 110.7 s | 196 | 24 |
| Additional kernels, original order | 96.8 s | 197 | 23 |
| Additional kernels, grouped by domain, condition and prompt length | 41.9 s | 197 | 23 |

Grouping increased throughput **2.31× compared with kernels alone** and 2.64× compared with the starting path. These are individual runs after model loading. The grouped pass actually emitted more tokens than the other kernel run (3,248 versus 3,162). Three cases improved and three regressed. Twenty-nine answer strings and five query sequences changed. The aggregate score mixes several conditions on the same questions and serves only as a performance check. See the [optimization analysis](OPTIMIZATION.md) for the next tests.

## Kernel benchmark

The baseline already uses GPU BF16 and PyTorch scaled dot product attention. The alternative adds Hugging Face activation, rotary position embedding and Liger normalization kernels. All three revisions are pinned in [fetch-kernels](fetch-kernels). Model weights and prompts are unchanged.

| Workload | Standard median | Optimized median | Throughput increase |
|---|---:|---:|---:|
| 64 first-round prompts, stop at EOS or 48 tokens | 14.810 s | 13.008 s | 13.9% |
| 16 prompts, exactly 48 generated tokens each | 3.285 s | 2.945 s | 11.6% |

Each row used three timed runs per configuration in the same process, in the order off, on, on, off, off, on. Each run used a warm-up and GPU synchronization. Times include prompt formatting and decoding and exclude model loading. The first row produced 411 versus 367 tokens and differed on two responses. The second row holds generated work constant at 768 tokens and is only a timing test. A single machine and three repeats give a local estimate. Results may change with batch size, context length and model.

The full 550-outcome pass took 110.7 s with the reference path and 96.8 s with the additional kernels. Correct outcomes went from 196 to 197, with three improvements and two regressions. The 100 staged outcomes took 43.9 s and 38.7 s respectively, with four improvements and two regressions. In the staged pass, 27 of 100 query sequences changed. These are single passes and include different output lengths. Compare weight edits within a single backend and batching policy.

See the [protocol and commands](README.md) for reproduction. Run `python3 report.py` for per-condition counts and paired comparisons on the local result files.
