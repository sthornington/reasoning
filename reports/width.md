# Dense compression and the research queue

At dispatch on Dec 27 at 02:24 UTC-05:00, **build-narrow_1917_5120_energy** was running or queued. The last dispatch had 4 completed steps, 32 eligible including the current step, and 234 waiting on prerequisites or retry. The GPU is shared serially with [routing experiments](reports/loop.md). Steps include preparation, fitting and evaluation. The next batch of five fresh tests replaces the preceding batch after it finishes.

## Does narrowing preserve previous successes?

Keep the trained routing model at one pass and physically remove feed-forward channels. For each target width compare four rankings with the same ridge reconstruction. Context reserves a quarter of the channels for the largest differences between decision-changing and decision-preserving activation changes. Energy uses mean square activity times output weight energy. Shuffled permutes the context scores before selection. Random chooses channels uniformly. All three matrices get smaller.

Each row requires an exported checkpoint, a separate reload and a parameter fingerprint check. Lost counts previously correct answers that became wrong against the corresponding parent. Other gains do not cancel them. Latency is the median of ten warm one-token queries. Memory is peak allocated GPU memory during the batched routing test.

| Model and seed | Params B | GB | Routes / 320 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | ms | GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Parent · 1917 | 3.222 | 6.444 | 272 | 0 | 141 | 0 | 108 | 0 | 42.8 | 6.71 |
| Context · 5120 · 1917 | 2.448 | 4.895 | 272 | 11 | 73 | 77 | 93 | 18 | 34.8 | 5.20 |

Recovery uses the same 1,920 examples, batch order and query/value adapter rank. Keys use exact targets. Distillation puts half the loss on the same targets and half on the full output distribution of the 3.22B parent at temperature two. This isolates self-distillation during compression.

## Fresh comparisons with the 120B teacher

Each round draws new balance, ordering, grid and evidence pairs. Both variants must be right. The target size and seed rotate. Prior development scores select the candidate with the highest worst relative score across the three tasks. Only the teacher’s previous results set the next difficulty. All models have the same 768-token limit, with all evidence supplied. Tool use is checked separately in the archive.

Original is the 3.22B parent. Student is the selected smaller checkpoint. Distilled uses a fresh set of completed teacher answers. Key uses exactly the same prompts with independent correct answers. The last column counts training examples. The tests are disjoint from training. Scores at different levels should be interpreted separately.

The first round depends on the recovery screens at width 5,120.
