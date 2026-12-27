# Held-out results

We test how a model answers a new question, updates its answer when the record changes, and handles a missing fact. Each run starts in a fresh process. No teacher, editor or training adapter participates in generation. The paired repair and its full-width control were designed after inspecting earlier errors on this split. Read their results as exploratory.

## Short answers

The reasoning score counts 128 two-step inventory calculations and 128 questions about relative positions. The templates, entities and wording differ from development. The operation types overlap training. A case counts as correct only with a completed response. Other than the separate instruction check, answers use the same case, article and punctuation normalization as the pilot.

| Model | Text parameters | Arithmetic /128 | Order /128 | Total /256 | Instructions /128 | Recall /256 | Language loss | Truncated /1,792 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 3B | 3,429,006,336 | 99 | 34 | 133 | 73 | 23 | 2.3245 | 23 |
| Random cut | 3,221,978,112 | 15 | 30 | 45 | 61 | 11 | 2.4698 | 16 |
| Fisher cut | 3,221,978,112 | 91 | 0 | 91 | 78 | 27 | 2.3804 | 19 |
| Fisher + transfer | 3,221,978,112 | 107 | 39 | 146 | 88 | 33 | 2.3780 | 4 |
| Fisher + varied order | 3,221,978,112 | 117 | 75 | 192 | 93 | 39 | 2.3761 | 1 |
| Paired repair (exploratory) | 3,221,978,112 | 120 | 97 | 217 | 95 | 39 | 2.3793 | 0 |
| Full width + paired training | 3,429,006,336 | 122 | 127 | 249 | 87 | 42 | 2.3205 | 0 |

Instructions use exact case and formatting across four short transformations. Recall uses first-hop questions from MuSiQue and may undercount aliases. Passage loss in nats per predicted token covers 64 reserved blocks of 256 tokens. Truncations cover the seven main prompt types, excluding the separate instruction check.

## What the model does with evidence

Each figure is out of 256. We count both versions only when the original and the changed value are correct on the same case. In the missing version an irrelevant record still contains a plausible number. Correct abstention requires UNKNOWN.

| Model | Original | Changed | Both | Abstained | Retrieved | Supported answer |
|---|---:|---:|---:|---:|---:|---:|
| Original 3B | 256 | 256 | 256 | 155 | 256 | 232 |
| Random cut | 256 | 256 | 256 | 77 | 255 | 214 |
| Fisher cut | 255 | 255 | 254 | 47 | 255 | 227 |
| Fisher + transfer | 256 | 256 | 256 | 27 | 255 | 233 |
| Fisher + varied order | 256 | 256 | 256 | 69 | 255 | 248 |
| Paired repair (exploratory) | 256 | 256 | 256 | 256 | 256 | 250 |
| Full width + paired training | 256 | 256 | 256 | 256 | 256 | 254 |

The search task supplies the first record about a race. The model writes a query for the next record, a local SQLite full-text index returns up to two hits and the model computes an elapsed time. Credit requires the true supporting record among the hits. This tests a guided second lookup. It does not test the decision to initiate a search.

## Paired changes from the 3B parent

Gains and losses count individual cases. The difference and interval use percentage points, with 5,000 bootstrap resamples of paired cases per outcome. The intervals reflect variation among these questions, conditional on the fitted weights and templates. They cannot measure variation across training seeds or novel task families. At a perfect score they may collapse to zero.

| Model | Measure | Gained | Lost | Difference | 95% interval |
|---|---|---:|---:|---:|---:|
| Random cut | Both records | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Random cut | Instructions | 2 | 14 | -9.4 | -15.6 to -3.9 |
| Random cut | Abstention | 5 | 83 | -30.5 | -36.7 to -24.2 |
| Random cut | Reasoning | 2 | 90 | -34.4 | -40.6 to -28.1 |
| Random cut | Recall | 3 | 15 | -4.7 | -8.2 to -1.6 |
| Random cut | Supported search | 9 | 27 | -7.0 | -11.7 to -2.3 |
| Fisher cut | Both records | 0 | 2 | -0.8 | -2.0 to +0.0 |
| Fisher cut | Instructions | 8 | 3 | +3.9 | -0.8 to +9.4 |
| Fisher cut | Abstention | 0 | 108 | -42.2 | -48.0 to -35.9 |
| Fisher cut | Reasoning | 4 | 46 | -16.4 | -21.5 to -11.7 |
| Fisher cut | Recall | 9 | 5 | +1.6 | -1.2 to +4.3 |
| Fisher cut | Supported search | 4 | 9 | -2.0 | -4.7 to +0.8 |
| Fisher + transfer | Both records | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Fisher + transfer | Instructions | 15 | 0 | +11.7 | +6.2 to +17.2 |
| Fisher + transfer | Abstention | 0 | 128 | -50.0 | -56.2 to -43.8 |
| Fisher + transfer | Reasoning | 25 | 12 | +5.1 | +0.4 to +9.8 |
| Fisher + transfer | Recall | 14 | 4 | +3.9 | +0.8 to +7.0 |
| Fisher + transfer | Supported search | 8 | 7 | +0.4 | -2.3 to +3.5 |
| Fisher + varied order | Both records | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Fisher + varied order | Instructions | 20 | 0 | +15.6 | +10.2 to +21.9 |
| Fisher + varied order | Abstention | 16 | 102 | -33.6 | -40.6 to -26.6 |
| Fisher + varied order | Reasoning | 69 | 10 | +23.0 | +16.8 to +29.3 |
| Fisher + varied order | Recall | 19 | 3 | +6.2 | +2.7 to +9.8 |
| Fisher + varied order | Supported search | 18 | 2 | +6.2 | +3.1 to +9.8 |
| Paired repair (exploratory) | Both records | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Paired repair (exploratory) | Instructions | 22 | 0 | +17.2 | +10.9 to +24.2 |
| Paired repair (exploratory) | Abstention | 101 | 0 | +39.5 | +33.2 to +45.3 |
| Paired repair (exploratory) | Reasoning | 91 | 7 | +32.8 | +26.2 to +39.1 |
| Paired repair (exploratory) | Recall | 20 | 4 | +6.2 | +2.7 to +10.2 |
| Paired repair (exploratory) | Supported search | 19 | 1 | +7.0 | +3.9 to +10.5 |
| Full width + paired training | Both records | 0 | 0 | +0.0 | +0.0 to +0.0 |
| Full width + paired training | Instructions | 15 | 1 | +10.9 | +5.5 to +17.2 |
| Full width + paired training | Abstention | 101 | 0 | +39.5 | +33.2 to +45.3 |
| Full width + paired training | Reasoning | 118 | 2 | +45.3 | +39.1 to +51.6 |
| Full width + paired training | Recall | 21 | 2 | +7.4 | +3.9 to +10.9 |
| Full width + paired training | Supported search | 22 | 0 | +8.6 | +5.5 to +12.1 |

## Sensitivity to repeated questions

The first split has 249 distinct reasoning prompts among 256. Primary scores and bootstrap intervals use all generated cases, so a repeated prompt can receive extra weight. Counting only the first occurrence of each yields the results below. There were no exact prompt overlaps with training.

| Model | Correct /249 |
|---|---:|
| Original 3B | 131 |
| Random cut | 44 |
| Fisher cut | 90 |
| Fisher + transfer | 144 |
| Fisher + varied order | 189 |
| Paired repair (exploratory) | 212 |
| Full width + paired training | 242 |

## Does answer format explain the result?

These additional checks were chosen after inspecting the original and the Fisher cut. Strict scoring above remains the primary result. On the flag questions the model must give just a color. The second check accepts the right first normalized word even if more text follows. Choosing randomly among the four colors in each prompt would average 32 correct. A decoy error means the model returned exactly the number attached to an unrelated ship in the missing-evidence problem.

| Model | Strict order /128 | First word /128 | Copied decoy /256 | Other missing-record errors /256 |
|---|---:|---:|---:|---:|
| Original 3B | 34 | 34 | 101 | 0 |
| Random cut | 30 | 30 | 179 | 0 |
| Fisher cut | 0 | 30 | 203 | 6 |
| Fisher + transfer | 39 | 44 | 229 | 0 |
| Fisher + varied order | 75 | 75 | 187 | 0 |
| Paired repair (exploratory) | 97 | 97 | 0 | 0 |
| Full width + paired training | 127 | 127 | 0 | 0 |

The [distillation log](CORE.md) describes the development choices and limitations. The [Theta trials](THETA.md) concern an independent 8B model.
