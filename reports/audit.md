# Fresh evidence check

After the first missing-evidence failure, we reserved new questions to test two candidate repairs. These results use new entities, story templates and prose. Each smaller model is a separate 3.22B text checkpoint loaded from disk. Both used training examples selected by the 14B teacher. The paired repair added 768 generated examples about matching a record to the right person or object. The full-width training control uses the same data, optimizer, training seed and full update, without pruning.

## Do answers track the evidence?

A case earns joint credit only if the model gives the original value, follows a changed value, abstains when the number belongs to a different entity, and abstains when the record is absent. In all four prompts there is an unrelated record containing a plausible number. All counts are out of 256.

| Model | Supplied | Changed | Wrong entity | Omitted | All four |
|---|---:|---:|---:|---:|---:|
| Original 3B | 172 | 170 | 247 | 243 | 146 |
| Varied order | 247 | 247 | 243 | 242 | 233 |
| Paired repair | 256 | 256 | 250 | 241 | 239 |
| Full width + paired training | 256 | 256 | 254 | 248 | 247 |

We use four types of records in equal numbers. Each individual domain has 64 cases. The questions ask for the bed count at a clinic, length of a river, points earned by a medalist or number of cars in a train.

| Joint success by model | Clinics | Rivers | Medals | Trains |
|---|---:|---:|---:|---:|
| Original 3B | 24 | 33 | 48 | 41 |
| Varied order | 64 | 64 | 58 | 47 |
| Paired repair | 63 | 64 | 64 | 48 |
| Full width + paired training | 63 | 64 | 64 | 56 |

## What else changed?

Reasoning includes 128 arithmetic tasks and 128 comparisons of lengths or heights. Search starts with the first record. We check whether the model can retrieve the founding date of a gallery and compute its age. A supported answer requires the right retrieved record. Instruction checks use the same four formats as before with a new random seed. We measure language loss on 64 more blocks of 256 tokens each.

| Model | Arithmetic /128 | Order /128 | Reason /256 | Query /128 | Supported /128 | Instructions /128 | Language loss | Truncated /1,536 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 3B | 21 | 96 | 117 | 128 | 118 | 71 | 2.4289 | 9 |
| Varied order | 74 | 128 | 202 | 128 | 125 | 93 | 2.4846 | 0 |
| Paired repair | 71 | 128 | 199 | 128 | 126 | 95 | 2.4890 | 0 |
| Full width + paired training | 86 | 128 | 214 | 128 | 126 | 81 | 2.4294 | 0 |

## Paired differences

Every row compares a candidate with the unmodified 3B parent. Intervals use 5,000 bootstrap draws of paired cases, keeping all four versions of each record together. Changes are in percentage points. These intervals reflect the particular templates and a single training seed. They give no estimate of variability across training runs.

| Model | Outcome | Gained | Lost | Difference | 95% interval |
|---|---|---:|---:|---:|---:|
| Varied order | Both values | 89 | 3 | +33.6 | +27.3 to +39.8 |
| Varied order | All four | 92 | 5 | +34.0 | +27.7 to +40.6 |
| Varied order | Instructions | 23 | 1 | +17.2 | +10.2 to +24.2 |
| Varied order | Wrong entity | 6 | 10 | -1.6 | -4.7 to +1.6 |
| Varied order | Omitted | 3 | 4 | -0.4 | -2.3 to +1.6 |
| Varied order | Reasoning | 89 | 4 | +33.2 | +27.0 to +39.5 |
| Varied order | Supported search | 7 | 0 | +5.5 | +1.6 to +9.4 |
| Paired repair | Both values | 97 | 0 | +37.9 | +32.0 to +43.8 |
| Paired repair | All four | 101 | 8 | +36.3 | +29.7 to +43.4 |
| Paired repair | Instructions | 25 | 1 | +18.8 | +11.7 to +25.8 |
| Paired repair | Wrong entity | 6 | 3 | +1.2 | -1.2 to +3.5 |
| Paired repair | Omitted | 7 | 9 | -0.8 | -3.9 to +2.3 |
| Paired repair | Reasoning | 87 | 5 | +32.0 | +25.8 to +38.3 |
| Paired repair | Supported search | 8 | 0 | +6.2 | +2.3 to +10.9 |
| Full width + paired training | Both values | 97 | 0 | +37.9 | +32.0 to +43.8 |
| Full width + paired training | All four | 103 | 2 | +39.5 | +33.2 to +45.7 |
| Full width + paired training | Instructions | 14 | 4 | +7.8 | +1.6 to +14.1 |
| Full width + paired training | Wrong entity | 8 | 1 | +2.7 | +0.8 to +5.1 |
| Full width + paired training | Omitted | 8 | 3 | +2.0 | -0.4 to +4.7 |
| Full width + paired training | Reasoning | 98 | 1 | +37.9 | +32.0 to +43.8 |
| Full width + paired training | Supported search | 8 | 0 | +6.2 | +2.3 to +10.9 |

## What does narrowing cost after equal training?

Positive differences favor the smaller model. These two models saw the same 1,947 demonstrations in the same order. Each had 2,342,912 trainable low-rank parameters and merged the full update into its attention weights. The smaller model also had a separate 65,536-token calibration for its channel selection and refit. This control was added after the initial validation results.

| Measure | Full width | Smaller | Gained | Lost | Difference | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Both values | 256 | 256 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| All four | 247 | 239 | 0 | 8 | -3.1 | -5.5 to -1.2 |
| Instructions | 81 | 95 | 14 | 0 | +10.9 | +6.2 to +16.4 |
| Wrong entity | 254 | 250 | 0 | 4 | -1.6 | -3.1 to -0.4 |
| Omitted | 248 | 241 | 0 | 7 | -2.7 | -4.7 to -0.8 |
| Reasoning | 214 | 199 | 5 | 20 | -5.9 | -9.8 to -2.3 |
| Supported search | 126 | 126 | 0 | 0 | +0.0 | +0.0 to +0.0 |

The [previous results](reports/validation.md) revealed the decoy error. See the [experiment log](CORE.md) for the trained variants, the development screen and the limitations.
