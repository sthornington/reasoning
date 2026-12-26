# Distilling a dense reasoning core

With 65,536 calibration tokens, removing 4.03% of text weights increased development language loss by about 0.05 nats per token. At 16.1% removal, the increase was 0.25. The larger cut misses our language target.

## Why this attempt differs

The pilot estimated channel activity using only 1,024 tokens from repetitive prose. It then removed the same fraction in every feed-forward layer. The [pilot results](RESULTS.md) show that this impaired everyday tasks as well as factual recall.

For the new study the starting checkpoint is Ministral 3 3B Reasoning. The calibration mix includes natural passages, synthetic calculations, missing records, searches and answer formatting. The fitter records which feed-forward channels tend to be active together. When a group is removed, it can redirect the predictable part of its output through surviving channels. This is a direct weight edit with the intact parent providing the target.

## Evidence required

Check the file size and actual parameter count after reloading. Evaluate reasoning, use of supplied records, changed or missing evidence, external search and held-out language loss independently. The [research plan](PLAN.md) sets the thresholds for a larger study. No local test has yet established that factual memory can be separated cleanly from reasoning.

## A wider calibration set

The model saw 49,152 tokens of passages from the local corpus and 16,384 tokens of generated chat, including end markers and search examples. The [fitter](core_fit.py) uses the full feature cross-product matrix at each feed-forward output to fit a correction to surviving weights. It minimizes squared error against the unedited output with a ridge penalty scaled by each feature's energy.

These are single-seed screening measurements on 16 separate 256-token passage blocks. A full-width reconstruction reproduced every block loss exactly. The pilot used different evaluation passages. Compare only rows in this table.

| Remaining width | Selection | Refit | Text weights removed | Loss | Increase |
|---:|---|---|---:|---:|---:|
| 9,216 | Original | No | 0% | 2.479 | 0 |
| 8,928 | Activity | Yes | 2.01% | 2.507 | 0.028 |
| 8,640 | Activity | No | 4.03% | 2.529 | 0.050 |
| 8,640 | Activity | Yes | 4.03% | 2.532 | 0.053 |
| 8,640 | Random | Yes | 4.03% | 2.584 | 0.105 |
| 8,064 | Activity | Yes | 8.05% | 2.591 | 0.112 |
| 6,912 | Activity | Yes | 16.10% | 2.726 | 0.247 |

At 8,640 channels the activity ranking roughly halved the language penalty relative to random removal. The ridge correction added no measurable benefit at this width. The next test estimates how sensitive the parent's output probabilities are to each channel, separately for prose and chat. Language loss is only an initial screen.
