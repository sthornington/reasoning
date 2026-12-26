# Distilling a dense reasoning core

The first physical cuts damaged language and search. A new experiment is measuring how well surviving channels can reproduce the original model’s responses across varied text and conversation.

## Why this attempt differs

The pilot estimated channel activity using only 1,024 tokens from repetitive prose. It then removed the same fraction in every feed-forward layer. The [pilot results](RESULTS.md) show that this impaired everyday tasks as well as factual recall.

For the new study the starting checkpoint is Ministral 3 3B Reasoning. The calibration mix includes natural passages, synthetic calculations, missing records, searches and answer formatting. The fitter records which feed-forward channels tend to be active together. When a group is removed, it can redirect the predictable part of its output through surviving channels. This is a direct weight edit with the intact parent providing the target.

## Evidence required

Check the file size and actual parameter count after reloading. Evaluate reasoning, use of supplied records, changed or missing evidence, external search and held-out language loss independently. The [research plan](PLAN.md) sets the thresholds for a larger study. No local test has yet established that factual memory can be separated cleanly from reasoning.
