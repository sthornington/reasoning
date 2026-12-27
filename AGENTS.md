# Project objective

**Conserve intelligence when moving from a huge teacher to a local dense model.** The long-term target is a trillion-parameter or larger open-weight teacher and a student that can run independently on a MacBook or Mac Studio. Minimize real deployment size subject to preserving 100% of the teacher’s reasoning, logic, tool use, judgment and broader intelligence. Remove anything that can be spared without degrading those capabilities. Measure parameters, file size, runtime memory and latency separately.

Read [the research objective](MISSION.md) when planning experiments or interpreting results. Factual recall has zero weight in the objective. Do not target facts for erasure, train the model to forget or spend runs measuring trivia recall. Preserve whatever knowledge helps the model reason, understand research, search effectively and make grounded decisions. Use ablations as diagnostic experiments.

Compare against the teacher on fresh tasks with equivalent access to evidence and tools. Report remaining gaps by capability, including cases the teacher solves and the student loses. A gain over the small baseline is partial progress. Distinguish demonstrated equivalence from a small or inconclusive difference.

Test unaided maths, logic, riddles, rule induction and interactive play separately from evidence-assisted work. For research tests, give each model the same internet and fact database tools, record the sources used and add a reading control. Keep benchmark content offline.

Keep weights, adapters, private records, caches and raw runs out of Git and the LAN reading room. Publish code and aggregate results at checkpoints.
