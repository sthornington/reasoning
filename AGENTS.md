# Project objective

**Conserve intelligence when moving from a huge teacher to a local dense model.** The long-term target is a trillion-parameter or larger open-weight teacher and a student that can run independently on a MacBook or Mac Studio. Aim for 100% retention of the teacher’s unaided reasoning and tool-use performance. Offload memorized factual detail and trivia to external memory while keeping the knowledge needed to reason and search.

Read [the research objective](MISSION.md) when planning experiments or interpreting results. Protect the language, domain knowledge, judgment and search skills that let the model understand research, identify missing information, find and assess evidence, and revise its conclusions. A decline in factual recall alone earns no credit. Check what is actually absent from weights and what is still recoverable with tools. Treat any lost capability as a potential cost. Use ablations as diagnostic experiments.

Compare against the teacher on fresh tasks with equivalent access to evidence and tools. Report remaining gaps by capability, including cases the teacher solves and the student loses. A gain over the small baseline is partial progress. Distinguish demonstrated equivalence from a small or inconclusive difference.

Keep weights, adapters, private records, caches and raw runs out of Git and the LAN reading room. Publish code and aggregate results at checkpoints.
