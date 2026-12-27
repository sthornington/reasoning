# Ongoing distillation work

The objective in [MISSION.md](MISSION.md) supersedes the early pilot plan. Preserve 100% of the teacher's independent reasoning, logic, judgment and tool use in the smallest deployable model. Do not optimize for factual recall or deliberate forgetting.

## Resume from the evidence

Inspect `systemctl --user list-units --all 'reason-*'`, `ls -lt .local/results/inquiry`, the latest small log tails and the last Git checkpoint. The large model logs can be many megabytes. Use bounded tails. All GPU jobs share `.local/gpu.lock`. Jobs waiting on the lock can have empty output logs. Avoid duplicate runs. The run scripts and their output files are authoritative if this note ages.

- `reason-inquiry` runs `./run-inquiry` for independent decision controls, two initializations and later held-out checks. The initial teacher ran successfully on hard pairs and all decision splits. Its process was stopped intentionally after those outputs were saved because the user excluded unrelated recall work. Its completed outputs are in `.local/results/inquiry`.
- `reason-compact` runs `./run-compact` after the first program-supervised model saves. It tests actual Q6, Q4 and Q3 GGUF artifacts on independent search and reasoning. Check native retention and any failures on individual decisions before promoting a smaller artifact.
- `reason-guided` waits for the first answer-only control and then runs `./run-guided`. It retests tool use with a better description of how to use the search interface and collects new teacher demonstrations. The teacher then uses a larger generation budget on the hard pairs. Count truncations. Verify how well the stronger teacher actually performs before making a retention claim.

Refresh aggregates with `python3 inquiry_report.py`, then `python3 publish.py`. Check `http://192.168.0.240/retention.html` against the local HTML. Run tests with the existing offline PyTorch container. Review the diff, stage individual safe files, check the staged diff, commit a useful result and push. Never include model files, individual predictions or other private artifacts. Avoid changing unrelated user files or starting paid resources.

## Experiments to advance

1. Distinguish learning the search interface from learning to judge the returned evidence. Measure the first query, successful second lookup, response to a revised value, correct abstention and transfer to new subject areas. Make comparisons with guided and direct teacher scores separately. When measuring retention, count teacher wins lost as well as the aggregate.
2. Teach verifiable arithmetic and ordering steps on new cases. Match the prompt distribution and number of examples against answer-only learning. Report model-only computation separately from answers obtained by executing a model-written program. A calculator cannot count as preservation of unaided reasoning.
3. Isolate the helpful weight changes. On development cases compare reversible copies of the query/value updates in early and late layers, then check selected edits on a new split. Evaluate joint training with rehearsal of reasoning examples if behavior regresses after learning tools.
4. Test real reductions in parameter count, separately from quantization. Compare a narrower student or smaller native architecture against the best existing model with identical tools. Measure the serialized and reloaded artifact. A gain over a student with weak starting performance is a step toward the goal. Continue to the next informative comparison.
5. Use the strongest candidate for a fresh research task with source quality, conflicts and missing records. Keep a genuinely unseen confirmation set. Prioritize failure modes the teacher demonstrably solves. Proceed to larger teachers only with reproducible local evidence.

Continue useful work after a negative result. Coordinate through the active jobs and current repository. The user has not authorized cloud expenditure, hardware purchases or distribution of weights.
