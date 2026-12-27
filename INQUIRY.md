# Can the student conserve reasoning and tool use?

The 2.45B student went from 0 to 3 correct independent research decisions out of 24 after a targeted edit trained on verified actions. It kept 3 of the teacher’s 16 successes. With both records supplied, it kept 15 of 18. Seventeen first requests had invalid syntax or arguments. Adding the teacher’s scores during training yielded no independent successes on this trial.

[Tool decisions](reports/binding.md#do-the-edits-preserve-research-tool-use) and [controlled evidence changes](reports/binding.md#can-the-model-tell-which-evidence-it-lacks) show where the models disagree. The 32 selected attention heads span eight layers. The choice of heads still needs comparison against edits at other locations, and these cases have been inspected. The answer-only improvement gives no evidence of successful transfer from the teacher.

The 1.55 GB model roughly halved one-token routing latency on the GB10. Quantizing the arithmetic-protected version lost 14 archive decisions and 10 complete ticket families it solved in BF16. The new portable comparison tests both the source and the verified-action edit at BF16, Q6_K and Q4_K_M with the same tool access.

[Puzzles, games and research](reports/cognition.md) show completed comparisons on the new tasks. [Live aggregate results](reports/inquiry.md) include reasoning pairs, the teacher’s search demonstrations, new decisions and the effects of weight edits.

## What counts

Compare the original 120B teacher with the 3.22B student trained on its short answers. Measure the teacher on the same 256 harder reasoning pairs used previously. Each point requires two correct answers. The teacher's results were unknown when this protocol was committed.

In the next test, a model must decide between two products using a directory of reports. It chooses when to search. It has two searches, two fresh results per search and 24 generated tokens per call. Both models get the same protocol. A correct selection must include the decisive report number and the retrieval path must contain both the directory entry and the supporting report. Missing evidence requires a lookup of the linked identifier and an explicit UNKNOWN. Supplying all records tests whether the model avoids unnecessary searches.

Each decision has five versions. The original measurement is corrected, the correction flips the choice, the only relevant report disappears, a distraction changes, or the full records are supplied up front. Within each family the variants share their underlying question. Require all five to count a complete family. Report scores per variant and measure retention of individual teacher successes. No task gives the model a first result, other than the explicit reading control.

## Training and evaluation

Training uses 128 fictional organizations. We collect responses from the 120B model at 896 distinct states, including both search steps. Intermediate training states use the correct preceding results so that we can compare different answers at identical states. Actual test actions use the model's own search results. One control learns from the program's verified actions instead. A second control only sees terminal decisions and receives the same number of updates. Compare how much a small attention edit can teach without impairing the earlier reasoning behavior.

Development uses 24 new organizations. The main test has 80 new organizations, unseen products, new wording and a reversed measurement order. Confirmation uses two further domains and another 80 organizations. Keep confirmation scores out of model selection. We use the fixed full edit for primary comparisons. We will also check a second seed and test partial edits on development data. These short decisions are a test of tool behavior, not a complete measure of intelligence.

## Size and performance

Measure actual file bytes, parameter count, runtime memory and speed on the deployed artifact. Check each reasoning and tool behavior against a common higher-precision baseline. A smaller file is a candidate for comparison. Retention of teacher performance is the success criterion.

## Follow-up on the failed first search

The first 120B run produced no verified initial searches. A follow-up gives both models an explicit description of what to do when information is absent. The model still chooses whether and what to search, with the same number of calls, archive and result budget. The instructions never name the desired entity. Report each protocol separately. We also reserve a longer generation budget of 768 tokens for the teacher on the harder reasoning pairs. A short-answer score can understate the capability we want to retain.

The baseline and all fitted students in this study start with the same 3.22B checkpoint trained on the earlier 120B answers. All initial variants use the same rank-eight edit to attention query and value weights, a batch size of 16, one pass and learning rate 0.00012. We train on the same number of rows in each comparison. When an arm only uses a subset of examples, we repeat them. The verification step uses programmatically generated answers. The student never sees a test answer during training.
