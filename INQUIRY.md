# Can the student conserve reasoning and tool use?

The target is 100% of the teacher's reasoning and tool capability while moving memorized particulars outside the weights. We will report teacher successes lost, student-only successes, and exact overlap on each task. Zero observed losses on a finite sample would leave uncertainty about new tasks. A tie on a task both models fail is uninformative.

[Live aggregate results](reports/inquiry.md) include reasoning pairs, the teacher’s search demonstrations, new decisions and the separate memory checks.

## What counts

Compare the original 120B teacher with the 3.22B student trained on its short answers. Measure the teacher on the same 256 harder reasoning pairs used previously. Each point requires two correct answers. The teacher's performance here is still unknown at the time of writing.

In the next test, a model must decide between two products using a directory of reports. It chooses when to search. It has two searches, two fresh results per search and 24 generated tokens per call. Both models get the same protocol. A correct selection must include the decisive report number and the retrieval path must contain both the directory entry and the supporting report. Missing evidence requires a lookup of the linked identifier and an explicit UNKNOWN. Supplying all records tests whether the model avoids unnecessary searches.

Each decision has five versions. The original measurement is corrected, the correction flips the choice, the only relevant report disappears, a distraction changes, or the full records are supplied up front. Within each family the variants share their underlying question. Require all five to count a complete family. Report scores per variant and measure retention of individual teacher successes. No task gives the model a first result, other than the explicit reading control.

## Training and evaluation

Training uses 128 fictional organizations. We collect responses from the 120B model at 896 distinct states, including both search steps. Intermediate training states use the correct preceding results so that we can compare different answers at identical states. Actual test actions use the model's own search results. One control learns from the program's verified actions instead. A second control only sees terminal decisions and receives the same number of updates. Compare how much a small attention edit can teach without impairing the earlier reasoning behavior.

Development uses 24 new organizations. The main test has 80 new organizations, unseen products, new wording and a reversed measurement order. Confirmation uses two further domains and another 80 organizations. Keep confirmation scores out of model selection. We use the fixed full edit for primary comparisons. We will also check a second seed and test partial edits on development data. These short decisions are a test of tool behavior, not a complete measure of intelligence.

## Memory

Evaluate closed-book answers separately from the ability to use a reference, follow a correction and retrieve the appropriate entry. Declining to answer on request does not establish that a fact has left the weights. Offloading can only succeed where the lost detail is recoverable and neither reasoning nor tool use is sacrificed.

## Follow-up on the failed first search

The first 120B run produced no verified initial searches. A follow-up gives both models an explicit description of what to do when information is absent. The model still chooses whether and what to search, with the same number of calls, archive and result budget. The instructions never name the desired entity. Report each protocol separately. We also reserve a longer generation budget of 768 tokens for the teacher on the harder reasoning pairs. A short-answer score can understate the capability we want to retain.

The baseline and all fitted students in this study start with the same 3.22B checkpoint trained on the earlier 120B answers. All initial variants use the same rank-eight edit to attention query and value weights, a batch size of 16, one pass and learning rate 0.00012. We train on the same number of rows in each comparison. When an arm only uses a subset of examples, we repeat them. The verification step uses programmatically generated answers. The student never sees a test answer during training.

The factual probes use a searchable copy of 466 question and answer entries drawn from the existing MuSiQue data. This tests lookup and copying under favorable conditions. The prompts are short and can be ambiguous. Recognition is easier than recall because the alternatives supply hints. High scores here cannot establish judgment on long research reports.
