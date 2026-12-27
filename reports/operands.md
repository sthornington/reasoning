# Can the student tell which quantities matter?

An earlier [six-block transfer](reports/width.md) strengthened the signal for a correct tens digit but recovered only 13 of 192 arithmetic families, compared with 77 for the donor. This test asks whether a model can use two amounts together and ignore either one when the instruction changes.

## Free responses

Each setting has 48 new families. In each family the quantities stay fixed across three instructions. Use the first amount, use the second, or use both. One amount then changes by one or ten. The model answers each of the six questions separately, with a 12-token limit and no tools. All six must pass to score the family.

Use and Ignore require both answers right when the changed amount is relevant or irrelevant to a one-amount instruction. One requires all four such answers. Both requires both answers to the two-amount instruction. Miss counts successes of the 120B teacher lost by each student. Shortcut counts answers equal to a single subtraction among 96 questions requiring two. Cut off counts unfinished responses out of 288.

No full free-response evaluation has finished yet.

## Where does the compressed model lose the computation?

We substitute one feed-forward output at a time from the 3.22B parent into the 2.45B Conditional model. Each answer is scored by the log probability of generating its two digits after a space, with the first digit given when scoring the second. We take the lowest of the six scores per family. On 16 discovery families we select the six blocks that improve the average of these minima most. The first seed fixes the sites for both seeds.

We check joint effects on 32 different families and require a temporary physical weight exchange to reproduce the measured activation substitution. We verify that both complete networks return to their original fingerprints. The larger feed-forward modules are used only during this test.

The activation scan and its rollback checks are pending.

## What can the 120B teacher teach at those sites?

Each run starts from the same smaller model and fits rank-eight changes to six feed-forward output projections on 384 training prompts, then merges them. These are 393,216 trainable parameters. Each exported model must match the original parameter count and file size. We check the source after undoing the merge. The reloaded export must reproduce the merged model’s replication scores before free evaluation.

Every run uses the same exact response loss. An additional loss matches digit probabilities at temperature two, weighted by one quarter after scaling by temperature squared. The selected blocks receive the teacher’s probabilities, the same probabilities shuffled among examples with the same correct digit at that position, or exact digit targets. Late and random controls receive the teacher’s probabilities at six other chosen blocks. The comparison with shuffled targets tests whether the individual teacher predictions help. All intervals are exploratory.

Teacher digit distributions are pending.
