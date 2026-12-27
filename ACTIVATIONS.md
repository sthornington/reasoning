# How to find weights worth protecting

**Our first target is the ability to act on corrected evidence.** A small dense student chose the right product and report on both sides of a revised measurement in 69 of 80 cases with familiar language. Changing the correction wording reduced that to 2 of 80 with the same underlying evidence. This gives us a reproducible failure to study. [See the activation map](reports/activations.md) and [the behavioral controls](reports/inquiry.md).

## A single change with a known consequence

Suppose a store wants the brighter display. The report corrects display A from an earlier reading to 42 in one version and to 62 in the other. Both questions include the same unrelated report.

| Fixed reading of B | A at 42 | A at 62 | What should happen |
|---|---|---|---|
| 52 | Choose B | Choose A | Reverse the decision |
| 32 | Choose A | Choose A | Keep the decision |
| 72 | Choose B | Choose B | Keep the decision |

We also reverse the goal by asking for smaller latency. Each family has six prompts. Each change to A replaces the same single digit in each of its three contexts. We run every change in both directions. Different organizations, report numbers, positions, devices and magnitudes help expose shortcuts. The question contains the evidence so that retrieval cannot account for a difference.

## Navigate from behavior to weight columns

1. **Locate candidate blocks.** Run the same six prompts together. At one site, replace the recipient's activation with its counterpart's activation at matching positions. Resume the unmodified computation from there. Repeat independently for 26 attention output projections and 26 feed-forward outputs. Retain the original weights throughout.
2. **Subtract a matched control.** Measure how far the A versus B logit margin moves in the direction of the donor's answer for the changing decision. Keep the same measurement axis when B is below or above both readings. Subtract the average shift in those two controls. A linear response to the changed digit alone cancels. A positive difference indicates sensitivity to the comparison context. Several mechanisms could produce it.
3. **Lock and replicate.** On 12 discovery families, select the largest signed difference in each type of block and the smallest absolute difference overall. On 24 new families, test the selected sites using familiar and changed wording. For the overall leader, restrict the swap to the changed digit, intervening positions or the last prompt token. Swapping only positions before the changed digit must do nothing in a causal model. Check exact restoration after removing the hooks.
4. **Narrow to heads.** At the strongest attention block, repeat the intervention on the input to the output projection, one head at a time. This isolates each head's contribution before mixing. Choose the largest signed effect, the smallest remaining absolute effect and a seeded control among the four remaining heads closest in weight norm. Verify all three on the replication cases.
5. **Test the weights separately.** A head occupies 128 input columns of a 3,072-row attention output projection. In memory only, zero each of the three heads separately, then try a gain of 1.25 on the leader and the norm control separately. Compare against unedited inference. Restore the original columns and check the full parameter fingerprint after every arm. Never use a donor prompt when testing a weight change.
6. **Check consequences.** On 48 further families, require both freely generated decisions and both report numbers to be correct. Compare familiar wording, changed wording and a third wording held out of selection. Check 96 earlier reasoning problems and 40 archive decisions as guards. Count cases lost and gained individually. A brittle gain, an effect shared equally by controls or an irreversible change fails the screen.

## Interpret the evidence

The first driver is the 3.22B student after verified search-action training. Its model fingerprint and prompt digests identify the run. The initial question concerns a local comparison skill. A high score for one site does not identify a general reasoning core. An apparently quiet block can carry useful information in a different context or work in parallel with another block. A layer may be important to the output even when intervening on that layer is a poor way to change the behavior.

Report uncertainty by resampling whole families, keeping all six related prompts together. The displayed 95% intervals use 1,000 bootstrap samples with a fixed seed. The discovery winner has selection bias. Treat replication as evidence for a direction only when its interval excludes zero in that direction. The wording checks share examples. They do not count as independent replications. A diagnostic zeroing experiment saves no bytes.

We will prioritize preserving effects that recur on new families and testing transfer to logic, arithmetic, tool routing and unfamiliar languages for the same instruction. A candidate for actual removal must pass multiple capability checks against the strong teacher after reconstruction, export and reload. A small average change in distribution already proved inadequate on the [depth tests](reports/inquiry.md).

## Reproduce the map

Run the following after the verified-actions student has been saved by `./run-inquiry`. Results and activations stay on this machine. The scripts retain per-family changes and a model fingerprint locally. The site publishes aggregates.

```bash
./torch-run activation_map.py
./torch-run activation_surgery.py
python3 inquiry_report.py
python3 publish.py
```

All indices start at zero. The three random seeds are 824271, 212951 and 541079. Full intervention rows are local to `.local/results/inquiry/activation`. Preserve a completed directory separately before rerunning with a different protocol.

## Methods behind the design

We draw on [activation patching and metric choice](https://arxiv.org/abs/2309.16042) and [causal tracing and localized editing](https://arxiv.org/abs/2202.05262). [Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213) motivates the independent weight test. For a much larger teacher, [AtP*](https://arxiv.org/abs/2403.00745) offers an approximate way to screen candidates before exact interventions. The first map uses actual swaps at every tested site.

## Can reorganizing the weights make an edit more precise?

An invertible change of coordinates preserves linear separability. A classifier can undo the transformation before applying the same linear rule. The useful possibility is **concentration**. A distinction spread across 128 dimensions could line up with a single coordinate, making a selective edit easier to test.

We compare the strongest original coordinate, a seeded random orientation and a learned orientation. For the selected head, we record its input to the output projection. At each position from the changed digit to the response, we compute the difference between the high and low corrected values. We subtract the mean of the same differences when the comparison reading is above or below both values. The leading eigenvector of the resulting uncentered second moment defines the learned axis. We fit it only on the 12 discovery families. The 24 replication families test the share of signal energy captured by one coordinate and its effect when removed.

A reflection places the chosen axis first. We fold the transform into one value projection and the inverse into all four output slices sharing that value head. This use of [grouped-query attention](https://arxiv.org/abs/2305.13245) preserves the function in exact arithmetic. It follows the general rotation principle in [QuaRot](https://arxiv.org/abs/2404.00456). We leave queries, keys and nonlinear activations in place. We test unedited logits again after each rotation because BF16 rounding may alter the outputs. Then we zero just one column of the selected head, compare with its own rotated baseline and undo both changes.

A second check holds the receiving prompt constant. We apply the activation difference measured under a different comparison condition and test how well it substitutes for the original difference. Similar effects would be consistent with the model carrying a numerical signal that acquires meaning downstream. This is exploratory. Transplanted differences can produce states outside the normal distribution.

Both follow-ups run after the single-head interventions in `activation_surgery.py`. To replay the same selected sites after training on varied phrasing, use `./torch-run activation_compare.py iq_varied_1917`. All follow-ups reuse development data. Treat a reproducible effect as a candidate for fresh confirmation.

## Do individual heads tell the whole story?

After inspecting the single-head discovery map, we take the strongest remaining head outside the three selected heads. We swap it alone, together with the leading head, and compare with the leader combined with its norm control. For each family, subtract the sum of the two individual effects from the joint effect. The same downstream nonlinearity can affect several heads, so this check can find non-additive behavior without proving a direct connection between heads. These results guide the next independent test.

## Recover a lost skill at fixed size

The first reduction from 3.22B to 2.45B parameters lost two-step subtraction even when its route score stayed level. [The compression report](reports/width.md) follows the interventions and the exported models. These are diagnostic trials on local dense students. The 120B model supplies a separate direct-answer reference.

Each subtraction family changes one amount. The balance should change after that transaction and stay fixed before it. At the common answer prefix we measure the logit difference between the two possible tens digits. We take the difference between the two transaction amounts, then subtract the corresponding change on the earlier balance. The intervention score is the change in that statistic when an original feed-forward block processes the narrowed model’s hidden state.

1. Scan all 26 blocks one at a time on 32 families. Freeze the six largest and six smallest effects and a random set. Test each set together on 48 more families. Check that removing the hooks restores the measured logit differences. Reuse the frozen sites on the other training seed.
2. Fit corrections on 128 separate families. At each selected block, predict the missing part of the original output from the surviving gated channels. Compare a difference of differences with one ordinary observation per family, balancing which observation is chosen. Shuffle the target differences as a negative control. Add the fitted coefficients to the existing output matrices and verify rollback after each export.
3. Independently test whether retaining the original six blocks is worth removing more channels from the other twenty. Hold total parameters exactly fixed and reuse the original context ranking and reconstruction. Include the last six blocks as a depth control. All variants use the same three positions for rounding the channel counts.
4. Load each export independently and generate complete answers on hiking questions. Require all four answers per family, separately for changes of ten and one. Report losses on older reasoning, route and tool decisions. Compare the 120B model under the same direct answer limit. Use the longer tests for evidence about deliberation.

The initial seed is 1917 and the repeat is 7093. The local dispatcher runs these steps when their model and calibration prerequisites exist. To inspect the commands without running duplicate GPU jobs, use the following in the project directory.

```bash
python3 - <<'PY'
from campaign import plan
for job in plan():
    if job.key.startswith(("sub-", "build-protect_")):
        print(*job.command)
PY
```

The unequal-width checkpoints store each layer size in `config.json`. Use `ask_core.py` for those exports. Its local loader creates the matching dense projections from the saved configuration. Keep the tokenizer and model together. A standard uniform-width loader will expect different tensor shapes.

A follow-up exchanges the six selected feed-forward modules between the uniform cut and the model that protected those six. The two temporary models isolate the cost of reducing channels elsewhere. We run free answers again and compare both source fingerprints after restoring the original modules. A separate check repeats the 48-family activation measurement on each permanent export and compares the observed signal with the lost problems actually recovered. The first training run motivated this follow-up. The same locations and tests carry over to the second seed.

The equal-size follow-up rebuilds the larger swap configuration independently from the original calibration. It compares four exports with exactly 152,512 gated channels across 26 blocks. Three keep six entire blocks and use 5,120 channels in the other twenty. The fourth uses eighteen blocks of 5,856 and eight of 5,888 to distribute capacity as evenly as possible in multiples of 32. We compare individual answers against the temporary swap to test the rebuild. Further checks measure stable routes, hard reasoning pairs and grounded archive decisions, including losses relative to the direct 120B teacher and the one-pass parent separately.

### What the first training run established

Under the 12-token cap the 120B model passed all 192 hiking families. The 3.22B parent passed 166. Keeping the selected six blocks at full width in a 2.63B model passed 117, compared with 53 when distributing the same number of channels nearly evenly. The selected model also lost 11 grounded archive decisions and gained six relative to that control. Keeping the last six blocks passed 109 hiking families. The paired interval for the selected model’s advantage over this simpler rule includes zero.

This is evidence that capacity allocation affects this task. We have yet to establish an advantage for the causal scan over layer depth or to preserve the teacher’s performance. At 2.45B, preserving the same six blocks required cutting the other twenty more deeply. Neither version of those six blocks got a complete hiking family right under that constraint. The locations matter in combination with the rest of the network.

## Does teacher confidence help the student decide when to search?

[Learning when to search](reports/policy.md) tests the 120B teacher and the physically smaller exports. Use a directory decision with four first actions, choose A, choose B, fetch or abstain. One contrast changes the number of available calls from zero to one. Fetching should replace abstention when the attached report covers the wrong condition. The number of calls should have no effect when a matching report is already present. The second contrast changes one digit in a measurement. It should alter the preferred option only under the requested condition.

All four runs on the selected 2.63B model share the complete, programmatically checked responses and the same initial weights, optimizer, batch order and random seed. Add one quarter of a four-action divergence loss at temperature two, scaled by the square of temperature, to the full sequence loss. The target distribution is the teacher’s conditional action distribution, a permutation of those distributions within each correct action, a point mass on the teacher’s choice or a point mass on the correct action. The comparison with the permutation isolates the value of matching the teacher’s confidence to the individual prompt. It preserves class-level information.

The scan compares the probability-trained model with the shuffled control. For each of 26 blocks, temporarily replace its query and value outputs with what the control weights produce on those same inputs. Measure the reduction in the difference between the two call-count effects on the fetch-versus-abstain logit margin. Freeze the six largest reductions from twelve projects. On 24 different projects test joint substitution, and transfer the corresponding six weight updates in the other direction. Compare with random, largest-norm and weakest sets. The first seed fixes all sets for the second seed. Verify exact rollback, export each transfer, reload independently, and test free actions, citations, old reasoning, routing and archive decisions.

The directory is simulated offline. Every model sees the same possible responses to an exact request. Both success after retrieval and abstention after an empty result require the model to issue the right query. Also report what happens if the evidence is simply supplied. A separate extended test compares direct responses with a 768-token deliberation budget on the same stratified sample. The comparison was chosen after observing failures in the teacher’s direct mode.

### Separate the size of an edit from its direction

After observing smaller changes and fewer lost earlier successes with probability training, measure the two merged query and value updates relative to their shared starting point. Check that returning those projections to their original values restores the same full model fingerprint. Scale each update to the other’s Euclidean length and test the sum of both unit vectors at the probability update’s length. Choose the scale using only weight distances after BF16 rounding. Record actual length, residual error and both cosines. Rounding can alter the direction, so this comparison only approximates control of length. Recheck the parent fingerprints after export. Reload each edit independently. Count individual losses on old tasks even when new successes offset them.

To isolate prompt sensitivity, cross two request phrasings, two header layouts and two option orders on the same 32 projects. A project is stable only when all four responses are correct in every rendering. Treat these reused diagnostics as development evidence. Test transfer separately on the existing two-source MCP task, verify the same source records, and distinguish independent research from supplied evidence and a controller that chooses tools.

### Test whether one channel brings information the others cannot reproduce

At a width of 5,120, start from the 3.22B parent, which saw none of the hiking evaluation families in this fit. In every feed-forward block retain the 3,840 channels with the largest mean square activation times squared output weight norm. Rank the rest by how much the best linear output reconstruction improves when each candidate joins this fixed set. For another export, permute those scores before choosing. Compare with continuing down the original energy ranking and with the existing context ranking. Use the same ridge reconstruction and count real parameters in every case.

For the calibration Gram matrix G, add 3% of each diagonal entry, with a floor at 1% of the mean diagonal before scaling and a small additive constant. Let S be the Schur complement of the fixed channels in this regularized matrix. W contains the original output columns for the remaining candidates. The individual decrease in regularized squared error for candidate i is the squared length of column i of WS divided by S[i,i]. Check these predictions against independent least-squares fits with duplicated and silent channels. Choosing 1,280 channels jointly from this ranking is a heuristic because they can predict one another. The reconstruction uses the existing ridge fit on that final set, including its original local floor for almost silent channels.

Test each reloaded model on complete four-answer families, earlier reasoning, grounded decisions and routing. Count teacher and parent losses. A reduction in layer reconstruction error alone does not establish a causal reasoning mechanism. Use the same rule on the second seed without retuning.

### Transfer differences between two equal-width exports

Use two additional disjoint shop panels. On 32 families measure the change in the tens-digit contrast when replacing the output of one Energy feed-forward module with that of the corresponding Conditional module applied to the same input. Select the largest six effects. On 48 other families compare them jointly with the final six, a seeded random six and the other twenty. Retain the first seed’s choices. Perform both directions of the physical weight exchange. Check that a full exchange reproduces the opposite model, that each forward exchange reproduces the activation intervention on the measured margins exactly, and that both sources return to their original fingerprints. Save the models only in local storage.

Remove all hooks before independent generation. Check parameter count, file size, model identity and the previous hiking, reasoning, archive and routing outcomes. If a large effect on the tens digit does not improve full arithmetic answers, it is a failed predictor of that behavior. A stronger causal contrast cannot compensate for losing another capability.

### Check whether the student uses the right quantities

The equal-width transfer revealed a limitation of ranking by the tens digit. Transferring six selected blocks produced a larger mean change on the internal digit contrast than transferring the entire donor. The reloaded model passed 13 of 192 hiking families. The full donor passed 77. Of 384 questions requiring two subtractions, 125 answers from the six-block transfer matched the result of performing only one. The full donor gave 15 such answers.

The [quantity selection study](reports/operands.md) changes the instruction and one number independently. Each family contains three instructions that select the first amount, the second or both. Change one amount by one or ten and ask all three questions again. Only two answers should change. Disallow repeated triples of numbers, including reordered amounts, across splits and the earlier subtraction panels. Generate answers as two digits, but let each model respond freely in evaluation. Score the individual pairs, all six questions jointly and losses against the 120B teacher.

Use the 2.45B Conditional export as the recipient. On 16 discovery families replace one feed-forward output at a time with the 3.22B parent output on that input. Score each question by the sum of both correct digit log probabilities after a fixed space. Rank blocks by the increase in the worst score in each family averaged over the families. Freeze the first seed’s choices. On 32 other families substitute selected, lowest, random and final blocks in groups of six. Require agreement with the corresponding temporary weight exchanges and verify rollback. These substitutions use the 3.22B parent only as a diagnostic.

Train a separate rank-eight change to each of the six selected output projections. Merge into the same 2.45B footprint. Every condition gets identical supervised answers, settings and example order. On 384 training prompts obtain ten digit probabilities from the 120B teacher for each position. Supply the correct tens digit when scoring the units position. Use the teacher signal, a permutation within each correct digit and position, or exact targets. Fit the same teacher signal at the final six and at the random six. Compare independent generations on 96 new families with the teacher and both starting models. The system prompt, output cap and access to information are the same. Recheck every export against earlier arithmetic, reasoning, archive and routing successes. Keep per-example data private.

### Measure interactions and prompt sensitivity

Compare Energy, the six-block transfer, its complement and Conditional on exactly the same items. Measure the change caused by adding the six blocks on each background. Their difference estimates the interaction in score units. Resample archive and arithmetic families as intact units. Examine individual two-step questions as well as family passes. The family metric combines multiple binary decisions, which can produce a statistical interaction even for additive effects on underlying scores.

The teacher missed all complete shopping families under the short answer cap. To investigate this failure, vary exclusion phrasing, price order and placement of the purchase statement independently on a balanced subset of 16 families. Every cell uses the same values and answers. The wording switch removes a mention of the excluded item, so attributing its entire effect to negation would be premature. Separately compare reasoning mode at 768 tokens against the 12-token direct results on eight families per setting, including the questions that require both purchases. These controls were chosen after inspecting the aggregate results. The next independent evaluation must use new families.

To test position bias separately, keep a requested city fixed while reversing which city is listed first. Independently swap the amounts assigned to the two names. Repeat for both requests and both versions of the original numbers on 16 stratified museum families. A model that always follows the first amount will pass only half of the single-city questions but none of the paired name checks. The two amounts are distinct, so a model cannot pass both the name and first-position check for the same order reversal. These are additional development measurements.

### Trace selection and arithmetic through attention

The [attention study](reports/binding.md) varies the named target, order, irrelevant name and calculation independently. Hold the numerical family together. Reject a same-length name contrast unless it changes exactly one token. Derive the sensitivity of each correct answer’s log probability to a scalar gain immediately before the attention output projection. Estimate both digits with the correct prefix and score generated answers independently. Select the 24 largest signed improvements for second-position subtraction after charging predicted losses in the other three roles. Compare the 25% changes with shifted heads in the same layer and with reversed signs. Freeze this selection across model seeds. Apply the changes simultaneously, remeasure on 24 new families and require exact rollback.

After the first large hiking regression, add a test of interference. Build a matrix J from the row-normalized gradients on the first 64 inventory training families. For the selected gain change d, compute d − Jᵀ(JJᵀ + 0.01 I)⁻¹Jd and restore its original length. Repeat with one fixed permutation of head indices within each layer. Fit separately for each seed. Compare half and full steps. Measure actual changes on the other 64 inventory families. These examples check the projection and are separate from the hiking evaluation. The repeated hiking and ticket tests are now development measures. Reserve new wording and values for independent confirmation.

For compression, group the four query heads that share each key and value. Rank groups within layers by the root mean square of the summed gain derivatives across discovery prompts. Test removing two of eight groups per layer, with and without reconstructing the original output by regularized regression on retained head outputs. Use random and energy-ranked refitted controls at the same size. Check the exact dimensions, parameter count, restored source and independent reload before evaluating any export. Record the bytes, runtime memory and timing separately. A good score on the mapped task does not license a cut that loses earlier reasoning or tool successes.

### Confirm whether one edit can select and combine quantities

Freeze the full-step, half-step, arithmetic projection, half projection and permuted projection recipes before evaluating ferry bookings. The first ticket and hiking comparisons informed this follow-up. The booking panel holds out the names, context and number triples. Each of 48 families has two orders, two versions of the amounts and three approval conditions. One amount changes by one or ten. Require all eight single-team outcomes, all four two-team outcomes and the conjunction separately. Report losses relative to the teacher and the source, including when the total is unchanged. Retain the same twelve-token direct protocol. Treat later edits designed after seeing these results as exploratory on this panel.

### Separate changes in precision from changes in runtime

Measure actual GGUF exports of the 2.45B source and its arithmetic projection at seed 1917. First compare BF16 GGUF with the corresponding PyTorch model. Then compare Q4_K_M and Q6_K with their own BF16 GGUF. For each precision compare the edit with the unedited source. Keep the same single-token routing limit, answer budgets, local archive and frozen problems. Check the named parameter fingerprint before conversion, the prompt template at server startup and the file checksum before accepting a result.

The queue runs each comparison under the same device lock as the other experiments. The launcher uses the local llama.cpp build described in the [reproduction instructions](README.md). Timing includes local server requests, tokenization and the effects of prompt caching. Report logged CUDA model, key and value cache, and compute buffers together. They do not cover all runtime allocations. Leave Mac performance unestimated until tested on the target hardware.

After observing a strong effect of the teacher’s answer budget, run the same matched comparison on the unedited student, the arithmetic projection, the original gain and its half step. Require a new 12-token evaluation for each attention edit before switching it to reasoning mode. Use the same subset and 768-token cap for all participants and count any unfinished responses. Report these in the [wording and budget study](reports/operands.md). Changes in instruction template and reasoning mode prevent attributing the whole difference to the token limit.

### Fit an edit to changes in the requested operation

For each of 128 number triples from the earlier store training set, evaluate all three choices of operation. Compare the correct answer against each of the other two answers at the first differing digit. If the tens digits coincide, both models receive the common first digit. Use the stored 120B log probabilities at those prefixes. Each pair of instructions gives two directed margins. In the correct-minus-alternative convention the average measures instruction following and the half difference measures preference for one number independent of the instruction.

Measure the Jacobian of each margin with respect to all 832 head gains. Fit a regularized linear change toward the positive part of the teacher minus student margin. Use squared error on the average plus one quarter of the squared error on the half difference. Penalize changes to mean correct token log probabilities on 128 inventory questions, 96 routes and 96 archive prompts from training data. Normalize each preservation row, make each resulting Gram matrix contribute four times the average diagonal of the task matrix and use ridge damping of 0.1 times that original diagonal mean. Scale each proposed change to the length of the initial 24-head edit. This leaves parameter count unchanged.

Check four controls. Use a fixed margin of six, rotate teacher scores between triples while preserving the six comparison roles, give the average and half difference equal weight, or omit preservation. Replicate on 64 triples in 32 different families and require exact restoration after each activation intervention. Recompute both the digit contrasts and the original replication scores on the physical export and after reload. Keep restricted choice results separate from free responses. Compare the source, arithmetic projection and teacher contrast edit with the 120B teacher on frozen MCP tasks. Record the first action class in new evaluations without changing the accepted syntax, tools or budget.

The original training wording left little headroom, with 125 of 128 triples already passing the restricted choice test. To test whether training on more difficult examples improves transfer, use the same number triples and instruction labels in four settings. Balance the order of the requests and whether the instruction precedes them. Keep each family together and use each numerical case once per arm. Apply the original teacher’s margin, the fixed margin and the shuffled margin under the same preservation penalties. The teacher scores pertain to the original wording only. These comparisons test whether the supervision transfers across equivalent arithmetic settings.

### Test the decision to retrieve evidence

The source answered early on all 24 public questions. Repeat the matched MCP task with five pairs of tool commands. Only the two tool words change in both the instructions and the strict parser. Preserve the source snapshot, read-only tools, argument syntax, answer format, two-call budget and supplied evidence control. Test the original words, an alternative two-token pair, a single-token word pair and a pair of letters in both orders. This varies lexical cues as well as length. The 120 trials reuse 24 questions.

For training, keep all example content offline. On 48 fictional gauges vary the direction of a comparison and present no data, only the directory record, or both records with either of two measurements. Record the raw teacher response and the relative first-token scores for the four actions at each state. The lookup commands span more than one token. A preference for the first token alone cannot count as a correct request. Test on 48 fictional stations with disjoint names, dates and language. Require exact arguments and citations. These states diagnose the parts of a decision separately. Use the live MCP comparison for independent multi-step behavior. The command vocabulary is now shared with training, and the public sample has been inspected. A new protocol will be needed to establish generalization.

Measure how the preference for each lookup over a final answer changes when the lookup is needed. Subtract the average preference in the other two states. Average over measurements and both directions of comparison within each case before combining cases. Differentiate the mean of the two contrasts with respect to each of 832 head gains. In each layer take the four heads with largest absolute mean sensitivity, then take the eight layers with the highest sum over those heads. Fix the first student's sites and directions for replication on the second. Intervene with 20% changes, reversed signs and two controls on the same layers. Confirm exact rollback on the independent device panel. Inspect both contrasts individually so that a gain on one cannot hide a loss on the other.

Make one physical gain edit and five rank-eight edits confined to the same number of output projection columns. Match training order, optimizer and number of parameters. Compare correct action supervision with and without teacher scores, teacher scores rotated within each correct action, and two other head selections with the same teacher scores. Require unchanged stored size and exact source restoration. Recompute the device contrasts after reloading. Check unassisted decisions, grounding and route losses as well as complete requests and public MCP performance. Reserve direct comparison with a teacher for tasks it can solve.

The teacher's initial action was unreliable on the gauge training set. Rerun the same 384 training cases in a single teacher session. Cross an explicit instruction to look up the measurement with labels identifying records as tool outputs. Do not change facts, names, comparison direction, gold action, budget, order or student input. Compare the repeated original with the version containing both cues as supervision on identical student inputs. Also repeat the correct-action-only fit at random and weak heads to test whether the mapped sites matter when the teacher gives bad guidance. These follow-ups were added after the first comparison. Treat scores on the existing test set as exploratory.

After the first four teacher runs, record labels improved first-token selection more than the explicit query alone. Fit both single changes as follow-ups to the repeated and combined teacher comparisons. Keep all four student runs matched, including the examples' original text and order. Compare all eight correct actions per family with paired resampling. Report teacher successes retained in independent and supplied MCP tasks separately. For the first correct-action edit run the same five command vocabularies as the teacher and source. Include the teacher’s repeat on the original command pair as a check of run-to-run variation.

### Separate the argument from the command

Use 32 training, 24 replication and 40 test groups of two fictional registry members. The two models encode each name with a single token after the command. Give either one name, a pair in both orders with the requested position reversed, or the registration records one at a time. Hold evidence fixed and compare full generation with a continuation after FACT. Each response must end correctly, including under the prefix control. Report wrong choices separately from extra fields. The latter remain invalid.

Let the name margin be the first name’s logit minus the other name’s logit after the command. For each order take half the difference of the margins for requests for the first and second member. Subtract the result under the reversed ordering and divide by two. This cancels an additive preference for a particular name or position. Compute the same signed half difference on the two single-name prompts as a copying control. Verify all four paired prompts are identical in length with precisely one token changing for the instruction.

Use the mapped correct-action student as the starting point. Differentiate the contrasts with respect to all head gains. Select four heads in each of eight layers by absolute mean sensitivity to the choice contrast. Fix the first seed’s locations for the second seed. Fit a ridge regression toward the 120B teacher’s per-group margins. Penalize changes to the copying contrast. Give the copying Gram matrix four times the average diagonal of the task matrix and damp the system with 10% of that original average diagonal. Rescale every solution to length 0.5. Controls replace the teacher targets with their average, rotate them by one group or use random or weakly sensitive heads at the same layers. Also reverse the main intervention. Check exact rollback, fold the forward interventions into output projection columns and require identical measurements on the saved and reloaded models. Score free behavior separately from conditional name preferences, audit lost development successes and repeat the independent tool test.

### Separate a correct argument from the decision to end a command

The mapped student began all 80 single-name test requests correctly and appended extra fields to 43. On the 160 two-name requests, 128 began correctly and five of those contained extra fields. These observations motivated a separate test with 48 new registry names. A wrong command or additional field still fails. The early test set is now exploratory.

Require just a name under one format and a name plus threshold under the other. Switch a single token to select the format and then swap the definitions. Add an unmodified registration request and a supplied-record decision which requires a measurement after a member number. Use one member per group from the 32 training and 24 replication pairs. For each response, provide the correct partial command up to the point where the number might follow. Contrast the end token against a space. Check that these really are the next tokens for stopping and continuing in the pinned tokenizer.

Select 32 heads based on the signed change to the two instructed conditions and the plain request. Fit the head gains by ridge regression. Target a one-unit increase in the end margin when no number belongs in the command and a one-unit decrease when one does. Encourage ending on the plain request and protect the margin for citing the measurement. Use the same damping and gain budget as the name experiment. Compare with always favoring an end token for both instructed formats and with random heads on the selected layers. Include a reversed activation control. Repeat with fixed sites on the second student. Require exact rollback and independent weight measurements. Compare complete free responses, including those needing a number, and rerun the independent MCP benchmark.

For the separate long-budget test, count choice and report citation separately while retaining exact commands as the primary score. Check both members of each pair with a reversed winner. Treat cutoffs as failures on every behavioral measure. A measurement in place of a report number is a failed citation even when the chosen option wins.

## Report applicability and deliberating teacher transfer

Use a full grid of requested period, report period, winning option and remaining call. Each switch changes one token in the local student. For each project and budget, subtract mean log odds of choosing a winner on mismatched reports from the same quantity on matching ones. Average over the winner reversal. An additive preference for a single period cancels out. Test the signed effects of 32 attention heads across eight layers at a 20% gain change. Use 12 discovery projects and 16 separate replication projects. Compare random sites from the same layers, the least sensitive sites and reversed signs. Undo the hooks between arms and verify exact recovery. Lock the sites for seed 7093.

A first set of dense edits rescales output columns on the mapped or random heads. A separate experiment distills final first-action choices from the 120B teacher. Hold the 256 training prompts fixed, use only those with a completed and recognized action in both teacher modes, keep incorrect actions and record the coverage. Direct and deliberating labels come from generation with caps of 16 and 768 tokens. Only the final action enters the training targets. Compare teacher modes, deliberating targets at random heads and independently computed answer keys. The action loss includes a penalty for changing the student's relative preferences within each action pair. Merge rank-eight updates and verify both rollback and the reloaded contrast. Test prompts never supply training targets.

The [condition results](reports/policy.md#does-this-report-apply) count every exact command and require all 16 variations for complete projects. Always report gains and losses against the same underlying student. Recheck the original tool states and continuation tests, older reasoning exercises, hiking, archive decisions, routing, and independent MCP tasks. The 24-project test uses unfamiliar time periods and two new layouts. Any edits designed in response to these outcomes need further independent evaluation.

### Transferring lookup behavior across widths

The 5% gain follow-up and the lookup transfer were selected after inspecting the first 24-project results. Treat those cases as development data. For the transfer, verify all 26 attention output matrices of the 2.45B lookup donor’s unedited parent against the 2.63B recipient. Verify the original files and check the support of the difference column by column. Add just the learned difference at 32 selected heads, with or without the 20% applicability edit. Where sites overlap, add the original difference after scaling the recipient. Repeat with a donor trained at random heads in the same layers. No new optimizer step is used.

Keep the [independent tool test](reports/policy.md#transfer-to-public-research-tools) distinct from the supplied-record control and the staged procedure. Recheck command length on the [stopping tasks](reports/binding.md#can-the-model-stop-only-when-required). Compare a separate set of [unaided reasoning tasks](reports/cognition.md#does-the-edit-preserve-unaided-thinking) under equal 24-token direct and 768-token deliberating limits. Score paired changes separately for each task family, with 24 interactive games using a fixed mapping within each game. Only the model’s own actions determine the observations it receives.

## Compressing a transferred lookup policy

Keep the transplanted attention calculation fixed. The compressed candidates use uniform feed-forward blocks at width 5,120 or 3,072 selected on the parent’s activation covariance. For each layer, keep the highest-energy channels for three quarters of the budget. Rank the rest by the individual reduction in regularized reconstruction error given the retained channels. Compare with shuffled conditional scores at width 3,072. Also hold the body fixed and exchange the lookup-trained output columns for either the unedited reader or the same update trained at random heads.

Stream the selected BF16 tensors from the original files into a new checkpoint. Check the SHA-256 fingerprint of each input, require matching embeddings, key projections and normalization parameters, and verify each written checkpoint separately. Reload and replay signed 20% head interventions using the frozen selection, random controls and reverse direction for report applicability and for catalog versus month requests. Undo every intervention and verify the original responses and weights before measuring free generations.

[Physical size and retention](reports/policy.md#how-much-of-the-transferred-behavior-survives-a-smaller-file) compare to the corresponding wide checkpoint on 384 report prompts. The lookup score uses a separate direct teacher on 48 eight-action families. For deployment, compare GGUF BF16 to Q6_K and Q4_K_M on the same GB10, including ordinary syntax and prose, the actual MCP calls and a reading control. Include the teacher’s losses under each prompt. The matched deliberation study allows 768 tokens per action with the same tools and three-action limit. Its longer cap also changes the model’s thinking mode, so the comparison measures the combined change.

## Locating damage to evidence handling at fixed file size

The wide reader with transplanted attention and its uniform 5,120-channel counterpart differ only in their feed-forward blocks. At the smaller model, evaluate each counterpart block on the current hidden state. Differentiate the log probability of the correct first action among four legal choices with respect to the fraction of each output difference added back. Give the last prompt token and preceding tokens separate gates. Use the mean signed sum across 12 discovery projects to select four of the 20 layers with identical widths. Compare against four disjoint low-magnitude layers and four random layers from the remainder. Repeat for one out of six layers that require a wider block. Freeze all choices from seed 1917 for 7093.

For replication, use 24 different projects with eight states each. Test every layer separately and all six predefined sets, including the reverse swaps. Exchange the actual modules so later layers see the changed state. Require all 26 replacements together to exactly recover the wide model, check unmixed scores after each group and verify parameter fingerprints. Interpret discovery gradients as local predictions. Individual replication effects are descriptive and cannot be used to pick a new winner on this panel.

Write three independent dense checkpoints at the same byte count by restoring the four mapped, weak or random equal-width blocks. Verify the prefix, input fingerprints, restored gate, up and down projections and output fingerprint. Assess exact commands, complete projects, tool trajectories, evidence reversals and unaided reasoning separately. No extra weights or second model are available to a candidate at inference.

## Distill the teacher after physical compression

Use the 2.45B and 1.96B exports with transplanted lookup attention as fixed starting points. Reuse the head locations from the 2.63B applicability map. The compressed models have their own signed activation checks at those sites, independent of the subsequent fitting step. The high-saturation four-action block scan does not select the teacher update.

Apply the same two-epoch, rank-eight procedure used for the wider reader. Compare teacher decisions with 768 and 16 tokens, the deliberating teacher at layer-matched random sites, and answer keys at the mapped sites. Fit only on the intersection of recognized actions from both teacher modes. Preserve the teacher’s errors and log coverage. Only the first action is transferred. Hold the starting weights fixed across arms and require the student’s parameter count and file bytes to stay unchanged. Recheck the merged activation contrast from a separately loaded file and verify rollback in the original model.

For the 384 test commands, isolate the examples solved by the deliberating teacher that it missed in direct mode. Count gains and losses on those examples relative to the original compressed model. Report the full teacher gap including lost projects, unsupported choices and unfinished commands. Measure transfer to eight combinations of wording and order with fixed measurements, real research tool interactions, and independent reasoning tests. Neither coverage of the teacher’s gains nor an improved average can offset regressions elsewhere.

## Mapping a decision across changes in report order

The first block screen was almost saturated on familiar wording. The maximum absolute slope was below one part in a hundred million, and the apparent replication improvement was concentrated in a single project. A separate 384-prompt grid produced 23 unsupported answers at 2.45B, all in the question-first subset. That subset also used different projects and wording. Use new matched examples before inferring a cause.

Generate 12 discovery, 24 replication and 24 final test projects. Each has 32 states. Independently vary which condition is required, which condition is reported, the winner, the remaining call and the position of the report. The order switch moves intact lines. The other four changes each alter one token. The final test also changes the vocabulary, phrasing and numerical option order.

Measure the log odds of answering over searching or abstaining. For each order and budget, subtract the mean on mismatches from the mean on matches. Average across winner reversals and both condition values. Keep the underlying shifts for both states so a preference for always withholding can be detected.

Keep the six wider blocks compressed. In the other 20 blocks interpolate the current and alternative feed-forward outputs on the same hidden state. Run the full network at four equally spaced midpoints. Backpropagate through both branches, measuring separate derivatives at the last prompt position and earlier positions. Estimate the contribution of each block by averaging the derivatives. Compare their sum with the observed result of switching all 20 together. Report the mean absolute error over project, order and budget combinations. Large approximation errors warrant caution even when aggregate signs agree.

Rank blocks by their minimum signed contribution across the four order and budget combinations. Keep the top four, the four remaining with smallest maximum absolute effects and four disjoint random controls. Freeze the first seed’s assignments. Compare actual forward and reverse swaps on new projects, including the initial four-action selection and all eligible sites. Check behavioral rollback and source fingerprints. Write independent equal-byte exports of each new group, verify exact replay after reload and test freely generated commands against the original student and direct 120B teacher. Keep the final order test out of training, selection and action prompts sent to any search tool.

## Can the teacher supply a name without controlling the lookup?

The direct teacher completed all 160 two-name requests when the verb was supplied and only one without it. Of the other 159 requests, 132 began with a premature decision and 27 requested the second tool. Its conditional preference favored the right name in every one of the 128 independent training comparisons. The two skills are scored separately.

Fit the teacher’s conditional name preference, its mean and a rotation across groups with the existing equal-norm procedure. Use the exact same edits twice, once on their original source and once on a verified copy of the conditional stopping edit. The latter composition applies the second gain to the stored weight columns, including any columns shared by both changes. Record the number of shared heads and the distance between the teacher and control updates. Require an unchanged byte count and parameter count, replay both independent contrast panels after reloading the composition, and verify the original stopping checkpoint after rollback.

Compare each composition with both single edits. Count complete requests and lost groups, changed name choices, switching to the next tool, premature stopping and independent reasoning performance. The earlier comparison motivated these edits, so performance on that panel is development evidence.

## Can the student infer a button it never tested?

The 120B teacher finished two valid tests in each of 24 interactive games in each mode. It won 24 games with deliberation and none directly. We did not retain the final strings, so those failures alone cannot separate a formatting problem from a reasoning failure.

In `switch_study.py`, supply the results of two tests. One button always lit the same lamp. Change the lamp lit by the second tested button and independently change the requested lamp. One digit changes in each comparison. The two possible answers are the second tested button and the untested button. Ask about the fixed lamp under both observations as a control. All six answers must be correct. Each of training, replication and final evaluation has 24 distinct button sets. The final test changes the instructions. None of the layouts from interactive play supplies training labels.

In `switch_edit.py`, sort the two candidates alphabetically. Take the logit difference between their first tokens. For the two observations and two requests use the signed average with signs +, −, −, +. This cancels preferences for either letter and additive effects of either digit alone. Rank heads by the mean absolute derivative of that interaction with respect to scaling the head. Choose four heads in each of eight layers with the largest summed sensitivities. Freeze those locations across training seeds. These are candidate sites only.

The teacher answers without hints. Code each choice as +1 for the alphabetically first letter, −1 for the other and zero for any other response. Use twice the same interaction contrast as the desired margin. This uses the generator to define the two candidates. It does not assume the teacher solved the problem. Fit gains with a ridge penalty, penalize moving the fixed lamp preference and normalize the gain change to length 0.5. Compare deliberating answers, direct answers and keys at the same locations. Repeat deliberating supervision on random and low-sensitivity heads in the same blocks.

Measure temporary changes on replication examples, restore the original model, then independently scale the output columns in the dense weights. Check export size, exact parameter rollback and exact reproduction of the new margins after reloading. The free answer test requires one button without providing the candidates. Recheck full interactive play, other reasoning and tool behavior separately. The controlled task alone cannot demonstrate transfer to play. See [the measurements](reports/cognition.md#can-the-student-infer-the-untested-button).

## How much survives export?

The [standalone reasoning comparison](reports/cognition.md#does-reasoning-survive-standalone-deployment) runs the same 224 problems and 24 games through llama.cpp. Recreate the evaluation inputs with `./torch-run portable_reasoning.py inputs`. This enumerates the 408 distinct prompts for each mode, including each possible observation history. It verifies an ordered digest of the prompts and native token IDs. This evaluation cache remains local and supplies no answers.

The serial campaign measures BF16 and Q4_K_M for the compressed transfer, its teacher-trained and mapped edits, and the narrower transfer. Every run checks file size and identity, verifies response indices, enforces the cap, and rejects context truncation. Deliberation ends at the last closing control token. Only the final answer is scored and stored. Track per-skill teacher losses and changes across runtimes, including failures introduced by quantization. Runtime buffers, resident memory and batch timings are reported separately.

The supplemental three-thread CPU control uses the unmodified conditional 2.45B export. With CUDA hidden, run `python3 memory_watch.py portable_reasoning.py narrow_1917_5120_conditional Q4_K_M direct --cpu` after building the evaluation inputs and export. Sharing the GB10 with the teacher makes its timing unsuitable for speed claims. This control provides a behavioral baseline. The paired BF16 and Q4_K_M measurements of each intervention use the GPU.

## Can an edit make the model act on the right measurement?

On the original applicability test, the direct teacher switched its choice correctly with the citation on 60 of 64 training pairs and three of 96 evaluation pairs. The latter included 82 pairs with A chosen twice. The compressed student repeated B more often. This prompted two checks. The first remains a development diagnosis. Neither changes the examples used to fit the teacher-guided updates.

* Reuse the same 24 evaluation projects. For each, fix one requested period and call budget. Cross three phrasings, two positions of the question and two orders of A and B. Keep the report, project, winner, available calls and conditions the same across the twelve presentations. For each presentation change only A’s reading with both matching and mismatching reports. Check the 96 unchanged prompts against earlier direct outputs and report each presentation separately. The new contrasts identify presentation effects within these projects. They do not isolate residual differences across project populations.
* Freeze the 20-block path analysis and its selections before inspecting winner scores. In each independent replication forward pass, also record the A versus B logit difference on matching reports. Score A over B when A wins and B over A when B wins. Averaging these two numbers removes a constant preference for a letter. Half their difference measures that preference. Check both margins after forward and reverse weight interventions, exact rollback and independent model reload. The [ordering study](reports/policy.md#which-presentation-changes-affect-the-winner) and free command tests can then distinguish changing a preference from using the evidence.

## Does the action loss preserve valid commands?

With the first 2.45B teacher update, unsupported A or B choices fell from 23 to zero on the 384 report decisions. The edit also introduced 32 finished responses without a recognized first action, including 29 of the 96 cases requiring abstention. The training objective compared only the four allowed first tokens. It could assign the right command more probability than the other three while assigning an unrelated token even more. This observation motivates a test of the loss.

For each of the four 2.45B training runs, retain the original source, 254 shared prompts, first-action targets, 32 head locations, adapter rank, seed, minibatches and preservation penalty. Add the negative log of the probability mass of all four actions under the entire vocabulary. With the original four-way cross-entropy this gives the full categorical cross-entropy at the first token. Verify that an unrelated token with the highest logit now receives a gradient and that excluded rows still receive none. Merge into standalone weights and reproduce the replication panel after an independent reload. This is an experiment with the training loss. Generation stays unrestricted.

Report invalid responses, unsupported decisions, abstentions, measurement reversals, exact commands and complete projects. Compare each new result with its own four-choice control and compare different supervision sources at the same normalization. Recheck grounding, routing, other reasoning and independent tool use separately. This follow-up reuses the panel that revealed the invalid responses. Any improvement needs confirmation on new tasks.

## Can we teach an intermediate state to carry a lookup?

Use the frozen 2.45B lookup transplant. Generate 12 discovery, 16 replication and 48 training families. Each family crosses two input alphabets, two boxes reached and two final maps. The input alphabets and the two sets of output letters are disjoint. Changing a start within an alphabet changes its box, leaving the rest of the prompt identical. Each box can be reached from either alphabet. Only the first map and start are visible at the four tokens ending the box question.

For each recipient, copy those four residual states from a prompt using the other input alphabet and the other final map. Repeat with one donor reaching the same box and one reaching the other box. Compute the original gate logit minus the alternative gate logit. Subtract the changed-box margin from the same-box margin. This difference tests sensitivity to the first question under a fixed second map. A positive result by itself does not establish a representation of the abstract box. Check actual changes of preference, a four-token intervention before all problem-specific inputs and exact recovery without hooks.

Scan the inputs to layers 4, 7, 10, 13, 16, 19 and 22. Freeze the largest signed effect and the remaining effect closest to zero before replication. Repeat these locations across seeds. Estimate uncertainty by resampling all eight variants of each family together. The protocol uses separate generator seeds for discovery, replication, training and free testing. Interventions use original prompts, never the teacher’s hidden states.

Train rank-eight updates to query and value projections in six layers surrounding the selected boundary. Each minibatch contains one intact family and one family with exchanged states. In the latter, four exchanges preserve the box and four change it. Assign the label for the donor prefix combined with the recipient final table. This is a permutation of the same eight labels. Compute full vocabulary loss on the answer letter and stop token. Keep the same 72 updates, initialization, order, target counts and six trainable layers across conditions.

* Compare ordinary training to exchange with independent answer keys on all 384 training prompts. This is a control for what can be taught with perfect labels.
* Compare ordinary training to exchange with the deliberating 120B teacher’s answers. Additional controls use only same-box donors, exchanges at the weak site and answers from the direct teacher. The teacher fits include errors and use the same prompts for which both modes produced single letters.
* Remove all activation interventions, merge into the existing tensors, verify unchanged parameter count and byte size, restore the source fingerprint and replay the scan on a separately loaded copy. Test direct answers in new wording and on new three-step problems without intervention. Check earlier logic, maths, puzzles, games and matched research tools separately.

The two-step test reached its ceiling before training. Add a separate depth test with six maps and queries at two, four and six steps on the same families. Freeze it before evaluating these new questions. Report every depth separately. The original study remains unchanged.

## Which layers carry the requested step count?

Each problem contains six random three-letter permutations. The seven stages have disjoint alphabets. Change only the starting letter or only the step count. The development panel asks for steps two, four and six. Record early and late responses on the right route, the wrong route at the right stage and failures of both. Also count decisions requiring all three starts to be correct.

On 12 new discovery sets, swap the change accumulated at the last token across six consecutive layers. Subtract the input to that window from its output for a donor query. Add the result to the recipient’s input at that position. Leave earlier positions alone. Contrast the original answer with the donor answer in logits before and after. Repeat for both alternative depths and both alternative starts. Check the same swap at the first position and require exact recovery without hooks.

Compare windows starting at layers 4, 10 and 16. Select by the largest mean shift toward the other depth’s answer. Test the frozen choice on 16 independent sets. Test a full or quarter-strength second pass through each window and a 25% increase in each original residual update. Verify separate cache entries for repeated visits. Check the source weights and predictions after restoring the ordinary execution plan. The generation comparison uses the same 24 development sets that exposed early stops. This changes computation at inference while leaving parameter count fixed.

Reserve new sets for the 120B teacher and its students. The training panel has 32 sets with three starts at each of steps two, four and six. The held-out comparison has 24 sets with new wording, including an untrained request for step five. Validate all chains with an independent solver and exclude these sets from the window selection.

### Distill the requested stopping point

Use the frozen window selected by the activation exchange. Train on final letters from the 120B teacher in direct mode or with deliberation and compare with the generator’s answer keys. Include the same cases with one capital letter from both teacher settings, preserving all letter mistakes. Preserve the count and indexed prompt identities in the local records. Use the same initial student, rank-eight query and value updates, three epochs and minibatch order. Compare the near-zero window to the selected one. An additional fit revisits the selected layers during training, sharing the same trainable tensors across both visits.

Evaluate the reloaded weights in one pass and with the extra quarter-strength visit. Require the same saved replication logits after reload and the original logits and fingerprint after rollback. Compare two, four, five and six steps separately. Score the held-out panel on exact final letters, complete sets of three starting positions and lost teacher successes. A good short-path result cannot offset a failed longer path. The repeated layout costs six additional layer visits, without changing the number of stored parameters. Further reasoning and tool checks on the saved weights use a single pass, so any benefit requiring recurrence needs its own broader checks before deployment.

## Can the student use a reserved answer field?

The initial 2.45B lookup transplant finished 102 of the 224 unaided questions in deliberating mode without an extractable final answer. An additional 65 generations reached the cap. Reuse this panel to diagnose timing and format. Keep the original evaluation unchanged.

Compare the native deliberating prompt with zero or 192 model-generated tokens before the final answer. End this pass at a closing delimiter, an end token or the cap. Present the same closing delimiter and answer prefix in both conditions. Allow at most 24 generated tokens for the final answer. Score the paired decisions against the original direct and deliberating runs and the teacher’s deliberating successes. Reprocessing the prefix costs time. A shorter generation budget by itself cannot establish a speed improvement.

Keep only the first stop category, the final outcome category and generated token counts per question in local records. Discard intermediate text and token IDs. This is a development comparison of response protocols, separate from weight edits and interactive games.

## Can a shorter teacher answer guide a longer route internally?

For each table set, the three starts at a given step must produce three distinct letters. In the development test, full repetition at layers 10–15 had 51 replies at step six, with 16 correct. Randomly reassigning starts within each set gives 17 correct in expectation. This distinguishes reaching the requested stage from identifying the right route. Repeat this comparison on all new depth evaluations. Use the mean over all six possible assignments and bootstrap the excess accuracy over table sets.

We test whether the student can carry the identity of a route through the six layers selected by the causal step-count intervention. Use the same teacher answers and final loss as the one-pass deliberating fit. For each longer training query, retrieve the teacher’s own deliberating answer at an earlier requested stop on the same tables. Keep the teacher’s errors. Use an earlier answer only if all three starts at both stops have valid single-letter targets from both modes. Retain the original final loss on every shared prompt.

* On requests for four or six steps, read the step-two answer after the second layer of the selected window. On six-step requests also read the step-four answer after its fourth layer. Use the last prompt position, before the answer token.
* Use the frozen final normalization and 26 rows of the output projection. Add the sum of the intermediate letter losses multiplied by 0.25 and divided by the number of training prompts in the batch. Preserve initialization, order, trainable projections and the number of updates. Only the query and value updates are merged. Remove the extra readouts before generation.
* Compare against the final loss alone, assigning earlier letters from a rotated start within each triple, and asking for the final letter at both earlier layers. Rotating starts preserves the earlier label counts. Also compare with the unmodified student. Report gained and lost complete triples by depth, including the unseen fifth step. Additional tool and reasoning evaluations use each independent export.

On 16 separate table sets, present only the six-step prompt to the reloaded student. At each of the two layers, measure whether the correct earlier letter ranks first. In a separate forward pass, change the component of the last prompt state along the difference between the output rows for two earlier letters, scaled by the final normalization weights. Replace that component with its value for the alternate start. This intervention uses the unnormalized residual stream. The control applies the same signed displacement along a random orthogonal unit vector before rounding. Measure the change in preference between the two final answers across both alternative starts, keeping the six comparisons per set together for resampling. Require exact clean-logit recovery and unchanged weights. This checks a specific direction chosen with the aid of known answers. Free tests provide no answers, swaps or external probes.

A readable letter can be unused by subsequent layers. A causal shift can also hurt performance. Require independent gains on whole sets and preservation of shorter routes, reasoning and tool use before treating the edit as a candidate. These intermediate letters come from separate teacher queries. This experiment cannot establish that the student copied the teacher’s own internal algorithm.

## Is the last displayed table mistaken for the requested one?

The repeated six-layer comparison used different table sets and question wording from the next test. To separate those factors, run the four-step and six-step questions on the same 24 sets used in the new wording test. Vary the two wordings and the presence of a seventh table independently. Each seventh table maps the last three letters to three unused letters, so an answer from it is unambiguous. Generate the conditions with a fixed seed and retain all three starts. Keep the original tasks unchanged.

Use the standalone Q4_K_M export of the 2.45B starting student on the GB10 CPU. This reuses development sets and asks about sensitivity within one deployment. Compare the original six tables in the new wording with the native BF16 GPU result on the same prompts as a separate deployment check. The follow-up repeats all 576 prompts in the same order with the BF16 file in the same CPU runtime. Report lost and gained answers, complete sets of starts, letters from the appended table and intervals resampled by table set. Compare memory, file size and latency separately. The timing includes local requests with prompt caching while the GPU is busy.

Run from the project directory after exporting the portable lookup model for seed 1917. The client validates the template and the parent export identity, checks the file before and after the test and binds the server to localhost. It saves progress locally every six replies.

```bash
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -u route_wording.py
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -u route_wording.py --format BF16
```

## Can a few generated symbols preserve the route?

First test the unmodified 1.55 GB file. Use the same new wording on 24 table sets with three starts each, at steps four and six, with and without the irrelevant seventh table. Change only the final request to ask for all the letters reached in order, excluding the starting letter. Keep the direct 24-token limit. The primary measure requires the exact number and order of space-separated letters. Report complete routes for all three starts and score final letters with the correct list length separately. After observing comma-separated lists, add an exploratory error breakdown allowing commas and extra spaces. Keep the original strict score.

```bash
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -u route_letters.py
```

Next test whether a trained model can make use of two additional output tokens while returning only a single final answer. Start with the same 2.45B transplant and update the same query and value projections selected by the step-count intervention. Use the matched 120B training panels only. For two-step problems the target contains no earlier answers. At four steps, use the teacher’s two-step answer as a single intermediate letter. At six, use the two-step and four-step answers in order. Keep mistakes and use the same complete-triple eligibility rule as the earlier internal readout. Compare with rotating starts within a table and replacing each intermediate letter with X. The three fits share prompt identities, final answers, number of tokens per prompt, training order, initialization and optimizer settings.

Use the native opening delimiter as the final prompt token, without an extra reasoning guide. Teach the model to emit the intermediate letters, closing delimiter, response prefix, final answer and end token. The control symbols and actual letters each take one token. Merge the updates into the dense weights. Check rollback on the source and replay on the reloaded student. There is no extra module or teacher in the deployment.

Run the reloaded models on 288 new-wording questions across four requested depths. Also ask 144 of the questions with an extra table. Require the student to generate the whole continuation within 24 tokens, with no forced closing time, no supplied intermediates and no decoding constraints. Step five requires generalizing to a new depth. The final answer must have exactly one letter and the native response format. Count early-answer correctness and final correctness separately. Keep only scores and lengths in the local records of these generations. The test with the seventh table has no matched teacher reference. Compare the teacher’s complete-set successes on the original six tables. The standard direct execution of the same student forces the closing delimiter and prefix before asking for the answer. The remaining logic, game and tool checks use the ordinary response modes, so an improvement in the short generation protocol still needs broader verification.

The existing transfer sets informed this follow-up. A first positive result needs replication on unrelated examples before it can support a preservation claim.

As a separate diagnostic, use the 16 table sets reserved for the projection probe. On the six-step prompt, insert the correct step-two and step-four letters and the same response prefix. For each alternative start on those tables, replace only the earlier or only the later letter. Measure the shift from the original final letter toward the alternative in the next-token logits. Count sign reversals and bootstrap the paired difference in shifts across whole sets. Recompute the original logits and check the model fingerprint. A response to a supplied letter does not show that the model can generate it or that changing it improves free decisions.

## Do the edits still work in a small standalone file?

Use the original 2.45B lookup transplant from seed 1917 and the three verified feed-forward swaps. Keep attention fixed. The integrated report-matching score selected layers 3, 12, 14 and 16. The weak group uses 8, 15, 17 and 19. The fixed random draw uses 2, 6, 9 and 11. Each of these four native exports must already exist. Run the portable comparison on the host.

```bash
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -u portable_edits.py
python3 inquiry_report.py
python3 publish.py
```

Convert each model to BF16 GGUF and then Q4_K_M with the same local tools. Check that the deployment files have distinct fingerprints and matching byte and parameter counts. Verify the file before and after its run. Start a fresh CPU server for each model, with four threads, one slot and unconstrained decoding. Save progress after each complete project. Rerun the same command to resume. Keep the files, logs and generations private.

Replay the same 24 development projects with 16 states each. Use a 16-token direct budget and score the whole action, including its argument or citation. Pair each deployment with the starting Q4 file, its native model and the two 120B references. Count lost and gained exact decisions and winner reversals. Also check for unsupported claims, with explicit controls for irrelevant changes to measurements. Resample projects as units. These comparisons test whether the shifts in first-action preference predict free decisions. They reuse a diagnostic panel and cannot establish preservation on new tasks. The cross-format comparison also changes runtime and processor.

## Does restoring one projection pair rescue the unseen stopping point?

The first 2.45B fit on the teacher’s deliberated answers improved on four and six steps, but usually answered step five with a letter from step six. This follow-up is exploratory. Freeze the procedure before collecting any of the three new panels. Use seed 1917, the starting transplant and the reloaded fit, each with one pass. Change only the requested depth or the start within each set of tables. All three panels use the amended wording from the earlier test. No earlier tables are reused.

1. On 12 fresh sets, replace the learned query and value outputs at one of layers 16 through 21 with the original projections evaluated on the current inputs. Measure the correct first-token logit minus the largest rival in the entire vocabulary. Average the change over three starts per set at each depth.
2. Rank the six layers by the mean change at step five plus the negative part of each mean change at steps two, four and six. A decline at any practiced depth is a penalty. Freeze the best layer, the remaining layer with score closest to zero, and a random remaining layer drawn with seed 7390664. A winner can still be harmful.
3. Repeat those three interventions on 16 fresh sets. Require that actually exchanging both weight matrices reproduces the intervened logits exactly. Remove the change after each use. Verify that unaltered outputs return and that the original checkpoint fingerprints survive.
4. On 32 more sets generate unconstrained answers with each weight exchange in memory. Include the starting and fitted students. Score step five and the other steps separately. Require all three starts for a complete set. Report paired changes and bootstrap intervals across sets, including the controls. These new diagnostic sets have no teacher reference. An improvement here needs a separate saved export, teacher comparison and preservation checks.

Run `./torch-run route_rollback.py` after both source exports and their reload checks. Only aggregate counts and changes are published.

## Can we change the requested stop and keep the teacher answer?

The six-step training panel asks only for even stops. The teacher answered all 288 questions correctly with deliberation. Test whether a fit on those labels can use the same number of examples more effectively. Keep two original copies. Replace the third copy using one of two transformations, then apply the original global shuffle. The source, initialization, six selected layers, rank, learning rate, batches and update count stay fixed. Both fits spend 72 updates on 864 examples. Each has 138 input tokens and two target tokens, including the end token.

Both transformations permute letter names on the initial and odd-numbered stages and shuffle the entries of each table. This leaves every even-step answer unchanged. The control keeps the requested step count. In the other arm, advance the start along the first table, drop that table, renumber the other five, append a fresh sixth mapping to the vacated letters and request one fewer step. This changes requests for steps two, four and six to requests for one, three and five. Keep the teacher label verbatim. Do not supply any transformed prompt or helper computation during inference.

Use seed 2731314 plus the table index for the transformations. Check the complete input panel and the identity of each answer before fitting. A separate solver checks the mathematical equivalence of both transformations. Use the same native export and rollback checks as the other fits. Compare freely generated answers on the original evaluation panel in both one-pass and repeated layouts against the teacher, the two controls and the starting student. Step five is now practiced in one arm. The previous results motivated this comparison. It can measure recovery on development cases but cannot establish generalization to an unseen stop. Test preservation on independent examples with changes to irrelevant context as a separate check.

## Will changing the last table change only the right answers?

Freeze 24 new six-table sets with seed 6018163. For each of three starts ask for step five and step six with the training wording and the alternate wording. Pair every prompt with a version rotating the last table’s outputs by one or two places, using seed 714301. This changes three letters without changing the available letters, lengths or earlier tables. Each fifth answer must stay fixed and each sixth answer must change. Verify all 576 targets independently by following the displayed rules.

The main test for each wording is the number of starts out of 72 with all four correct answers. Also report both fifth answers, both sixth answers and the number of whole table sets with all three starts correct. Compare the starting student and the three fits using the same teacher labels, including both relabeling conditions. Separate valid stability from merely repeating the same answer. Give each model identical prompts and free decoding. Use direct generation for the students and both direct and deliberating modes for the 120B teacher. Compare gains and losses with the teacher when those offline runs finish. Replicate on the actual Q4_K_M files using 24 slots on the local GPU. Replay the 288 original questions in that same deployment and compare them to the corresponding native one-pass answers. Distinguish file bytes, parameter counts, inference buffers and elapsed time. The CPU and GPU results do not estimate Mac latency.

Use `./torch-run route_suffix.py shift native` for the mixed-depth fit after its export passes reload checks. The dispatcher serializes the other students, teacher and portable tests and keeps the model files and responses private.

### Follow-up on layers 4–9

The first study trained only layers 16–21 for the two relabeling conditions. A previously queued control used layers 4–9 because their absolute step-count effect was smallest among the other windows. It performed better on the original route evaluation. We added it to the last-table test after choosing it from that earlier result. The original confirmation tables were fresh for the control. Follow-up comparisons on these same tables are exploratory.

Keep the new location fixed. Repeat the direct-answer training and both relabeling conditions at that location, holding teacher prompts, answer identities, training schedule and update size constant across windows. Compare matched one-pass generation and the same quarter-strength repeat. Keep the original fit on deliberating answers separate from the additional fits. The direct-answer comparison tests whether the early-layer result depends on the quality of the teacher labels.

Test the unchanged student and the early fit in the same Q4_K_M CPU runtime with one slot and four CPU threads. Use the existing read-only MCP evidence snapshots and exactly the same instructions, histories, budgets and first-action scoring. Keep independent lookup, reading and externally staged calls separate. The staged protocol helps diagnose command formatting. It does not demonstrate independent search. Reuse the unrelated paired reasoning and game tests in the native model and again in the standalone GPU runtime.

## Can the early route edit spare existing tool behavior?

Use the fixed layers 4–9 fit and its starting checkpoint. Before the intervention, returning just the six query and value projection pairs to the original must recover the exact starting fingerprint. Record the original model’s input to each query projection at the last prompt position on 256 training states for report applicability. The query and value projections share the same input. Do not use the output labels to construct the subspace. In each layer take the 32 leading uncentered right singular vectors. Fit each layer independently.

For each projection subtract from the learned weight change its component acting on these 32 input directions. Add what remains to the original weights and round to BF16. Compare with removing 32 random orthonormal directions (seed 184371 plus the layer) and scaling down the entire change in each matrix to match the retained norm before rounding. Keep all three edits fixed. There is no runtime gate, domain detector or adapter.

Measure the remaining change to projected features on the original fixed inputs and 256 separate replication states. Also report the remaining weight change, using norms after rounding. The ratios measure local responses at fixed inputs. In a live forward pass, earlier edits can change the inputs to later layers. A local reduction cannot guarantee preservation.

Run each temporary set of weights on the 288 development routes, 384 evidence decisions and the original public MCP panel with independent, supplied and staged protocols. Check the evidence snapshot, the temporary fingerprint before and after generation, the original logits on a replication batch and both source fingerprints after rollback. The same development tasks motivated this follow-up. Require independent confirmation and a saved export before considering deployment.

## How far can we shrink the route file?

Freeze two sources, the 2.45B starting student and its layers 4–9 edit trained on the deliberating teacher's final letters. Quantize each directly from its verified BF16 GGUF to Q3_K_M and Q2_K. Compare to the same parent's Q4_K_M. Verify parent identity, parameter count, file checksums, actual byte reductions and equal file sizes within each format. No retraining or higher-precision helper is allowed at inference.

Use the 24-slot GB10 deployment to replay all 288 development routes and 576 last-table counterfactuals in both wordings combined. Report the measured model, KV and compute buffers separately from file size and batched generation time. Run the 112 unaided question pairs and 24 interactive games in the same direct format used for Q4. Compare each smaller file with its Q4 version and the teacher on identical questions. Count successes lost and gained separately. Keep the deliberating teacher visible as the target.

For the three MCP conditions reuse the CPU control with one slot, four threads, identical records and budgets. Verify a complete Q4 control first. Keep Q3 and Q2 files, server logs and responses in separate local directories. An increase on one task cannot compensate for losses on another. All these tests reuse development cases. A smaller file retaining this student's scores still has to close the gap to the teacher.

Start the CPU conversions and research tests with `CUDA_VISIBLE_DEVICES="" nice -n 10 .local/research-tools/bin/python -u route_tools.py --smaller`. Each GPU evaluation waits for the matching standalone files. The existing dispatcher serializes GPU use.

## Which projections interfere with complete tool commands?

The early even-stop fit with relabeled tables solved 273 of 288 routes and failed every independent research decision. Test the behavior of its 12 edited attention projections one at a time. Keep the original 2.45B source and the fitted model frozen. At all positions in one projection, replace its output with the original matrix applied to the same current hidden state. This holds the input fixed at the intervention site. It leaves all downstream computation free to change.

Use the first 12 fictional gauge families for discovery and the first 16 device families for replication. Within each family change how much evidence is present and reverse the inequality. Score the log probability of the full required response, including arguments and the end token. Separate the first lookup, second lookup and final reading. Use the matching 12 and 16 sets of route prompts from the earlier rollback study for the route guard. Count the complete letter and end token on all four stops and all three starts. Neither the public MCP cases nor their answers enter this selection.

Rank the six query changes and six value changes separately. For each projection average the change in log probability of the two lookup commands. Subtract any decrease in reading log probability and any decrease in route log probability, in nats per response. This is a selection rule for a diagnostic test. Gains on one task cannot excuse losses for deployment. Restore one query and one value matrix at the highest score. Compare to the lowest scores and a random interior choice for each type with seed 391786. Break ties by increasing layer. Keep the choices fixed on replication. Compare the joint effect with the sum of the two effects measured separately.

Verify that restoring all 12 matrices recovers the original fingerprint. For each pair of matrices compare joint output replacement with the actual weight edit on the replication families, check rollback logits and both original fingerprints, and save a separate same-size student. Reload each export, verify the intervention and score unconstrained command generation on a third domain of 48 weather stations. Require the correct argument as well as the operation. Replay the original routes, the two last-table phrasings, public MCP calls and separate reasoning tasks. These are exploratory checks. The station records are fictional and the public cases use the same frozen evidence as the teacher.

After selection we added a storage audit to distinguish equal matrix sizes from equal edit magnitudes. Run `python3 route_restore_audit.py` in the local PyTorch environment after the replication marker exists. It reads the five saved BF16 tensor files on CPU. For each restored student, check every stored bit against the starting checkpoint at the two selected projections and against the fitted checkpoint everywhere else. Check that the two parents have identical weights outside the 12 edited sites. Report the number of changed entries and the norm of the change. Neither measure enters selection.

## Does a final-answer example interfere with an earlier lookup?

The relabeled route fit handled all 48 fictional lookup families but did not make a valid first request in the separate public research task. The first projection restoration also failed the public check. Hold each of the 24 public questions fixed, including its name, threshold and comparison. Replay the original system prompt and a compact explanation modeled on the fictional task. Cross both versions with presence or absence of the original final-answer example. For each condition ask once with no record and once with the correct archived card in the history. The first state calls for the exact catalog request and the second requires the exact month request.

Freeze all 192 prompts before comparing the original student, the relabeled fit, the highest-scoring restoration and the direct teacher. Use direct decoding and 24 tokens. Count a bare command separately from extra fields, wrong operands, cutoffs and other responses. Count both requests correct on a single question and all four requests correct for both comparisons about the same exhibit. Check effects of the added example within each instruction and of instruction wording with the example held fixed. These are conditional one-action checks. They neither execute the requested calls nor score independent research. Keep the archived names and all generated text out of the report. Do not use the public examples to fit weights.

## Can clearer instructions restore autonomous evidence use?

The conditional probe exposed a large wording effect before any action was executed. Freeze both instructions with and without the example for a complete interactive replay. Give each model exactly the same catalog and USGS evidence through the existing MCP host. No hints, repairs or injected commands. Each generated call must pass the original parser. Keep the same two calls, direct format, 24-token responses and strict citation check. Also replay with both records supplied. Verify checksums against the original snapshot and require matched question identifiers. Reuse the archive without sending any benchmark prompts outside the local machine.

Repeat the starting student, relabeled fit, highest-ranked restoration and direct teacher on all four conditions. Report both records retrieved, exact decisions, both inequalities correct, and individual gains and losses against each model's original interactive replay and the teacher under identical instructions. This test was motivated by the conditional result on these questions. Any gain needs independent replication before use as preservation evidence.

The native result motivated a follow-up using the two corresponding standalone Q4_K_M files, each 1,552,260,000 bytes. Keep all four conditions and both modes. Use the same 24-slot llama.cpp GPU configuration as the route replay. Check the model fingerprint before and after serving and verify the direct template. Compare each file to its native run and the direct teacher separately. The smaller files and native models use different runtimes.

The relabeled Q4 export lost 15 native decisions under the compact instructions with the example. Separate the effect of switching runtimes from the effect of lowering precision by serving the BF16 parent in the same llama.cpp GPU configuration, for both the starting student and relabeled fit. Require the exact BF16 fingerprint recorded by the Q4 converter. Repeat the four instruction conditions with frozen sources. Decompose gains and losses from native to BF16 GGUF, and from BF16 GGUF to Q4_K_M. This distinguishes the two deployment steps, but a runtime change can still involve multiple kernels and different numerical behavior.
