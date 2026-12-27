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
