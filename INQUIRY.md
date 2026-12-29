# Can the student conserve reasoning and tool use?

Protecting calculation pathways throughout training raised unaided reasoning from 26 to 28 of 48 pairs and successful offline searches from 29 to 105 of 192. Shuffling the protected coordinates cut reasoning to five pairs. The student still missed 14 of the teacher’s 40 unaided pairs. This preliminary result uses the full 3.22B student plus a small adapter.

[What changed in unaided reasoning?](INQUIRY.md#what-changed-in-unaided-reasoning) · [Per-skill counts and losses](reports/cognition.md#did-native-protection-survive-independent-generation) · [Why we are testing the card display](ACTIVATIONS.md#can-a-protected-update-learn-when-to-ask-for-the-missing-card)

The [next physical reduction](ACTIVATIONS.md#can-protection-survive-a-real-reduction-to-269b) keeps 6,144 feed-forward channels per layer in a 1,572,387,744-byte base. With both repairs, the planned deployment has 2,708,241,408 stored parameters and about 1.60 GB including the adapter. These are design figures. The deployed size and behavior still need verification.

The intact 3.22B student improved from 29 to 147 successful searches out of 192 after training on 120B teacher lessons. On a different evidence year, searches solved under both wordings rose from 24 to 89 out of 120. These gains use short offline actions. The update still lost some of the original student’s decisions.

[Which tool decisions changed?](INQUIRY.md#did-the-intact-student-learn-to-use-the-tools) · [Full transfer tables](reports/cognition.md#did-native-protection-survive-independent-generation) · [Why the teacher budget matters](INQUIRY.md#what-happens-with-more-time-to-reason)

Projecting a teacher update away from the intact student’s calculation pathways reduced changes to its next-token predictions from 141 to ten at matched weight strength. The check covered four reserved examples with the earlier steps supplied. Sorting also separated the two groups of tasks at all sixteen measured layers. These findings concern internal activity. Independent decisions remain the test of intelligence conservation.

[Equal-strength test](INQUIRY.md#did-protecting-native-calculations-reduce-interference) · [What did sorting isolate?](INQUIRY.md#did-sorting-separate-any-part-of-the-teacher-update) · [Measured activations and edits](reports/cognition.md#can-we-add-teacher-skills-without-changing-native-calculations)

All six ways of training the four-block reduction failed every arithmetic question. Training on the intact student's own successful calculations did help elsewhere on this panel. The resulting file retained 13 of the teacher's 48 reasoning pairs and won five of twelve games. Its size-matched control retained ten pairs and won two games.

[Reasoning and games](INQUIRY.md#which-teacher-skills-survived-self-distillation) · [How much did each file cost?](reports/cognition.md#what-can-the-smaller-files-recover-from-teacher-demonstrations) · [Longer tool test](ACTIVATIONS.md#do-the-transfer-gains-survive-a-stronger-teacher-comparison)

Training the smaller student on its own correct arithmetic work raised searches from 66 to 77. It lost six readings and one of the teacher’s successful searches. Together the six training variants solved 92 different searches. They recovered none of the 120B teacher’s successes missed by the earlier distributed repair on that panel.

[What changed across all six variants?](INQUIRY.md#did-training-on-calculations-help-the-student-research) · [Which decisions changed?](reports/cognition.md#did-the-training-changes-recover-the-same-teacher-decisions) · [Sorting the transferred weights](ACTIVATIONS.md#can-we-separate-the-transferred-update-by-its-activations)

Cutting eight blocks saved a quarter of the file. All three repairs lost every one of the 48 reasoning pairs solved by the 120B teacher. The most successful repair recovered 40 searches, but only nine coincided with the teacher’s 47 successes.

[Eight-block results](INQUIRY.md#what-survived-the-eight-block-repairs) · [Full comparisons](reports/cognition.md#what-can-the-smaller-files-recover-from-teacher-demonstrations) · [Protecting the intact student](ACTIVATIONS.md#can-we-protect-native-calculations-while-learning-from-the-120b-teacher)

The compressed student can use a running balance when earlier steps are supplied. With 48 new problems, the distributed repair got 46 fourth balances right with the correct steps and two with a list. It solved one whole problem unaided in 128 tokens.

[Fresh calculations](INQUIRY.md#did-the-arithmetic-pattern-repeat-on-new-problems) · [Where did the calculation break?](INQUIRY.md#could-the-smaller-files-still-do-the-last-subtraction) · [Which activations helped?](INQUIRY.md#which-internal-states-helped-the-next-digit) · [Did better first moves help?](INQUIRY.md#did-learning-when-to-search-improve-whole-decisions)

After removing four blocks, an adapter spread across sixteen sites recovered 70 of 192 searches. It shared only two of those successes with the intact student. It solved eleven of 56 reasoning pairs and missed every arithmetic question. The 120B teacher solved 48 pairs.

[Where did the search gains come from?](INQUIRY.md#did-the-student-recover-the-same-decisions) · [Which sites best preserved reasoning?](INQUIRY.md#what-did-the-adapters-do-to-unaided-thinking) · [Deployment results](reports/cognition.md#what-can-the-smaller-files-recover-from-teacher-demonstrations)

On 72 games the student missing blocks 18 and 24 won 21. Another 39 answers had the right letters separated by spaces. Ten turns ran out of tokens. At the same file size, removing 15 and 24 instead produced eight wrong orders and just two wins.

[Which part of play failed?](INQUIRY.md#what-did-the-72-games-reveal) · [Which surviving blocks helped after four cuts?](INQUIRY.md#where-can-a-surviving-block-still-help)

The student that removed blocks 18 and 24 gave the right switch order in all twelve games. Spaces cost it ten official wins. The arithmetic loss was real. It gave a valid integer every time, but correct answers fell from 16 to three.

[What did the smaller files lose?](INQUIRY.md#did-the-smaller-files-lose-the-game-or-miss-the-format) · [What happened at larger cuts?](INQUIRY.md#how-well-did-the-map-predict-larger-cuts)

Changing the examples preserved 48 of 53 reversals in which block was safer to cut. Changing the student preserved only 21. Measuring the narrower student directly recovered a repeatable ranking. These scores predict activation effects. The full decision tests still show substantial losses.

[Can we reuse the map on another student?](INQUIRY.md#can-we-reuse-the-map-on-another-student) · [How did we lock the comparisons?](reports/cognition.md#which-block-interactions-repeated-on-the-same-two-partners)

Testing all 88 ways to remove two blocks at the same cost found a file that completed 20 searches under both wordings on a second evidence year. The previous repair got 10 and the intact student got 24. The new file lost five of the repair’s successful readings.

[Which cuts protected more searches?](INQUIRY.md#which-cuts-protected-more-searches) · [Can the student finish the request?](INQUIRY.md#can-the-student-finish-the-request) · [Did the ranking depend on the other cut?](reports/cognition.md#how-often-did-the-preferred-block-depend-on-the-other-cut)

All four smaller files failed to complete a single search under both wordings on the alternate catalog. The intact student completed 24 of 120 and the 120B teacher completed 45. We could predict how the weight changes would affect the next token. That still left the student unable to finish the task.

[Did the recovery repeat?](INQUIRY.md#did-the-search-recovery-repeat-on-a-different-year) · [Which part kept search alive?](INQUIRY.md#which-part-of-block-11-kept-search-alive) · [How much did the smaller files preserve?](INQUIRY.md#how-much-did-the-smaller-files-preserve)

Training on what differs between problems helped a small adapter track rule changes in three of four blocks. The benefit largely disappeared on different logic puzzles and riddles. A separate experiment found that removing block 11 eliminated every opening request for evidence on the first catalog.

[Can the repair follow individual problems?](INQUIRY.md#can-we-preserve-the-differences-between-problems) · [Did it change the answer?](INQUIRY.md#did-the-repair-change-the-immediate-answer) · [Which block stopped search?](INQUIRY.md#which-block-stopped-the-student-from-asking-for-evidence)

Across four missing blocks, a small adapter consistently improved the opening prediction compared with the damaged student. No repair gained teacher searches while preserving all teacher readings on the first catalog. Removing just one more block from the two-cut baseline cost 14 of its 19 shared reasoning successes.

[Which reasoning problems did both cuts break?](INQUIRY.md#which-reasoning-problems-did-both-cuts-break) · [Could a projection replace one missing block?](INQUIRY.md#could-a-projection-replace-one-missing-block)

Two equal-size files made 197 and zero initial tool requests on the same 240 cases. One finished ten searches and one reading. The other finished zero searches and 23 readings. Neither preserved the intact student’s decisions.

[How did the two layer rankings compare?](INQUIRY.md#did-measuring-the-calculation-help-us-choose-layers) · [Could the files use correct work?](INQUIRY.md#what-could-the-students-do-with-a-correct-calculation)

Removing either of two additional blocks erased every completed search. After removing both, the student solved zero reasoning pairs. Repairing the weights recovered two of 56 pairs and no game wins. The four-cut file saves 12.6% on disk.

[Which additional removal stopped search?](INQUIRY.md#which-additional-removal-stopped-search) · [Did protecting the opening also protect reasoning?](INQUIRY.md#did-protecting-the-opening-also-protect-reasoning) · [Can later calculations guide layer removal?](ACTIVATIONS.md#can-the-student-lose-layers-without-losing-the-calculation)

The first Match edit broke 161 of 240 opening commands. Protecting the opening choice while suppressing the edit on later tokens cut that to one. Compared with the unedited 3.22B student, the revised edit gained six teacher searches on the first test and one on the other year. It lost one teacher reading. The adapter adds 23,360 bytes.

[Did the edit transfer across model sizes?](INQUIRY.md#did-the-edit-transfer-across-model-sizes) · [Can the edit leave the rest of a command alone?](INQUIRY.md#can-the-edit-leave-the-rest-of-a-command-alone)

The earlier Plain fit raised completed searches from 29 to 46 on the first test. The intact 3.22B student kept only 15 of the teacher’s 47 successes. The other year brought no net search gain and one lost reading. The edit also cost two game wins.

The four-cut student solved two of 56 reasoning pairs and won no games. One new edit recovered five teacher searches across two tests without losing earlier teacher searches. It still lost two teacher readings. This file fails the reasoning requirement.

[How much reasoning survived?](INQUIRY.md#did-the-tool-edit-preserve-reasoning-and-play) · [What transferred across catalogs?](INQUIRY.md#did-crossing-the-questions-and-cards-help) · [What did the wording change?](INQUIRY.md#why-did-rewording-trigger-extra-requests)

A 23,360-byte adapter in the final block raised the number of teacher searches the student kept from 11 to 17 on the first test. On the other year that count fell from eight to five. The ability to issue a database request transferred. Reliable tool choice remains unsolved.

[Which searches did the final block recover?](INQUIRY.md#which-searches-did-the-final-block-recover)

[Where did the edit lose its effect?](INQUIRY.md#where-did-the-edit-lose-its-effect) · [Can the model act on the signal?](INQUIRY.md#can-the-model-act-on-the-signal) · [What happens with more time to reason?](INQUIRY.md#what-happens-with-more-time-to-reason)

A smaller change inside block 12 recovered 16 reading decisions without losing any earlier readings. On a different year it recovered 12. It still lost some searches the teacher solved. A random control also recovered many readings.

[Which choices survived the smaller edit?](INQUIRY.md#can-a-smaller-edit-protect-search-and-reading-together) · [What did two removals cost in reasoning and games?](INQUIRY.md#what-did-two-removals-cost-in-reasoning-and-games)

Changing one matrix in the four-block reduction consistently suppressed search and improved reading. A different matrix helped search in some settings at a cost to reading. These effects repeated on a second set of records. No version retained all the teacher’s successes.

[Which weight changes caused the trade-off?](INQUIRY.md#which-weight-changes-caused-the-trade-off)

A repair that helped search after two block removals hurt it after four. The reversal repeated on a second evidence test. After two cuts the smaller model kept eight of 47 successful teacher searches on the first test. The intact student kept ten. The larger gap to the 120B teacher remains.

[How closely did the repairs match the intact model, and which searches survived?](INQUIRY.md#does-a-closer-activation-match-restore-search)

**The 1.62B model recovered the ability to finish replies but lost most of the teacher’s successes.** Removing ten blocks saved 29.1% of the file. On 1,020 short prompts, plain removal yielded no correct answers. Repairing one projection restored 200. The 2.39B student got 419 right. On two extended logic panels the smaller file kept only four of 111 teacher successes. It completed none of 192 searches.

[Keeping block 14 at a fixed size](INQUIRY.md#did-keeping-block-14-improve-the-smaller-files) recovered seven of 192 searches in one layout. That gain disappeared in the larger cuts. The [second evidence catalog](INQUIRY.md#did-the-search-failure-repeat-in-another-year) tests whether the original diagnosis transfers.

The [two parts of block 19](INQUIRY.md#can-a-smaller-edit-do-more-damage-than-a-larger-one) interact. Leaving only its feed-forward update eliminated many searches that the student could still complete without either update.

[Removing block 14](INQUIRY.md#which-block-stopped-the-wider-student-from-calling-tools) eliminated every valid opening tool call in the wider student. Removing block 19 left 120 calls. The [combined intervention](INQUIRY.md#did-updating-the-ranking-help-at-the-same-file-size) predicted exactly which first tokens the exported files would produce on the calibration check.

The 1.62B repair also lost all four pairs the 2.39B model solved in a [broader test of reasoning and games](INQUIRY.md#how-early-did-the-broader-reasoning-loss-appear). The effect of skipping a single block was fairly repeatable for tool requests and logic. The combined ranking was much less stable. [Did the rankings carry over to a wider model?](INQUIRY.md#does-the-ranking-carry-over-to-the-intact-student) · [How well did the block rankings repeat?](INQUIRY.md#how-well-did-the-block-rankings-repeat)

[Could it still use tools?](INQUIRY.md#could-the-16-block-model-still-use-tools) · [Which answers survived?](INQUIRY.md#did-the-smaller-file-still-work) · [Did matching the rule change help?](INQUIRY.md#did-matching-the-rule-change-help) · [How did we remove ten blocks?](INQUIRY.md#what-happened-when-we-removed-ten-blocks) · [What did the average error miss?](INQUIRY.md#what-did-the-average-error-miss)

On fresh puzzles a 159,844-byte adapter raised the 2.39B student from 10 to 22 of 72 pairs after work. With immediate answers the score rose from 12 to 25. The new method lost six earlier successes after work and seven in the immediate comparison. On this one puzzle generator, the 120B teacher solved 58 of 72 after work. The adapter kept 19 of those 58, up from eight. It missed 39.

[What repeated with the local adapter?](INQUIRY.md#what-repeated-with-the-local-adapter) · [Which prediction failed?](INQUIRY.md#did-the-recovery-prediction-hold) · [Can we protect tool requests?](INQUIRY.md#when-should-the-adapter-stay-off) · [How much of the teacher survives?](INQUIRY.md#which-teacher-successes-survived-the-filter)

On a separate [sixth panel](INQUIRY.md#did-protecting-the-gate-help-on-a-fresh-panel), the teacher solved 54 pairs. A standalone weight edit kept eight, up from seven. Using the edit only at the first answer token kept eleven. The [seventh-panel teacher comparison](INQUIRY.md#how-many-new-pairs-did-both-models-solve) tests a different intervention.

The 2.39B student solved 27 of 72 logic pairs when we supplied a learned clue signal and restored the gate from before work. Its original score was six. The 120B teacher solved 59. The intervention kept 23 of those successes and lost two that Project had solved. It uses saved activations on a familiar panel.

[What changed in the actual answers?](INQUIRY.md#did-the-clue-signal-reach-the-answer) · [Did the earlier static edit repeat?](INQUIRY.md#did-protecting-the-gate-help-on-a-fresh-panel)

The 2.39B model solved 11 of 72 logic pairs after protecting work and tool requests during editing. The starting file solved six. The edit kept nine of the 120B teacher’s 59 successes, lost one of the original five and missed 50. Three of twelve puzzle groups improved and nine tied.

[Which gains survived the controls?](INQUIRY.md#did-the-smaller-edit-also-help-reasoning) · [How many answers did it already have?](INQUIRY.md#how-many-gains-were-recoveries) · [Where does the student lose track of the answer?](INQUIRY.md#can-the-model-tell-who-is-in-the-puzzle) · [Which channels matter at answer time?](INQUIRY.md#which-channels-could-we-silence-during-a-decision)

The smaller 3,072-code edit kept all 22 searches the 2.39B file previously solved. It lost one reading. An equal-count edit without explicit protection kept 20 searches and all 21 readings. Neither file preserved every success.

[How much did protection help?](INQUIRY.md#how-much-did-protecting-individual-positions-help)

The permanent gate edit failed the tool-use test. The 2.39B model lost 13 of its 22 successful searches and gained none. It solved two more logic pairs on balance. Keeping the original weights during calculation prevented two losses on teacher-solved logic pairs in a separate timing test.

[What happened to search?](INQUIRY.md#did-search-survive-the-temporal-edit) · [Which stage caused the logic losses?](INQUIRY.md#when-do-the-lost-answers-disappear)

A fixed edit to 24 gate rows raised the 2.39B model from six to eight complete logic pairs out of 72. It gained five and lost three. The 120B teacher solved 59. The edited file kept seven of those successes.

[Did the static gate recover the same answers?](INQUIRY.md#did-the-static-gate-recover-the-same-answers) · [When do the lost answers disappear?](INQUIRY.md#when-do-the-lost-answers-disappear)

The 2.39B student distinguished the two rules internally on all 144 logic pairs after working, yet solved only 14 pairs. Restoring 24 earlier gate activations raised that to 23. The 120B teacher solved 128. The restoration requires a second pass.

[Which part of the answer breaks?](INQUIRY.md#what-survives-the-students-own-calculation) · [Does search transfer to new records?](INQUIRY.md#did-the-search-repair-transfer-to-another-year)

Changing 2,654 three-bit values in a 2.39B model added four complete searches and four readings. All previously solved logic pairs survived, but one individual answer was lost. The model still missed 39 of the teacher’s 47 successful searches.

[Did the logic survive the repair?](INQUIRY.md#did-the-logic-survive-the-repair) · [What changed during search?](INQUIRY.md#did-the-projected-edit-recover-complete-searches)

With 768 tokens the 120B teacher solved 59 of 72 new logic pairs. Our 2.69B student kept four of those successes before the gate edit and seven afterward. Only one of the original four survived. The net gain is inconclusive.

[Which answers survived with time to think?](INQUIRY.md#which-short-answer-gains-survived-calculation)

The combined 2.39B model solved 34 of 216 paired logic puzzles, up from 20 with the logic edit alone. It completed 18 of 192 searches, down from 26 with the search edit alone. The file size stayed fixed at 1,413,442,464 bytes.

The [combined result](INQUIRY.md#can-we-keep-both-logic-and-search) tracks which individual successes survived.

In the 2.39B model, fitting 24 channels to the larger student’s activations solved 20 logic pairs out of 216, versus 10 by copying and one before editing. Only 10 of the larger student’s 40 wins survived. All three smaller files scored zero on 192 complete searches.

The [cross-width test](INQUIRY.md#did-transferring-the-gate-recover-the-same-answers) measures what the smaller model did with the new weights.

On fresh logic puzzles, a gate activation test predicted eight of twelve gains and both losses before we ran the edited model. It improved immediate replies under a long instruction from 5 to 15 complete pairs out of 72. The edit saved no space.

The [prospective result](INQUIRY.md#did-the-predicted-recoveries-happen) separates predicting a repair from preserving the teacher’s reasoning.

The 3.22B student solved 6 of 72 logic pairs with 768 tokens. The 2.69B cut solved 4 different pairs, losing all 6 original successes. The 120B teacher solved 55. The smaller file saved 15.4% in storage and showed no speedup in this run.

The [width comparison](reports/cognition.md#how-much-of-the-reasoning-gap-came-before-the-cut) tracks exactly which teacher successes survived the physical cut.

A change to 24 gate rows raised complete logic pairs from 10 to 25 out of 144 when the student answered immediately after a long instruction. With the brief instruction it slipped from 39 to 38. Both files are the same size. The 768-token test of this change is separate.

The [gate experiment](INQUIRY.md#did-the-stored-gate-improve-complete-answers) follows a specific activation change into the packed file. The [budget comparison](INQUIRY.md#how-much-does-the-teacher-gain-from-time-to-think) below describes the earlier timing edit.

The 120B teacher solved 55 of 72 new logic pairs with 768 tokens. The edited 2.69B student matched 19 of those successes in short replies, up from nine. Given 768 tokens too, it kept only five, down from six. The short-answer gain disappeared on both panels we tested with longer calculations.

The [tool-use tests](INQUIRY.md#what-changed-when-we-added-one-irrelevant-card) show how a third irrelevant record disrupted a previously successful request. The [budget comparison](INQUIRY.md#how-much-does-the-teacher-gain-from-time-to-think) separates what fits in a short reply from what each model can do with time to work.

Changing two rows only on the first turn raised the 2.69B student from 10 to 23 complete searches out of 192. It kept all nine of its earlier teacher-solved searches and added seven. It still missed 31 of the teacher’s 47 successes and lost one reading. The same method completed no searches at 2.39B.

The [one-model search test](INQUIRY.md#does-restoring-two-rows-after-the-first-turn-help) compares opening and follow-up decisions separately. The [logic test](INQUIRY.md#how-much-does-the-teacher-gain-from-time-to-think) has a much larger remaining gap.

On the preceding panel, the 120B teacher solved 56 of 72 logic pairs with time to think. The 2.69B student solved two and retained only one of the teacher’s successes. Amplifying 24 channels at the first answer token exchanged one success for another. The short-answer benefit disappeared.

The [matched calculation test](INQUIRY.md#how-much-does-the-teacher-gain-from-time-to-think) compares different ways of answering after identical work. The student exhausted its work allowance on 143 of 144 questions.

One loaded 2.69B model solved 22 of 72 new logic pairs, up from ten. We doubled the contribution of 24 channels while the model chose its first token and immediately restored them. On that panel it gained twelve pairs and lost none. It still failed all 24 tool requests and 48 riddles in separate short tests.

The [single-model timing experiment](INQUIRY.md#can-one-loaded-model-reproduce-the-timing-gain) shows a specific gain in rule following. It does not establish that the student conserves the 120B teacher’s reasoning. The same timing rule applied to all 732 prompts.

The 24 edited channels predicted the direction of a score change on 283 of 285 comparisons. On a separate set of puzzles, doubling their contribution increased correct choices among four names from nine to ten pairs out of 48. We can predict how a score will move much more reliably than whether the answer will be right.

The [four-name experiment](INQUIRY.md#what-happens-when-all-four-names-compete) also checks complete replies. The change in scores alone is insufficient to establish a reasoning gain.

At 2.39B, choosing weights by their predicted effect on the teacher’s decisions gained one paired choice and one teacher-solved reading without losing any previous successes on those tests. The model still completed zero of 192 searches. At 2.69B the same procedure lost seven teacher-solved searches.

The [comparison at two widths](INQUIRY.md#did-the-teachers-choices-identify-useful-weight-changes) measures actual deployed files. The one-pair gain is inconclusive.

Changing 24 rows of the 2.69B model made it respond more strongly to a real change in clues than to a rewrite on 84 of 87 teacher-solved puzzle pairs, up from four. It still answered both questions correctly on just 19 pairs, exactly as many as before. These were short answers on two panels used to design the edit.

The [controlled edit](INQUIRY.md#did-changing-24-rows-fix-the-rule-switch) corrected the direction of the clue response under two opposite instructions. Adding the same signal instead made the error worse.

We reproduced a failure of activation matching on three panels. In the 2.39B control, the response to a changed premise got smaller. That lowered squared error even when the response pointed further from the intact model’s direction. This happened on 53 of the 110 pairs where error fell.

The [size and direction comparison](INQUIRY.md#when-does-a-weaker-response-look-like-a-better-one) explains why we are testing scale changes ranked by the 120B teacher’s decisions. The internal reference is the intact 3.22B model. The teacher sets the standard for performance.

A scale repair gained three teacher-solved readings at 2.69B and lost three at 2.39B. The larger file also lost four teacher-solved searches. Neither repair meets the conservation goal. At 2.39B the control with the lowest final activation error retained the fewest correct readings.

The [scale repair study](INQUIRY.md#did-the-scale-repair-save-the-same-teacher-decisions) compared three choices of weights while matching the size of the scale change in each output row before rounding. All three edits lost searches at 2.69B. The 2.39B files started and ended with no successful searches at the short limit.

Sorting reduced packing error by 27.4% at 2.69B and 16.6% at 2.39B. Including the damage from removing channels, the gains shrank to 1.7% and 0.4%. The 2.69B file completed 11 of 192 searches, down from 15. All four 2.39B files completed zero searches at the same 24-token limit.

The [comparison across widths](INQUIRY.md#did-the-sorting-result-repeat-at-239b) found a consistent improvement in how accurately the files store the remaining weights. The final hidden activations tracked the original model more closely on only three of the same 32 premise pairs at both widths. Reasoning tests on the sorted 2.69B model gave an inconclusive change. It retained 22 of 48 teacher reasoning pairs, up from 21.

The [logic replay](INQUIRY.md#did-the-original-work-recover-the-lost-answers) reversed on replication. Restoring the original weights for the intermediate work beat restoring them at answer time by four teacher pairs on one panel and trailed by four on another. With at most 96 tokens of work, both panels favored restoring the writer. Neither mixed run approaches the 120B teacher.

The [sorting comparison](INQUIRY.md#did-sorting-the-same-surviving-weights-protect-their-computation) isolates the contribution of keeping the original quantization scales. All four files used the same parameter count and file size. The one-pair increase is inconclusive.

We can transfer part of a search skill between two 2.39B versions of the same student. Neither version conserved intelligence. The stronger reasoning model went from zero to 11 successful searches out of 192, but kept only 8 of the teacher’s 48 solved reasoning pairs, down from 12. The other gained 25 searches and lost seven reading successes on balance.

The [transfer experiment](INQUIRY.md#can-we-move-a-search-skill-to-the-better-reasoning-file) used 24 tokens per search turn and 768 per reasoning question or game turn. The 120B teacher completed 47 searches at the short limit and 188 with deliberation. Longer searches for the two transfers are pending. In the [restoration test](INQUIRY.md#can-we-undo-just-the-changes-that-cause-unnecessary-searches), correct first requests rose from 45 to 57 on the first file, but finished searches fell to eight. The second file lost all 25 searches. We rejected both edits.

The [four-file comparison](INQUIRY.md#does-the-best-internal-score-identify-the-best-cut) shows why we cannot choose weights by their activation error alone. A [follow-up at the same sample count](ACTIVATIONS.md#does-it-matter-where-we-sample-the-same-200-positions) separates position from coverage.

Two repairs of the 2.69B student each kept 43 of the 120B teacher’s 92 correct puzzle answers. The starting student kept 33. Each repair gained 25 and lost 15. Fixing two command formatting errors recovered every search the repairs had lost on one catalog.

The [paired results](INQUIRY.md#can-we-restore-calculation-ability-without-losing-searches) compare the same decisions across files. Both repairs retained more teacher answers than their matched controls. Neither met the conservation target.

We found the same error in all 24 logic puzzle families across two panels. Swapping in clues for the wrong answer weakened the right choice when the rule asked for one true statement. It strengthened the right choice when the rule asked for three.

With [768 tokens for each model](INQUIRY.md#did-the-edit-still-help-with-768-tokens), the 120B teacher solved 69 instruction pairs, the starting 2.69B student solved six and the refit solved three. We rejected the refit for deployment.

On a second panel, [only one direct success survived deliberation](INQUIRY.md#which-direct-logic-gains-survived-deliberation) again. The refit kept ten teacher pairs directly and four with room to reason.

The [activation swaps](INQUIRY.md#why-did-opposite-clues-help-under-one-instruction) exposed the problem in four related weight edits. We then [changed only 24 rows](INQUIRY.md#did-changing-24-rows-fix-the-rule-switch) and kept a third panel of puzzles separate for confirmation.

Choosing two adapter layers by their response to changed premises solved 16 of 24 correction pairs. Reversing that ranking solved five. On the other 119 reasoning pairs the teacher solved, the two edits each kept 37. The original student still did better overall.

The [correction test](INQUIRY.md#did-the-layer-ranking-protect-corrected-decisions) shows how often the answer stayed fixed when the evidence required it to change.

The [four-layer comparison](INQUIRY.md#did-the-layer-ranking-protect-corrected-decisions) found 18 gains and 17 losses when we removed two layer updates. We are now testing [which dense weights to keep](ACTIVATIONS.md#can-paired-teacher-decisions-guide-a-physical-width-cut) at 2.39B parameters.

Halving the calculation adapter kept the same successful searches and readings on the 2.69B and 14B students. Both lost a logic answer the teacher solved. The 8B student also lost one of the teacher’s answers, the same one as the 14B.

The [three-student comparison](INQUIRY.md#does-halving-the-adapter-preserve-the-same-skills) separates weight magnitude from preserved decisions. The [14B replication](INQUIRY.md#did-the-input-projection-protect-the-14b-model) checked search, reading and puzzles after the same four-layer procedure.

In [36 more games](INQUIRY.md#did-the-game-gain-repeat-on-other-buttons) the two-layer edit gained ten wins and lost eight. On the accompanying reasoning tests it gained nine teacher pairs and lost 23. We rejected it as a replacement.

The 120B teacher solved 141 of 144 logic questions with room to deliberate. Every completed answer was correct. In direct answers, the 2.69B student became more consistent under rewrites but less able to switch rules. Correct pairs fell from twelve to seven. We rejected this edit.

The [three new weight edits](INQUIRY.md#did-more-consistent-clue-weights-improve-reasoning) change only 24 rows in the last layer. The strongest control by individual score solved the fewest pairs.

The [teacher comparison](INQUIRY.md#what-does-the-teacher-gain-from-deliberation) counts complete solutions across changes to the instruction, the evidence and the wording. Twelve underlying puzzles generate all 144 questions.

The edited 2.69B student solved both instructions on 12 of 72 fresh logic pairs, up from one. It gained 17 individual answers and lost 19. Only one of those pairs stayed correct across all three ways of expressing the clues.

The [new reasoning test](INQUIRY.md#what-survived-a-change-in-clue-structure) compares free answers with the same solutions under different wording and different lists of names. The [compression test](INQUIRY.md#can-later-cuts-correct-earlier-errors) found that a 12% reduction in internal error came with eight fewer shared teacher successes.

The 2.39B student made fewer unnecessary searches after it found the evidence. It still gave only two correct answers in 24 checks. The targeted edit and a simpler control produced identical replies on all 24. Neither preserved the starting model’s tool performance.

The [follow-up test](INQUIRY.md#did-the-student-stop-after-finding-the-observation) separates stopping a search from making a correct decision. The [logic experiment](ACTIVATIONS.md#can-teaching-every-name-assignment-repair-the-programmed-logic-gate) tests whether the model can apply the requested rule when the names change.

The 2.39B model learned part of the 14B model’s response to stale evidence. It made 20 correct initial requests instead of 14 on 24 questions. Across both catalogs it completed only 12 of 192 searches, down from 26. We rejected this edit.

The [transfer results](INQUIRY.md#did-the-239b-model-learn-when-to-refresh-a-record) distinguish a useful first call from a completed task. We found a similar response to activation swaps in both models.

The [14B intervention](INQUIRY.md#when-does-the-14b-model-refresh-the-record) compares the same question with a current or stale record. A separate [physical compression experiment](INQUIRY.md#can-later-cuts-correct-earlier-errors) compares three choices of surviving weights at the same file size.

The 14B student completed 38 of 120 searches at 24 tokens per reply. It solved 19 of 24 cases with a measurement from the wrong month. Both two-layer edits of the 2.69B student solved zero of those cases. With more time to deliberate, the 120B teacher completed 117 searches.

The [short-budget comparison](INQUIRY.md#which-searches-can-the-14b-student-teach) separates using a supplied card from finding one. The [two-layer test](INQUIRY.md#can-we-keep-just-two-of-the-four-layer-updates) compares layer choices on identical inputs.

The same edit reduced interference on tool inputs in two students. The unedited 8B student ran out of tokens on all 144 initial requests. No 8B variant finished a successful search. Its rank-eight edit solved 18 puzzles against 15 before training, yet preserved only 11 of the teacher’s 23 answers, down from 14.

The [8B replication](INQUIRY.md#what-transferred-to-the-8b-student) used the same short limit for the teacher and students. On a separate reasoning test the 2.69B student kept 22 of the 120B teacher’s 48 successful pairs. Calculation training cut that to eight. Protecting tool inputs brought it back to 15 at rank eight and 18 at rank four. Both edits lost five of the same original successes.

The [reasoning and game comparison](INQUIRY.md#did-protecting-tool-inputs-also-protect-reasoning) counts changes on the same problems. On the earlier development panel, a rank-four input projection on the 2.69B student recovered 12 searches while keeping four of five complete letter-puzzle families. The calculation adapter had solved zero searches. The edited student still missed 56 of the 92 teacher successes and did not solve a single complete logic family.

The [comparison with matched edits](INQUIRY.md#can-the-calculation-adapter-leave-tool-inputs-alone) tracks individual answers lost and gained, along with adapter size, memory and time.

On fresh reasoning tasks the intact 3.22B student kept 30 of 48 pairs solved by the 120B teacher. Joint channel selection at 2.39B kept 12 and individual selection kept five. At 2.69B both kept 21, with only 15 in common. Editing the individual cut recovered 11 successful short searches out of 192, then 19, then 26. That file still missed 36 of the teacher’s 47 successful short searches.

The [Fresh panel](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) measures reasoning before the tool edits. Separately, the first four rounds of edits brought the 2.39B file from zero searches to 11. Five were successes shared with the 120B teacher. No search problem succeeded in both comparison directions. On 24 matched questions, adding a measurement from the wrong month reduced correct web calls from 17 to zero.

We [located a signal for deciding whether evidence applies](INQUIRY.md#can-we-locate-the-decision-to-search-for-another-month) in two layers. All three initial attempts to improve that decision increased unnecessary searches. A [change to the last normalization](INQUIRY.md#can-we-recover-reading-without-giving-up-search) recovered some reading ability. We also [compared three channel rankings](INQUIRY.md#did-optimizing-channel-interactions-help-at-the-same-size) at exactly the same deployment size.

At 2.69B, selecting individual channels and refitting the surviving weights kept 40 of 95 teacher reasoning successes on the broader test. The earlier block cut kept 16 at the same file size. The intact local student kept 59. Individual selection already kept 35 before refitting. Refitting only four layers kept 39 reasoning successes. At 24 tokens per turn it kept 10 of 20 teacher searches on the independent catalog and zero of 27 on the first. The full refit lost all 20 on the independent catalog.

**The [first uniform 2.39B file](INQUIRY.md#which-reasoning-decisions-survived-at-239b) kept eight of 48 teacher reasoning successes and won none of 12 games.** The same comparison at 2.69B kept 18 and won seven games. [Choosing widths using teacher replies](INQUIRY.md#did-teacher-replies-tell-us-which-layers-to-narrow) has yet to recover a short search.

**[Direct edits to three-bit weights](INQUIRY.md#did-editing-the-layers-sensitive-to-missing-evidence-help) improved prediction of held-out teacher replies.** The edited file retained zero of the teacher's 47 short searches and lost ground on reading.

The [first-turn replay](INQUIRY.md#did-the-student-know-which-month-to-request) found two distinct problems. The student often wrote a correct date without the required space. When the requested card and measurement were both missing it copied the date from an unrelated card on all 24 trials. [Inserting the space](INQUIRY.md#what-did-the-file-do-with-the-retrieved-record) allowed four searches to succeed. Those assisted results earn no credit in the original test.

**A single adapter [kept all 13 searches](INQUIRY.md#did-the-combined-file-finish-the-task) that the command edit solved.** It also matched the stronger puzzle response on a forced choice between tokens. In free generation under the short limit, the fit and the average both solved 17 of 96 puzzles. The starting model solved 19. Deliberation and games still need testing for the combined file.

We can [restore a lost tool action](INQUIRY.md#did-targeting-the-full-command-recover-usable-searches) by removing one direction at each of four adapter layers. Selecting the directions using complete commands recovered 13 searches on one catalog. Removing the same amount along different directions recovered none. The repair kept only 23 of 92 teacher successes on logic and letter problems, down from 33 before attaching the adapter. A [different, smaller adapter](INQUIRY.md#does-the-smaller-adapter-keep-more-of-the-teachers-reasoning) kept 36 but completed no searches. Neither result meets the goal.

On the [first test](INQUIRY.md#can-we-choose-channels-before-the-first-damaging-cut) the individual ranking with refitting kept 21 of 31 teacher reasoning successes, compared with eight for the block cut and just one for the 2.08B individual fit. The [broader tests](INQUIRY.md#does-individual-ranking-help-on-the-broader-reasoning-test) show where the gains came from. On a separate tool test, [the fitted file stopped after the web command](INQUIRY.md#where-did-the-search-fail) before giving the required month. All of these results use development questions. We [froze a new test](ACTIVATIONS.md#will-the-channel-selection-advantage-repeat-on-new-questions) before running the teacher or students.

## What can we repeat across students and teachers?

**We can repeat the search for a mechanism. We cannot yet predict which weight changes will preserve intelligence.** The 3.22B and 2.69B students descend from the same Ministral checkpoint. We also [tested three distinct checkpoints](reports/cognition.md#do-the-search-and-weight-fit-repeat-on-separate-checkpoints). Changing teachers has been tested separately in answer training.

| What changed | What repeated | What limits the result |
|---|---|---|
| [Logic at two budgets](INQUIRY.md#which-direct-logic-gains-survived-deliberation) | Refitting 24 channels helped direct answers on two panels, but only one teacher-solved pair in each stayed correct with deliberation. | The budgets also change generation policy. The panels use different names within the same task family. |
| [Transferring a sparse weight edit](INQUIRY.md#can-we-move-a-search-skill-to-the-better-reasoning-file) | Correcting the direction of each physical update beat literal copying on short searches in both recipients. | Shared ancestry and catalogs. The advantage over literal copying was uncertain for one recipient. Reading fell relative to literal copying in both. |
| [Tool protection at two ranks](INQUIRY.md#does-halving-the-adapter-preserve-the-same-skills) | The projected update had a smaller response than its reflection at every measured layer and tool position group in all three students. | Rank four lost at least one previously correct logic answer on each student. The 8B baseline had no successful searches to protect. |
| [Which channels can compensate for each other](INQUIRY.md#does-changing-the-width-change-the-ranking-result) | Accounting for interactions reduced squared calibration error by 13.00% at 2.39B and 10.92% at 2.69B. | Fresh reasoning improved by seven teacher pairs at 2.39B. At 2.69B joint selection gained six and lost six. The wider edit lost two previous teacher searches. |
| [How many actions compete](INQUIRY.md#can-we-recover-reading-without-giving-up-search) | Replaying the same prompts with and without a competing action exposes cases where the first-token test predicts the wrong behavior. | Comparing WEB against just the two verdicts overlooked 18 database calls on 24 mismatches. Measuring all first tokens still leaves command arguments, follow-up searches and verdicts untested. |
| [Ranking channels before cutting](INQUIRY.md#does-individual-ranking-help-on-the-broader-reasoning-test) | At the same 2.69B size the individual fit kept 13 more teacher successes on 32 pairs, 24 more on 112 pairs and 11 more on 56 pairs than the block cut. | The broader comparisons change both selection and fitting. All three tests use the same student and teacher. The new file lost 23 of the intact student's 59 matches on the largest test. |
| [Training teacher](reports/transfer.md#did-changing-teachers-help-on-the-same-questions-twice) | With the same 3.22B student, switching from 14B to 120B supervision improved short-answer accuracy by 9.6 and 9.5 percentage points across two training seeds. | On 256 harder pairs only one gain and three losses repeated on the same items. |
| [Student checkpoint](reports/cognition.md#does-the-projection-repair-transfer-to-separate-students) | Fitting surviving weights on intact inputs preserved the internal response to a changed premise better than fitting on previously repaired inputs in six of six comparisons. | The 3B, 8B and 14B checkpoints belong to one family. The intact-input fits retained zero, zero and five of 30 teacher successes under the short limit. |
| [Guide used to choose channels](reports/cognition.md#can-a-final-projection-distinguish-conflicting-evidence-from-sufficient-evidence) | Two guided versions of the same compressed student learned to separate conflicting from sufficient evidence more strongly at the first token. | Both completed fewer independent searches. Both started from the same student and shared the tool demonstrations. |
| [Fitting tool commands after switching guides](INQUIRY.md#does-the-model-need-to-learn-every-token-of-the-command) | Training every command token increased short searches from 8 to 13 with 14B guidance and from 8 to 19 with 8B guidance. Five newly solved searches were the same. | Only one of those five was a short-budget teacher success. The two edits lost one and five previous searches respectively. |
| [Choosing four layers after changing width](INQUIRY.md#did-layer-selection-repeat-at-208b) | With fresh questions, the selected layers reduced aggregate error in the internal response at both widths. The full refit made that error worse at the narrower width. | The selected layers had no overlap. At 2.08B the selection still completed zero short searches. Both cuts have the same parent. |
| [Testing the repairs on the same questions](INQUIRY.md#which-teacher-decisions-survived-the-repair) | The selected 2.69B repair regained three of the exact teacher successes that compression had lost. | It also lost three others, leaving eight of 31. The quiet control kept 11. The intact student had retained 26. |
| [Changing the skills used for selection](INQUIRY.md#how-sensitive-are-the-layer-choices-to-the-skill) | At both widths individual choices usually beat controls on new questions from familiar skills. | In the matched test at 2.69B, including the target skill helped on one panel and hurt on another. |

One reason to test each width separately is that a [calculation repair](reports/cognition.md#did-the-repair-recover-the-same-reasoning-problems-the-tool-update-lost) improved the score from 29 to 49 pairs at 3.22B and reduced the score from 22 to 14 at 2.69B. The 120B teacher solved 95 of those 112 pairs.

### Did refitting the remaining weights help the deployed model?

**One repair preserved every previous short search and reading success at 2.69B.** We removed whole groups of channels from the 3.22B model, then [refitted the output of each feed-forward layer](reports/cognition.md#can-refitting-the-surviving-projections-recover-both-widths) against the intact model. Each deployment runs from one file. The 2.69B files occupy 1,572,387,744 bytes each. The 2.08B files occupy 1,254,497,184 bytes each. We included a second round of quantization without a fit to isolate its effect.

| 24-token limit | Searches /120 | Teacher searches kept /20 | Reading /24 | Previous searches lost | Previous reading lost |
|---|---:|---:|---:|---:|---:|
| 120B reference | 20 | 20 | 15 | – | – |
| 2.69B original cut | 1 | 0 | 8 | – | – |
| 2.69B repack only | 1 | 0 | 7 | 0 | 1 |
| 2.69B fit on intact inputs | 6 | 4 | 12 | 0 | 0 |
| 2.69B fit on previously repaired inputs | 6 | 6 | 6 | 1 | 5 |
| 2.08B original cut | 0 | 0 | 0 | – | – |
| 2.08B repack only | 0 | 0 | 0 | 0 | 0 |
| 2.08B fit on intact inputs | 0 | 0 | 3 | 0 | 0 |
| 2.08B fit on previously repaired inputs | 0 | 0 | 0 | 0 | 0 |

The two 2.69B fits recovered the same four teacher searches. All four supplied the relevant card and required looking up the measurement. They also gained the same two reading successes. Neither solved both comparison directions on even one independent search problem. The gains did not extend to searches at 2.08B. This catalog has been inspected in earlier experiments. The [long-budget teacher](reports/cognition.md#can-refitting-the-surviving-projections-recover-both-widths) solved 117 of these 120 searches.

**All six searches solved by the intact-input fit at 24 tokens hit the limit on the first reply in deliberation mode.** At 768 tokens both the original 2.69B cut and this repair completed zero searches out of 120. The number of first replies that ran out of tokens rose from 76 to 87. Reading rose from three to nine out of 24, with one earlier success retained, two lost and eight gained. The 120B teacher solved all 24 reading tasks. This comparison changes both the token budget and how the model is prompted to think. It cannot isolate the effect of the budget alone.

The sequential fit also reached the first reply limit on all six of its short successes. At 768 tokens it issued no valid web or database calls on the 120 searches. It ran out of room 90 times, answered directly 19 times and gave 11 invalid replies. Reading reached ten of 24, losing all three baseline successes. Only four of the 15 reading problems solved by either repair were solved by both. The four short searches recovered by both fits all asked whether a measurement was **at least** the threshold, which motivates testing the same measurements at different thresholds.

**The internal result changed direction with the cut.** With no calculation supplied, fitting on intact inputs reduced the error in the response to a changed premise on 44 of 64 pairs at 2.69B and 19 of 64 at 2.08B. This measure combines all 26 layers at the last prompt token. The separate BF16 experiment below measures only the final layer. Against the repack control, aggregate error fell by 0.071 at 2.69B and rose by 0.182 at 2.08B. The exploratory difference was 0.253 with a descriptive 95% interval of 0.173 to 0.343. We resampled the same problems together across all four files. The two cuts also differ in which groups they keep. Eleven groups survived only in the narrower model.

We predicted that accounting for preceding repairs would improve the internal response on both panels at both sizes. It improved over the intact-input fit on only one of four comparisons, the direct panel at 2.08B. There it still scored worse than the original cut. At 2.69B it won five direct token pairs against two with intact inputs, even though its internal error was higher. Neither token accuracy nor this internal measurement establishes that the deployed model can reason independently.

### Did the repaired file keep its reasoning?

**It gained grid problems and lost previously solved problems in four skills.** We tested the 2.69B intact-input repair against the same local cut, using the [768-token reasoning panel](reports/cognition.md#can-refitting-the-surviving-projections-recover-both-widths). Complete pairs increased from 17 to 21 out of 112. The repair kept ten of the original 17 and added eleven others. Among the teacher’s 95 successes it gained ten, lost seven and kept 19 in total. The net gain of three has a descriptive 95% interval of −5 to +10 when resampling teacher successes within each skill.

| Teacher successes | Available | Cut kept | Repair kept | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Balance | 16 | 2 | 1 | 0 | 1 |
| Ordering | 16 | 1 | 1 | 1 | 1 |
| Grids | 16 | 8 | 13 | 7 | 2 |
| Supplied evidence | 16 | 4 | 2 | 1 | 3 |
| Logic | 14 | 0 | 0 | 0 | 0 |
| Riddles | 14 | 0 | 0 | 0 | 0 |
| Rule induction | 3 | 1 | 2 | 1 | 0 |
| Interactive games | 24 | 0 | 0 | 0 | 0 |

**The [prediction for 56 different pairs and 12 games](ACTIVATIONS.md#does-the-grid-improvement-survive-a-second-panel) failed.** We predicted that the repair would solve at least seven grid pairs after seeing the original cut solve six of eight. It solved four. It lost two grids and both previously solved evidence pairs and gained one balance pair. Single answers improved from 25 to 27 out of 112, yet complete pairs fell from nine to six of 56. The cut matched eight of the teacher’s 48 successes and the repair matched five. Neither student won a game. The teacher won all 12.

Across both panels, the two files each solved 24 of the 143 pairs solved by the teacher. Only 13 successes survived the edit. Eleven were gained and eleven lost. The second panel used the same task generators with different examples. The combined count describes these two runs and includes the data that motivated the prediction.

At the same 768-token limit the local student reserves room for an answer and the teacher uses native stopping. The two local files each used 3,407.9 MiB of runtime buffers. For the first panel, questions and games took 334 seconds for the cut and 323 seconds for the repair. For the repeat they took 173 and 169 seconds. These are single GB10 measurements with different generated answers.

**Fitting on previously repaired inputs caused a larger loss.** On the first panel the sequential fit solved five of 112 pairs and matched three teacher successes, all on grids. Relative to the original cut it gained one teacher success and lost 14. The descriptive 95% interval for the net change was −20 to −6. It also lost every game. It used 3,407.9 MiB of buffers and took 303 seconds for the batch.

The [breakdown of lost answers](reports/cognition.md#can-refitting-the-surviving-projections-recover-both-widths) gives us a more specific target. The sequential fit reached its work limit on 209 of 224 questions, compared with 175 for the cut. Yet both final answers were complete in all 14 lost teacher pairs. Four repeated the same answer when a changed premise required a different one. Ten gave different answers with at least one wrong. On the smaller repeat panel, all four teacher pairs lost by the intact-input fit received the same reply twice.

On the repeat, the sequential fit kept six of 48 teacher successes against eight for the cut. It gained three, lost five and won none of the 12 games. The net change of −2 had a descriptive interval of −7 to +3. It reached the work limit on 108 of 112 questions. All five lost pairs received different, completed replies with at least one error. Across both panels the sequential fit kept nine of the 143 teacher successes, compared with 24 for the cut. The decline repeated in direction, although the smaller panel alone is inconclusive.

### Can exchanging activations identify useful layers?

**The chosen four improved the internal response to new questions at 2.69B. The advantage over four quiet layers depended on the evidence questions.** The [selection rule](ACTIVATIONS.md#can-paired-activation-exchanges-choose-which-refitted-layers-to-keep) tested all 26 layers individually on 16 discovery pairs. Each pair changed a premise. At one layer we measured how much a refitted projection changed the signal, then exchanged just that change between the two questions. A positive score required the refit to improve the response and the exchange to weaken it. We chose one layer in each depth range, then tested those choices on 32 other pairs.

Here the target is how the intact 3.22B student responds to the changed premise. We measure the error at the final normalized hidden state before the model starts generating. The [physical comparison](reports/cognition.md#can-paired-activation-exchanges-choose-which-refitted-layers-to-keep) uses three independently reloaded files, all 1,572,387,744 bytes and 2,692,905,984 parameters. The files use no partner question during normal inference.

| File | Layers changed | Error on 32 new pairs | Pairs where chosen four beat this file |
|---|---|---:|---:|
| Original cut | None | 1.34704 | 19 |
| Chosen four | 5, 6, 16, 19 | 1.32131 | – |
| Quiet four | 1, 7, 13, 24 | 1.36934 | 16 |
| Repack without fitting | 5, 6, 16, 19 | 1.34551 | 19 |
| Full refit | All 26 | 1.26902 | 4 |

The chosen four reduced error by 0.02573 compared with the cut, with a descriptive 95% interval of 0.00811 to 0.04661. The reduction against the quiet four was 0.04803 with an interval of −0.00346 to 0.10933. Three of the four choices still ranked above the control at the same depth. Only layers 16 and 19 repeated both positive effects. At layer 5 the exchanged correction worked better. Layer 6 increased error.

The chosen four beat the original cut on eight of eight evidence pairs, five of eight ordering pairs, four of eight grids and two of eight balance pairs. Excluding evidence, the chosen four still beat the original cut by 0.01468 but trailed the quiet four by 0.01202. This breakdown is exploratory. The full refit achieved the lowest aggregate error, yet it exchanged eleven teacher successes for eleven others on the earlier reasoning panels.

We have [registered a direct check](ACTIVATIONS.md#does-a-better-response-to-the-premise-predict-which-answers-survive) on the exact 32 pairs used for replication. It tests whether the individual questions with reduced error are also the ones where the student recovers the 120B teacher's decisions.

**The first independent tool test exposed a cost.** On the short catalog the chosen four increased complete searches by one and lost three earlier reading successes. The file opened 20 web searches. Fifteen asked for the wrong month, three requested the correct month when the observation was already supplied, and two requested the required missing observation. Neither reading nor search entered layer selection.

| 2.69B file, 24 tokens | Searches /120 | Teacher searches kept /20 | Reading /24 | Earlier searches lost | Earlier reading lost |
|---|---:|---:|---:|---:|---:|
| Cut | 1 | 0 | 8 | – | – |
| Chosen four | 2 | 1 | 6 | 0 | 3 |
| Quiet four | 0 | 0 | 5 | 1 | 4 |
| Repack at chosen layers | 1 | 0 | 7 | 0 | 1 |
| Full refit | 6 | 4 | 12 | 0 | 0 |

The [simpler selection rule](ACTIVATIONS.md#does-the-exchange-itself-improve-layer-selection) picks the largest reductions in internal error at the same depths without using the partner exchanges. At 2.69B it picked layers 2, 8, 17 and 20. Comparing the two files tests how much the exchange contributes to the choice.

### Did layer selection repeat at 2.08B?

**Yes for the internal measurement. The 2.08B file still completed zero of 120 short searches and zero of 24 reading controls.** The same rule chose layers 3, 8, 13 and 24. Each 2.08B file occupies 1,254,497,184 bytes and has 2,079,489,024 parameters. We verified the four intended matrix changes in each new file, then compared all files on the same 32 new question pairs as at 2.69B.

| 2.08B file | Error | Pairs where chosen four beat this file | Error reduction from choosing four | Descriptive 95% interval |
|---|---:|---:|---:|---:|
| Original cut | 1.57374 | 25 | +0.10074 | +0.06144 to +0.14287 |
| Chosen four | 1.47300 | – | – | – |
| Quiet four | 1.60241 | 27 | +0.12941 | +0.08693 to +0.17629 |
| Repack at chosen layers | 1.57294 | 26 | +0.09993 | +0.06092 to +0.14104 |
| Full refit | 2.09245 | 27 | +0.61945 | +0.46163 to +0.79717 |

The four projections improved the internal response versus the cut on seven of eight pairs each in balance, ordering and grids. On supplied evidence they improved four of eight, and aggregate error rose slightly. That was the strongest skill for the wider file. The two cuts use the same pairs, so they tell us how the result changes with width and channel selection on these questions.

At 24 tokens all three four-layer files failed to issue a valid initial action on any of the 120 search tasks. The chosen file reached its limit 72 times and produced 48 invalid responses. The quiet file reached its limit only five times but produced 115 invalid responses. The repack reached its limit 48 times and produced 72 invalid responses. None completed a reading control.

The [rankings of the 26 layers](reports/cognition.md#can-paired-activation-exchanges-choose-which-refitted-layers-to-keep) had a Spearman correlation of 0.222 between widths. Only layers 5 and 24 had positive scores at both widths on discovery. None of the four winners were the same. This favors measuring each cut separately. The simpler rule selected layers 1, 11, 13 and 25 at 2.08B.

One layer deserves a separate test. At 2.08B, layer 13 had a slightly negative discovery score but ranked first in its depth range. We kept it under the original rule. On replication its individual correction reached 1.47546 error, close to 1.47300 for all four together. We spotted this after looking at the data. The individual test used an activation intervention and has yet to establish what a file with only that edit can do.

### Which teacher decisions survived the repair?

**The selected repair at 2.69B regained three teacher successes and lost three others.** The [test](reports/cognition.md#does-a-better-response-to-the-premise-predict-which-answers-survive) used the exact same 32 pairs as the internal replication. We scored a pair only if the model answered both versions correctly within 768 tokens each. The teacher and student use different stopping rules. Each student sees the same prompt tokens used in its activation test. No teacher answers enter selection or generation.

| File | Correct /64 | Both correct /32 | Teacher successes kept /31 | Gained over cut | Lost from cut |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 63 | 31 | 31 | – | – |
| 3.22B intact | 59 | 27 | 26 | – | – |
| 2.69B cut | 24 | 8 | 8 | – | – |
| 2.69B chosen four | 28 | 8 | 8 | 3 | 3 |
| 2.69B quiet four | 33 | 11 | 11 | 4 | 1 |
| 2.69B block cut with earlier full refit | 26 | 9 | 9 | 3 | 2 |
| 2.69B block cut re-encoded without refit | 20 | 5 | 5 | 1 | 4 |
| 2.69B block cut with matched refit | 26 | 8 | 8 | 2 | 2 |
| 2.69B individual energy without refit | 42 | 18 | 17 | 11 | 2 |
| 2.69B individual energy with full refit | 50 | 22 | 21 | 14 | 1 |
| 2.08B cut | 7 | 0 | 0 | – | – |
| 2.08B chosen four | 4 | 0 | 0 | 0 | 0 |
| 2.08B quiet four | 7 | 0 | 0 | 0 | 0 |
| 2.08B individual energy with full refit | 12 | 1 | 1 | 1 | 0 |

The intact student solved the one pair the teacher missed. Compression cost 19 of its 26 teacher matches and gained one teacher success the intact student had missed. The four selected edits recovered three of those 19. The edits cost one ordering and two grid decisions. The descriptive 95% interval for the net change against the cut runs from −4 to +5 pairs.

For the selected edit all six changed teacher decisions followed the predicted direction. On the 19 teacher successes where internal error fell, the student recovered 3 of 16 prior misses and kept all 3 previous successes. On the remaining 12 it recovered none of 7 misses and lost 3 of 5 successes. The denominators are small. A predictor of where an edit will cause damage could help us reject edits before deployment, even when average error improves.

**The prediction that the chosen layers would retain more teacher decisions than the quiet control failed at 2.69B.** The quiet edit raised average internal error and still regained four of the 19 matches that compression had lost. It lost one other match. Both edits kept six of the same teacher successes, including just one shared recovery. The chosen edit alone kept two, and the quiet edit alone kept five. The difference of −3 pairs has a descriptive interval from −8 to +2. We cannot conclude that choosing quiet layers is generally better.

**At 2.08B even the direction of the internal change gave little guidance.** The chosen four reduced error on 24 of the 31 teacher successes. The model recovered none. The cut stopped early on 58 questions. The edit reduced that count to eight but hit the work limit on 47. Across the 64 questions it used 36,186 tokens of budget against 4,921 for the cut, including inserted closing tokens. Correct individual answers fell from seven to four. With no complete pairs in either model, the data tell us nothing about how well an edit protects successes at this width.

### How sensitive are the layer choices to the skill?

We repeated the search after [leaving each skill out](reports/cognition.md#can-three-skills-predict-which-layers-help-a-fourth). Only seven of 16 choices at 2.69B and eight at 2.08B stayed the same. The table counts how often the chosen layer beat the quiet layer at the same depth on internal error. Each comparison uses a single intervention. The four skills and four depth ranges give 16 dependent comparisons per width.

| Selection and test | 2.69B wins /16 | 2.08B wins /16 | Native 3B wins /16 |
|---|---:|---:|---:|
| All skills in selection, new questions | 12 | 11 | 12 |
| Omit the target skill, test that skill | 3 | 6 | 6 |

This contrast is exploratory. The first row uses 16 pairs for selection and eight per skill for testing. The second uses 12 for selection and four per skill for testing. We [specified an equal-count comparison](ACTIVATIONS.md#does-layer-selection-depend-on-seeing-the-target-skill) on two further panels. The [separate checkpoint study](ACTIVATIONS.md#does-the-activation-exchange-rule-transfer-to-separately-trained-students) repeats the search at native depths of 26, 34 and 40 layers within the same model family.

**The prediction failed at 2.69B when the example count was held fixed.** We always chose layers using 12 pairs from three skills. For each target skill we [tested all four choices of training skills](reports/cognition.md#does-layer-selection-depend-on-seeing-the-target-skill) on eight new pairs per panel. The advantage of including the target skill is the mean reduction in internal error for the three selections that included it minus the reduction for the one that omitted it. A positive number favors inclusion.

| Exchange selection | Panel A | Panel B |
|---|---:|---:|
| Mean advantage for individual layers | +0.00351 | −0.00613 |
| Skills with positive advantage | 4/4 | 3/4 |
| Advantage for the four layers together | +0.00722 | −0.01844 |
| Skills with positive joint advantage | 3/4 | 2/4 |

In panel B the evidence questions had a large negative effect of −0.03466 for single layers, outweighing smaller gains on balance, ordering and grids. Dropping any one test pair and recomputing the means left the direction unchanged on both panels. That last check is exploratory. At 2.69B we have no consistent evidence that adding a particular skill to the selection set protects it.

**The smaller 2.08B block cut showed a repeatable internal effect.** Including the target skill improved the single-layer response for all four skills on both panels. Mean advantages were +0.05990 and +0.05454. Ordering contributed the largest gain both times. With the four layers changed together the averages were +0.05787 and +0.02648, with three of four skills improving each time. The earlier chosen four-layer repair at this width solved zero complete pairs out of 32. We need to check the answers separately even when the internal benefit repeats.

### Does the layer rule survive a change in precision and channel selection?

**The internal improvement repeated on the native 3B checkpoint.** This model shares ancestry with the packaged student. We removed a quarter of the channels in each feed-forward layer using the checkpoint's own activations. The language model went from 3,831,659,520 to 3,279,584,256 parameters in memory. We [selected layers anew](reports/cognition.md#does-the-activation-exchange-rule-transfer-to-separately-trained-students) and ran the same 32 replication pairs in BF16.

| Native 3B intervention | Layers | Premise error | Pairs where exchange had lower error /32 |
|---|---|---:|---:|
| Cut | None | 1.29723 | 23 |
| Exchange | 0, 8, 16, 22 | 1.25586 | – |
| Quiet control | 2, 12, 15, 19 | 1.28059 | 17 |
| Error only | 0, 12, 16, 22 | 1.24762 | 15 |
| Complete fit | All 26 | 1.23239 | 13 |

The reduction against the cut was 0.04138, with a descriptive interval of 0.01840 to 0.06622. Against the quiet control it was 0.02474, with an interval of −0.00530 to 0.05457. Including the exchange changed just one choice compared with ranking by error alone. It increased error by 0.00824 relative to that rule. These measurements concern the response before any generated work. This experiment uses an in-memory cut and establishes no deployment savings.

### Can we choose channels before the first damaging cut?

The earlier [individual sorting test](INQUIRY.md#does-finer-sorting-help) began at 2.69B. Our [new comparison](ACTIVATIONS.md#can-a-channel-be-removed-after-its-neighbors-have-already-been-removed) starts from the intact 3.22B file. In each layer we rank all 8,352 active channels, keep 6,144 or 3,584, copy their input rows and fit the remaining output weights. All methods use the same training examples, quantization and file budget.

Suppose two channels carry the same signal. Removing either may be cheap while the other can compensate. Removing both can destroy that signal. We test three rankings. One uses the strength of each channel's contribution. Another estimates the cost of losing each channel if the others adjust. The third recomputes those costs after each batch of removals. Our primary test is how many complete teacher decisions survive in the reloaded files.

**On 32 development pairs the new file kept 21 teacher successes, up from eight.** We [ranked individual contributions](reports/cognition.md#can-a-channel-be-removed-after-its-neighbors-have-already-been-removed) by activation energy times squared output weight norm. The reloaded file reproduced the activation intervention exactly. It has 2,692,905,984 parameters and occupies 1,572,387,744 bytes, down from 1,858,489,248 bytes for the intact file. This is the same size as the earlier cut that removed whole groups.

The [individual ranking with a full refit](reports/cognition.md#does-a-better-response-to-the-premise-predict-which-answers-survive) gained 14 teacher matches and lost one compared with the unrefitted block cut. It recovered 13 of the 19 matches the intact student had lost in compression. Its one other gain was a pair the intact student missed. The net change of +13 has a descriptive paired interval from +8 to +18. The experiment changes both channel selection and fitting, so it cannot yet tell us how much of the gain comes from sorting.

Refitting the earlier block cut raised its score from eight to nine teacher matches. Compared with that refit the individual file kept seven of the same successes, gained 14 and lost two. The net gain was 12 pairs, with a descriptive 95% interval from +5 to +18. The two fits differ in how they stabilize the regression and round the fitted weights. The [matched comparison](reports/cognition.md#how-much-did-channel-selection-and-refitting-each-contribute) controls both details.

**With identical refitting and rounding, individual selection kept 21 teacher matches and block selection kept eight.** Individual selection replaced 36,843 of the 159,744 channels chosen by block selection across the 26 layers. The individual selection gained 14 matches and lost one. Its net gain of 13 has a descriptive 95% interval from +8 to +18 pairs. The individual selection also lost all seven short searches the matched block fit completed. This isolates the choice of channels for a fixed fitting procedure on these development tasks. It leaves open whether the effect repeats on new questions and at different widths.

**Individual selection also helped without refitting.** The original block cut retained its packed output weights. Decoding and re-encoding those weights with the same Q3 encoder used for the other files cost three net teacher matches. Rebuilding this control reproduced the earlier file byte for byte. The table compares files that all paid the cost of encoding the surviving output columns.

| 2.69B, teacher pairs kept /31 | Block selection | Individual selection | Individual advantage | Paired 95% interval |
|---|---:|---:|---:|---:|
| Original columns re-encoded | 5 | 17 | +12 | +6 to +18 |
| Columns refitted and encoded | 8 | 21 | +13 | +8 to +18 |

The [predicted extra advantage from combining selection with fitting](ACTIVATIONS.md#how-much-did-channel-selection-and-refitting-each-contribute) was just one pair. The interval for that difference runs from −3 to +5. The advantage of choosing individual channels is clearer than any interaction with refitting.

| Skill | Teacher /8 | Intact matches | Block cut matches | Individual matches |
|---|---:|---:|---:|---:|
| Balance | 7 | 7 | 0 | 4 |
| Order | 8 | 6 | 2 | 4 |
| Grid | 8 | 7 | 6 | 7 |
| Supplied evidence | 8 | 6 | 0 | 6 |

The block cut used 38,262 tokens on these questions. The individual file used 31,744 and finished all 64 answers, with 50 correct. Of the 26 teacher successes the intact model matched, this file kept 20 and lost six. One additional pair was solved by both the intact and individual files despite a teacher miss. These questions had already been used to study other cuts. Replication on different tasks is essential.

Holding the inputs to each layer fixed, the output fit reduced normalized error in 23 of 26 layers. Encoding the fitted outputs in Q3 increased that error in all 26 compared with the unencoded fit. Only nine layers still beat simply removing those channels. Pooled local error went from 0.27565 after removal to 0.26341 after fitting and 0.27886 after encoding. This identifies a cost inside the model. We did not run full answer generation on the unencoded fit, so we cannot attribute missed answers to quantization alone.

| 2.69B file | Final premise error | Independent searches /120 | Teacher searches kept /20 | Reading /24 |
|---|---:|---:|---:|---:|
| Block cut | 1.34704 | 1 | 0 | 8 |
| Block cut with full refit | 1.26902 | 6 | 4 | 12 |
| Block cut with matched refit | 1.26861 | 7 | 5 | 13 |
| Individual energy without refit | 1.36456 | 15 | 12 | 17 |
| Individual energy with full refit | 1.38126 | 0 | 0 | 15 |

**Refitting the same channels gained four reasoning pairs and lost all 15 successful short searches.** Every one of the 159,744 channel choices and the size of the resulting file stayed fixed. Both versions used the same Q3 encoder. The fitted model kept all 17 of the unfitted model's teacher matches on the 32 reasoning pairs. The paired interval for the gain runs from +1 to +8. The measurements include any effect the changed weights had on quantization.

At 24 tokens per turn the unfitted model opened with a web call 46 times and answered immediately 74 times. It kept 12 of the teacher's 20 search successes and all 15 of its reading successes. After refitting it made no valid initial search call, answered immediately 65 times and produced 55 invalid actions. It kept 12 of the teacher's 15 reading successes. Both used 3,407.9 MiB of reported buffers. The unfitted and fitted files took 6.1 and 5.5 seconds of batched inference respectively on this catalog.

The teacher completed 117 of 120 searches at 768 tokens per turn. The intact student completed six at that budget and 28 at the short budget. Check both policies before generalizing the effect of refitting.

**Keeping fewer channels with the same ranking lost almost all the benefit.** The [2.08B file](reports/cognition.md#can-a-channel-be-removed-after-its-neighbors-have-already-been-removed) kept 3,584 channels per layer, down from 6,144 at 2.69B. It matched one of the teacher's 31 successes, a grid problem. The 2.08B block cut matched none. The paired interval for that one-pair gain runs from zero to three. The individual fit completed zero of 120 short searches and four of 24 reading tasks.

| Individual selection with refitting | 2.69B | 2.08B |
|---|---:|---:|
| Parameters | 2,692,905,984 | 2,079,489,024 |
| File bytes | 1,572,387,744 | 1,254,497,184 |
| Reported buffers (MiB) | 3,407.9 | 3,096.7 |
| Teacher successes kept /31 | 21 | 1 |
| Question tokens for 64 answers | 31,744 | 41,320 |
| Batched seconds for 64 answers | 67.8 | 80.6 |

The smaller file took longer on this workload and used 30% more question tokens. Even though the encoded fit improved local error in 17 of 26 layers at 2.08B, the complete model performed poorly. Choosing an edit on local error alone would miss the scale of the loss.

### Where did the search fail?

**The fitted file generated the web verb and stopped before the month on all 24 questions with a known exhibit card and a missing measurement.** The unfitted file supplied a valid month on all 24 and chose the right month on 20. The [first-action replay](reports/cognition.md#why-did-a-predicted-web-start-fail-to-produce-a-valid-command) reproduced the parsed action, argument and token count for all 144 questions in each of five files. Both files started these 24 commands with the same two tokens. On the third token the fitted file ended its answer and the unfitted file generated the space before the date.

The [first intervention](reports/cognition.md#where-did-refitting-lose-the-decision-to-search) targeted the initial decision to search. We paired the same request with and without the needed observation. Using a different catalog for selection, we chose layers 5, 9, 16 and 23. Substituting their original output projections increased the margin for starting a web call on missing observations by 0.367 on the independent catalog. The four quiet controls raised it by 0.185. Reversing the exchange lowered it by 0.570. Both the fitted and unfitted baselines already favored starting a web call on all 24 missing observations.

| 2.69B file | Verb alone /24 | Valid web calls /24 | Correct month /24 | Complete searches /24 | All searches /120 | Shared with teacher /20 |
|---|---:|---:|---:|---:|---:|---:|
| Unfitted | 0 | 24 | 20 | 15 | 15 | 12 |
| Fitted | 24 | 0 | 0 | 0 | 0 | 0 |
| Restore four selected projections | 18 | 6 | 4 | 2 | 4 | 1 |
| Restore four quiet projections | 20 | 4 | 4 | 2 | 2 | 1 |
| Reverse the selected exchange | 0 | 19 | 17 | 13 | 13 | 10 |

Of the four searches the selected edit completed, two were on the 24 missing observations and two on questions with a misleading observation. On the 32 reasoning pairs it matched the teacher 21 times. Only 18 of the fitted file's 21 matches survived. Three gains offset three losses. The [next intervention](ACTIVATIONS.md#does-refitting-make-the-model-stop-before-giving-the-month) tests whether the model continues after the verb and stops after the argument. All scored decisions still require generating the entire command.

**Refitting only four layers gave a better combination of reasoning and search on this development set.** This was the reverse control in the experiment. Starting with the unfitted file, we copied fitted output matrices into layers 5, 9, 16 and 23. In the forward direction we had left 22 layers fitted and restored the original columns in those four. All files have the same size and the same channels.

| Fitted layers | Teacher reasoning matches /31 | Of the full fit's 21 | Successful searches /120 | Teacher searches kept /20 | Reading /24 |
|---|---:|---:|---:|---:|---:|
| None | 17 | 17 | 15 | 12 | 17 |
| All 26 | 21 | 21 | 0 | 0 | 15 |
| All except four selected | 21 | 18 | 4 | 1 | 15 |
| All except four quiet controls | 20 | 18 | 2 | 1 | 15 |
| Only four selected | 21 | 18 | 13 | 10 | 17 |

Relative to the unfitted file, the four fitted layers gained six reasoning matches and lost two. The interval for the net gain of four runs from −1 to +9 pairs. The file retained 13 of the 15 successful searches and all 17 successful readings. It lost three teacher reasoning matches relative to the full fit and gained three others.

The [broader comparison](INQUIRY.md#does-individual-ranking-help-on-the-broader-reasoning-test) shows how similar totals can hide different answers. Of the 40 teacher matches the full refit kept, the four-layer file retained 31 and lost nine. It added eight other matches. The net change of −1 has a descriptive paired 95% interval from −9 to +7. That leaves room for a meaningful loss. In games it added five wins and lost three.

### Did layer selection help at 2.39B?

**It helped preserve one internal response. The simpler local measure kept more reading decisions.** Starting with a 2.08B model, we restored the wider feed-forward network at one of every two adjacent layers. The [three standalone files](reports/cognition.md#where-should-the-239b-model-keep-more-channels) each contain 2,386,197,504 parameters in 1,413,442,592 bytes. That saves 11.4% of parameters and 10.1% of file space relative to the 2.69B source. We measured 3,256.3 MiB of server buffers for each short run on the GB10. The current loader supports a separate width at each layer. Mac compatibility is untested.

We measured how the final hidden response changed when one premise changed. For the selected file we temporarily exchanged the effect of restoring a layer between matched prompts. We favored layers where restoring the right effect worked better than using the partner's. The opposite file reversed every choice. The local ranking favored layers where restoration made the largest change at that layer. It agreed with the selected file on ten of thirteen choices.

| File | Internal error | Teacher reading kept on first catalog /18 | On second /15 | Batched seconds, first and second |
|---|---:|---:|---:|---:|
| Wide 2.69B | 0.000 | 17 | 12 | – |
| Narrow 2.08B | 1.607 | 11 | 4 | – |
| Selected 2.39B | 1.152 | 12 | 10 | 3.1 and 4.0 |
| Opposite 2.39B | 1.296 | 11 | 9 | 3.1 and 5.2 |
| Local ranking 2.39B | 1.193 | 17 | 13 | 3.1 and 4.0 |

The wide file defines zero internal error. On the 32 replication pairs, selection beat the opposite allocation 25 times. The relative error reduction was 11.12%, with a descriptive 95% interval from 6.65% to 15.42%. Against the local ranking, selection won 17 times and reduced aggregate error by 3.46%. That interval runs from 0.51% worse to 7.28% better. The evidence cannot distinguish the two methods reliably.

**No file in the table completed a search** at 24 tokens per turn. The [teacher completed 27 of 72 and 20 of 120](reports/cognition.md#can-the-smaller-physical-files-still-use-tools). With a measurement supplied the students could still make some correct decisions. Without it, the selected deployment tried to answer immediately on all 96 first-catalog episodes and 143 of 144 second-catalog episodes, including reading controls. The remaining reply was invalid. Both source files used refitted projections throughout and already failed the search test. This comparison cannot establish that the additional size reduction caused that failure.

### Did undoing the refit restore search at 2.39B?

**No. All four files completed zero of 72 searches on the first catalog and zero of 120 on the second.** At 24 tokens per turn the 120B teacher completed 27 and 20. We kept the same selected channels at every layer and changed only which down projections used their original columns. We checked each tensor after export. All four files had identical size and parameter count.

| Layers with original down columns | First teacher reads /18 | Second teacher reads /15 | Valid first web calls /24 | Immediate answers /24 | Other replies /24 |
|---|---:|---:|---:|---:|---:|
| None | 12 | 10 | 0 | 24 | 0 |
| 13 wide | 12 | 8 | 0 | 24 | 0 |
| 13 narrow | 13 | 11 | 0 | 2 | 22 |
| All 26 | 17 | 11 | 0 | 6 | 18 |

The final three columns use only the 24 cases on the second catalog with the right card and a missing measurement. When we restored the original columns at narrow layers, most immediate answers became unusable replies. Reading with all evidence supplied improved on both catalogs when we restored every column.

The [position intervention](reports/cognition.md#do-the-refitted-down-projections-change-when-search-starts) shows why a partial intervention can be misleading. In the diagnostic computation, the refitted file preferred a web prefix on one missing measurement. Restoring the original columns in narrow layers only at positions before the last prompt token kept that start and gained six. Applying the change at every position gave zero. No variant preferred a web prefix when the measurement was supplied. The reloaded files must complete the entire command and reach a decision for credit.

At 2.08B, keeping the original down columns also produced zero short searches and no correct reading controls. On [32 premise pairs](reports/cognition.md#does-a-better-response-to-the-premise-predict-which-answers-survive) with 768 tokens, the 2.08B file retained two of 31 teacher successes versus one with the refit. The 2.69B file without refitting retained 17. These tests rule out the refit as the sole cause of the losses.

### Can later cuts correct earlier errors?

**Accounting for earlier errors helped the internal measurement. Matching those errors to the right example had no clear advantage.** Every file retained 4,864 feed-forward channels per layer from the same 3.22B student. They each contain 2,386,197,504 parameters in 1,413,442,464 bytes. We used the same budget of 256 exchanges per layer, packed each layer at three bits, and passed its output into the next layer.

| Earlier error used when selecting channels | Relative error on 32 premise pairs | Searches /192 | Reading /48 | Teacher reads retained /33 |
|---|---:|---:|---:|---:|
| Same example | 1.2543 | 0 | 22 | 21 |
| Ignored | 1.2857 | 0 | 23 | 22 |
| Other example in the same group | 1.2459 | 0 | 22 | 21 |

On the [paired measurement](reports/cognition.md#can-the-next-cut-compensate-for-earlier-quantized-cuts), the same-example method reduced error by 2.44% relative to ignoring earlier errors. The descriptive 95% interval was +0.25% to +4.55%. Against a different example from the same group the reduction was −0.68%, with an interval of −2.01% to +0.72%. This fails the prediction that using the right example would beat both controls. Relative to the earlier joint selection file, the reduction was 12.11%.

All three files missed every one of the short-budget teacher's 47 searches. The [two catalogs](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) allowed 24 tokens per reply. The servers allocated 3,251.2 MiB per file. Batched evaluation of both catalogs took 7.3, 7.9 and 7.3 seconds respectively, summing reported times and excluding loading. These are models before tool-specific edits.

**The internal score led us toward the poorer file.** On [56 further reasoning pairs and twelve games](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games), the teacher solved 48 pairs and won all twelve games. Every model received 768 tokens per question or turn.

| Selection at 2.39B | Pairs solved /56 | Teacher pairs kept /48 | Teacher pairs missed | Games won /12 |
|---|---:|---:|---:|---:|
| Earlier joint selection | 13 | 12 | 36 | 1 |
| Same example | 5 | 4 | 44 | 0 |
| Ignored | 3 | 3 | 45 | 0 |
| Other example | 4 | 4 | 44 | 1 |

The same-example file lost ten teacher pairs and gained two relative to joint selection. The eight-pair gap favored joint selection by four to twelve pairs in the descriptive 95% interval. Both files have the same deployment size. The earlier search selected channels from intact inputs at 2,176 positions. The three later searches saw the effect of earlier cuts at 200 decision positions. A [crossed comparison](ACTIVATIONS.md#do-later-cuts-need-intact-inputs-or-more-positions) separates input source from how we sample positions.

### Does the best internal score identify the best cut?

**The internal score ranked both sampling choices backwards on this reasoning panel.** We narrowed the same 3.22B student to 2.39B parameters in four ways. The first choice was whether to select later channels from the intact model or after applying earlier cuts. The second was whether to observe 200 positions near decisions or 2,176 positions spread across the same 136 sequences. All four files use 1,413,442,464 bytes.

| Inputs when choosing channels | Positions | Response error ↓ | Teacher pairs kept /48 | Grid /8 | Other /40 | Games /12 |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 200 | 1.2694 | 4 | 2 | 2 | 0 |
| Intact | 2,176 | 1.4272 | 12 | 8 | 4 | 1 |
| Earlier cuts | 200 | 1.2857 | 3 | 1 | 2 | 0 |
| Earlier cuts | 2,176 | 1.4040 | 8 | 6 | 2 | 1 |

The [deployment measurements](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) show a 23.95% file reduction from 1,858,489,248 bytes. The parent has 3,221,978,112 active parameters and stores 3,244,981,248 including padding. All four cuts have 2,386,197,504 parameters. Server buffers fell from 3,689.8 to 3,251.2 MiB. Batched reasoning and game times were 173.2, 171.4, 171.7 and 192.8 seconds in table order, versus 192.2 for the parent. The runs generated different numbers of tokens.

The [activation comparison](reports/cognition.md#should-channel-selection-use-inputs-from-the-intact-model) measures how much the final response to changing a premise differs from the intact student on 32 separate pairs. Lower is closer. Broader sampling increased this error by 12.43% with intact inputs and 9.20% with earlier cuts. The earlier cuts changed 7,094 and 8,139 channel choices respectively at the two sample counts.

The [paired reasoning comparison](reports/cognition.md#do-internal-errors-and-autonomous-behavior-favor-the-same-cuts) gave each file 768 tokens per question or turn. With intact inputs, broader sampling gained nine teacher pairs and lost one. With earlier cuts, it gained six and lost one. The descriptive 95% intervals for the net gains were +4 to +12 and +1 to +9. These comparisons reuse the Fresh panel that motivated the experiment.

We separated the grid tasks after seeing the results. Grid problems accounted for six of the eight additional pairs with intact inputs and all five with earlier cuts. On the other skills the changes were +2 (−1 to +5) and 0 (−3 to +3). All four files lost every teacher success in ordering, logic and riddles. The intact student kept 30 teacher pairs and won 11 games. Even the best cut lost 18 of those 30 pairs.

These eight pairs ask for a final coordinate after a sequence of moves. The separate rule-induction task asks for a transformation of a grid of digits. The [coordinate check](reports/cognition.md#do-internal-errors-and-autonomous-behavior-favor-the-same-cuts) found that every earlier route contributed a nonzero change on the requested axis. Adding the final move to the starting coordinate would have failed all eight pairs. All four cuts produced two valid integers on every pair. The final move increased by one between questions. The output increased by one on precisely the pairs each cut got right. This rules out a difference in integer formatting and leaves open how the models computed the route.

**None of the four files made a valid tool call in 240 episodes each.** The [short tool tests](reports/cognition.md#do-internal-errors-and-autonomous-behavior-favor-the-same-cuts) allowed 24 tokens per turn. With the evidence supplied, the files kept 20, 21, 22 and 25 of the teacher’s 33 reading successes in table order. No file qualifies for deployment.

The [location test](ACTIVATIONS.md#does-it-matter-where-we-sample-the-same-200-positions) changes the sample positions while holding the count at 200. Only 12 positions overlap with the original decision sample. The [channel gain test](ACTIVATIONS.md#can-each-surviving-channel-restore-part-of-the-deleted-signal) keeps the best cut’s channel identities fixed and changes how strongly those channels contribute.

### Did adjusting channel strength restore the signal?

**The fit using matched premise changes missed its prediction.** We froze the channels in the 2.39B joint cut that kept twelve teacher pairs. At each layer, we fitted one multiplier per retained channel to reproduce more of the intact 3.22B student’s output. We stored the multipliers in existing weight scales. All three files still have 2,386,197,504 parameters in 1,413,442,464 bytes.

| Fit | Calibration error on answer changes | Calibration error on tool changes | Separate response error | Searches /192 | Teacher readings /33 |
|---|---:|---:|---:|---:|---:|
| Untreated cut | 100% | 100% | 1.4272 | 0 | 21 |
| Ordinary activations | 100.26% | 100.03% | 1.4071 | 0 | 21 |
| Matched changes | 92.69% | 85.94% | 1.4434 | 0 | 21 |
| Mismatched changes | 99.57% | 86.48% | 1.4234 | 0 | 21 |

The [measurement by layer](reports/cognition.md#can-we-restore-a-channels-contribution-at-the-same-size) uses the same matched changes for all fits. The percentages compare squared local error to the untreated cut. On 32 separate premise pairs the matched fit had lower final response error on only seven pairs against the ordinary fit and ten against the mismatched fit. The matched fit increased overall error by 2.58% and 1.40% respectively. Each file answered immediately on all 240 short tool and reading requests.

In [longer runs](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games), the ordinary fit retained eight of 48 teacher pairs, including seven coordinates. Against the untreated cut, it gained one and lost five. The matched fit retained ten, eight coordinates and two supplied-evidence pairs. It gained two and lost four relative to the untreated cut, for a net change of −2 with a descriptive 95% interval from −6 to +2. The mismatched control also kept ten, including seven coordinates, two arithmetic pairs and one rule. It gained two and lost four, with an interval from −7 to +3. All three fits lost the only game the untreated cut had won. Matching the premise changes showed no overall advantage over mismatching them.

**Did the file accurately represent the intended edit?** The [audit of all 126,464 up rows per file](reports/cognition.md#how-closely-did-the-packed-rows-follow-a-common-multiplier) bounds relative error at about 0.12% on decoded weights and 0.26% in the BF16 activation experiment. For the matched fit, disagreement between the activation intervention and the reloaded file reached 0.8251 times the intact model’s response to changed premises. These quantities measure different things. We predicted that storing the gains in packed weights would introduce more disagreement at the output than moving the multiplier across the gate. The [layer replay](reports/cognition.md#where-does-the-response-start-to-diverge) contradicted that prediction for every fit.

| Fit | Move across gate | Fold into BF16 weights | Store scales in GGUF | Entire change |
|---|---:|---:|---:|---:|
| Ordinary | 0.8391 | 0.8303 | 0.8321 | 0.8389 |
| Matched | 0.8261 | 0.8204 | 0.8166 | 0.8251 |
| Mismatched | 0.8430 | 0.8349 | 0.8259 | 0.8293 |

Each entry divides the disagreement between two implementations by the size of the intact response to changed premises. The first three columns compare consecutive implementations. Their effects can cancel. Even the change in multiplication order, which needs no file conversion, produced a substantial difference. We cannot use a precise match in the stored coefficients to infer that the deployment will reproduce the activation experiment.

### Can we move a search skill to the better reasoning file?

**A literal copy would send about one in seven weight changes in the wrong direction.** The [common gain file](INQUIRY.md#can-we-recover-reading-without-giving-up-search) completed 26 of 192 short searches. The joint cut completed none, but kept twelve reasoning pairs on Fresh. Both descend from the same 3.22B checkpoint. We traced the 24,013 sparse changes in seven output projections back to their parent channel IDs and mapped them into two independently packed 2.39B files.

| Recipient | Edits on shared channels | Fit in both directions | Moved columns among those edits | Reversed by copying codes | Corrected cosine | Literal cosine |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 23,874 | 23,039 | 15,501 | 3,447 | 0.9824 | 0.7467 |
| Intact decisions | 23,659 | 22,947 | 16,458 | 3,177 | 0.9809 | 0.7622 |

The stored three-bit integer is multiplied by a signed step. Repacking changes both the channel’s position and sometimes the sign of its step. The [corrected transfer](reports/cognition.md#can-the-same-search-edits-move-to-different-channel-selections) accounts for both. Cosine measures alignment of the decoded edits on the retained entries, with one indicating the same direction. Random signs gave −0.0157 and −0.0120. We verified all eight physical files at 2,386,197,504 parameters and 1,413,442,464 bytes each, including controls with only the donor’s final normalization. The [search results](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) and [reasoning tests](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) are separate checks of whether that alignment preserves behavior.

**The corrected edit brought back some searches in both files.** The two unedited recipients completed zero. Both controls using random signs and both using the final normalization alone also completed zero. The models had 24 tokens per turn and made their own calls against two frozen catalogs. A search requires the shortest correct sequence of requests followed by a decision supported by the right card number and measurement.

| Recipient and edit | Correct first request /192 | Searches /192 | Also solved by donor /26 | Teacher 24 kept /47 | Teacher 768 kept /188 | Reading /48 |
|---|---:|---:|---:|---:|---:|---:|
| Donor | 108 | 26 | 26 | 11 | 26 | 22 |
| Joint before transfer | 0 | 0 | 0 | 0 | 0 | 22 |
| Joint, literal | 12 | 5 | 1 | 3 | 5 | 28 |
| Joint, corrected | 45 | 11 | 6 | 9 | 11 | 24 |
| Intact decisions before transfer | 0 | 0 | 0 | 0 | 0 | 21 |
| Intact decisions, literal | 40 | 4 | 2 | 1 | 3 | 25 |
| Intact decisions, corrected | 107 | 25 | 11 | 6 | 24 | 14 |

The corrected edit kept six more of the deliberating teacher’s searches than literal copying in Joint and 21 more in Intact decisions. Exploratory 95% intervals grouped by the twelve target months were −1 to +15 and +14 to +28. Both recipients share ancestry and questions. Reading fell by four and eleven relative to literal copying. Only one and two of the teacher’s 93 successful pairs survived both comparison directions.

**Where did the 107 correct starts go?** On Intact decisions, 21 repeated the first request when a different second lookup was necessary. Five missed that second lookup in another way. Of the 81 that obtained all required evidence in order, 34 requested more, 21 gave a wrong decision or supporting detail, one gave an invalid or incomplete response and 25 finished correctly. On the 48 reading controls, the same file made nine unnecessary initial requests. This is a reason to measure starting, continuing and stopping separately in the next intervention.

**What did the searches cost in reasoning?** At 768 tokens, the teacher solved both versions of 48 of 56 fresh problems and won 12 games. The original 3.22B student retained 30 of those pairs and 11 games. All four files below share the same 1.41 GB budget. Each row tracks the same teacher successes. The intervals are exploratory paired 95% intervals within skills.

| Version | Pairs before | Pairs after | Gained | Lost | Net change and interval | Games before | Games after |
|---|---:|---:|---:|---:|---|---:|---:|
| Joint | 12 | 8 | 0 | 4 | −4 (−8 to −1) | 1 | 0 |
| Intact decisions | 4 | 5 | 3 | 2 | +1 (−3 to +5) | 0 | 1 |

Joint lost both arithmetic pairs, one coordinate pair and its only supplied-evidence pair. It kept seven coordinate pairs and one rule. Intact decisions lost its arithmetic and supplied-evidence successes. All five remaining pairs were coordinates. Neither file kept a teacher success in logic, ordering or word riddles. The one-pair increase in Intact decisions is inconclusive.

The unedited 3.22B file uses 1.86 GB and 3,689.8 MiB of server buffers. These 2.39B files save 24% on disk and use 3,251.2 MiB of buffers. Joint took 171.4 seconds before and 167.0 after the transfer for the batched evaluation. Intact decisions took 173.2 and 167.7 seconds. Run times include games, exclude loading and depend on the number of generated tokens. They do not establish a latency gain. The [restoration test](ACTIVATIONS.md#when-should-the-model-stop-searching) restores 5,757 changes in Joint and 5,734 in Intact decisions, comparing teacher guidance with reversed answers and random choices.

### Can we undo just the changes that cause unnecessary searches?

**The proposed rule failed in both 2.39B recipients.** We restored a quarter of the transferred weight changes without changing either model's size. We chose entries using the sensitivity of verified 120B replies to those weights. For the reversed control we kept the same replies but exchanged the targets for continuing and stopping. The random control restored the same number of similarly sized changes within each layer.

| File | Check actions /84 | Correct first request /192 | Searches /192 | Both directions /96 | Teacher 24 retained /47 | Teacher 768 retained /188 | Reading /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint before | 46 | 45 | 11 | 1 | 9 | 11 | 24 |
| Joint selective | 45 | 57 | 8 | 0 | 6 | 8 | 24 |
| Joint reversed | 46 | 46 | 7 | 0 | 5 | 7 | 26 |
| Joint random | 32 | 10 | 4 | 0 | 2 | 4 | 29 |
| Intact decisions before | 38 | 107 | 25 | 2 | 6 | 24 | 14 |
| Intact decisions selective | 24 | 2 | 0 | 0 | 0 | 0 | 23 |
| Intact decisions reversed | 24 | 1 | 0 | 0 | 0 | 0 | 22 |
| Intact decisions random | 38 | 34 | 4 | 0 | 1 | 2 | 26 |

Check actions count correct first-token categories with a supplied history on six development exhibits. The other columns score [autonomous trials](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) with 24 tokens per turn on two different catalogs. Both directions requires a correct search for each inequality. The selective Joint edit gained one and lost four of the longer-budget teacher’s successes. Its net change against reversed targets was +1 with a descriptive 95% interval from −2 to +4 over twelve target months. Intact decisions lost all 24 shared successes and the one additional search the longer-budget teacher had missed. More correct readings accompanied a collapse in requesting evidence.

**Matching the histories exposed two different problems.** On 15 Joint cases where both versions retrieved the same first record and needed another, correct second requests rose from six to nine. On 34 where both versions obtained all required evidence, immediate answer attempts fell from 20 to 14 and correct answers from ten to eight. Only one Intact decisions case reached complete evidence in both versions. The first request failed on 190 of 192 trials after selective restoration. We cannot attribute its search decline to a stopping rule.

The [activation exchanges](reports/cognition.md#which-transferred-weights-help-the-student-stop-searching) showed a larger average effect for changing the observation than for reversing the comparison in both splits and both recipients at only one of seven layers, layer 5. The check differences were +0.0078 for Joint and +0.0156 for Intact decisions. The intervals were −0.0156 to +0.0365 and +0.0052 to +0.0260. Each uses six exhibits. The layers were inspected together and the two recipients share ancestry. These data do not establish a general stopping mechanism.

The [physical sorting test](ACTIVATIONS.md#can-we-keep-the-scales-of-important-surviving-weights) keeps the selected channels fixed and measures whether putting active channels back into their original quantization groups protects the computation. Independent reasoning and games remain required for each file.

### Did sorting the same surviving weights protect their computation?

**Sorting reduced the packing error in all 26 layers, but changed the final response more than the original cut did.** We kept exactly the same 6,144 channels per layer in four 2.69B files. Each contains 2,692,905,984 parameters in 1,572,387,744 bytes, with 3,407.9 MiB of server buffers.

The [scale experiment](ACTIVATIONS.md#can-we-keep-the-scales-of-important-surviving-weights) keeps channels in their old positions within the highest-energy blocks and fills the holes with the remaining survivors. We tried this order with fresh encoding, then let each group of weights keep its original scales when that reduced error. Of 159,744 retained channels, 124,147 stayed at the same position within their block. We reused the old scales for 48.44% of the groups. The random control chose the blocks to preserve at random and used the same rule for storing their scales.

| File | Packing error | Error including removal | Final premise error | Searches /192 | Teacher searches /47 | Reading /48 |
|---|---:|---:|---:|---:|---:|---:|
| Individual, original order | 0.08058 | 0.28675 | 1.36456 | 15 | 12 | 28 |
| Sorted, fresh encoding | 0.06454 | 0.28288 | 1.37777 | 7 | 7 | 28 |
| Sorted, preserve scales | 0.05848 | 0.28192 | 1.40322 | 11 | 10 | 28 |
| Random blocks, preserve scales | 0.07019 | 0.28437 | 1.38719 | 0 | 0 | 28 |

On separate inputs, packing error fell 27.43% versus the original order, 9.39% versus fresh encoding of the same order and 16.68% versus the random control. Most local damage was already present before packing. Removing the same channels without encoding caused 0.27565 relative error. Including removal, the best local reduction versus the original was 1.68%. Across the whole network, only eight of 32 premise pairs had lower error than the original order. Normalized response error rose by 2.83% with an exploratory paired 95% interval from 0.76% to 5.45%.

The error components barely cancelled. In the original order, channel removal contributed 92.41% of the combined squared error, packing contributed 7.90% and their interaction subtracted 0.30%. After sorting and preserving scales the corresponding contributions were 95.60%, 4.30% and +0.10%. These shares describe projected outputs on fixed inputs. They cannot identify the cause of an individual wrong answer.

The [stand-alone trials](reports/cognition.md#does-keeping-the-original-scale-groups-help-a-physical-cut) used 24 tokens per turn for every file and the 120B teacher. Preserving scales kept all seven teacher searches completed by fresh encoding of the same order and added three. Against the original order it lost two and gained none. It retained exactly the same 26 of the teacher’s 33 readings as the original order. The four files took 9.7, 7.9, 8.4 and 7.5 seconds respectively in table order for both batches without loading. Different numbers of calls make those times unsuitable for estimating per-token speed.

**On [reasoning and games](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) the sorted file gained four teacher pairs and lost three versus the original order.** The interval for the net gain of one was −4 to +6. Relative to the intact 3.22B parent, the sorted file gained one teacher pair and lost nine. The interval for the net loss of eight was −13 to −3. The 120B teacher solved 48 of 56 pairs, with 768 tokens per question or game turn.

| Teacher successes | Teacher | Intact 3.22B | Original order 2.69B | Sorted 2.69B |
|---|---:|---:|---:|---:|
| Arithmetic | 7 | 7 | 6 | 6 |
| Ordering | 8 | 7 | 2 | 3 |
| Coordinates | 8 | 8 | 8 | 8 |
| Supplied evidence | 8 | 6 | 4 | 4 |
| Logic | 8 | 0 | 0 | 0 |
| Riddles | 8 | 1 | 0 | 0 |
| Rule induction | 1 | 1 | 1 | 1 |
| Pairs retained | 48 | 30 | 21 | 22 |
| Games won | 12 | 11 | 0 | 2 |

The [game records](reports/cognition.md#which-game-actions-failed) distinguish understanding the order from submitting a valid move. The sorted file gave the right sequence with forbidden separators in eight additional games. It gave one wrong sequence and failed one second test. Those ten games remain losses. The sorted file used 61,175 question tokens and took 175.9 seconds for the batch including games, versus 62,246 tokens and 180.9 seconds before sorting. Load time is excluded. The reasoning comparisons with the same-order and random controls are pending.

### Did the sorting result repeat at 2.39B?

**The reduction in packing error repeated. The benefit to final responses did not transfer reliably.** The narrower files have 4,864 feed-forward channels per layer, 2,386,197,504 parameters and 1,413,442,464 bytes. We used the same sorting rule and calibration prompts as at 2.69B. The [paired check](reports/cognition.md#did-sorting-help-on-the-same-layers-and-premise-pairs-at-both-widths) compares exact layer and prompt identities. Positive numbers below mean less error than the original channel order. Final error measures the distance from the intact model’s change in hidden activations when a premise changes. It does not score generated answers.

| File | Lower packing error | Packing reduction | Reduction including deletion | Lower final error | Final reduction | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B | 26/26 | 27.43% | 1.68% | 8/32 | −2.83% | −5.45% to −0.76% |
| 2.39B | 23/26 | 16.62% | 0.38% | 14/32 | +0.99% | −0.93% to +3.16% |

Across widths, packing error fell in the same 23 layers. Including deletion, only 16 layers improved at both widths. The final response to a changed premise improved on three of the same 32 pairs and worsened on thirteen. On the other sixteen the direction depended on width. These models share a parent and prompts. A transfer claim across independent model families requires another test.

In the sorted 2.39B file, removing channels accounted for 96.88% of combined squared error, packing accounted for 2.91% and their interaction added 0.21%. The [scale repair](ACTIVATIONS.md#can-agreement-across-tasks-repair-a-sorted-file) tests whether surviving channels can replace part of the deleted signal using the scales already stored in each file.

All four 2.39B files completed zero of 192 searches at 24 tokens per turn. The 120B teacher completed 47. With the evidence supplied, the sorted file retained 27 of the teacher’s 33 correct readings. It kept all 24 teacher successes of the original order and added three. The random block control retained 28. This result gives no reason to prefer the sorting rule for reading.

Each 2.39B file used 3,251.2 MiB in reported server buffers. The combined search and reading batches took 7.2 to 7.3 seconds per file, excluding loading. The 2.69B files used 3,407.9 MiB. These are local GB10 measurements. Peak memory and timing on a Mac remain open.

On the same 768-token reasoning panel the sorted 2.39B file kept six teacher pairs, up from five before sorting. It gained three and lost two, with an interval of −3 to +5 on the net gain. It kept five coordinate pairs and one arithmetic pair. It kept none of the teacher’s ordering, evidence, logic, riddle or rule-induction pairs. It lost the only game won before sorting. It used 63,516 question tokens and took 203.5 seconds for the full batch including games, excluding loading.

### Did the scale repair save the same teacher decisions?

**The repair kept all 26 teacher-solved readings that the sorted 2.69B model got right and added three. It also lost four of that model’s ten successful teacher searches and gained none.** These were independent runs of verified files at 24 tokens per turn. The 120B teacher completed 47 of 192 searches and 33 of 48 supplied readings at the same limit.

We fitted the missing signal twice, once on 64 reasoning prompts and once on 72 tool prompts. When the fits agreed on which direction to adjust a scale, we used the smaller change. We edited 989,945 two-byte scales across 26 layers. For controls we used a mean correction with the same change norm per output row and a rotation that moved each agreed correction to another block. No other bytes changed. Each file contains 2,692,905,984 parameters in 1,572,387,744 bytes.

| File | Local error | Final error | Searches /192 | Teacher searches /47 | Reading /48 | Teacher readings /33 |
|---|---:|---:|---:|---:|---:|---:|
| Sorted baseline | 0.28192 | 1.40322 | 11 | 10 | 28 | 26 |
| Agreed changes | 0.27717 | 1.35521 | 6 | 6 | 31 | 29 |
| Matched mean | 0.27666 | 1.36467 | 7 | 6 | 30 | 28 |
| Rotated | 0.28657 | 1.37276 | 6 | 6 | 29 | 27 |

The [activation check](reports/cognition.md#does-agreement-across-tasks-protect-a-sorted-model) measured projected output error at fixed inputs, then the change in final hidden activations when a premise changed. The agreed edit reduced final error on 22 of 32 pairs versus the sorted file. The reduction was 3.42% with a paired 95% interval from 1.50% to 5.54%. Against the matched mean and rotation the reductions were 0.69% and 1.28%. Both intervals included zero. The mean achieved lower local error than the agreed edit.

Sorting itself had increased final error. Starting the comparison before sorting, the combined change reduced final error on 16 of 32 pairs and increased it on the other sixteen. The overall reduction of 0.68% had an interval from −0.71% to +2.10%. Most of the apparent 3.42% improvement reversed the earlier damage.

Exchanging the correction with the opposite premise increased local squared error in 25 of 26 layers. The total effect was tiny, just 0.87 parts per million of the unedited squared error. This comparison gives little evidence that the local repair depends on the changed premise. The files used 3,407.9 MiB of reported buffers, and the tool and reading batches took between 8.0 and 8.4 seconds excluding loading. In the [768-token evaluations](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games), the repair kept 20 of 48 teacher pairs, down from 22. It gained two and lost four, with a net interval from −6 to +3. Both files won two of twelve games, sharing one win. The repaired file used 60,547 question tokens. The batch including games took 172.9 seconds without loading.

### Did the same repair help at 2.39B?

**The reading gain reversed.** At 24 tokens per turn, the agreed edit kept 24 of the sorted file’s 27 correct teacher readings, lost three and gained none. The 120B teacher solved 33. All four files completed zero of 192 searches. Each uses 2,386,197,504 parameters, 1,413,442,464 bytes and 3,251.2 MiB of reported buffers. The tool and reading batches took 7.2 to 7.4 seconds excluding loading.

| File | Local error | Final error | Readings /48 | Teacher readings /33 |
|---|---:|---:|---:|---:|
| Sorted baseline | 0.38147 | 1.37408 | 29 | 27 |
| Agreed changes | 0.37016 | 1.35681 | 26 | 24 |
| Matched mean | 0.36914 | 1.36755 | 31 | 29 |
| Rotated | 0.38534 | 1.33008 | 22 | 21 |

The agreed correction improved final activation error by 1.26% against the sorted file and by 2.23% against the original order. Both intervals included zero. It had 2.01% higher error than the rotation, with a paired 95% interval from 0.66% to 3.43% higher. That rotation had the worst local error, the lowest final error and the weakest reading performance. The mean retained all 24 teacher readings kept by the agreed edit and five more.

On [fresh reasoning tasks](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games), the 2.39B repair kept six of the teacher’s 48 pairs. The sorted file also kept six. Only four were the same. Each file solved five coordinate pairs and one arithmetic pair and won zero of twelve games. The net difference had a paired 95% interval from −4 to +4 pairs. With the same 768-token allowance per question or turn, the repaired file used 63,543 question tokens and took 190.5 seconds for the batch including games, excluding loading. The intact 3.22B student retained 30 teacher pairs and won eleven games.

The [cross-width comparison](reports/cognition.md#does-agreement-across-tasks-protect-a-sorted-model) found that rotating changes to the wrong groups increased local error in the same 24 of 26 layers at both widths. Yet it lowered final activation error on 16 of the same 32 premise pairs. A smaller distance to the intact model can arise either from moving in the correct direction or from shrinking a response that points in the wrong direction. The current distances alone cannot distinguish these possibilities.

### When does a weaker response look like a better one?

**The rotated changes at 2.39B lowered activation error mainly by reducing the size of the response. This repeated on both separate panels.** We took each pair of opposite questions, subtracted their final hidden activations before generation, then compared that difference with the corresponding difference in the intact 3.22B model. When a response points in the wrong direction, making it smaller can reduce the distance even if the angle gets worse.

The [paired measurements](reports/cognition.md#does-a-smaller-error-mean-better-alignment-with-a-changed-premise) reproduce the original 32 distances and use the exact prompts of two additional reasoning panels. Each row compares the rotated scales with the sorted file. The three effects are percentage points of the sorted file’s **squared** error. Positive values mean less error. Rounding can affect the sum.

| Panel | Pairs | Effect of size | Effect of direction | Total reduction | Lower error | Lower error and worse direction |
|---|---:|---:|---:|---:|---:|---:|
| Original | 32 | +7.03 | −0.73 | +6.30 | 25 | 14 |
| Fresh | 56 | +4.71 | −0.66 | +4.05 | 38 | 18 |
| Repeat | 56 | +4.42 | About zero | +4.41 | 47 | 21 |

On each panel the size contribution exceeded the direction contribution. The paired 95% intervals for that difference were 5.35 to 10.42, 3.44 to 7.03 and 1.57 to 7.04 percentage points. The intervals for direction alone included zero in all three cases. This supports the [specific prediction about the 2.39B rotation](ACTIVATIONS.md#does-a-smaller-activation-error-reflect-a-better-response-to-evidence). At 2.69B the rotation lowered squared error on the original panel but raised it by 0.99% and 1.11% on the other two. The finding is specific to the smaller cut.

The 2.69B agreement repair also shows why a decision check remains necessary. The two teacher pairs gained on Fresh both had lower activation error. So did one of the four pairs lost. Closer alignment to the parent accompanied one gain and two losses. These small counts do not support choosing weights from direction alone.

### Did the teacher’s choices identify useful weight changes?

**The result depended on the width of the model.** The [teacher-guided test](ACTIVATIONS.md#can-the-teacher-decide-which-fitted-scales-to-keep) ranks proposed adjustments by their predicted effect on 30 pairs of teacher decisions. We grouped changes of similar magnitude in the same layer and took the higher-ranked, lower-ranked or randomly chosen adjustment from each pair. All three exports altered the same number of groups at each width, with unchanged file sizes.

The [measurements after reloading](reports/cognition.md#can-paired-decisions-guide-the-transfer-of-scale-changes) use 30 different pairs. The model sees only the answer prefix common to both alternatives. A pair requires the teacher’s token to beat the opposite token for both questions. Searches and readings require full correct replies at 24 tokens per turn. Counts in the last two columns use only cases solved by the teacher at that limit.

| File | Token pairs /30 | Teacher searches /47 | Teacher readings /33 |
|---|---:|---:|---:|
| 2.69B sorted | 9 | 10 | 26 |
| 2.69B higher | 7 | 3 | 26 |
| 2.69B lower | 7 | 11 | 28 |
| 2.69B random | 8 | 8 | 26 |
| 2.39B sorted | 9 | 0 | 27 |
| 2.39B higher | 10 | 0 | 28 |
| 2.39B lower | 6 | 0 | 22 |
| 2.39B random | 7 | 0 | 25 |

The higher-ranked 2.39B edit kept all nine original pairs and all 27 original teacher readings. Its one extra pair and one extra reading are weak evidence. It completed zero searches even though it preferred both teacher tokens in seven of twelve database or web pairs. At 2.69B the higher-ranked edit lost three token pairs and gained one. Its three teacher searches were a subset of the ten original successes. None of the six new files passed any of the six paired logic choices. We have no evidence of conservation from this ranking.

### What did the student choose when it could give any answer?

**Every one of the eight files gave a verdict on all 24 prompts that needed a database or web request.** The [free reply comparison](reports/cognition.md#do-the-teacher-token-choices-survive-a-free-reply) uses the same 60 held-out prompts as the two-token comparison. The two verbs differed on the first token. The diagnostic never compared them to the verdict tokens. All the apparent command choices disappeared under free generation. This failure concerns the 24 matched prompts. It does not imply that none of these files can search on other catalogs.

On the 2.39B higher-ranked file, only two of the ten pairs that passed the token comparison produced both complete replies. One more pair passed only in free generation. At 2.69B the higher-ranked file kept five complete pairs, the same count as the sorted file.

On a separate set of 144 initial actions, the 2.69B higher-ranked replay differed from the original multi-turn run on three parsed arguments. The lower-ranked replay differed on five arguments and four action types. None of these differences arose from reply length alone. We cannot assume a replay recreates the exact earlier trajectory.

### Can the student request evidence and then stop?

**Editing two vocabulary rows helped both students begin a request. Neither file preserved independent searches and reading.** The [matched update](reports/cognition.md#do-two-tied-verb-rows-work-after-the-student-rereads-the-question) used twelve training questions with three versions of the available evidence. Each version required a verdict, a database call or a web call. We changed only the first token row of each tool verb. Those same rows also read the instructions. Each packed file stayed the same size.

On twelve separate questions we tested whether the correct first token beat every other token on both requests. The original files each scored zero of twelve pairs. The matched edit reached ten at both widths. Averaging the update across evidence conditions scored two at 2.69B and zero at 2.39B. Exchanging the two requests scored zero at both widths. This pattern repeated at two widths of one model family. These questions use familiar wording.

| Student | Complete database commands /12 | Complete web commands /12 | Complete pairs /12 |
|---|---:|---:|---:|
| Sorted 2.69B | 0 | 0 | 0 |
| Matched 2.69B | 12 | 2 | 2 |
| Sorted 2.39B | 0 | 0 | 0 |
| Matched 2.39B | 3 | 0 | 0 |

The pooled controls completed eight database commands at 2.69B and one at 2.39B. Neither completed a web command. Neither reversed control completed any request. The advantage on full pairs appeared at 2.69B only.

We also [supplied the first token or the whole verb](reports/cognition.md#can-the-student-finish-a-request-after-the-verb) to the original files. Both interventions produced twelve correct database calls and three correct web calls at 2.69B. Neither produced any exact command at 2.39B. The signed logic model at 2.69B showed the same pattern as the sorted model. These trials ran one request at a time after concurrent attempts failed to reproduce the original tokens. The two sorted files have different retained channels as well as different sizes.

| Independent MCP trials | Right first request /192 | Finished searches /192 | Teacher searches kept /47 | Teacher readings kept /33 |
|---|---:|---:|---:|---:|
| Sorted 2.69B | 15 | 11 | 10 | 26 |
| Matched 2.69B | 41 | 6 | 5 | 25 |
| Sorted 2.39B | 0 | 0 | 0 | 27 |
| Matched 2.39B | 0 | 0 | 0 | 25 |

The matched 2.69B file gained two teacher searches and lost seven. On 27 searches it retrieved all required evidence and asked again. These extra calls account for most failures after a correct start. The [turn experiment](ACTIVATIONS.md#does-restoring-the-old-rows-after-one-turn-prevent-repeated-searches) restores the original two rows after the first turn, including on cases where a second call is necessary.

### Does restoring two rows after the first turn help?

**Yes, on the two familiar search catalogs at 2.69B.** We loaded the sorted file and tried four schedules in a [single llama.cpp process](reports/cognition.md#does-switching-off-the-request-edit-prevent-unnecessary-lookups). The schedule sees the turn number alone. Every question gets up to three turns, with 24 tokens per turn. The 120B teacher solved 47 searches and 33 reading controls at this budget.

| 2.69B schedule | Right first request /192 | Extra call after obtaining evidence | Finished searches /192 | Teacher searches kept /47 | Teacher readings kept /33 |
|---|---:|---:|---:|---:|---:|
| Original | 15 | 0 | 10 | 9 | 26 |
| Edited throughout | 42 | 27 | 6 | 5 | 25 |
| Edited on first turn only | 42 | 4 | 23 | 16 | 25 |
| Edited after first turn only | 15 | 12 | 3 | 3 | 26 |

The two schedules using the edit at the start generated identical opening replies, token for token. Restoring the original after the first turn cut extra calls from 27 to four. The 42 correct starts then led to 23 complete searches, fourteen wrong answers, four extra requests and one invalid reply. This isolates the effect of changing the follow-up turns. The independent server in the previous table differs slightly because the runtime and batching changed.

**How repeatable is the gain?** Against Original the first-turn schedule gained thirteen searches and lost none. Seven gains were on teacher successes, covering six target months. The exploratory 95% interval for that net change was +3 to +12 teacher searches, resampling the twelve months. Six of those seven came from the second catalog. Both catalogs have informed earlier experiments. The 2.39B student failed all 192 searches with every schedule.

**Which skill improved?** The [source breakdown](reports/cognition.md#can-the-model-choose-the-right-source-when-it-needs-two-lookups) shows that 22 of 23 successes needed only the web. The original action records reproduced exactly across the three files. The [control edits](reports/cognition.md#does-the-evidence-contrast-matter-on-the-first-turn) suggest why the overall score can mislead us.

| Opening at 2.69B | Card then web /96 | Card only /48 | Web only /48 | Total /192 | Kept from direct teacher /47 | Reading /48 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 10 | 10 | 9 | 28 |
| Matched | 1 | 0 | 22 | 23 | 16 | 27 |
| Averaged targets | 0 | 0 | 19 | 19 | 13 | 25 |
| Reversed targets | 10 | 0 | 3 | 13 | 6 | 28 |
| 120B at 24 tokens | 29 | 0 | 18 | 47 | 47 | 33 |
| 120B at 768 tokens | 94 | 46 | 48 | 188 | 47 | 48 |

Averaging the teaching targets retained four of the seven extra teacher searches. Reversing the targets helped two-step searches but lost all nine of the original student’s shared successes. The direct teacher itself failed every card-only task. With 768 tokens and a work field it solved 46 of 48. The matched student with short replies missed 165 of the longer teacher’s 188 search successes.

Each edited token appears once in all 528 opening prompts across the old and new tests. The [separate input and output tests](INQUIRY.md#did-the-model-read-the-tool-names-differently-or-choose-different-output-tokens) check whether the gain depends on how the model reads the instructions or how it writes its reply. A [one-row correction](INQUIRY.md#did-protecting-the-old-activations-protect-the-decisions) tests the evidence combination missing from the earlier fit.

The 2.69B student still missed 31 teacher searches and eight teacher readings. It lost one teacher reading that the original got right. In that case the original gave a valid verdict and the edited first turn produced a malformed reply. Every schedule that opened with the edit made this error. We have no evidence yet that the search gain carries over to new domains or preserves reasoning.

**How large is the switchable model?** The 2.69B file and its patch together occupy 1,572,392,784 bytes. The 2.39B file and patch occupy 1,413,447,504 bytes. These numbers include a single 5,040-byte patch per model and exclude the runner, tokenizer and evidence services. We exported the alternate rows separately for all six edits. For each we reproduced the exact hash of the entire edited file by streaming only the original and those two rows. The original deployments stay intact. The extra bytes preserve both settings without another model in memory.

The host structure holding both versions occupies 10,128 bytes. The 2.69B run used 3,632.05 MiB of CUDA buffers. Across both catalogs, generation took 19.86 seconds with the first-turn edit and 10.81 seconds with original weights. The edited run made more calls. Row checks and changes took 1.97 milliseconds in total. These single measurements exclude loading and MCP wait time.

### Did the search gain transfer to new evidence?

**Only for questions that needed a web lookup alone.** We froze the 2.69B edit before this [new test](ACTIVATIONS.md#will-the-two-row-edit-work-on-unseen-records). We used a different year of USGS observations, twelve new exhibits and new card assignments. Both wordings cover the same 120 searches and 24 readings, so they count as repeated measurements. The teacher and student each had 24 tokens per turn. The edit applied only during the first reply.

| Wording | Search /120 | Teacher /120 | Teacher searches kept | Missed | Reading /24 | Teacher readings kept /18 |
|---|---:|---:|---:|---:|---:|---:|
| Familiar, original | 16 | 51 | 16 | 35 | 18 | 18 |
| Familiar, edited | 22 | 51 | 19 | 32 | 18 | 18 |
| Reworded, original | 7 | 59 | 6 | 53 | 14 | 14 |
| Reworded, edited | 16 | 59 | 13 | 46 | 10 | 10 |

The edit added six searches under familiar wording and nine under changed wording. It lost no searches. Of those gains, three and seven were on teacher successes. The [descriptive 95% intervals](reports/cognition.md#does-the-first-turn-gain-survive-a-new-year-of-evidence) for net teacher gains ran from zero to seven and from two to thirteen, resampling six pairs of months. Rewording exposed four lost readings, all malformed replies on tasks the teacher solved. The interval for that change ran from eight lost to one lost. The edit fails our preservation test.

The [source breakdown](reports/cognition.md#does-the-edit-generalize-across-the-required-sources) localizes the failure. Under each wording the edited student solved none of 48 two-step searches and none of 24 card-only searches. With familiar wording it opened four card-only searches correctly, then asked for web evidence it already had in all four. The other wording produced no correct card-only openings. A web-only improvement leaves both problems open.

**How much did matching each action to its evidence add?** Pooling the demonstrations retained 17 of the teacher’s 51 successes under familiar wording and twelve of 59 after rewording. Matching added two and one respectively, with no losses on the teacher's searches. Both intervals include zero. Reversing the evidence association retained eleven and zero. Yet the reversed edit solved five of 48 two-step searches with familiar wording. None survived rewording. We cannot claim that the matched fit taught the intended two-step procedure.

### Did the model read the tool names differently or choose different output tokens?

**Both effects matter, and they interact.** The single model has separate runtime copies of two rows. One reads the instructions. The other scores possible replies. On the two earlier catalogs, we changed each copy separately and together, then restored the original rows. We [checked every other token score](reports/cognition.md#which-copy-of-the-tool-rows-changes-behavior) at the first prediction. Changing only the output copy left them bit-identical.

| 2.69B intervention | Correct starts /192 | Searches /192 | Teacher searches kept /47 | Teacher readings kept /33 |
|---|---:|---:|---:|---:|
| Original | 15 | 10 | 9 | 26 |
| Input only, first turn | 8 | 6 | 6 | 26 |
| Output only, first token | 43 | 21 | 14 | 23 |
| Both, first token | 41 | 19 | 15 | 25 |
| Both, first turn | 42 | 23 | 16 | 25 |

We predicted that changing the output alone on the first token would recover at least three quarters of the gain on teacher searches. It recovered five of seven, narrowly missing that threshold. Changing only the input lost three teacher searches. Adding the input change to the output edit for the whole first turn gained two teacher searches and two teacher readings over output alone, with no further losses. Even the best combination still lost one reading relative to the original.

Restoring just the output edit after a token or after a turn produced identical action records in all 240 cases. When both copies changed, the first tokens still agreed, but 28 action records differed between the two durations. This includes changes in reply length. The whole-turn edit gained one teacher search over the one-token edit. These results concern the earlier catalogs.

On the new records, changing the output alone at the first token recovered one of the three net teacher gains with familiar wording. It gained two and lost one. After rewording it recovered all seven gains but cost six teacher readings, compared with four lost when both copies changed for the first turn. The input edit alone cost seven teacher searches under familiar wording and one after rewording. The predicted three-quarter recovery held in only one of the three comparisons.

### What changed when we added one irrelevant card?

**The edited student stopped asking for the right record in eleven of sixteen cases.** We held the requested exhibit, threshold and displayed measurement fixed. We appended a third unrelated record to a list of two. The [matched test](reports/cognition.md#is-the-database-request-sensitive-to-wording-card-count-or-order) scores the first request only. Each column covers the same 24 questions with different evidence. Both missing requires requesting the correct exhibit before finding its measurement.

| Wording and display | Both missing | Only card missing | Only web missing | Read directly | Correct under all four |
|---|---:|---:|---:|---:|---:|
| Lesson, two cards | 16 | 22 | 4 | 18 | 1 |
| Lesson, three cards | 5 | 15 | 10 | 17 | 2 |
| Familiar, two cards | 0 | 4 | 12 | 18 | 0 |
| Reworded, two cards | 0 | 0 | 8 | 10 | 0 |

Changing familiar wording to the lesson wording gained sixteen requests with no losses when both records were missing. Appending the third card then lost eleven and gained none. Both effects occurred in all six pairs of months. The descriptive 95% intervals ran from twelve to twenty gains for wording and eight to fourteen losses for the extra card. The extra card also adds text and changes the position of the measurement, so this does not isolate counting.

There are two separate errors. First, changing the wording moved the model's preference toward the database even on questions that needed no lookup. Estimating that shift from readings on the other five month pairs reduced the mean absolute unexplained shift on 72 lookup prompts from 5.60 to 1.48 logits. This retrospective calculation never helped select a reply. Second, on reworded questions that needed only the card, thirteen replies started with the database token, yet none requested the right exhibit. Twelve named a distractor and omitted the target.

### Did the paraphrase fit improve tool decisions?

**None of the three fits passed the first test.** We fitted two packed rows using four phrasings, then [checked the first token](reports/cognition.md#does-fitting-paired-paraphrases-make-opening-decisions-more-reliable) on six separate exhibits. Holding the original input activations fixed, all three fits got all four evidence conditions right on sixteen of 48 question and phrasing combinations. Just three of twelve questions passed across all four phrasings. Extra weight on consistency across paraphrases gave no advantage over ordinary ridge or deliberately mismatched paraphrases.

Using the same rows to read the prompt and to score replies reduced the sixteen successes to zero for every fit. In the paired fit, correct database tokens when both records were missing fell from 40 of 48 to zero. The same fit chose the web token correctly on all 48 web-only cases. This is a reason to [test the output copy independently](ACTIVATIONS.md#can-separating-the-output-rows-recover-the-missing-requests) on whole searches. These measurements concern the first token on a small development split. They cannot establish a gain in reasoning or a reduction in model size.

In [full searches](reports/cognition.md#does-fitting-paired-paraphrases-make-opening-decisions-more-reliable), the paired fit with both copies changed failed all 192 earlier searches and 48 readings. On the new year it failed all 120 searches and 24 readings under each wording. Even the web-only requests failed despite the high rate of correct first web tokens in the smaller check. The original model reproduced its earlier responses after we restored both rows.

**Separating the copies did not recover reliable tool use.** In the [output-only trial](reports/cognition.md#can-the-output-rows-alone-restore-complete-searches) the student solved two of 48 two-step searches with familiar wording. Only one was a teacher success. Both disappeared under rewording. Reading recovered to sixteen of 24 and eleven of 24 under the two wordings, still below the original eighteen and fourteen. The output-only change lost every web-only success under both wordings, sixteen and seven respectively. We rejected this fit.

### Did protecting the old activations protect the decisions?

**No.** We added the combination missing from the first fit, a missing card and a measurement from the wrong month. We changed one database token row using twelve verified examples. We projected the update away from 408 hidden vectors where we wanted the existing score to stay fixed. On those vectors the largest database score change was below 0.000001 before packing. After quantization it was 0.12 logits, compared with 3.96 for the unconstrained update. The protected update needed about ten times the weight change.

On twelve other questions, we [scored the first token again](reports/cognition.md#does-adding-the-missing-evidence-state-recover-two-step-decisions) after loading the packed rows and rereading the prompts. A complete set requires the correct opening token under all four evidence conditions.

| 2.69B model | Both sources missing /12 | Complete sets /12 |
|---|---:|---:|
| Previous matched edit | 11 | 7 |
| Protected correction | 11 | 3 |
| Opposite correction | 3 | 0 |
| Unconstrained correction | 12 | 4 |

The protected correction already fell to three complete sets with the old input activations held fixed. The loss therefore survives removing the effect of rereading the prompt with changed weights. The earlier edit was already strong at choosing the first token on these examples, yet it finished no two-step searches on the unseen year. These examples share the training format.

**Did the correction recover full searches?** Under familiar wording on the new year, the protected correction completed six of 48 two-step searches, up from zero. Only one of the six was among the 23 solved by the teacher. The correction also lost one teacher-solved web search, leaving total overlap unchanged at nineteen of 51. The student solved 27 of 120 searches overall, up from 22.

After rewording the same cases, all six two-step successes disappeared. The student completed fifteen searches instead of sixteen and still missed 46 of the 59 teacher successes. On the previous catalogs, the protected correction raised the two-step total from one to six but added no teacher successes there and lost two teacher-solved web searches. It solved no card-only searches on any panel. Protecting the old activation scores did not preserve behavior.

### Did optimizing channel interactions help at the same size?

**Most of the gain in fitting the activations disappeared on separate prompts.** We built three [uniform student files](reports/cognition.md#can-channels-compensate-for-each-other-at-239b) with 4,864 channels at every layer. Each contains 2,386,197,504 parameters in 1,413,442,464 bytes. None uses an adapter or a projection refit.

Individual selection keeps the channels with the largest separate effects. Joint selection starts there, then exchanges channels when their combined removal does less damage. The control scrambles the signs used to predict that damage and exports the real unmodified signs. Each file preserves the original order of its surviving channels.

| File | Channels replaced | Squared calibration error reduction | Squared local error reduction on separate prompts after packing | Final premise error |
|---|---:|---:|---:|---:|
| Individual | 0 | – | – | 1.3877 |
| Joint | 6,640 | 13.00% | 0.58% | 1.4272 |
| Scrambled | 6,635 | −6.59% | −4.23% | 1.3883 |

On 32 separate premise pairs, the joint file preserved the intact model's final response better than individual selection on 13 pairs and worse on 19. Aggregate error rose by 2.84%. The paired 95% interval ranged from 1.73% better to 7.83% worse.

**Joint selection led on both reasoning panels at the same file size.** Each [reasoning panel](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) contains 56 pairs. The 120B teacher solved 48 in each. The columns count those same successes retained by each student. The exploratory 95% intervals resample pairs within skills.

| Panel | Intact 3.22B | Individual | Joint | Scrambled | Joint minus individual | Joint minus scrambled |
|---|---:|---:|---:|---:|---:|---:|
| Repeat | 32 | 8 | 9 | 4 | +1 (−3 to +5) | +5 (+1 to +9) |
| Fresh | 30 | 5 | 12 | 9 | +7 (+3 to +12) | +3 (−1 to +7) |

On Fresh, Joint gained eight teacher successes and lost one relative to Individual. It kept eight grid pairs, two arithmetic pairs, one supplied-evidence pair and the only rule pair the teacher solved. It kept no ordering, logic or riddle pairs. All twelve successes were among the thirty the intact student had retained. Joint won zero games on Repeat and one on Fresh, the same counts as Individual. Scrambled won two and zero. Both comparisons have one panel where the interval includes zero. We [registered a repeat at 2.69B](ACTIVATIONS.md#does-joint-channel-selection-repeat-at-269b).

All three uniform files answered immediately on every episode at 24 tokens per turn. Each completed zero of 192 searches. When supplied with the evidence, Individual answered 14 of 24 correctly on the first catalog, versus 11 each for Joint and Scrambled. All three answered 11 of 24 correctly on the second catalog. The [next comparison](ACTIVATIONS.md#can-complete-120b-replies-determine-which-layers-to-narrow) uses complete verified teacher replies to choose layer widths.

### Was it important to pair the right decisions?

**We reduced the error in how the model responds to changed premises. So far, meaningful pairing gets no clear credit.** We [chose channels to preserve activation differences](ACTIVATIONS.md#can-we-preserve-the-changes-that-a-decision-depends-on) when a premise changed or the model received new evidence. We repeated the search with the same examples and deliberately mismatched partners. Both 2.39B exports passed readback and rollback checks. Each file is 1,413,442,464 bytes.

On the training examples, the paired edit preserved differences just before the answer better than the mismatched edit. Its squared error at those positions was 75% of the individual cut's error, versus 91% for mismatched partners. On [32 separate premise pairs](reports/cognition.md#did-protecting-changes-between-decisions-help), the result depended on which control we used.

| 2.39B control | Pairs where the paired edit had lower error /32 | Overall error reduction after packing | Exploratory 95% interval |
|---|---:|---:|---:|
| Individual ranking | 15 | 4.86% | +2.32% to +7.44% |
| Joint selection on ordinary activations | 24 | 7.49% | +4.13% to +10.72% |
| Mismatched partners | 15 | −1.22% | −3.27% to +1.02% |

Overall error combines squared errors before taking the square root. A few large changes can outweigh a majority of small ones. The mismatched edit had slightly lower overall error than the paired edit. Both methods give extra weight to positions where a decision is due. We need the independent reasoning, game and tool scores to judge whether either edit preserves more capability.

The [same pairing control at 2.69B](reports/cognition.md#did-protecting-changes-between-decisions-help) went the other way. Paired selection reduced error on 26 of 32 pairs against mismatched partners, a 2.77% reduction with an exploratory 95% interval of +0.71% to +4.75%. Against ordinary joint selection it reduced error on 23 pairs, an overall reduction of 5.48%. This is an internal response result at one width. Its value depends on the behavioral tests.

### Did protecting decision positions help?

**Protecting individual activations at the decision worked better on the internal test than protecting them 16 tokens earlier.** Both 2.39B files keep the same number of channels at every layer and occupy 1,413,442,464 bytes. We [fixed the positions and comparison](ACTIVATIONS.md#does-the-position-of-a-decision-explain-the-benefit) in advance. Each edit used the same 136 sequences and 6,656 exchanges. The extra observations cover the end of the question, the moment before two answers diverge and three points in a tool sequence.

On 32 separate pairs we measured how faithfully each packed file preserved the intact student's response to a changed premise. The [full comparison](reports/cognition.md#did-protecting-changes-between-decisions-help) includes absolute errors and the effect of packing. A win means lower error for the file protecting decision positions.

| Comparison at 2.39B | Wins /32 | Error reduction | Exploratory 95% interval |
|---|---:|---:|---:|
| Same sequences 16 tokens earlier | 28 | 12.03% | +8.62% to +15.45% |
| Joint selection on ordinary activations | 26 | 11.43% | +6.79% to +16.38% |
| Individual ranking | 26 | 8.92% | +5.96% to +12.14% |
| Matched differences | 23 | 4.27% | +1.61% to +7.31% |
| Mismatched differences | 21 | 3.10% | +0.61% to +5.70% |

We repeated this comparison at 2.69B. Protecting the decision positions reduced internal error by 5.99% against the earlier positions, with a 95% interval of +4.28% to +7.53%. Only 19 of the 32 individual pairs improved. Against the paired selection using differences between activations, the reduction was 1.07% with an interval of −0.53% to +2.53%. These measurements concern the packed weights on the internal test.

In [24-token tool tests](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) the 2.69B decision file solved ten searches, including all three solved by the earlier-position file. It kept eight of the teacher’s 47 searches, up from three. Both solved 30 of 48 reading questions with evidence supplied. All successful searches came from the second catalog. These files use different channel selections from the 2.69B calculation adapter experiments.

**The predicted reasoning gain failed to appear on Fresh at 2.39B.** The final 16 tokens can supply information unavailable at the earlier position. Protecting that later state lowered internal error but retained fewer of the 120B teacher’s successes. It gained two teacher pairs and lost five compared with the earlier positions. The exploratory interval for the net change ranges from −8 to +2 pairs. All five lost pairs received complete replies on both sides. The failures cannot be explained by missing final answers.

| 2.39B file | Teacher pairs kept /48 | Games won /12 | Short searches /192 | Reading /48 | Batched reasoning and games in seconds |
|---|---:|---:|---:|---:|---:|
| Decision positions | 7 | 1 | 0 | 23 | 165.1 |
| 16 tokens earlier | 10 | 0 | 0 | 22 | 155.2 |
| Ordinary joint | 12 | 1 | 0 | 22 | 171.4 |

All three files used 3,251.2 MiB of server buffers. The [reasoning and game trials](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) allowed 768 tokens per turn. The [separate tool trials](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) allowed 24. The file with the lowest internal error retained the fewest teacher pairs of these three.

### Does changing the width change the ranking result?

At 2.69B we [repeated the channel swaps](reports/cognition.md#does-joint-channel-selection-transfer-to-269b) using 6,144 surviving channels in each layer. The rebuilt individual control matched every byte of the earlier 1,572,387,744-byte file. The first run flagged a difference in the per-layer error calculation. Replaying that calculation at the original multiplication precision reproduced it exactly. The largest relative difference between the two precision settings was under 0.005%. All three rankings below use the same higher precision for measuring error.

Joint selection reduced final activation error on 24 of 32 changed premises against Individual, a 4.62% overall reduction with a descriptive 95% interval from 1.33% to 7.75%. Against the scrambled control the reduction was 1.65% with an interval from −0.97% to 4.12%. At 2.39B the direction of the change against Individual was reversed. Lower activation error alone cannot establish that the model solves more pairs.

On the [two short tool catalogs](reports/cognition.md#can-the-smaller-physical-files-still-use-tools), every 2.69B ranking completed zero searches on the first catalog. Joint retained six more teacher reading successes than Individual and lost none. It lost two teacher searches and gained none. Scrambling the signs gave the same six extra teacher reading successes on the first catalog but lost two on the second. The table counts the two catalogs together.

| Unfitted 2.69B | Searches /192 | Teacher searches kept /47 | Teacher search pairs kept /14 | Reading /48 | Teacher reading kept /33 |
|---|---:|---:|---:|---:|---:|
| Individual | 15 | 12 | 4 | 28 | 26 |
| Joint | 12 | 10 | 2 | 35 | 32 |
| Scrambled | 9 | 7 | 1 | 33 | 30 |

### Did the reasoning advantage repeat at 2.69B?

**Both 2.69B files kept 21 of the teacher’s 48 successes on Fresh. They shared just 15.** Joint selection gained six and lost six against Individual. The exploratory 95% interval for the net change was −6 to +6 teacher pairs. At 2.39B the gain had been seven. The wider result leaves a substantial range of effects possible. Neither file used refitting or an adapter.

| Fresh skill | Teacher pairs solved | Intact student kept | Individual kept | Joint kept |
|---|---:|---:|---:|---:|
| Arithmetic | 7 | 7 | 6 | 3 |
| Ordering | 8 | 7 | 2 | 4 |
| Grid | 8 | 8 | 8 | 7 |
| Supplied evidence | 8 | 6 | 4 | 6 |
| Logic | 8 | 0 | 0 | 0 |
| Riddles | 8 | 1 | 0 | 0 |
| Rule induction | 1 | 1 | 1 | 1 |
| Total | 48 | 30 | 21 | 21 |

The [per-skill comparison](reports/cognition.md#which-reasoning-skills-survived-the-channel-edits) shows one limit of preserving the intact student's response. It already missed 15 of 16 teacher successes in logic and riddles. These tasks need capability transfer from the teacher. Both 2.69B files allocated 3,407.9 MiB of server buffers. The batched panel including games took 180.9 seconds for Individual and 193.7 seconds for Joint, excluding loading.

**The [game breakdown](reports/cognition.md#which-game-actions-failed) separates failures during play from errors in the final order.** Each model had to test two different buttons, infer the remaining assignment and return three letters together. The 120B teacher won all 12 games and the intact student won 11. The following columns partition each file's 12 games. Only the last column earns credit.

| Fresh file | Failed second test | Wrong order | Right order with separators | Strict wins |
|---|---:|---:|---:|---:|
| Individual 2.69B | 5 | 1 | 6 | 0 |
| Joint 2.69B | 0 | 2 | 8 | 2 |

Individual's five failed second moves came from three distinct prompts in one button set. The model sees the requested order only after both tests. Several games can present the same second question. The small change in strict wins leaves the advantage in interactive play uncertain.

The sign-scrambled 2.69B control retained 20 teacher pairs and won three games. Joint selection gained six and lost five relative to this control. The estimated interval for the net change was −5 to +6 pairs. None of the three files demonstrated a dependable advantage on both reasoning and games.

### Which reasoning decisions survived at 2.39B?

**The 2.39B file retained six grid pairs and two supplied-evidence pairs.** It retained none in arithmetic, ordering, logic, riddles or rule induction. On this [development panel](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) the 120B teacher solved 48 of 56 pairs and won all 12 games. Each pair requires two correct answers after changing a premise. The budget was 768 tokens per question or turn.

| File | Teacher pairs kept /48 | Games won /12 | Server buffers in MiB | Seconds including games |
|---|---:|---:|---:|---:|
| Intact 3.22B | 32 | 10 | 3,689.8 | 188.0 |
| Unfitted 2.69B | 18 | 7 | 3,407.9 | 162.0 |
| Uniform individual 2.39B | 8 | 0 | 3,251.2 | 208.9 |

Of the 18 teacher pairs the 2.69B file kept, the 2.39B file kept six and lost 12. It also gained two. The net change was −10 pairs with a descriptive 95% interval of −15 to −5. The losses comprised seven arithmetic pairs, two ordering pairs, one grid, one evidence pair and one rule. The smaller file finished all 24 replies on those lost pairs and got just one answer right. Sixteen replies used the full thinking allowance before the reserved answer step.

Both cuts kept the original output columns. The smaller file saved 158,945,280 bytes on disk and 156.7 MiB of server buffers. It took longer on this single GB10 run. The loader and generated actions differed, so we cannot attribute the timing difference to width alone. These timings exclude loading. We have no Mac measurement for this comparison.

**On the separate Fresh panel the 120B teacher also solved 48 of 56 pairs and won all 12 games.** The teacher got all 100 finished replies right. Eleven rule-induction replies and one arithmetic reply failed to finish under the 768-token limit. Only one of eight rule pairs qualifies as a teacher success. That leaves little evidence for comparing students on this skill. The teacher uses its native stopping policy. The local student reserves part of the same budget for a final answer.

The [intact 3.22B student and the 2.39B cut before the tool edits](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) kept 30 and five of those 48 pairs respectively. They shared four. The cut gained one and lost 26, a net change of −25 pairs with a 95% interval of −30 to −19. It kept four grid pairs and one supplied-evidence pair. It lost every arithmetic and ordering pair the intact student had kept. It finished all 52 replies on the 26 lost pairs, but only nine answers were correct.

The intact student won 11 of 12 games and the cut won one. Server buffers fell from 3,689.8 to 3,251.2 MiB. Batched elapsed time for the reasoning and game panel went from 192.2 to 203.4 seconds excluding loading. This run showed no speedup.

### Did teacher replies tell us which layers to narrow?

**The sequential cuts had slightly lower average loss on held-out replies, yet all three files still completed zero of 192 short searches.** To select the layout we used 60 verified replies from the 120B teacher and changed one layer at a time. Each pair of adjacent layers had to lose the same number of channels. Sequential selection evaluated each new cut with all later cuts in place. Independent selection scored each cut against the same wide model. The third layout scored only the first reply token.

| 2.39B layout | Selection loss | Held-out loss | Teacher reads kept /18 on first catalog | Teacher reads kept /15 on second |
|---|---:|---:|---:|---:|
| Sequential, full replies | 1.618 | 1.689 | 7 | 11 |
| Independent, full replies | 1.829 | 1.702 | 12 | 9 |
| Independent, first token | 1.812 | 1.691 | 9 | 6 |

The [loss measurement](reports/cognition.md#did-complete-teacher-replies-identify-which-layers-to-narrow) gives the student each preceding token of the correct reply. The two full-reply methods chose different widths in only three of the thirteen layer pairs. The sequential choices improved 25 of 60 held-out replies. The mean reduction was 0.0132 with an exploratory paired 95% interval from −0.1529 to +0.1945. Database requests improved the most. Web commands, logic and letters got worse.

On the independent catalog the sequential model gained five teacher reading successes and lost three relative to the independent full-reply model. On the first catalog it gained one and lost six. All 24 cases with the correct card and a missing measurement needed a web call. The sequential file attempted ten immediate answers and gave fourteen unusable replies. The [next test](ACTIVATIONS.md#can-the-existing-three-bit-weights-carry-a-complete-teacher-command) changes code levels inside the uniform model while keeping its layout fixed.

### Did editing the layers sensitive to missing evidence help?

**We found layers that respond to missing evidence. Editing them failed the independent search test.** We asked which layers changed the likelihood of starting the right command when we substituted the activation from a question with complete evidence. The control changed the comparison direction while keeping the same evidence missing. We chose layers 5, 12, 16 and 24 using six exhibits. On six other exhibits, the average effect at those layers exceeded the control layers' effect on 23 of 24 requests. Each exhibit contributed four related requests.

We changed 12,288 three-bit weights in the 2.39B file by one level each, using derivatives of the loss on 60 verified 120B replies. On 60 separate replies, the chosen edit reduced mean loss from 2.103 to 1.345. Editing the same number of weights in less responsive layers reduced it to 1.427. The [paired advantage](reports/cognition.md#can-direct-three-bit-edits-restore-missing-requests) was 0.082 with a descriptive 95% interval from 0.038 to 0.129. This test supplies every correct preceding token.

| 24 tokens per turn, no answer prefix | Searches solved /192 | Teacher searches kept /47 | Reading solved /48 | Teacher reading kept /33 |
|---|---:|---:|---:|---:|
| Original | 0 | 0 | 25 | 24 |
| Chosen layers | 1 | 0 | 12 | 12 |
| Less responsive layers | 2 | 0 | 0 | 0 |
| Opposite edit at chosen layers | 0 | 0 | 25 | 24 |

The [one search the chosen edit solved](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) was one the teacher missed at this budget. With the correct card supplied and a measurement missing, the edited student issued no valid web calls on 24 opportunities. When all evidence was supplied on the same catalog, reading fell from 11 to one out of 24. This rules out the edit as a replacement at the short budget. The effect on longer reasoning and on other students remains open.

### Did the student know which month to request?

**The chosen edit wrote the correct date on 16 of 24 card-only requests. Every one lacked the required space after WEB.** The quiet control got 18 dates right and made the same formatting error. Both scored zero valid web calls. The original file answered directly every time. We made [fresh generations of the opening responses](reports/cognition.md#where-do-the-first-independent-requests-go-wrong) because the original tool logs discard invalid text. The parsed action, argument and length matched the original run in 135 of 144 cases for the chosen file and 141 for the quiet control. The counts below describe the replays.

| First response with no measurement | Chosen | Quiet |
|---|---:|---:|
| Right date when requested card appeared first /12 | 11 | 12 |
| Right date when requested card appeared second /12 | 5 | 6 |
| Copied first displayed date when neither card matched /24 | 21 | 22 |
| Copied second displayed date when neither card matched /24 | 3 | 2 |

On all 24 cases without a matching card the student needed to look up the exhibit first. A missing space cannot explain the wrong source choice. The first and second positions involved different questions. We [froze a comparison that swaps the cards and changes the requested name independently](ACTIVATIONS.md#does-the-requested-name-control-which-date-the-file-chooses). We also [registered a continuation test](ACTIVATIONS.md#does-a-missing-space-explain-the-failed-web-searches) for all joined dates, including the wrong ones.

On the 60 check prompts from the teacher experiment, the chosen edit generated nine of twelve exact database requests, two verdicts, four logic answers and no web or letter answers from scratch. The quiet control got all twelve database requests and four logic answers. It missed every other check reply. These are single replies under the 24-token limit.

### What did the file do with the retrieved record?

**After we inserted one space, the chosen edit completed four searches. The quiet control completed none.** We kept the date each file wrote, including wrong dates. A local tool returned the corresponding evidence and the file continued on its own. The [assisted test](reports/cognition.md#what-happens-after-inserting-one-missing-space) covered 46 rejected first attempts from the chosen file and 48 from the quiet control.

Both files supplied the right date for the same 16 questions. Once the tool had returned the measurement, both the card and the measurement were in view.

| Next action on those 16 questions | Chosen | Quiet |
|---|---:|---:|
| Asked for another card | 10 | 15 |
| Gave a verdict | 6 | 0 |
| Invalid reply | 0 | 1 |
| Finished correctly with only the required call | 4 | 0 |
| Also solved by the short teacher | 3 | 0 |

The final two rows count subsets of the verdicts. One exhibit succeeded in both comparison directions. The short teacher solved 11 of the same 16 questions. The selected edit did better with a returned record on this small subset. The separate reading test had already shown that the same edit damaged decisions when all evidence was provided at the start.

### Does the model simply copy the first date?

**Changing the requested name made both files switch dates more often than we predicted.** We held two cards in a fixed order and asked about each exhibit in turn. We then reversed the display order and repeated both comparison directions. We counted dates even when WEB lacked its space in this [diagnostic of name selection](reports/cognition.md#does-the-student-follow-the-exhibit-name-or-the-display-order).

| Matched comparisons | Chosen | Quiet |
|---|---:|---:|
| Followed both names /48 | 20 | 27 |
| Copied the first date twice /48 | 17 | 16 |
| Other or incomplete /48 | 11 | 5 |
| Got all eight date choices in a group /12 | 1 | 1 |
| Issued a valid web request to the right month /96 | 0 | 0 |
| Asked for the right missing card /48 | 1 | 1 |

We expected copying the first date to win more comparisons than following the name. The chosen model followed the name in 20 comparisons and copied the first date in 17. With neither matching card nor measurement in view, the same edit chose a displayed distractor month in 37 of 48 cases. The control did so in 46. These files sometimes follow a name that is present. Both struggle to recognize when it is absent.

### Did the original larger students recognize a missing card?

**The 14B model chose the right web query in all 96 cases where the requested card was visible. It chose the database just once in the 48 cases where the card was missing.** It used a date from an unrelated card in the other 47. We saw the same failures before compression at both reply limits.

We [replayed 144 first requests](reports/cognition.md#did-the-model-finish-the-request) on three original students and the 120B teacher. The students received identical input tokens. The teacher received the same prompts in its own format. Each reply had to end within the budget and contain a single valid command with the right argument. The table shows the [longer direct limit](ACTIVATIONS.md#can-a-longer-direct-response-distinguish-timeout-from-a-wrong-request). There was no separate deliberation stage.

| Model at 96 tokens | Finished /144 | Correct web request with card /96 | Correct database request without card /48 | Teacher successes kept /69 | Teacher successes lost |
|---|---:|---:|---:|---:|---:|
| Original 3B | 144 | 77 | 0 | 58 | 11 |
| Original 8B | 104 | 0 | 0 | 0 | 69 |
| Original 14B | 144 | 96 | 1 | 65 | 4 |
| 120B teacher | 144 | 64 | 5 | 69 | 0 |

At 24 tokens the 8B model ran out of time on every reply. At 96 tokens it finished 104 replies, all rejected by the command parser. Extra time recovered no strict successes for any of the three students. The teacher gained five and lost three, moving from 67 to 69. Prompt format and the ability to follow the command protocol affect these results. This is a first-action diagnostic. We score complete searches, reading and reasoning separately.

### Did recomputing the edit recover independent search?

**The full-reply edit recovered some searches, but it failed to solve both comparison directions on any search pair.** Each of three new 2.39B files changes 12,288 three-bit weights, one per output row in four layers, with no additional storage. We recomputed the derivatives after each quarter of the rows. One method trained through the first wrong token of each reply. The other used the entire reply. Both used the same 60 examples. The controls changed which layers received the edit or made all changes at once.

| 24 tokens per turn | Searches solved /192 | Teacher searches kept /47 | Teacher reading kept /33 | Reading gained | Reading lost |
|---|---:|---:|---:|---:|---:|
| Original 2.39B | 0 | 0 | 24 | – | – |
| Single update, chosen layers | 1 | 0 | 12 | 2 | 14 |
| Through first error, chosen layers | 4 | 1 | 25 | 4 | 3 |
| Through first error, quiet layers | 5 | 2 | 22 | 5 | 7 |
| Full reply, chosen layers | 11 | 5 | 22 | 6 | 8 |

The [reading gains and losses](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) compare identities on the teacher's successes against the original 2.39B file. The original and full-reply edit each solved 25 of 48 reading questions in total. They succeeded on different questions.

We predicted that [training through the first error](reports/cognition.md#does-training-through-the-first-error-help) would help. On the second catalog it retained one teacher search compared with three for full replies and zero for quiet layers. On the single-turn check prompts it matched ten of 24 commands exactly, compared with twelve for full replies and eleven for quiet layers. All of those matches were database requests. None of the three files matched a web command in that check.

On the [matched card-order test](reports/cognition.md#does-the-student-follow-the-exhibit-name-or-the-display-order) the full-reply edit made 68 correct web requests in 96 attempts with the relevant card visible. With that card missing it made only four correct database requests in 48 attempts and selected a distractor month 43 times. In this test the order of the cards changes independently of the question. Each observation measures a single turn.

### What happens between a correct call and the final decision?

**The full-reply file issued 17 correct first calls on 24 card-only questions.** The short teacher also made 17 correct calls, including 14 of the same ones. The [matched action results](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) use the original parser with no inserted spaces.

After the 17 correct calls, the edited file asked for another record five times. It answered the other twelve questions with the correct card number and measurement. It said YES on all twelve. Six of those comparisons required NO. The short teacher answered 13 of its 17 correctly.

We then added one measurement for an unrelated month to each of the 24 prompts. Removing the extra line restores the original prompt exactly. The required web request stays the same.

| Correct web requests /24 | Card alone | Unrelated measurement added | Correct on both |
|---|---:|---:|---:|
| Full-reply edit, 24 tokens | 17 | 0 | 0 |
| Teacher, 24 tokens | 17 | 6 | 6 |
| Teacher, 768 tokens with deliberation | 24 | 24 | 24 |

Of the 17 calls lost by the edited file, 16 became immediate answers. Twelve of these combined the requested card number with the unrelated measurement. This comparison isolates a specific failure to check whether the displayed evidence belongs to the requested month. The teacher's longer condition also changes how the model is instructed to deliberate. The local file still needs testing at that budget and on fresh reasoning and games.

### Can we locate the decision to search for another month?

**Layers 18 and 20 were sensitive to whether a record belonged to the requested card.** We gave the 2.39B full-reply file two cards and one observation. We could switch the requested name, the observation, or both. Switching just one changes whether the model should look up another month. Switching both preserves that decision.

We [exchanged internal activations in one layer at a time](reports/cognition.md#do-activations-distinguish-a-matching-record) and measured the effect on the model's preference for starting a web call over giving a verdict. On a second group of six exhibits, the four selected layers averaged +0.167 for either single change relative to changing both. The control layers averaged +0.008 for the name and +0.005 for the observation. Almost all of the selected effect came from layers 18 and 20. The twelve comparisons reuse exhibits. They test one student on one task.

**The strongest activation effects did not predict the largest weight-edit effect.** We [changed 12,288 three-bit entries per file](reports/cognition.md#did-the-matching-signal-survive-a-direct-weight-edit). Rewarding the correct switch between a web call and a verdict raised the first-token contrast on the check group from 0.64 to 2.00 at the selected layers. The same training at the control layers raised it to 2.61. Ordinary training at the selected layers reached only 0.84 but gave the best average likelihood for complete reference replies. Every edit improved the likelihood of the required web requests while hurting the likelihood of the verdicts on matching records. These measures use reference responses and cannot establish that the model will act correctly on its own.

On the [check exhibits without a reference prefix](reports/cognition.md#can-the-file-give-the-entire-response-without-a-hint), only the control layers solved all four combinations of name and observation even once, in one of twelve sets. No file solved all four under both comparison directions. The selected layers failed both predictions. The control layers also produced more correct web requests with a distracting observation in the separate tool test.

**All three edits increased unnecessary searches.** We tested each file on the [same two MCP catalogs](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) at 24 tokens per turn. The first two columns track 24 questions with an unrelated observation. The third counts web requests on 24 questions with all the evidence supplied in the same catalog. The final four columns cover both catalogs. Kept counts the same successes as the short-budget teacher.

| File | Right request /24 | Correct after request /24 | Unneeded web /24 | Searches /192 | Kept /47 | Reading /48 | Kept /33 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full-reply parent | 0 | 0 | 0 | 11 | 5 | 25 | 22 |
| Selected layers with contrast | 13 | 0 | 11 | 7 | 3 | 14 | 11 |
| Selected layers with ordinary replies | 20 | 1 | 23 | 19 | 8 | 2 | 2 |
| Control layers with contrast | 15 | 0 | 12 | 5 | 4 | 12 | 10 |

After the 13 correct requests with the selected contrast edit, the model made nine further lookups and gave four invalid or unfinished replies. The ordinary edit gained 11 complete searches and lost three relative to the parent. Among the teacher's successes it gained four searches, lost one and lost 20 previously correct reading cases. None of the three files completed both directions of any search pair the teacher solved. We reject all three as replacements.

### Can we recover reading without giving up search?

**Changing the final normalization improved both tasks relative to the immediate parent.** Starting from Record replies, we changed only the gains applied after the last transformer layer. The [three files](reports/cognition.md#can-the-last-normalization-recover-evidence-matching) retain all 2,386,197,504 parameters and the same 1,413,442,464 bytes. The common edit requested the same shift away from searching across the 48 crossed training prompts. The conditional edit requested different shifts depending on which evidence was present. The control shuffled those requests.

| File at 24 tokens per turn | Searches /192 | Teacher searches kept /47 | Reading /48 | Teacher reading kept /33 | Unneeded web calls /24 |
|---|---:|---:|---:|---:|---:|
| Individual cut before tool edits | 0 | 0 | 25 | 24 | 0 |
| Earlier full-reply file | 11 | 5 | 25 | 22 | 0 |
| Record replies parent | 19 | 8 | 2 | 2 | 23 |
| Conditional gain | 22 | 7 | 20 | 14 | 7 |
| Common gain | 26 | 11 | 22 | 16 | 6 |
| Shuffled gain | 20 | 8 | 2 | 2 | 23 |

Common gain kept the eight searches and two reading cases its parent had solved in common with the teacher. It added three teacher searches and 14 reading cases. Across all questions it gained eight searches and lost one. Relative to the earlier full-reply file, it gained seven teacher searches but lost one, and gained two teacher reading cases but lost eight. None of these three edits solved a search pair the teacher solved in both directions. The results use two development catalogs and the short-budget teacher.

The two catalog runs for Common gain took 9.4 and 13.5 seconds in batches, excluding model loading. The server allocated 3,251.2 MiB of buffers. Record replies took 11.9 and 14.7 seconds with the same allocation. The files chose different numbers of lookups, so elapsed time alone cannot establish faster inference.

**The first-token comparison missed a competing action.** On separate check prompts, the parent chose the expected action type 26 times out of 48 when comparing only WEB with YES and NO. Applying a single fitted offset raised that to 45 and the exported common edit reached 46. But when the exported model generated [complete responses](reports/cognition.md#can-the-file-give-the-entire-response-without-a-hint), it asked the database for a card it already had on 18 of 24 mismatches. Only six requested the correct web record. It gave 13 of 24 correct verdicts on matching records and solved none of the twelve complete sets of four. We therefore [added the missing database action](ACTIVATIONS.md#does-accounting-for-the-database-request-close-the-first-action-gap) to the next test.

### What happened when the model could choose the database?

We [measured the winning token over the full vocabulary](reports/cognition.md#does-the-model-choose-the-right-tool-when-all-tokens-compete) in the reconstructed model. On the same check prompts, Common gain chose WEB on only seven of 24 mismatches. Its deployed version made six correct calls. Subsequent edits targeted the choice between requesting the card and acting on the evidence already displayed.

The free-response test exposed the cost of suppressing database calls. Card common solved three of twelve complete sets of four prompts, ahead of Card conditional with one and Card shuffled with zero. But Card common requested a genuinely missing card on only six of twelve prompts. Card conditional kept all twelve and Card shuffled kept eleven. No file solved both comparison directions for the same display. The conditional fit failed our prediction on complete sets of four.

| 24-token MCP trials | Searches /192 | Teacher searches kept /47 | Reading /48 | Teacher reading kept /33 | Teacher searches gained | Teacher searches lost |
|---|---:|---:|---:|---:|---:|---:|
| Common gain parent | 26 | 11 | 22 | 16 | – | – |
| Card conditional | 23 | 8 | 23 | 17 | 0 | 3 |
| Card common | 12 | 5 | 22 | 16 | 1 | 7 |
| Card shuffled | 21 | 7 | 23 | 17 | 0 | 4 |

The conditional edit preserved every reading case its parent solved and gained one teacher success. It lost three teacher searches. Only the common shift gained a new teacher search, at the cost of seven previous ones. All three missed every search pair the teacher solved in both directions. We keep the parent as a comparison for longer deliberation.

### Can we move the older student's search skill to the four-layer file?

**Reconstructing the missing weights improved the internal fit and lost more of the teacher's searches.** The [adapter transfer](reports/cognition.md#can-a-tool-adapter-work-after-changing-which-channels-survive) uses a tool update learned from verified 120B actions on an earlier 2.69B student. The two students share 123,882 of 159,744 feed-forward channels. Both have the same parent. The first transfer copied only the shared columns. The second estimated what the missing columns contributed on 2,176 calibration positions. Each added 3,837,632 bytes.

| Short-budget deployment | Correct first database requests /72 | Completed searches starting with a database request /72 | All searches /120 | Teacher searches kept /20 | Reading /24 |
|---|---:|---:|---:|---:|---:|
| Earlier student with adapter | 50 | 26 | 51 | 18 | 13 |
| Four fitted layers alone | 0 | 0 | 13 | 10 | 17 |
| Copy shared columns | 6 | 1 | 16 | 8 | 18 |
| Reconstruct missing contribution | 11 | 1 | 14 | 6 | 18 |
| Shuffle the reconstruction | 0 | 0 | 8 | 6 | 15 |
| Adapter at four selected layers | 0 | 0 | 0 | 0 | 18 |
| Adapter at four quiet layers | 0 | 0 | 5 | 3 | 17 |

On separate reasoning inputs, reconstruction reduced relative error in the adapter's rank-eight response from 0.1389 to 0.1009. In the deployed file it made the first database request correctly in nine of 24 cases with a correct measurement, two of 24 with a misleading measurement and zero of 24 with no measurement. Only one of those eleven correct starts led to a completed search. Relative to the four-layer recipient, the reconstruction gained two teacher searches and lost six. These results give us a reason to evaluate the rest of the decision sequence after every edit.

**Channel identity mattered for the first call.** Reconstruction kept all six correct database starts from the shared columns and gained five. Shuffling the same input weights produced none. Reconstruction and shuffling each retained six teacher searches, with only one in common. We cannot use correct starts to predict end-to-end retention here.

The two smaller adapters each added 590,560 bytes to the same recipient. The selected adapter used layers 2, 8, 17 and 23. The quiet control used 5, 7, 14 and 21. Our prediction that the selected layers would outperform the quiet controls failed. On the 120 questions needing a search, the selected adapter answered immediately 70 times and produced 50 invalid first actions. It still passed 18 of 24 reading controls.

### Could we fix an early stop by changing a different set of layers?

**Targeting the point where the command broke restored 19 of 24 valid web calls.** The [stopping experiment](reports/cognition.md#does-refitting-make-the-model-stop-before-giving-the-month) held every question fixed and varied how much of the command was supplied to the activation probe. The model should continue after the verb and stop after the date. It received no command prefix during deployment tests.

The training catalog selected layers 2, 7, 15 and 19. All four beat their matched controls on the second catalog's internal score. The strongest individual layer on both catalogs was 15. Replacing only its output projection changed the 2.69B model from zero to 12 valid calls, nine to the right month. The earlier scan at the start of the command selected four entirely different layers.

| 2.69B file | Probe chose space and stopped correctly /24 | Valid web calls /24 | Correct month /24 | Complete searches /24 | Teacher searches kept /20 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|
| Fully fitted | 3 | 0 | 0 | 0 | 0 | 15 |
| Restore four quiet layers | 5 | 4 | 4 | 2 | 1 | 16 |
| Restore layer 15 | 14 | 12 | 9 | 5 | 4 | 16 |
| Restore four selected layers | 24 | 19 | 17 | 11 | 9 | 16 |
| Unfitted | 24 | 24 | 20 | 15 | 12 | 17 |
| Fit only the four selected layers | 18 | 18 | 14 | 10 | 8 | 16 |

The probe tests two decisions with the correct prefix supplied. During free generation the selected edit answered immediately in five cases. This explains why a perfect probe score still left five missing calls. In the reverse direction, putting the same four fitted projections into the unfitted file reduced valid calls from 24 to 18.

**The repair lost four reasoning matches.** The deployed file retained 17 of the fully fitted model's 21 teacher matches, with no new matches. It lost one balance pair, two ordering pairs and one supplied-evidence pair. The descriptive paired interval runs from one to eight fewer matches. The final hidden-state error improved from 1.38126 to 1.34605 even as the reasoning score fell. The file used 3,407.9 MiB of reported buffers and took 64.8 seconds for 64 questions. We can locate and influence this stopping decision, but the edit failed the reasoning requirement.

**The benefit depends on which tool the question needs.** The selected edit completed 11 of 120 searches in the independent catalog, all in the 24 cases where the correct card was supplied and the measurement was absent. It kept nine of the teacher's 20 successes. In the other catalog every one of the 72 searches requires a database lookup first. The intact student, the fully fitted model and the selected edit made zero correct first calls there at 24 tokens. The teacher completed 27. Fixing how the model writes a web command still leaves the database decision unresolved.

On the independent catalog's 72 database-first cases, the selected edit began 54 responses with a verdict, 11 with a web command and a month, and seven with the web verb alone. None began with the database verb. The [replay](reports/cognition.md#why-did-a-predicted-web-start-fail-to-produce-a-valid-command) matched all 144 recorded first actions. A future repair must change the choice of tool in these cases while protecting the ability to finish a web request when the card is present.

### Does individual ranking help on the broader reasoning test?

**Most of the gain was present before refitting.** On this [112-pair test](reports/cognition.md#how-much-did-channel-selection-and-refitting-each-contribute), selecting individual channels and re-encoding their original weights kept 35 of 95 teacher successes. Against the original block cut this gained 24 and lost five. The interval for the net gain of 19 runs from +10 to +28 pairs. This comparison includes the effect of re-encoding. The [smaller test](INQUIRY.md#can-we-choose-channels-before-the-first-damaging-cut) also compared the two selection methods with identical re-encoding.

Refitting four layers took that score from 35 to 39. It gained ten teacher matches and lost six. The interval for the net gain of four runs from −3 to +11. Refitting all layers took the score from 35 to 40. It gained 11 and lost six. Neither improvement over the unfitted file is clear on these data. Both fits lost searches, with the larger loss from fitting all 26 layers.

The full refit gained 27 teacher matches over the original block cut and lost three. The net gain was 24 pairs, with a descriptive 95% paired interval from +15 to +33. Against the earlier block refit it gained 26 and lost five. Against the intact parent it gained four and lost 23.

| File | Correct /224 | Pairs /112 | Teacher successes kept /95 | Games /24 | Question tokens | Batched seconds including games |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 196 | 95 | 95 | 24 | 87,273 | 1,044.0 |
| 3.22B intact | 136 | 61 | 59 | 20 | 144,695 | 365.8 |
| 2.69B block cut | 53 | 17 | 16 | 0 | 150,567 | 334.0 |
| 2.69B earlier block fit | 64 | 21 | 19 | 0 | 153,529 | 323.0 |
| 2.69B individual, no refit | 94 | 37 | 35 | 6 | 126,271 | 347.9 |
| 2.69B individual fit | 100 | 42 | 40 | 6 | 122,788 | 349.1 |
| 2.69B individual, four fitted layers | 95 | 41 | 39 | 8 | 130,245 | 313.2 |

Each question and game turn allows up to 768 tokens. The teacher uses native stopping. Students reserve the final 24 tokens for the answer. Elapsed times depend on batch sizes, generated lengths and moves played. Reported student buffers fell from 3,689.8 to 3,407.9 MiB. The smaller file reduced storage by 15.4% relative to the 3.22B parent. The 120B model supplied the reference answers for evaluation and verified tool examples for calibration. The deployment comes from the 3.22B model.

| Skill | Teacher /16 | Intact matches | Block cut matches | Individual, no fit | Four fitted | All fitted |
|---|---:|---:|---:|---:|---:|---:|
| Balance | 16 | 16 | 2 | 10 | 9 | 10 |
| Order | 16 | 14 | 1 | 4 | 4 | 6 |
| Grid | 16 | 15 | 8 | 10 | 12 | 11 |
| Supplied evidence | 16 | 12 | 4 | 8 | 12 | 11 |
| Logic | 14 | 0 | 0 | 1 | 0 | 0 |
| Riddles | 14 | 1 | 0 | 0 | 0 | 0 |
| Rule induction | 3 | 1 | 1 | 2 | 2 | 2 |

The first four skills accounted for 23 of the full refit's 24 net gains over the block cut. Both fitted models lost the unfitted file's one logic match and missed every riddle. The intact parent already missed 27 of 28 teacher successes on logic and riddles. Even perfect preservation of that parent would leave a large gap. Testing whether the teacher can teach those missing skills is a separate problem from preserving the student's existing skills through compression.

**The direction repeated on a second development set.** The teacher solved 48 of 56 pairs and won all 12 games. The individual fit recovered 13 teacher matches the original block cut missed and lost two, for a net gain of 11 with a descriptive 95% interval of +5 to +17. Against the earlier block refit the net gain was 14. Every one of the individual fit's 19 teacher matches was already solved by the intact student. It lost 13 more that the intact student had solved.

| File | Correct /112 | Pairs /56 | Teacher successes kept /48 | Games /12 | Question tokens | Batched seconds including games |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 98 | 48 | 48 | 12 | 43,723 | 571.1 |
| 3.22B intact | 70 | 33 | 32 | 10 | 73,410 | 188.0 |
| 2.69B block cut | 25 | 9 | 8 | 0 | 77,086 | 172.6 |
| 2.69B earlier block fit | 27 | 6 | 5 | 0 | 74,790 | 168.5 |
| 2.69B individual, no refit | 53 | 19 | 18 | 7 | 62,599 | 162.0 |
| 2.69B individual fit | 49 | 20 | 19 | 2 | 60,588 | 167.0 |
| 2.69B individual, four fitted layers | 44 | 18 | 17 | 6 | 63,229 | 165.9 |

The unfitted individual selection gained 12 teacher successes and lost two against the original block cut. The paired interval for this gain of ten runs from +5 to +15. As on the first panel, this comparison includes re-encoding the surviving columns. The full refit gained five matches and lost four against the unfitted selection. Fitting just four layers gained four and lost five. Neither refit clearly improved reasoning over the same channels without fitting. The unfitted model won seven games, ahead of both refitted versions on this panel.

### What did the intact student get wrong?

Two [patterns in the wrong answers](reports/cognition.md#which-wrong-rules-recur-before-compression) recurred on the second development set. We counted individual questions within pairs solved by the teacher.

* **Exactly one true statement.** The intact student picked the name satisfying the most statements on 22 of 28 questions, including ties. A uniform choice among the four names would give 8.75 such answers on average. On the second set the same pattern occurred on 10 of 14 questions. The student gave the correct name once across both sets.
* **Letter placement.** The riddles give the head, tail and middle clues in that order. When the last two letters differed, the student gave exactly the three letters in clue order 17 times in 24 questions and six times in ten on the second set. It placed all three letters correctly four times and zero times respectively.

The [frozen prediction](ACTIVATIONS.md#which-wrong-rules-recur-before-compression) concerns those behaviors on new questions from the original generator. We designed a separate experiment to change what the rule requires while holding the possible answers fixed.

**One of the two predictions held up on Fresh.** Among 16 logic questions in pairs the teacher solved, the intact student chose a name satisfying the most statements 13 times. Uniform guessing predicts six. Both 2.69B selections did this 14 times. Even on the ten questions with just one such name, Individual picked it ten times and Joint picked it eight times. The teacher picked it zero times. This recurring error survives channel selection.

The intact student returned letters in clue order on just four of twelve eligible riddles, below our prediction of more than half. It got the first character right nine times, the middle twice and the last twice. The [puzzle breakdown](reports/cognition.md#do-the-compressed-students-make-the-same-puzzle-mistakes) keeps invalid answers in the totals. The students share a clear error on logic. A simple swap does little to explain the failed riddles on this panel.

### Can the same layers tell when a rule should change the answer?

**The layer ranking did not transfer reliably.** In each logic puzzle we changed the requested number of true statements and independently negated every statement. In each letter puzzle we exchanged two destination labels and independently exchanged their clues. Either change switches the correct answer. Making both changes together preserves it.

We [exchanged one feed-forward output at a time](reports/cognition.md#which-layers-distinguish-a-rule-reversal-from-an-equivalent-request) in the intact student. We compared the effect of each answer reversal with the effect of the double change. We chose layers 4, 7, 17 and 25 on 24 discovery families and froze controls 0, 11, 15 and 23. On a further 24 families the selected layers scored slightly higher in the intact model. The direction reversed after compression.

| New families | Selected minus controls, logit units | Paired 95% interval |
|---|---:|---:|
| 3.22B intact | +0.00690 | −0.02692 to +0.03314 |
| 2.69B, four fitted projections | −0.00355 | −0.02540 to +0.02086 |

Both intervals include zero. The comparison supplies the common answer prefix and examines just the first token that distinguishes the alternatives. The [weight experiment](ACTIVATIONS.md#how-will-the-layer-ranking-be-turned-into-a-weight-change) tests complete answers without this help. It compares the same teaching pairs at selected and quiet sites with a third edit that reverses the teacher's labels.

### What did the two students prefer when the rule changed?

**Both students followed the same shortcut in 11 of 12 new logic families.** Given a choice between the first tokens of the two possible names, they favored the name satisfying three statements across all four versions. Negating the clues changed that preference. Changing the requested count between one and three left it intact. Neither student preferred the right token on all four versions of any logic family.

In the letter puzzles the most common behavior was different. The [intact student favored one candidate](reports/cognition.md#does-the-answer-follow-the-requested-rule-or-a-shortcut) across all four versions of 11 of 12 families. The compressed student did so on ten. A choice between two tokens with a shared prefix can differ from generating the entire answer. The earlier clue-order errors came from free generation on other questions.

The 120B teacher answered 76 of 80 training questions correctly in each task. Requiring both answers under opposite instructions left 36 verified logic pairs and 36 letter pairs. The 96 evaluation questions are separate from these teaching pairs and from both sets of activation probes.

The [fixed-size experiment](ACTIVATIONS.md#can-the-last-feed-forward-layer-combine-a-rule-with-the-evidence-for-each-name) tests whether 24 existing channels in the last layer can combine an estimate of the requested count with the evidence for each name. The model must decide when to apply the change from its own activations.

### How much does the 120B teacher gain from deliberation?

**On 96 new questions the teacher went from 23 correct in direct mode to 92 with deliberation.** The [same prompts](reports/cognition.md#can-a-direct-answer-recover-what-the-teacher-solved-with-deliberation) ask for a name or three extracted letters. The teacher answered all 96 in direct mode. Each of the four misses in deliberation mode ran out of its 768 tokens before finishing. Both the mode and token limit change between runs.

| Teacher | Logic /48 | Letters /48 | Complete families /24 | Generated tokens | Batched seconds |
|---|---:|---:|---:|---:|---:|
| Direct, 24 tokens | 19 | 4 | 0 | 259 | 8.8 |
| Deliberating, 768 tokens | 46 | 46 | 21 | 44,508 | 472.4 |

Both modes solved 22 of the same questions. Deliberation gained 70 and lost one. The direct teacher solved no complete family, so the planned comparison on those families cannot distinguish any of the edits. We retain both matched-budget comparisons and label the extra comparison against the deliberating teacher separately.

The [rank-four edit](reports/cognition.md#can-four-directions-carry-the-rule-and-clue-interaction) uses 295,648 additional bytes, compared with 590,560 for its parent. The four directions selected using the interaction captured 99.01% to 99.95% of its squared magnitude on the training families across the four layers. The equal-size singular-value control already captured 97.54% to 99.92%. That small separation on training data leaves open whether the selection improves any answers.

### Can the student answer both ways with the same clues?

**The intact student answered 23 of 48 logic questions correctly, but got both versions right on just one of 24 instruction changes.** On eleven pairs it repeated the name satisfying three statements even when asked for one. On the remaining twelve it changed its answer but gave at least one name or response outside the two correct alternatives. The deliberating teacher solved both versions on 22 of 24 pairs.

The intact 3.22B student [reached the reasoning cutoff](reports/cognition.md#does-changing-the-instruction-change-both-answers-correctly) on all 48 logic questions. Its controller set aside three transition tokens and 24 answer tokens from the 768-token budget. The 120B teacher finished 42 correct answers within the first 741 tokens and another four later. Token counts come from each model's tokenizer.

Letter puzzles followed a different pattern. The intact student ended reasoning voluntarily on 32 questions and got 27 of them right. It solved eight of the 16 that reached the cutoff. Harder problems may take longer, so the difference cannot tell us how much extending the limit would help.

| 768-token run | Logic /48 | Letters /48 | Teacher answers kept /92 | Both instructions right /48 | Whole families /24 | Generated tokens | Batched seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 46 | 46 | 92 | 45 | 21 | 44,508 | 472.4 |
| Intact 3.22B | 23 | 35 | 55 | 15 | 3 | 60,712 | 150.5 |
| Four projections, 2.69B | 12 | 21 | 33 | 3 | 0 | 66,408 | 119.2 |

The 2.69B recipient lost 25 of the intact model's matches to the teacher and gained three. On letter puzzles it reached the reasoning cutoff 36 times, up from 16. The smaller file finished the batches faster despite using more tokens. Reported student buffers fell from 3,689.8 to 3,407.9 MiB. These are server allocations. Batched seconds exclude loading.

### Can the student learn the calculation behind the answer?

We used 72 training pairs on which the 120B teacher had answered both questions correctly. We generated the intermediate work from the puzzle rules. For logic this meant checking all four statements for every possible holder. For riddles it meant extracting letters for the requested positions. Each adapter adds 294,912 parameters in 590,560 bytes to the four-projection 2.69B file. The evaluation gives the student no examples or work prefix.

**Our [first pilot](reports/cognition.md#did-the-student-generate-the-correct-calculation-on-its-own) scored zero of 96.** We mistakenly trained it to generate the controller’s `Response:` prefix when closing its work voluntarily. The scorer included that prefix in all 96 answers. Removing the prefix during an offline inspection would give 14 correct logic replies and 24 correct letter replies. None earns credit. The generated work matched the exact expected calculation in 25 of 48 riddles and zero of 48 logic questions. Other formats may contain valid calculations.

We [corrected the training targets](ACTIVATIONS.md#correction-to-the-voluntary-reply-boundary) and verified each one through the same answer extractor. The strict grading rule is unchanged. This is a development panel. The [broader transfer check](ACTIVATIONS.md#do-the-generated-calculations-help-on-a-different-mix-of-problems) also covers different statement structures, unaided reasoning and interactive games.

**The corrected adapter learned to answer much more briefly and recovered five complete letter families. It also lost every short search the recipient could complete.** The 768-token [development panel](reports/cognition.md#does-changing-the-instruction-change-both-answers-correctly) has 12 logic and 12 letter families. A family needs all four answers correct across a rule change, a clue change and both changes together. All models received the same questions. The teacher solved 92 of 96.

| Deployment | Teacher answers kept /92 | Logic families /12 | Letter families /12 | Generated tokens | Batched seconds |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 92 | 10 | 11 | 44,508 | 472.4 |
| 2.69B recipient | 33 | 0 | 0 | 66,408 | 119.2 |
| Verified calculation | 40 | 0 | 5 | 2,838 | 6.8 |

The adapter used 95.7% fewer generated tokens on these questions. Server buffers rose from 3,407.9 to 3,408.4 MiB. The times cover batched inference, excluding loading. The edited file [gained 23 teacher answers and lost 16](reports/cognition.md#how-sensitive-are-the-gains-to-which-puzzles-we-sampled). Resampling whole families gives a 95% interval of −7 to +21 for the net gain of seven. The advantage in total answers is uncertain.

On the 48 letter puzzles, 25 generated calculations matched the expected tokens exactly, and 24 of those answers were right. No other letter answers were correct. On logic, none of the 48 calculations matched exactly, although 16 final answers were correct. The [short tool trials](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) used 24 tokens per turn. Independent searches fell from 13 of 192 to zero. With evidence supplied, total reading successes rose from 28 of 48 to 32. On the 33 questions the teacher answered correctly, the student fell from 26 to 18. These losses rule out adopting the edit as a general replacement.

**Scrambling the calculations had very different effects on the two skills.** The [matched control](reports/cognition.md#did-the-student-generate-the-correct-calculation-on-its-own) used exactly the same training work tokens and final answers, with intermediate values assigned to different names or letter positions. It generated 2,835 tokens on the 96 development questions, three fewer than the correctly trained file.

| Teacher successes kept | Logic /46 | Letters /46 | Complete logic families /10 | Complete letter families /11 |
|---|---:|---:|---:|---:|
| 2.69B recipient | 12 | 21 | 0 | 0 |
| Correct calculations | 16 | 24 | 0 | 5 |
| Correct calculations at quiet layers | 19 | 25 | 1 | 3 |
| Scrambled calculations | 15 | 0 | 0 | 0 |
| Answer only, closing work immediately | 24 | 2 | 0 | 0 |

On logic the correct assignments gained ten teacher answers and lost nine relative to the scrambled control. On letters they gained 24 and lost none. Resampling each skill’s 12 families gave exploratory 95% intervals of −7 to +8 on logic and +12 to +36 on letters. Part of the large letter difference may come from damage caused by teaching incorrect assignments. Compared with the starting student, the gain was only three letter answers, with an interval of −8 to +14. The full-family scores measure how often the model can follow all four versions of a rule.

**Our [prediction for logic](ACTIVATIONS.md#can-intermediate-calculations-transfer-the-teachers-rule-following) failed.** With the same names, layer choices, final answers and training schedule, the answer-only control kept eight more teacher logic answers than the correct calculations. It solved no complete logic family. Compared with this control, correct calculations gained seven logic answers and lost fifteen. On letters they gained 24 and lost two. The exploratory 95% intervals for these differences were −18 to +2 on logic and +9 to +35 on letters.

Answer-only training also shortened replies to 353 generated tokens across all 96 questions. It completed four searches correctly in 192 attempts, below the recipient’s 13. This control shows that some search performance disappeared even without teaching intermediate calculations.

**The [activation ranking](INQUIRY.md#can-the-same-layers-tell-when-a-rule-should-change-the-answer) gave us no reliable advantage.** We repeated the same training at four layers with a weaker response to rule changes. Those layers kept 44 teacher answers, up from 40 at the selected layers. Changing the layers gained 21 teacher answers and lost 17. The 95% interval for the net difference of four spans −11 to +19 when resampling whole families within each skill. The intact 3.22B student kept 55.

The two edits shared a more specific behavior. At the quieter layers the student [generated the exact calculation](reports/cognition.md#did-the-student-generate-the-correct-calculation-on-its-own) on 30 of 48 letter questions and answered 26 of those correctly. At the selected layers it did so on 25 and answered 24 correctly. In both runs every correct letter answer followed an exact calculation. Neither run produced an exact logic calculation. This association on one student and one set of problems cannot establish that the model used the calculation to decide its answer.

**The layer choice mattered for reading with evidence supplied.** The [24-token tool tests](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) cover two catalogs. The quiet-layer edit solved just one reading question and missed all 33 the teacher solved. Both calculation edits lost all 13 successful searches. Neither meets the retention goal.

| Deployment | Complete searches /192 | Reading correct /48 | Teacher reading successes kept /33 |
|---|---:|---:|---:|
| 120B teacher | 47 | 33 | 33 |
| 2.69B recipient | 13 | 28 | 26 |
| Correct calculations | 0 | 32 | 18 |
| Correct calculations at quiet layers | 0 | 1 | 0 |
| Scrambled calculations | 0 | 25 | 23 |
| Answer only, closing work immediately | 4 | 27 | 25 |

### Did a search direction transfer to calculation training?

**One effect transferred across two adapters on the same student.** On an independent catalog the [transferred direction](reports/cognition.md#can-search-directions-transfer-between-adapters) increased predicted web starts from 10 to 24 of 24. Removing the same amount of weight along a reflected direction gave one start. These probes check the first token with a measurement missing. With the measurement supplied, every file gave zero starts.

We recovered the direction removed in the earlier whole-command edit, then projected it into the space of possible outputs of the calculation adapter. Each new adapter keeps seven of eight directions in four layers. It adds 258,048 parameters in 516,832 bytes to the same base file, saving 73,728 bytes of adapter storage. We froze these files before checking the independent catalog.

| Edit | Starts on calibration /24 | Starts on independent /24 | Independent change in preference, missing | Same change, supplied |
|---|---:|---:|---:|---:|
| Calculation parent | 2 | 10 | 0 | 0 |
| Transferred direction | 12 | 24 | +1.250 | +0.677 |
| Its reflection | 0 | 1 | −0.674 | −0.089 |
| Newly measured direction | 10 | 20 | +0.177 | −0.276 |
| Its reflection | 1 | 17 | +0.109 | −0.583 |

Layer 25 retained 22.95% of the old direction’s squared length, compared with 3.04% to 5.52% in the other layers. Editing only layer 25 raised the web margin by 1.076 with missing evidence and 0.979 with supplied evidence. This raises the possibility of a general bias toward making calls. In the calibration catalog, the four-layer edit raised the margin more when evidence was supplied. The [deployment results](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) require the right arguments, a minimal sequence of calls and the correct final answer.

**Only the transferred direction recovered any complete searches.** Its six successes spanned five topics, all with the correct exhibit card supplied and the measurement missing. Five were also teacher successes. It lost eight of the 13 searches the unadapted recipient had solved, gaining one different search. In five topic groups the transferred file beat its reflection and in none did it lose. The two-sided exact sign probability across these five differing topics is 0.0625. We have no evidence here of recovery on a second catalog.

| Deployment | Valid web calls /24 | Right month /24 | Searches /192 | Teacher searches kept /47 | Teacher reading kept /33 |
|---|---:|---:|---:|---:|---:|
| 2.69B recipient | 19 | 17 | 13 | 10 | 26 |
| Calculation parent | 0 | 0 | 0 | 0 | 18 |
| Transferred direction | 9 | 7 | 6 | 5 | 22 |
| Its reflection | 0 | 0 | 0 | 0 | 21 |
| Newly measured direction | 0 | 0 | 0 | 0 | 26 |
| Its reflection | 0 | 0 | 0 | 0 | 23 |

All four edits used 24 tokens per reply on both catalogs. The first two columns cover only the 24 independent cases with the right card and no measurement. The newly measured direction also [lost three complete letter families](reports/cognition.md#how-sensitive-are-the-gains-to-which-puzzles-we-sampled). On the 768-token panel it gained 12 teacher answers and lost 19 relative to the calculation parent. It retained 33 of 92. The net change has an exploratory interval of −18 to +5. Generation rose from 2,838 tokens in 6.8 seconds to 22,632 in 91.1 seconds across 96 questions.

**The transfer cost 24 teacher puzzle answers on balance.** At 768 tokens the transferred edit kept 16 of 92, gaining eight and losing 32 relative to the calculation parent. The exploratory 95% interval runs from 38 fewer to ten fewer. It lost all five complete letter families. [Exact letter calculations](reports/cognition.md#did-the-student-generate-the-correct-calculation-on-its-own) fell from 25 to two of 48. It finished all 96 replies, using 2,526 tokens in 7.1 seconds. The next [input projection test](ACTIVATIONS.md#can-we-keep-the-calculation-update-away-from-tool-inputs) asks whether we can protect the original tool behavior without deleting the same output direction across all contexts.

**The same amount of weight removal can produce very different skills.** We matched each edit to its reflection layer by layer. The transferred direction cost 26 teacher answers relative to its reflection. The reflection retained five complete letter families, sharing three with the calculation parent. It generated zero exact training-format calculations on the letter questions. This is a counterexample to using an exact calculation match as a requirement for successful reasoning. The model could have followed another procedure or used another format.

| 768-token puzzle run | Teacher answers kept /92 | Complete letters /12 | Exact letter calculations /48 | Generated tokens | Batched seconds |
|---|---:|---:|---:|---:|---:|
| Calculation parent | 40 | 5 | 25 | 2,838 | 6.8 |
| Transferred direction | 16 | 0 | 2 | 2,526 | 7.1 |
| Its reflection | 42 | 5 | 0 | 3,399 | 15.1 |
| Newly measured direction | 33 | 2 | 17 | 22,632 | 91.1 |
| Its reflection | 36 | 1 | 15 | 23,236 | 96.6 |

The [first-action replay](reports/cognition.md#why-did-a-predicted-web-start-fail-to-produce-a-valid-command) reproduced all 144 parsed first actions and lengths for the parent and both targeted edits. Of 24 independent requests with the correct card, the transferred file produced the two-token web verb 24 times. Fifteen calls had extra arguments, two requested the wrong month and seven requested the right one. The newly measured file produced the verb 18 times and stopped without an argument every time. The parent produced it eleven times and added extra arguments each time. These measurements use the deployed runner. The earlier first-token probes ran in the intervention model, so the counts can differ.

**Thirteen of the 15 invalid calls with extra fields already contained the right month as their first argument.** Including the seven valid calls, the transferred file wrote the correct prefix 20 times in 24 attempts. The parent did so eight times and the newly measured file zero times. The prefix check came after inspecting the error categories. No rejected command receives credit, and we cannot infer whether a model that stopped at the right time would have used the result correctly.

### Can the calculation adapter leave tool inputs alone?

**The suppression generalized across catalogs. It also removed much of the adapter’s response on puzzles.** We took 504 inputs per layer from the unadapted student as it processed the calibration questions and correct tool replies. We [projected each layer’s update away from those inputs](reports/cognition.md#can-we-suppress-the-calculation-update-on-tool-inputs). At each rank we also tested a reflection with the same weight displacement and singular values before rounding.

| Adapter | Bytes added | Predicted web starts /24 | Predicted starts if evidence supplied /24 |
|---|---:|---:|---:|
| Original calculation | 590,560 | 10 | 0 |
| Rank eight projection | 590,560 | 24 | 0 |
| Rank eight reflection | 590,560 | 0 | 0 |
| Rank four projection | 295,648 | 22 | 0 |
| Rank four reflection | 295,648 | 0 | 0 |

On the independent tool inputs, both projections left less than 0.2% of the original adapter’s response energy at every tested layer, both at the first token and during the request. The reflections amplified that response to more than twice its original energy. On separate rule inputs the projections left about 5% to 27%. These percentages compare squared output norms on fixed activations. They cannot tell us whether the model completed the task.

The [first rank-four replay failed](ACTIVATIONS.md#check-the-memory-layout-during-reload). Matching tensor storage order restored exact replay and rollback on both catalogs. The four exported files were byte-identical across attempts. Only the verified rerun contributes results. Halving the rank saved 294,912 bytes on the adapter. The underlying 2.69B file stayed the same size.

**The rank-eight projection completed 12 of 192 short searches.** The original 2.69B recipient solved 13. Ten were the same searches. The projection lost three and gained two. Both kept ten of the 47 teacher successes but only eight of those were shared. All 12 projected successes came from the same independent catalog condition with a correct card and a missing measurement. With a measurement from the wrong month, the projection still made zero web calls in 24 attempts.

| File | Valid calls /24 | Right month /24 | Searches /192 | Teacher searches kept /47 | Teacher reads kept /33 |
|---|---:|---:|---:|---:|---:|
| 2.69B recipient | 19 | 17 | 13 | 10 | 26 |
| Calculation parent | 0 | 0 | 0 | 0 | 18 |
| Rank eight projection | 20 | 16 | 12 | 10 | 26 |
| Rank four projection | 21 | 17 | 12 | 10 | 26 |
| Rank eight reflection | 0 | 0 | 0 | 0 | 14 |
| Rank four reflection | 0 | 0 | 0 | 0 | 14 |

The [short tests](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) used 24 tokens per reply. The projection kept every reading success of the 2.69B recipient. It missed seven teacher reading successes. The first two columns use the same 24 independent missing-measurement questions as the output-direction experiment.

**Three of the five letter families survived together with the 12 searches.** The projection missed our targets of all five families and all 13 original searches. On the same 96 puzzles the projected student kept 36 teacher answers, up three against the original recipient and down four against the calculation parent.

| Deployment | Teacher puzzles kept /92 | Logic families /12 | Letter families /12 | Generated tokens | Batched seconds | Server buffers in MiB |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B recipient | 33 | 0 | 0 | 66,408 | 119.2 | 3,407.9 |
| Calculation parent | 40 | 0 | 5 | 2,838 | 6.8 | 3,408.4 |
| Rank eight projection | 36 | 0 | 3 | 12,547 | 75.0 | 3,408.4 |
| Rank four projection | 36 | 0 | 4 | 15,678 | 87.5 | 3,408.2 |
| Rank eight reflection | 39 | 0 | 5 | 2,836 | 6.7 | 3,408.4 |
| Rank four reflection | 42 | 0 | 5 | 2,839 | 6.6 | 3,408.2 |

On the [768-token puzzles](reports/cognition.md#how-sensitive-are-the-gains-to-which-puzzles-we-sampled) the projection gained 18 teacher answers and lost 15 against the recipient. The exploratory 95% interval for that difference runs from nine fewer to 16 more. Relative to the calculation parent it gained eleven and lost 15, with an interval of −14 to +6. Fifteen logic responses needed the controller to end the work period. The calculation parent needed zero. Batched time excludes loading. Server buffers are a partial measure of runtime memory.

**The half-rank adapter kept four of five complete letter families, one more than the rank-eight projection.** Both projections solved the same 12 searches and 28 reading questions. Their action records including token lengths matched on 131 of 144 independent episodes. The shorter adapter file took longer to run on puzzles. Twenty-one logic replies needed the controller to end the work period.

The two projections kept 31 of the same teacher answers, with five unique to each. The exploratory 95% interval for that difference spans −7 to +7. Against the original 2.69B recipient, rank four gained 19 teacher answers and lost 16. The interval for the difference runs from ten fewer to 15 more. This small development panel does not establish a net reasoning gain.

**The controls support a tradeoff.** Both reflections retained the parent’s five letter families and solved zero searches. Relative to its own reflection, the rank-eight projection gained ten teacher puzzle answers and lost 13. At rank four the projection gained nine and lost 15. The corresponding 95% intervals for the net changes were −13 to +7 and −13 to +2. We tested both ranks on the same questions and student. A separate student and an independent task sample would be needed to establish that the technique generalizes.

### Can we restore calculation ability without losing searches?

**Neither repair kept all 13 original searches and the five complete letter puzzle families.** Both preserved more of the teacher’s answers than the earlier projection. We tested the same 2.69B file with different small weight updates. Reducing the update from rank eight to rank four saved 294,912 bytes. The base model stayed the same size.

| File | Teacher answers kept /92 | Complete logic families /12 | Same letter families /5 | Searches /120 | Original searches kept /13 |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 92 | 10 | 5 | 20 | 10 |
| Starting 2.69B | 33 | 0 | 0 | 13 | 13 |
| Calculation adapter | 40 | 0 | 5 | 0 | 0 |
| Projection at rank eight | 36 | 0 | 3 | 12 | 10 |
| Repair at rank eight | 43 | 0 | 5 | 10 | 9 |
| Matched reflection at rank eight | 32 | 0 | 1 | 12 | 10 |
| Projection at rank four | 36 | 0 | 4 | 12 | 10 |
| Repair at rank four | 43 | 1 | 4 | 11 | 10 |
| Matched reflection at rank four | 25 | 0 | 0 | 11 | 10 |

The [paired comparison](reports/cognition.md#did-the-repair-keep-the-same-puzzles-and-searches) uses 768 tokens on 96 puzzle questions. The teacher solved 46 of 48 in each skill. Each student repair solved 44, including one the teacher missed. Each kept only 18 of the 33 answers the starting student shared with the teacher. The repairs kept 37 and 34 of the calculation adapter’s 40 teacher successes. Each complete family requires four correct answers.

**The direction of the edit mattered in this experiment.** We protected the inputs seen during tool use and fitted the remaining directions to reproduce the calculation adapter’s responses. Each reflection matches the displacement and singular values before rounding. The repairs kept 11 and 18 more teacher answers than their reflections. The [95% intervals from resampling puzzle families](reports/cognition.md#how-sensitive-are-the-gains-to-which-puzzles-we-sampled) were +1 to +21 and +8 to +29. Against the starting student the interval was −4 to +24 for both. These comparisons reuse one student and one puzzle panel.

The [separate activation test](reports/cognition.md#can-a-second-projection-restore-calculation-responses) supplied checked work and the common answer prefix. Both repairs preserved all 92 of the calculation adapter’s correct preferences at the first distinguishing token on that panel. Replacing just the layer 17 response with its reflection lost two letter preferences at rank eight and four at rank four. This measures a local effect with the work supplied. The independent generation scores above measure the whole task.

The search test allowed 24 tokens per turn. On the independent catalog, each repair gained one new search. Both preserved all 28 previous readings across the two catalogs and added one. Both scored zero on the other catalog’s 72 searches, as did the starting student. The short teacher solved 27 there. These are [limited tool tests](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions).

**Every lost search failed on the first command.** The [replay](reports/cognition.md#why-did-a-predicted-web-start-fail-to-produce-a-valid-command) reproduced the parsed first action and length on all 144 cases per repair. At rank eight, three lost requests added fields after the right month and one joined the month to the verb. At rank four, all three added fields. The [continuation test](ACTIVATIONS.md#can-the-model-use-the-evidence-after-a-malformed-first-call) checks whether the same weights can act on the returned evidence. The original scores give no credit for an invalid command.

### What happened when we accepted the first month?

**Both repairs completed the same 15 searches, including all 13 the starting student solved.** We replayed each file’s own first reply. On invalid requests we inserted a missing space or stopped after the first month field. The parser used the student’s month even if it was wrong. We ran the remaining turns with the same weights, tool service and answer checks.

| File | Strict searches /120 | First replies changed /144 | New successes | Original losses recovered | Complete searches /120 | Correct pairs /60 |
|---|---:|---:|---:|---:|---:|---:|
| Starting 2.69B | 13 | 0 | 0 | 0 | 13 | 3 |
| Repair at rank eight | 10 | 16 | 5 | 4 of 4 | 15 | 5 |
| Repair at rank four | 11 | 9 | 4 | 3 of 3 | 15 | 5 |

The [continuations and matched controls](reports/cognition.md#did-a-valid-command-lead-to-a-correct-decision) reproduced the original search outcomes under strict parsing. Neither repair changed any reading result or any search whose first reply the parser left alone. Both earlier projections and the rank-eight reflection also solved those same 15 searches. This improvement gives us no reason to prefer the fitted weights for search.

The 120B teacher completed 20 searches with the original parser. Each repair now solved 12 of those same requests. We chose this test after observing the errors. We still need a new catalog and the same interface for the teacher and students before drawing a general conclusion. The result leaves the puzzle losses unchanged.

### Did protecting tool inputs also protect reasoning?

**It recovered some of the ability lost during calculation training.** We gave the same 56 pairs and 12 interactive games to the 120B teacher and six versions of one 2.69B student. Each reply could use 768 tokens. Both variants of a problem had to be right to earn a pair. The [Fresh panel](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) excludes the training questions. It has been used for earlier comparisons.

| Model | Pairs /56 | Teacher pairs kept /48 | Games /12 | Question tokens | Batched seconds |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 48 | 48 | 12 | 42,804 | 560.1 |
| 2.69B before calculation training | 24 | 22 | 2 | 64,552 | 172.7 |
| Calculation adapter | 9 | 8 | 0 | 9,582 | 32.8 |
| Rank eight projection | 17 | 15 | 3 | 17,546 | 107.9 |
| Rank eight reflection | 6 | 5 | 0 | 10,586 | 34.5 |
| Rank four projection | 20 | 18 | 5 | 26,195 | 149.6 |
| Rank four reflection | 8 | 7 | 0 | 12,069 | 62.7 |

Tokens count generated replies on the 112 questions. Time includes the games and excludes loading. The reflections control for the size of the weight change and its singular values before rounding. Both projections beat their own reflection on teacher pairs. The differences were ten at rank eight and eleven at rank four. Descriptive 95% intervals from resampling teacher pairs within skill were +4 to +16 and +5 to +17.

**Rank four kept 16 of the starting student's 22 teacher pairs, lost six and added two.** Its net change was −4 with an interval of −9 to +1. It kept one of the original two game wins and added four. Rank four and rank eight both recovered the same seven teacher pairs that calculation training lost. Both still lost three evidence pairs, one grid pair and one balance pair from the original 22. Neither kept any of the teacher’s eight logic or eight letter pairs.

The rank-four result was three pairs ahead of rank eight with an interval of −2 to +8. These are related edits of one student on the same questions. The [8B replication protocol](ACTIVATIONS.md#does-input-projection-protect-a-second-student) tests the procedure on another checkpoint with the same short tool budget. It does not test long-budget equivalence.

In the [three shared evidence failures](reports/cognition.md#did-changing-the-measurement-change-the-final-answer), both projections returned the same valid choice after the correction changed. Rank four reached the work limit on both questions in two of these pairs. The original recipient solved both in each pair. Each [two-layer edit](INQUIRY.md#can-we-keep-just-two-of-the-four-layer-updates) recovered two of those three pairs.

### What transferred to the 8B student?

**The method for reducing interference transferred. Search recovery remains untested on this checkpoint.** We fitted a new calculation adapter on the native Ministral 8B model and repeated the input projection with this student's own activations. Both projections left less than 0.21% of the original adapter’s response energy across all four layers on independent web starts and command arguments. The matched reflections left more than 280%. The [layer measurements and actions](reports/cognition.md#does-protecting-tool-inputs-work-on-the-8b-student) use separate examples from those used to fit the projections.

| File | First replies at limit /144 | Searches /120 | Reading /24 | Direct puzzles /96 | Teacher puzzles kept /23 |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 0 | 20 | 15 | 23 | 23 |
| Original 8B | 144 | 0 | 0 | 15 | 14 |
| Calculation adapter | 19 | 0 | 2 | 0 | 0 |
| Rank eight projection | 134 | 0 | 0 | 18 | 11 |
| Rank eight reflection | 16 | 0 | 2 | 0 | 0 |
| Rank four projection | 133 | 0 | 0 | 16 | 10 |
| Rank four reflection | 17 | 0 | 2 | 0 | 0 |

The unedited student exhausted the 24-token limit on every first request. The projections largely restored that behavior. Both reflections made 13 initial lookups, four correct. Neither completed a search. The 8B model had no successful searches for the projections to preserve.

**Nine of the original 15 puzzle successes survived each projection.** Rank eight gained nine different puzzles and rank four gained seven. Every puzzle solved by any 8B variant was a logic question. Only rank eight solved both sides of even one reversal. No variant solved an entire four-question family. The teacher solved two pairs under this short limit and 92 individual questions at 768 tokens. These short tests leave long-budget retention unresolved.

### Which searches can the 14B student teach?

**The 14B model succeeded mostly when it had the correct card.** On the [independent catalog](reports/cognition.md#can-the-unedited-14b-student-complete-independent-searches), we tested the unadapted model with the same sources, parser and 24-token limit as the other short tests. Each row requires the minimal sequence of correct calls and a grounded answer. The longer teacher comparison allows 768 tokens per turn and changes the prompting for deliberation.

| Starting evidence | 14B short | 120B short | 120B deliberating |
|---|---:|---:|---:|
| Right card without a measurement /24 | 18 | 13 | 24 |
| Right card with another month's measurement /24 | 19 | 5 | 24 |
| Missing card across three conditions /72 | 1 | 2 | 69 |
| All searches /120 | 38 | 20 | 117 |
| Separate reading controls /24 | 14 | 15 | 24 |

The 14B model retained 18 of the short teacher's 20 searches, all five complete search pairs and ten of 15 reading successes. It answered 21 direct puzzles correctly, including 14 of the teacher's 23. It still missed 79 searches solved by the deliberating teacher.

### Did the input projection protect the 14B model?

**It recovered one of two lost searches and left the other unsolved.** We repeated the [same procedure](ACTIVATIONS.md#does-the-projection-protect-14b-search-decisions) at layers 4, 7, 17 and 25 on the native 14B model. The unadapted replay matched every earlier action and puzzle answer. The short tests give every model 24 tokens per reply. Reading supplies the evidence. Each search requires valid calls, correct arguments and the right final decision.

| 14B file | Searches /120 | Wrong month /24 | Reading /24 | Puzzles /96 | Logic pairs /24 |
|---|---:|---:|---:|---:|---:|
| Original | 38 | 19 | 14 | 21 | 0 |
| Calculation training | 36 | 18 | 19 | 17 | 1 |
| Protected rank eight | 37 | 18 | 20 | 19 | 2 |
| Rank eight reflection | 36 | 18 | 18 | 16 | 0 |
| Protected rank four | 37 | 18 | 20 | 19 | 1 |
| Rank four reflection | 36 | 18 | 18 | 16 | 0 |

The two protected files both lost the same wrong-month search. Both gained seven supplied readings and lost one of the original fourteen. This loss fails the protection requirement. On the puzzles each gained three answers and lost five compared with the original. Neither solved a letter pair. The [individual outcomes](reports/cognition.md#does-protecting-tool-inputs-work-on-the-14b-student) distinguish individual successes from getting both directions of a comparison right.

The short teacher solved 20 searches. Both protected files kept 18 of them. With deliberation and 768 tokens per turn the teacher solved 117. The short 14B files kept 37 of those, leaving 80 unsolved. They each kept 18 of the deliberating teacher’s 92 puzzle answers. Comparing across limits measures the remaining gap under these policies. It cannot tell us what the students would have done with the same allowance.

### Does halving the adapter preserve the same skills?

**The weight change repeated across three students. Preserving reasoning remains unresolved.** We protected the 504 activations used to write tool replies in each student. On an independent catalog the adapter’s squared response was below 0.22% of its original value at each measured layer, both at the start and later in a command. The matched reflections exceeded 232%. These checks cover two ranks and four layers on the 2.69B, 8B and 14B students from the same model family. The [full comparison](reports/cognition.md#what-did-protecting-the-same-inputs-preserve-across-students) includes every student’s original decisions.

Four singular directions carried between 90.6% and 99.7% of the protected update’s squared weight magnitude across the twelve layers tested. We compared actual reloaded files on the same independent catalog and the same 96 direct puzzles. Each entry under Search and Reading counts the successes shared by both ranks. Neither rank had any other successes on those two tasks.

| Student | Adapter bytes saved | Search /120 | Reading /24 | Puzzles at rank eight | Puzzles at rank four | Puzzle gains | Puzzle losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B | 294,912 | 12 | 17 | 18 | 17 | 0 | 1 |
| 8B | 589,832 | 0 | 0 | 18 | 16 | 0 | 2 |
| 14B | 688,136 | 37 | 20 | 19 | 19 | 1 | 1 |

The 8B baseline completed no searches, so its zeros provide no evidence for preservation. All four lost puzzle answers were logic decisions. The 8B and 14B lost the same question that both teacher modes solved. On 14B the gain elsewhere hid a drop from two complete logic pairs to one. On 8B the only complete logic pair disappeared. The 2.69B loss came from a different problem. [Rank and overlap measurements](reports/cognition.md#did-halving-the-adapter-rank-preserve-the-same-decisions) use the saved weights and count identical decisions.

On the shared loss the question asked for one true statement. The 8B and 14B students both chose the person who made three statements true. Both got the other instruction right. I verified that each rank-four file contains exactly the first four directions of the rank-eight file at each of the four sites. The [next comparison at fixed rank](ACTIVATIONS.md#can-small-adapter-directions-protect-a-rule-reversal) tests all 70 choices of four directions per layer on training questions. We will evaluate the selected files against the original leading four on other questions.

These savings affect only the adapters. The 14B base stayed at 13,945,031,680 parameters. Peak PyTorch allocation was 27.95 GiB with both ranks held for comparison. The two tool evaluations took 45.7 and 46.1 seconds, respectively. We have no evidence of a speed gain here. The [next experiment](ACTIVATIONS.md#can-we-restore-calculation-responses-while-leaving-search-inputs-alone) uses calculation activations to choose what to keep in the space remaining after tool protection.

### When does the 14B model refresh the record?

**The 14B model can select the right month and still search too often.** We varied the requested exhibit and the displayed measurement independently. The two matching combinations need a verdict. The two mismatches need a WEB command with the requested month. The six check exhibits produced twelve related sets of four. They are separate from the catalog with 120 searches. Here we measure one complete reply.

| Model | Correct web request /24 | Unnecessary web request /24 | Correct verdict /24 | Complete sets /12 | Correct missing card requests /12 |
|---|---:|---:|---:|---:|---:|
| Unedited 14B | 24 | 15 | 7 | 1 | 0 |
| Common gain 2.39B | 6 | 1 | 13 | 0 | 12 |

We measured how much the 14B model's preference for WEB over the best competing action rose when the measurement went stale. With no intervention the increase averaged 2.76 logits on the first group and 3.15 on the check group. On the check group we [exchanged the final feed-forward output](reports/cognition.md#can-the-final-projection-learn-the-14b-search-decision) at the last prompt token. An exchange with the other requested name raised that contrast to 6.42. An exchange with the other observation raised it to 6.23. Both interventions increased the contrast in all twelve sets in each group. An exchange changing both inputs kept the relevance of the record fixed and yielded 3.25 on the check group.

The swap measures a change in relative scores. The [free responses](reports/cognition.md#can-the-file-give-the-entire-response-without-a-hint) show the 14B model's limitations. We [froze a test](ACTIVATIONS.md#can-a-14b-decision-about-stale-evidence-transfer-to-the-239b-file) that transfers only the change in preference to the final projection of the 2.39B model. Its targets preserve the smaller model's existing action scores on matching records, missing cards, post-lookup decisions and puzzle controls.

### Did the 2.39B model learn when to refresh a record?

**Partly. It became better at asking for a missing observation and often kept asking after it arrived.** The new file changes 12,288 three-bit weights in the final feed-forward projection. It has the same 2,386,197,504 parameters and 1,413,442,464 bytes as Common gain. It runs independently of the 14B model. We rejected it as a replacement.

We found a recurring pattern across the two model sizes. In each of the 12 check sets, changing only the name or only the record used to supply the last feed-forward output increased the contrast between a stale and a current record. Changing both at once had a much smaller average effect. The [intervention table](reports/cognition.md#can-the-final-projection-learn-the-14b-search-decision) uses the strongest competing request or verdict as the alternative to WEB.

| Model | Check contrast | Swap name | Swap record | Swap both |
|---|---:|---:|---:|---:|
| Unedited 14B | 3.15 | 6.42 | 6.23 | 3.25 |
| Common gain 2.39B | 0.09 | 3.23 | 3.20 | 0.38 |

We fit the 2.39B model to the 14B change in preference on six training exhibits. For the same editing budget, the controls applied the average shift across all four cases or applied the requested changes to matching records instead. The check exhibits were separate. All model files passed reload and rollback checks.

| 2.39B file | Check contrast | Correct requests /24 | Correct verdicts /24 | Complete sets /12 |
|---|---:|---:|---:|---:|
| Common gain | 0.09 | 6 | 13 | 0 |
| 14B interaction | 1.59 | 19 | 8 | 2 |
| Mean shift | 0.07 | 17 | 0 | 0 |
| Reversed | −1.68 | 13 | 0 | 0 |

This is evidence that the direction of the edit matters on these prompts. All three edits used known evidence states. These comparisons leave open whether a simpler rule using just those labels could have worked as well.

**The [independent catalog](reports/cognition.md#can-the-same-student-refresh-a-stale-record-and-accept-the-current-one) showed how often the improvement survived a second turn.** Each of 24 questions appeared once with the wrong observation and once with the right one. Both requires solving the same question in both conditions. The longer teacher run allowed deliberation and changed the prompt.

| Model | Right first request | Finished stale case | Read current record | Both /24 |
|---|---:|---:|---:|---:|
| 120B at 768 tokens | 24 | 24 | 24 | 24 |
| 120B at 24 tokens | 6 | 5 | 15 | 5 |
| 14B at 24 tokens | 24 | 19 | 14 | 12 |
| Common gain at 24 tokens | 14 | 1 | 12 | 1 |
| 14B interaction at 24 tokens | 20 | 2 | 11 | 2 |
| Mean shift at 24 tokens | 20 | 3 | 1 | 0 |
| Reversed at 24 tokens | 20 | 2 | 0 | 0 |

The interaction edit kept ten of the original twelve current-record answers, lost two and added one. On 13 of its 20 correct first requests it made further calls. Nine of 24 stale cases used all three turns for WEB commands. The two successes on both versions shared none of the short teacher's five paired successes. No 2.39B variant solved both versions under both comparison directions on even one exhibit.

Across [both catalogs](reports/cognition.md#can-the-smaller-physical-files-still-use-tools), the interaction edit lost seven of the 11 searches the starting file shared with the short teacher and gained one. It retained five of 47 teacher searches overall and 14 of 33 teacher reading cases. The starting file retained 11 and 16 respectively. The edited file took 21.4 seconds in batches excluding loading and used 3,251.2 MiB of server buffers. The [follow-up](ACTIVATIONS.md#can-the-weight-edit-learn-when-to-stop-searching) tests the decision to stop after the right measurement arrives.

### Did the student stop after finding the observation?

**Often it stopped searching and copied the source name.** We gave the same student a stale record, a correct lookup and its result. The earlier 14B interaction edit asked for another lookup in 14 of 24 checks. The [new conditional edit](reports/cognition.md#can-an-edit-preserve-the-decision-to-stop-after-a-lookup) did so in four. Only four replies started with a verdict. Two gave the right decision, exhibit and measurement. Fifteen started with the source name and one with a number. All replies ended within the budget.

The conditional edit reduced the preference for further calls according to the strength of the leading verdict. A control applied the average reduction everywhere after lookup. Both produced the same replies on all 24 checks after trimming whitespace. A third edit tried to preserve the original scores at those positions. Each file still has 2,386,197,504 parameters and occupies 1,413,442,464 bytes.

**When we let the student choose its own actions, it lost more than it gained.** Each of the [24 questions](reports/cognition.md#can-the-same-student-refresh-a-stale-record-and-accept-the-current-one) came with a stale record in one trial and the right record in another. The first column counts correct initial requests in the stale condition. Another call counts the subset that kept searching immediately afterward. Both requires correct answers on the same question in both conditions. The final columns cover [two catalogs](reports/cognition.md#can-the-smaller-physical-files-still-use-tools) with 24 tokens per reply.

| 2.39B file | Right request /24 | Another call | Solved stale /24 | Solved current /24 | Both /24 | Searches /192 | Teacher searches kept /47 | Teacher readings kept /33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Common gain | 14 | 8 | 1 | 12 | 1 | 26 | 11 | 16 |
| 14B interaction | 20 | 13 | 2 | 11 | 2 | 12 | 5 | 14 |
| Conditional | 19 | 4 | 4 | 6 | 1 | 14 | 6 | 9 |
| Mean | 20 | 6 | 4 | 7 | 1 | 14 | 6 | 11 |
| Preserve | 19 | 11 | 2 | 12 | 2 | 12 | 5 | 15 |

Compared with Common gain, the conditional edit lost seven previously shared teacher searches and gained two. It lost seven shared readings and gained none. The 120B teacher solved both versions of five questions under the short limit and all 24 with the longer deliberation prompt. None of the three new edits met the [retention criteria](ACTIVATIONS.md#can-the-weight-edit-learn-when-to-stop-searching). The test exposes a specific failure to address next. When the model has the measurement it needs, it must use it to choose and support a verdict.

### Can we keep just two of the four layer updates?

**The ranking repeated on new internal measurements. The lowest-ranked pair completed more searches.** We tested [all 16 combinations](reports/cognition.md#which-layer-updates-preserved-the-response-to-corrections) of the rank-four adapter's updates. We wanted the original student's response to a correction and the four-layer adapter's response to a changed rule. Lower scores indicate a closer match across both. The two selected exports each add 73,728 parameters and 147,936 bytes to the same 2.69B student.

| Layers | Selection error | Replication error | Correct direct evidence pairs /16 | Searches /192 | Teacher searches kept /47 |
|---|---:|---:|---:|---:|---:|
| No adapter | 0.5000 | 0.5000 | 1 | 13 | 10 |
| All four | 0.5000 | 0.5000 | 0 | 12 | 10 |
| 4 and 25 | 0.6173 | 0.6014 | 2 | 13 | 10 |
| 7 and 17 | 0.7408 | 0.7751 | 0 | 15 | 12 |

The two endpoints each have error 0.5 by construction. The direct evidence test compares only the two candidate tokens. In [independent tool use](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions), layers 4 and 25 kept exactly the original 13 searches. Layers 7 and 17 kept all 13 and gained two. Both kept every previously solved reading control. All the search successes were on the second catalog with a correct card and no measurement. Both files answered immediately on all 24 wrong-month cases, which required another lookup.

**The two edits matched the teacher on 19 reasoning pairs each, with only 12 in common.** On Fresh, layers 4 and 25 lost seven of the original 22 and gained four. Layers 7 and 17 lost four and gained one. The descriptive 95% interval for the difference between edits was −7 to +7 pairs, resampling the teacher's successes within each skill. Neither edit kept any of the teacher's eight logic or eight letter pairs.

| Layers | Teacher pairs kept /48 | Strict game wins /12 | Correct orders allowing separators /12 | Both button tests completed /12 |
|---|---:|---:|---:|---:|
| No adapter | 22 | 2 | 7 | 12 |
| All four | 18 | 5 | 6 | 12 |
| 4 and 25 | 19 | 0 | 7 | 12 |
| 7 and 17 | 19 | 8 | 9 | 10 |

The teacher won all 12 games. The [game records](reports/cognition.md#did-the-layer-choice-help-infer-the-button-order) show why the eight-win gap overstates the evidence for better inference. Seven of the answers from layers 4 and 25 gave the right sequence with spaces or commas. The game requires three letters together. We kept strict scoring and [prioritized another 36 games](ACTIVATIONS.md#does-the-game-difference-replicate-on-other-buttons) with other button labels to check both outcomes.

### Did the game gain repeat on other buttons?

**The edit at layers 7 and 17 won two extra games overall. Its answers contained fewer correct orders.** We ran the [two additional panels](ACTIVATIONS.md#does-the-game-difference-replicate-on-other-buttons) under the same 768-token policy. The teacher won all 36 games. The student had to choose two distinct tests and give the right sequence without separators. The diagnostic permits spaces or commas in that sequence.

| Panel | Games | Strict wins before | Strict wins after | Same wins | Orders before | Orders after |
|---|---:|---:|---:|---:|---:|---:|
| Main | 24 | 8 | 8 | 2 | 20 | 13 |
| Repeat | 12 | 6 | 8 | 4 | 11 | 8 |

Only six of the original fourteen wins survived. The edit added ten and lost eight. Allowing separators gave 21 correct orders across both panels, down from 31. The edit also completed both tests in 28 games, down from 36. The six button sets each reuse six possible mappings. We cannot treat all 36 games as independent evidence.

| Reasoning panel | Teacher pairs solved | Recipient kept | Edit kept | Shared | Gain | Loss |
|---|---:|---:|---:|---:|---:|---:|
| Main | 95 | 39 | 27 | 23 | 4 | 16 |
| Repeat | 48 | 17 | 15 | 10 | 5 | 7 |

On these separate questions the edit kept 42 of 143 teacher successes. The recipient kept 56. These losses disqualify the two-layer file despite its two extra game wins. The [paired results](reports/cognition.md#did-the-layer-choice-help-infer-the-button-order) also track the other layer selection and the four-layer projection as their tests finish.

### Did the layer ranking protect corrected decisions?

**The selected layers beat the opposite choice on corrections on both panels. The advantage did not extend to the other reasoning tasks in aggregate.** We ranked the six possible two-layer subsets of a calculation adapter by how the model’s internal response changed when we altered one premise. The two files have the same size and use the same 2.69B base. Each test gives the model a maximum of 768 tokens per question or game turn. We checked that the three evaluation panels and the two panels used to measure activations have no questions in common by exact text.

| Both follow-up panels | Corrections /24 | Other teacher pairs /119 | All teacher pairs /143 | Games won /36 |
|---|---:|---:|---:|---:|
| Unadapted student | 17 | 39 | 56 | 14 |
| All four layers | 12 | 40 | 52 | 12 |
| Selected layers 4 and 25 | 16 | 37 | 53 | 6 |
| Opposite choice 7 and 17 | 5 | 37 | 42 | 16 |

Across the two panels the selected layers solved 12 corrections missed by the opposite choice and missed one the opposite choice solved. That accounts for the entire net difference of eleven teacher pairs. The two edits solved only 26 of the same 37 other pairs. Relative to the unadapted student, the selected edit gained 13 teacher pairs and lost 16. We reject both edits as replacements.

**Removing two of the four updates traded game wins for better responses to corrections.** Relative to all four layers, the selected edit improved from 12 corrections to 16, gaining eight and losing four. It shared just 35 of the four-layer file’s 52 teacher pairs, gained 18 and lost 17. It lost eight game wins and added two. The adapter shrank from 295,648 to 147,936 bytes. The base stayed at 2.69B. A [separate experiment](ACTIVATIONS.md#can-paired-teacher-decisions-guide-a-physical-width-cut) now tests paired sensitivities when cutting the dense weights themselves.

| Main panel | Teacher pairs kept /95 | Gains | Losses | Corrections solved /16 | Games won /24 |
|---|---:|---:|---:|---:|---:|
| Unadapted student | 39 | – | – | 12 | 8 |
| All four layers | 37 | 9 | 11 | 9 | 6 |
| Selected layers 4 and 25 | 35 | 7 | 11 | 9 | 5 |
| Opposite choice 7 and 17 | 27 | 4 | 16 | 4 | 8 |

The 16 correction pairs are part of the 95. They account for five of the eight extra pairs solved by the selected layers over the opposite choice. We inspected this breakdown after seeing the scores. Each edit repeated the same valid answer on every correction the student previously solved and then lost. In those cases both prompts exhausted the deliberation allowance five times out of five for the selected layers and once out of nine for the other layers. This timing alone cannot tell us whether more time would help.

| Repeat panel | Teacher pairs kept /48 | Gains | Losses | Corrections solved /8 | Games won /12 |
|---|---:|---:|---:|---:|---:|
| Unadapted student | 17 | – | – | 5 | 6 |
| All four layers | 15 | 5 | 7 | 3 | 6 |
| Selected layers 4 and 25 | 18 | 6 | 5 | 7 | 1 |
| Opposite choice 7 and 17 | 15 | 5 | 7 | 1 | 8 |

On Repeat the selected edit kept all five corrections solved by the unadapted student and added two. We could not reproduce the timing pattern because this edit lost no corrections here. Both panels use the same model family and type of problem. These results suggest the ranking can distinguish which of two edits will better preserve a specific response. They leave transfer to another model open.

The [individual loss counts](reports/cognition.md#which-corrections-did-the-layer-choices-lose) separate repeated choices from unrecognized replies. The [game comparison](reports/cognition.md#did-the-layer-choice-help-infer-the-button-order) checks the same files with and without strict formatting.

### Did any weight edit recover complete rule families in direct mode?

**No. All eleven edits scored zero of 24 complete families.** The teacher itself failed this test in direct mode. The teacher column below uses the [deliberating teacher's 92 successes](reports/cognition.md#can-a-direct-answer-recover-what-the-teacher-solved-with-deliberation). The gains and losses compare the same questions against the direct 2.69B recipient. A constant family gives the same nonempty name on all four versions.

| Direct answer | Correct /96 | Teacher kept /92 | Gained | Lost | Both logic instructions /24 | Constant logic families /12 |
|---|---:|---:|---:|---:|---:|---:|
| Recipient | 19 | 19 | 0 | 0 | 0 | 0 |
| Selected sites | 22 | 21 | 12 | 10 | 0 | 8 |
| Quiet sites | 17 | 15 | 7 | 11 | 0 | 7 |
| Reversed teaching | 19 | 17 | 8 | 10 | 0 | 7 |
| Rank four interaction | 21 | 21 | 12 | 10 | 0 | 7 |
| Rank four complement | 20 | 20 | 1 | 0 | 0 | 0 |
| Rank four SVD | 22 | 21 | 12 | 10 | 0 | 8 |
| Gate for one | 19 | 19 | 7 | 7 | 2 | 0 |
| Gate for three | 8 | 8 | 1 | 12 | 0 | 0 |
| Sum of gates | 10 | 9 | 8 | 18 | 0 | 6 |
| Remove 24 channels | 19 | 19 | 0 | 0 | 0 | 0 |
| Re-encode one block | 19 | 19 | 0 | 0 | 0 | 0 |

The SVD projection and its rank-eight parent solved precisely the same 22 questions. They agreed on 92 of 96 answers, including many mistakes. The interaction projection solved 21 of those 22 and agreed with the parent on 82 answers. The discarded directions alone preserved all 19 of the recipient's correct answers and added one. None of these adapters solved both instructions with fixed clues even once, in either task.

The conditional gate was the only edit to answer both logic instructions on any pair. It did so twice but exchanged seven correct answers for seven others. Its advantage on the earlier two-token comparison did not improve the total number of questions solved independently. The longer student runs test whether the edits change what happens during deliberation.

### Did the interaction we preserved cause the answers?

**Removing the interaction at the answer position changed zero of 96 correct versus incorrect outcomes on the replication panel for each of the three original adapters.** The [causal test](reports/cognition.md#does-the-adapter-use-the-rule-and-clues-together-at-the-decision-position) scores which of two tokens the model prefers. A tie counts as a miss. It leaves earlier positions active. The selected adapter had two changes on discovery, so even this small effect did not repeat.

Removing the component shared by a family's four versions changed 18 outcomes for the selected adapter on replication. It gained seven and lost six on logic, gained three and lost two on letters. The differences between removing the interaction and removing either the rule or the clues alone were inconclusive. An interaction formed earlier could still affect the answer.

The [rank-four interaction fit](reports/cognition.md#do-the-reduced-adapters-preserve-the-interaction-on-other-prompts) preserved 97.60% to 99.89% of the local interaction on the replication prompts. It beat SVD on four of eight layer and task comparisons. Preserving this particular internal response was a poor guide to solving complete families.

The cost of the original selected adapter was substantial. In the [independent catalog](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) at 24 tokens it lost all 13 previous searches, including the ten shared with the teacher. It kept 12 of 15 teacher reading successes, down from all 15.

**The discarded directions alone kept all 13 searches and gained one.** The extra success required looking up a measurement with the exhibit card already supplied. It completed the opposite comparison for a previously half-solved pair. The number of fully solved pairs rose from three to four. The edit kept the same 17 reading successes. On the first catalog it still completed no searches and kept the same 11 reading successes. One additional search on one catalog is too little evidence for a reliable improvement.

The interaction projection and the SVD control both lost all 13 independent searches. All five physical files kept those same 13. This comparison changes how many weights are affected and where they act. It cannot tell us whether limiting the edit to the final layer was responsible.

### Did the adapter learn names instead of logical roles?

**Rotating the names reversed the apparent logic gain.** On the original 48 questions the selected adapter improved from 19 to 20 correct. Across all assignments of the same four names to the same four roles, it fell from 431 to 364 correct out of 1,152. Both files exactly reproduced the original answers on replay. The [permutation test](reports/cognition.md#does-the-answer-track-the-role-or-the-name) has 12 underlying families. The 1,152 answers are related measurements.

| Direct logic result | Recipient | Selected adapter |
|---|---:|---:|
| Correct on all 24 name assignments | 8 of 48 | 0 of 48 |
| Agreement with the most frequently chosen role | 82.12% | 47.57% |
| Agreement with the most frequently chosen name | 33.33% | 62.76% |
| Chose the name most often correct when present in training | 29.69% | 48.78% |

In all 12 families the adapter increased consistency by name and decreased consistency by role. Preference for the name with the highest fraction of correct training labels increased in nine of 12. A valid rule based only on role would choose that name 25% of the time, even if the rule were wrong.

The quiet-site adapter chose the favored name 68.23% of the time, and the reversed-label control did so 55.03% of the time. Reversing the two targets leaves the frequency of each name unchanged. Neither adapter solved any question under every assignment. These controls support testing whether label frequency matters.

The [counterbalanced experiment](ACTIVATIONS.md#can-counterbalanced-training-prevent-a-preference-for-particular-names) gives each name three correct answers in twelve presentations of a paired example. Its control gives each of the two original winners five and each other name one. Both use six different assignments, the same verified teacher pairs and the same 108 optimizer steps. Renaming the original answers and checking them against the new clues avoids using the teacher on evaluation prompts for training.

### Did deliberation help the selected adapter?

**The selected adapter solved two complete letter families and lost ground overall.** At the 768-token limit the recipient answered 33 questions correctly and the edited file answered 29. All were teacher successes. In logic the edit gained seven and lost six. On letters it gained six and lost eleven. Both files finished every question.

| 768-token student | Logic /48 | Letters /48 | Both instructions /48 | Whole families /24 | Generated tokens | Batched seconds |
|---|---:|---:|---:|---:|---:|---:|
| Four projections, 2.69B | 12 | 21 | 3 | 0 | 66,408 | 119.2 |
| Selected adapter | 13 | 16 | 8 | 2 | 57,714 | 129.4 |

Both-instruction successes increased from zero to two on logic and from three to six on letters. The edited model used fewer tokens but took longer in this batched run. The [paired results](reports/cognition.md#does-changing-the-instruction-change-both-answers-correctly) separate successful reversals from changing between two incorrect answers.

### Did balancing the names teach the rule?

**Balancing reduced the preference for previously frequent winners, but the student became more consistent about picking a particular name.** Relative to the skewed control, the balanced student lost 82 correct answers across all permutations. It improved in two of the twelve families, declined in nine and tied in one. The original direct test scored 19 of 96 for balanced training and 23 for skewed training. Each repeated a single name across all four versions of nine original logic families.

| Direct file | Correct /1152 | Favored training name | Same name as most common choice | Both instructions /576 | Both clue sets /576 | All four /288 |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B recipient | 431 | 29.69% | 33.33% | 0 | 160 | 0 |
| Selected adapter | 364 | 48.78% | 62.76% | 16 | 21 | 0 |
| Balanced | 301 | 27.17% | 78.47% | 4 | 8 | 0 |
| Skewed | 383 | 53.39% | 66.49% | 23 | 26 | 2 |
| Conditional gate for one | 438 | 31.51% | 52.60% | 40 | 103 | 1 |

The [paired comparisons](reports/cognition.md#does-the-answer-track-the-role-or-the-name) hold each name assignment fixed. One test changes how many statements must be true. The other negates the clues. Both require two correct answers. All four requires both changes to work together. Each family has 24 name assignments. The favored name always refers to the original training labels, including when evaluating a retrained file.

The conditional gate gave at least one correct instruction pair in ten of twelve families. It lost correct clue pairs in eight. Its seven extra individual answers came from six families improving, five declining and one tying. Only one of 288 sets was entirely correct.

### Did programming the gate cause the change?

**The gate for one raised accuracy on requests for one true statement from 1 to 97 correct while reducing accuracy on requests for three from 430 to 341.** On requests for one it gained 96 answers and lost none. On requests for three it gained 35 and lost 124. That leaves just seven extra correct answers across both instructions. The table counts correct answers under all permutations of names. A pair requires correct answers for both requested counts with the same clues and names.

| Same-size 2.69B file | One /576 | Three /576 | Pairs /576 | Gained /1152 | Lost /1152 |
|---|---:|---:|---:|---:|---:|
| Recipient | 1 | 430 | 0 | 0 | 0 |
| Re-encode same block | 1 | 430 | 0 | 0 | 0 |
| Remove same channels | 1 | 430 | 0 | 0 | 0 |
| Gate for one | 97 | 341 | 40 | 131 | 124 |
| Gate for three | 2 | 181 | 0 | 37 | 285 |
| Sum of gates | 103 | 112 | 0 | 147 | 363 |

The [matched controls](ACTIVATIONS.md#does-the-programmed-gate-explain-the-correct-instruction-changes) show that simply overwriting or silencing the same channels cannot explain the correct instruction pairs. The gate for one also changed 186 of the 576 responses when asked for three, even though the intervention was designed for one. This edit fails the joint test of instruction changes, clue changes and whole sets. All observations come from the same twelve puzzle families.

At 768 tokens the [quiet sites and reversed teaching controls](reports/cognition.md#does-changing-the-instruction-change-both-answers-correctly) retained 23 and 20 of the teacher's 92 successes, respectively. The selected adapter retained 29. It outperformed both controls and still missed four more teacher successes than the recipient. Across these three adapters, the largest net losses were on letter problems.

### Does practicing every assignment of names help?

**The improvement repeated on a narrow diagnostic.** We changed who played each role in 36 pairs solved by the 120B teacher. A solver checked all 24 assignments for each pair. The 1,728 prompts still represent only 19 underlying training problems. We [refit the last feed-forward layer](ACTIVATIONS.md#can-teaching-every-name-assignment-repair-the-programmed-logic-gate) on those prompts. Every export uses the same 24 channels in the same 2.69B student. The four reloaded files passed the replay and rollback tests.

Each test problem has two instructions and two versions of the clues. At the first token distinguishing the two competing names, we checked which name scored higher. A complete problem requires all four preferences to be correct. Each panel uses twelve other problems. These are development measurements.

| File | Complete on first panel /12 | Complete on second panel /12 | One true on second /24 | Three true on second /24 |
|---|---:|---:|---:|---:|
| Previous gate for one | 2 | 0 | 6 | 22 |
| Refit instruction alone | 2 | 0 | 8 | 23 |
| Refit clues alone | 6 | 1 | 15 | 19 |
| Refit both | 4 | 4 | 18 | 20 |
| Refit both with displaced labels | 0 | 0 | 1 | 24 |

Changing the clue weights helped more than changing the instruction weights alone in both panels. The combined edit gained three complete problems and lost one on the first panel. On the second it gained four. On individual requests for one true statement it gained twelve correct preferences in that second panel. It lost two preferences on requests for three. The control that assigned the wrong names with the same frequencies still favored the three-statement answer on every variant of eleven problems per panel.

**Free answers improved on the old development puzzles.** The [full comparison](reports/cognition.md#can-balanced-names-separate-the-instruction-from-the-clues) uses all 24 assignments per problem. A pair requires both instructions. A set adds both versions of the clues. The final columns count underlying problems with more or fewer complete sets than the previous gate.

| Same-size file | Both instructions /576 | Complete sets /288 | Better /12 | Worse /12 |
|---|---:|---:|---:|---:|
| Recipient | 0 | 0 | 0 | 1 |
| Previous gate for one | 40 | 1 | 0 | 0 |
| Refit instruction | 62 | 3 | 1 | 0 |
| Refit clues | 79 | 11 | 5 | 1 |
| Refit both | 98 | 10 | 7 | 1 |
| Displace labels | 0 | 0 | 0 | 1 |

On the original 48 logic questions, the 120B teacher answered 46 correctly with deliberation. At 24 tokens the combined edit kept 20, up from 19 for the recipient. It gained seven of those teacher successes and lost six. Each edited file still occupies 1,572,387,744 bytes.

### What survived a change in clue structure?

**The combined edit became better at switching between the two instructions. It remained sensitive to the way equivalent clues were written.** We froze the weights and generated [twelve other problems](ACTIVATIONS.md#will-the-logic-edit-survive-equivalent-and-structurally-different-clues). Each has three forms. We first used statements about pairs of people. We then expressed the same statements by switching each negation and naming the other two people. Finally we moved one name between statements to produce lists of different sizes while preserving the number of true statements for each person. Each problem still has the same two winners.

| Model at 24 tokens | Answers /144 | Both instructions /72 | Four versions /36 | Pairs correct in all forms /24 |
|---|---:|---:|---:|---:|
| Intact 3.22B | 50 | 1 | 0 | 0 |
| Recipient 2.69B | 63 | 1 | 0 | 0 |
| Previous gate | 46 | 1 | 0 | 0 |
| Refit instruction | 53 | 3 | 0 | 0 |
| Refit clues | 52 | 7 | 2 | 0 |
| Refit both | 61 | 12 | 2 | 1 |
| Displace labels | 59 | 1 | 0 | 0 |

Relative to the recipient, the combined edit gained twelve pairs and lost the one previous success. It gained 17 individual answers and lost 19. Six of 24 pairs were correct under familiar wording, three under the equivalent rewrite and three with different list sizes. Rewriting alone cost the combined edit eleven correct answers and added five. It solved all four questions on one original problem, zero under the equivalent rewrite and one with changed sizes. That misses the prediction of an advantage on every form. No student solved all twelve versions of any problem.

**Which weight changes mattered?** Switching from the previous gate to the combined refit added eleven fresh instruction pairs while keeping the one that the previous gate had solved. Of those eleven gains, seven also appeared with the clue refit alone and one with the instruction refit alone. Three required the combination among the tested files. On the older name assignments the corresponding counts were 40, three and 29, with another seven gains that either refit achieved by itself. Of 21 pairs lost on the older assignments, 14 were lost with the clue refit alone and preserved with the instruction refit alone. Changing how the model interprets clues accounted for many improvements and many regressions.

**The teacher comparison changes the interpretation.** At 24 tokens per answer the 120B teacher solved 59 questions and five pairs. The combined edit solved 61 questions, keeping 36 teacher answers and two teacher pairs. The recipient had kept 45 teacher answers and one teacher pair. The short limit hid much of the teacher's capability on the older puzzles. We score the longer budget separately.

The [detailed scores](reports/cognition.md#does-the-same-decision-survive-a-change-in-clue-structure) count the same decisions before and after each change. The observations reuse twelve problems. They do not establish preservation of the teacher's reasoning.

### What does the teacher gain from deliberation?

The 120B teacher went from 59 correct direct answers to 141 correct answers with deliberation enabled. It gained 84 and lost two. All three misses hit the 768-token limit. Every completed answer was correct. The teacher generated 95,919 tokens in 808 seconds across the 144 questions, compared with 327 tokens in 16 seconds in direct mode. Both timings exclude loading.

| Model and response limit | Correct /144 | Both instructions /72 | Both instructions and both clue polarities /36 | All twelve versions /12 |
|---|---:|---:|---:|---:|
| Teacher, 24 | 59 | 5 | 0 | 0 |
| Teacher, 768 | 141 | 69 | 33 | 9 |
| Recipient 2.69B, 24 | 63 | 1 | 0 | 0 |
| Refit both factors 2.69B, 24 | 61 | 12 | 2 | 0 |
| Recipient 2.69B, 768 | 61 | 6 | 0 | 0 |
| Refit both factors 2.69B, 768 | 43 | 3 | 0 | 0 |

At 24 tokens the refit kept 59 of the teacher's 141 long-budget successes and missed 82. The recipient kept 61. All twelve pairs solved by the refit were among the teacher's 69. Only one of the twelve survived all three ways of stating the clues. The existing edit helps the student switch instructions in specific settings. It has yet to preserve that skill across equivalent formulations.

The direct and deliberating modes differ in both prompt and allowance. These results establish a demanding reference for [the comparison at equal token limits](reports/cognition.md#does-the-same-decision-survive-a-change-in-clue-structure). They cannot isolate the effect of model size. We also test whether [changing only 24 rows of weights](ACTIVATIONS.md#can-the-clue-weights-ignore-a-rewrite-but-still-respond-to-a-reversal) makes the answer less sensitive to equivalent wording while keeping the response to a real change.

### Did the edit still help with 768 tokens?

**No.** With 24 tokens, changing 24 channels raised the number of complete instruction pairs from one to twelve. With 768 tokens the same change reduced the number from six to three. The edit gained two of the teacher’s pairs and lost five. Neither student solved both instructions under both clue polarities on even one of the twelve underlying problems at the longer limit.

| File at 768 tokens | Correct /144 | Teacher answers kept /141 | Teacher pairs kept /69 | Generated tokens | Batched seconds |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 141 | 141 | 69 | 95,919 | 808 |
| Starting 2.69B | 61 | 60 | 6 | 104,774 | 162.9 |
| Refitted 2.69B | 43 | 43 | 3 | 107,048 | 146.3 |

The 120B teacher solved five pairs under both policies and **64 more with deliberation**. On [those same 64 pairs](reports/cognition.md#does-the-same-decision-survive-a-change-in-clue-structure), the starting student solved zero with 24 tokens and five with 768. The refitted student solved ten with 24 tokens and three with 768. The short-answer improvement did reach some problems the teacher needed longer to solve in this run. It did not translate into better performance when both models could deliberate. The 72 pairs reuse twelve underlying problems.

Both students returned a final reply to every question. The [stopping records](reports/cognition.md#did-longer-answers-preserve-the-same-teacher-decisions) show that 137 starting replies and 143 edited replies used the full 741-token work allowance. The controller then supplied the answer boundary, reserving up to 24 tokens. The starting file named a valid candidate 139 times and the refit did so 128 times. Each student allocated 3,407.9 MiB in server buffers. Timings exclude loading.

The teacher used its own stopping policy. We matched the total allowance, so we can measure the gap under these policies. The edited file changes every generated step, including the tokens the model uses to reason. The [crossed replay](ACTIVATIONS.md#does-the-final-layer-edit-damage-the-work-or-the-answer) holds the work fixed while switching which file produces the answer. A second comparison holds the answering file fixed while changing who generated the work.

### Which direct logic gains survived deliberation?

**On each of two panels, just one teacher-solved pair stayed correct at both budgets after the refit.** We tracked the [same rule reversals](reports/cognition.md#does-deliberation-recover-the-rule-switch-on-the-same-problems) within each 2.69B file. Each pair uses identical clues and asks for the name satisfying one true statement or three. Each panel contains twelve problems, each expressed six ways. The panels use different groups of names.

| Panel | File | Teacher solved /72 | Kept at 24 | Kept at 768 | Both | Lost at 768 | Gained at 768 |
|---|---|---:|---:|---:|---:|---:|---:|
| Structure | Starting | 69 | 1 | 6 | 0 | 1 | 6 |
| Structure | Refit | 69 | 12 | 3 | 1 | 11 | 2 |
| Rewrites | Starting | 59 | 1 | 3 | 0 | 1 | 3 |
| Rewrites | Refit | 59 | 10 | 4 | 1 | 9 | 3 |

The 120B reference used 768 tokens. The 24-token student answered directly and the 768-token student could deliberate. Of the 20 paired successes the refit lost when switching policies, ten repeated the same name for both instructions, one reversed the answers, six gave other incorrect combinations of valid names and three had an invalid or missing answer. On Rewrites all nine losses contained two valid names. Simply enforcing valid output could not recover these losses.

### Did the original work recover the lost answers?

**The result reversed on the second panel.** On the first panel the 120B teacher solved 69 instruction pairs. The starting 2.69B model kept six and the refit kept three. They shared only one. A fresh run reproduced exactly which pairs each model kept on both panels.

In the [crossed test](reports/cognition.md#which-stage-of-generation-changed-the-decision), each model wrote its own intermediate work. We matched the number of work tokens across both models and both instructions in each pair, then let each model answer from each version. Both models kept one additional pair under replay. All five original losses remained.

| Work from | Answer from | Teacher pairs kept /69 | Gained vs refit | Lost vs refit | Original losses recovered /5 |
|---|---|---:|---:|---:|---:|
| Refit | Refit | 4 | 0 | 0 | 0 |
| Starting | Refit | 5 | 4 | 3 | 4 |
| Refit | Starting | 1 | 1 | 4 | 0 |
| Starting | Starting | 7 | 6 | 3 | 5 |

On the second panel the teacher solved 59 pairs. The starting model kept three and the refit kept four. They had no successes in common. Under matched replay the refit kept five. Restoring only the writer recovered one of the three original losses but lost all five refit successes. Restoring the reader also recovered one original loss and kept five pairs overall.

| Panel | Work length | Starting only | Refit only | Restore writer | Restore reader | Writer minus reader | 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|
| Structure | Matched | 7 | 4 | 5 | 1 | +4 | 0 to +8 |
| Rewrites | Matched | 3 | 5 | 1 | 5 | −4 | −9 to 0 |
| Structure | Up to 96 | 0 | 9 | 7 | 1 | +6 | −1 to +15 |
| Rewrites | Up to 96 | 1 | 5 | 8 | 0 | +8 | +3 to +13 |

The reversal remains when we exclude all pairs where a writer stopped before the 741-token cap. The two mixed settings then scored five versus one on Structure and one versus four on Rewrites. The 95% intervals in the table resample the twelve underlying problems per panel.

Shorter work favored restoring the writer over restoring the reader on both panels. That comparison alone is insufficient. On Structure the unmodified refit with short work still beat both mixed settings. These are replays of prefixes with a fixed answer boundary. Mixing two files for diagnosis earns no deployment credit.

### Can we read the instruction and the clues separately?

**We found a clue signal that changes decisions on both panels. Replacing the model’s own signal with it failed to improve the model.** We fitted [linear readouts](reports/cognition.md#can-attention-recover-the-clues-from-across-the-prompt) at all 26 layers using training examples. The discovery set selected the mean across prompt positions at layer 22 and the final prompt position at layer 18. Both readouts identified the requested instruction on all 336 held-out prompts. Decoding the two names from the clues was much harder.

| Test | Pairs | Layer 22 mean, decoded | Layer 18 last, decoded | Refit | Insert mean | Insert last | Insert mean from opposite clues |
|---|---:|---:|---:|---:|---:|---:|---:|
| Replication | 24 | 4 | 5 | 4 | 1 | 1 | 0 |
| Structure | 72 | 8 | 23 | 11 | 9 | 5 | 1 |
| Rewrites | 72 | 13 | 8 | 14 | 14 | 9 | 0 |

Decoded requires recovering both names from twelve possibilities under both instructions. In the intervention we replaced just the 24 clue activations at the last token, with the refitted instruction gate unchanged. The four rightmost columns require the correct first token for both prompts, chosen from the full vocabulary. These are different tests. A high decoding score did not predict which intervention would help.

Changing only the clues in the source of the mean cost eight pairs on Structure and fourteen on Rewrites. The respective paired 95% intervals were two to fifteen and seven to twenty-two. Changing only the instruction in that source cost zero and two pairs. This is evidence that the mean carries specific information about the clues. Against the refit, substituting the mean lost two pairs on balance on Structure and broke even on Rewrites, where it traded seven gains for seven losses. It also lost three pairs on Replication.

We rejected using an attention group for uniform averaging under the [predeclared test](ACTIVATIONS.md#does-uniform-attention-expose-more-of-the-clues-than-the-last-token). No complete answers, searches or deployment savings are credited for these interventions.

### Did more consistent clue weights improve reasoning?

**We rejected the edit.** We used the same training examples for three new versions of the 2.69B file. One learned from equivalent examples alone. The second also penalized the model for representing equivalent clues differently. A control applied the same pressure to clues with opposite meanings. We verified that only 24 rows in the last feed-forward layer changed. All files stayed at 2,692,905,984 parameters and 1,572,387,744 bytes.

| Student at 24 tokens | Same name after rewrite /48 | Correct /144 | Both instructions /72 | Both instructions in all forms /24 | Kept from the deliberating teacher /141 |
|---|---:|---:|---:|---:|---:|
| Previous combined refit | 26 | 61 | 12 | 1 | 59 |
| Equivalent examples alone | 21 | 64 | 12 | 0 | 62 |
| Tie equivalent clues | 29 | 63 | 7 | 0 | 61 |
| Tie opposite clues | 30 | 65 | 3 | 0 | 63 |

The penalty reduced the squared difference between equivalent training signals by 92% relative to using the same examples alone. It also reduced the difference between opposite clues by 69%. On the development questions it gained one correct pair and lost six relative to the previous refit. It solved three pairs with familiar clues, three with equivalent clues and one with different list sizes. The deliberately wrong control repeated the same name most often after a rewrite. It lost all twelve previously correct pairs and gained three others.

The [training and answer tables](reports/cognition.md#can-a-penalty-tie-equivalent-clues-without-tying-opposite-clues) separate internal changes from freely generated answers. These are twelve related problems we used to identify the failure. The [independent test](ACTIVATIONS.md#can-the-clue-weights-ignore-a-rewrite-but-still-respond-to-a-reversal) uses new name groups and rewrites only half the clues. The activation test swaps the 24 clue values while leaving the instruction fixed. It measures how much a harmless rewrite and a genuine reversal each change the preference between the two possible winners.

### Why did opposite clues help under one instruction?

**One branch of the edited network still appears to favor the answer to the first instruction when the student receives the second.** In each puzzle, the two instructions ask for the person who makes exactly one or exactly three statements true. Negating all four clues swaps those two winners. We copied the 24 clue activations from that opposite puzzle at the final prompt position, holding the instruction and every weight fixed.

Each number below measures the average drop in the correct name’s first-token score relative to its rival. A negative number means that the wrong clues helped the correct name. These are changes in a two-name comparison. They do not measure how often the student answered correctly.

| Clue weights in the 2.69B student | Development, one | Development, three | Replication, one | Replication, three |
|---|---:|---:|---:|---:|
| Combined refit | +15.594 | −3.962 | +14.554 | −3.168 |
| Equivalent examples | +15.694 | −4.005 | +13.826 | −3.029 |
| Tie equivalent clues | +8.623 | −2.198 | +7.558 | −1.595 |
| Tie opposite clues | +3.508 | −0.928 | +2.992 | −0.637 |

The [opposite signs](reports/cognition.md#did-the-two-pathways-respond-to-different-changes) appeared in the averages for every puzzle family, twelve per panel. We checked that pattern after seeing the instruction averages. All four edits share one gate, so this is one mechanism across related files. For the combined refit on the replication panel, copying the instruction signal from the opposite rule lowered the correct margin under **both** instructions, by 5.777 and 5.805. The [full swap table](reports/cognition.md#does-the-clue-signal-still-distinguish-an-equivalent-rewrite-from-a-reversal) includes equivalent rewrites, changes to the other branch and joint swaps.

The fitted gate was trained to activate for one and stay quiet for three. The clue weights point toward the winner for one. Any residual positive gate response under three could therefore work against the right answer. This led to the [test of subtracting the learned response to three](ACTIVATIONS.md#can-a-signed-gate-remove-the-interference-under-three-true-statements).

| Direct answers on the second panel | Correct /144 | Instruction pairs /72 | Both instructions and polarities /36 | Pairs across all three forms /24 |
|---|---:|---:|---:|---:|
| Starting 2.69B | 51 | 1 | 0 | 0 |
| Combined refit | 63 | 13 | 2 | 0 |
| Equivalent examples | 59 | 11 | 2 | 0 |
| Tie equivalent clues | 58 | 8 | 1 | 0 |
| Tie opposite clues | 49 | 2 | 0 | 0 |
| Intact 3.22B | 51 | 0 | 0 | 0 |
| 120B teacher | 58 | 3 | 0 | 0 |

The combined refit gained 13 pairs and lost the one pair solved by the starting student. It shared one of the teacher’s three successes at this limit. [Changing the wording and order](reports/cognition.md#do-the-new-weights-handle-partial-rewrites-and-reordered-clues) still broke every complete pair at least once. Each response had 24 tokens. The 144 questions reuse twelve underlying problems.

**With deliberation the 120B teacher solved 59 of 72 instruction pairs.** It solved 16 of 24 across every form. All 127 finished answers were correct. Of the 17 replies that ran out of tokens, one used original clues, seven used partially rewritten clues and nine reordered them. The runs allowed 768 tokens per question.

The teacher gained 56 pairs beyond its three direct successes. The refitted student at 24 tokens solved nine of those 56 and one of the other three. Its remaining three successes were on pairs where the teacher timed out. Of the ten shared pairs, seven used original clues, three used partial rewrites and none used reordered clues. These comparisons use different budgets. A matched test requires giving the student the same allowance.

### Did changing 24 rows fix the rule switch?

**The wrong clues now weaken the correct answer under both instructions in all 24 puzzle families, averaged within each family.** We changed only 24 rows in the last feedforward gate of the 2.69B model. We subtracted the learned signal for three true statements from the signal for one. Adding the same signal made the original error worse. The files passed byte checks, reload and rollback. Each still has 2,692,905,984 parameters and occupies 1,572,387,744 bytes.

The [activation swaps](reports/cognition.md#does-subtracting-the-second-instruction-repair-the-clue-response) measure the drop in preference for the correct name over the opposite winner when we inject the wrong clues. The table shows the instruction that previously failed. The other instruction kept a positive average in every case.

| Test | Original refit | Subtraction | Addition |
|---|---:|---:|---:|
| Development, drop for three | −3.962 | +9.842 | −16.929 |
| Second panel, drop for three | −3.168 | +11.080 | −16.770 |
| Families with positive drops under both instructions /24 | 0 | 24 | 0 |
| Families preferring the right name on all eight prompts /24 | 3 | 2 | 0 |

The two panels helped us choose this edit. They establish that we can control the direction of a specific response in this model. Even with the corrected direction, the right name beat its opposite on every prompt in only two families. A separate panel is reserved for confirmation.

We then [matched the same pairs](ACTIVATIONS.md#do-repaired-clue-effects-identify-the-decisions-that-survive) to complete generated answers. Of the 48 pairs probed on each panel, the teacher solved 45 and 42 with a 768-token allowance. For both instructions we required opposite clues to reduce the preference for the right name by more than the absolute change from equivalent clues. This compares what the model does with a change in meaning and a change in wording.

| Test on both questions in a pair | Development before → after /45 | Second panel before → after /42 |
|---|---:|---:|
| Responded more to changed meaning | 1 → 44 | 3 → 40 |
| Preferred the correct name to its opposite | 25 → 23 | 21 → 25 |
| Generated both correct answers in 24 tokens each | 9 → 8 | 10 → 11 |

The edit gained seven teacher pairs and lost seven across these matched prompts. The counts reuse wordings of the same underlying puzzles. They show why a response to changed clues alone is a poor test of whether the student can solve the problem.

Including the third wording expands each panel to 72 instruction pairs. The table counts pairs solved by the teacher at 768 tokens that the student solved with 24 tokens per question. The intervals resample the twelve families on each panel. The opposite edit lost every pair on both panels. Subtraction produced mixed results against the original refit.

| Panel | Teacher | Original refit | Subtraction | Gained | Lost | Net change, 95% interval | Addition |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 69 | 12 | 8 | 2 | 6 | −12 to +2 | 0 |
| Second panel | 59 | 10 | 12 | 6 | 4 | −5 to +9 | 0 |

### What happens when all four names compete?

**The channel contribution predicts which way the score moves. The student still often chooses the wrong person.** In two more 2.69B files we doubled or halved just the 24 clue rows that feed the corrected gate. Every other byte stayed unchanged. For every prompt tested, the four scores after loading each file exactly matched the scores from intervening at the last position of the original prompt. Each file still takes 1,572,387,744 bytes.

For a [fixed rival](reports/cognition.md#do-the-24-channels-favor-the-winner-over-all-three-rivals), the sign of the contribution from the 24 channels predicted the direction of the margin change from half to double. It agreed on 95 of 96 comparisons in development, 94 of 95 on the second panel and 94 of 94 on the reserved panel. We excluded three ties or zero predictions across the panels. These measurements concern the final layer, where a channel's contribution goes almost directly to the score. They test the local calculation and its implementation.

| Panel | Two names, original → double | Four names, original → double | Four names, half | Four names, 24 channels alone |
|---|---:|---:|---:|---:|
| Development | 23 → 39 | 9 → 14 | 3 | 19 |
| Second | 26 → 37 | 14 → 21 | 8 | 23 |
| Reserved | 22 → 30 | 9 → 10 | 3 | 13 |

All entries require both questions correct out of 48 pairs. The last column scores the edited channels in isolation. Among the 87 pairs the teacher solved on the first two panels, doubling raised four-name preferences from 22 to 32. Exact short answers fell from 19 to 17. [A separate test](ACTIVATIONS.md#does-amplification-help-the-first-token-and-hurt-the-rest) swaps which model finishes the first token's reply. We still require the full correct answer.

Including all three wordings, the doubled file retained eight of 69 teacher pairs on the first panel, gaining five and losing five. On the second it retained 15 of 59, gaining eight and losing five. The respective net intervals were −9 to +11 and −6 to +12. Students had 24 tokens per question and the teacher had 768. Neither comparison establishes a gain.

On the [reserved panel](reports/cognition.md#does-the-signed-gate-help-on-previously-unseen-name-groups), the signed file and the original refit each solved 12 of 72 pairs at 24 tokens. The signed file gained three and lost three against the refit. Doubling then gained six and lost three against the signed file, reaching 15. The net change had an interval from −4 to +11. Halving kept six pairs and adding the opposite instruction signal solved zero. These counts include every pair, regardless of teacher performance.

An [exploratory calculation](reports/cognition.md#do-the-same-channels-respond-to-the-combination-of-rule-and-clues) used four prompts per set. Changing either the rule or the clues swaps the winner. Changing both restores it. We aligned the scores by name, added the original and double-change scores and subtracted the other two. With the original signed file, the right name then led under all four conditions in 18, 21 and 12 of 24 sets across the three panels. The uncombined scores achieved this in zero, two and zero sets. This calculation uses the candidates and multiple prompts. It suggests a signal worth studying inside the model. It earns no credit for independent reasoning.

### Did the extra signal help the first token or the rest of the answer?

**It helped most at the first token.** We kept that token, including mistakes, and asked either file to finish the reply with the remaining 23 tokens. Neither file received a correct prefix or a list of possible answers. The [crossed runs](reports/cognition.md#does-the-signal-that-starts-the-reply-also-finish-it) compare the exact same first choice with two different continuations. All counts below require two complete, correct replies.

| Panel | Signed throughout | Signed then double | Double throughout | Double then signed | Change from double throughout |
|---|---:|---:|---:|---:|---:|
| Development /72 | 8 | 3 | 8 | 16 | +8 |
| Second /72 | 14 | 9 | 16 | 24 | +8 |
| Reserved /72 | 12 | 10 | 14 | 17 | +3 |

Using the stronger signal only at the first choice gained 19 pairs and lost zero against the resumed double controls. Some replays changed. We checked the two replies in each pair for the same outcome category in the earlier full run, the new full run and the same-file resumption. Categories were exact, correct beginning with extra text, other wrong or timeout. Among the 205 stable pairs out of 216, the switch gained 18 and lost zero. Compared with the earliest uninterrupted double runs on all pairs, the switch gained 21 and lost three. The former reserved panel informed the subsequent work.

### Can the change fit in one set of weights?

The [new weight test](reports/cognition.md#can-a-single-up-projection-recover-the-clue-contrast) used 1,632 matched training prompts and protected the response after the first name token. Four descendants of the signed file changed only 24 rows apiece. Every file still contains 2,692,905,984 parameters in 1,572,387,744 bytes. We scored them on 144 new prompts with a 24-token allowance. The four names appeared together in none of the earlier test groups or training groups. Each prompt was asked independently.

| File | Correct /144 | Invalid /144 | Pairs /72 |
|---|---:|---:|---:|
| Original signed | 69 | 1 | 10 |
| Direct doubling | 75 | 17 | 17 |
| Fitted contrast | 76 | 3 | 19 |
| Fitted sum | 62 | 0 | 4 |
| Fitted doubling | 79 | 0 | 20 |
| Contrast without protection after the first token | 75 | 7 | 17 |

The fitted contrast gained eleven pairs and lost two against the signed file. Its net gain had a 95% interval from +2 to +16 pairs. It clearly outperformed adding the opposite responses. Against fitted doubling it gained two and lost three, with an interval from −7 to +4. These results do not establish an advantage from using opposite clues. Protecting the token after the first choice reduced the measured change there from 2.526 to 0.525 on training inputs and cut invalid answers from seven to three on new problems. The net gain of two pairs had an interval from −2 to +7.

### Can one loaded model reproduce the timing gain?

**Yes, on these short logic tasks.** A [local llama.cpp runner](reports/cognition.md#can-one-model-change-the-gain-at-the-first-token) loads only the signed model. It changes two scale fields in each quantization block of the 24 edited rows for prompt processing. It restores them before predicting the second token. No task selector or answer choices are supplied. The two other timing controls amplify the signal throughout the response or only after the first choice.

| Panel | Original | Double throughout | Later only | First only | First only gained / lost against original |
|---|---:|---:|---:|---:|---:|
| Development | 8 | 8 | 3 | 16 | 9 / 1 |
| Second | 14 | 15 | 8 | 24 | 10 / 0 |
| Third | 12 | 14 | 10 | 17 | 6 / 1 |
| Fourth, new | 10 | 17 | 9 | 22 | 12 / 0 |

Every cell counts pairs out of 72 requiring two exact replies at 24 tokens each. On the fourth panel the 95% interval for the net gain against the original was +5 to +19 pairs, resampling the twelve underlying families. Against constant doubling the switch gained five and lost none, with an interval of zero to +14. Different batching can change the exact answers. All comparisons in this table use the same runner and batch size. The earlier static fits used the server.

Across the four panels, first-token amplification raised the total from 44 to 79 correct pairs out of 288, gaining 37 and losing two. Only the fourth panel was new. The three earlier panels influenced the choice of intervention.

**How many of the teacher’s successes did we keep?** At the same 24-token limit the 120B teacher solved only thirteen pairs across the four panels. The original student solved three of those thirteen and the timed student solved six, keeping the original three. On the fourth panel the teacher solved two pairs. The student with the timed edit solved one of those two. On the third panel alone the timed student went from twelve to seventeen correct pairs while still solving only one of the teacher’s three. This is why the [longer comparison](ACTIVATIONS.md#does-first-token-amplification-survive-deliberation) gives each model 768 tokens.

On other short prompts the timed student solved 29 of 48 logic questions, up from 25, and zero of 48 riddles. It matched ten of twelve reference verdicts and none of the 24 complete tool requests. Fifty of the new logic pairs still failed. The long-budget teacher comparisons are separate.

The model has 2,692,905,984 parameters and occupies 1,572,387,744 bytes. The switch uses 83,072 bytes of host state. CUDA model, compute and cache buffers totaled 2,384.05 MiB. On the GB10 the first-only run took 11.698 seconds for 732 prompts including 17.12 milliseconds to switch the rows. The original took 11.548 seconds. The runs produced 1,964 and 1,972 tokens respectively. This single measurement excludes loading and detokenization. A final replay after restoring the weights reproduced every baseline token.

### How much does the teacher gain from time to think?

**The 120B teacher solved 239 of 288 pairs at 768 tokens, up from thirteen at 24 tokens.** It gained 227 pairs and lost one. The longer run also lets the teacher write out its work. The comparison measures the combined effect of the budget and the reasoning mode. Each pair requires two correct replies under opposite instructions.

| Panel | Pairs at 24 tokens | Pairs at 768 tokens | Gained | Lost | Correct individual replies at 768 | Unfinished |
|---|---:|---:|---:|---:|---:|---:|
| Development | 5 | 69 | 64 | 0 | 141 | 3 |
| Second | 3 | 59 | 56 | 0 | 127 | 17 |
| Third | 3 | 56 | 53 | 0 | 125 | 19 |
| Fourth | 2 | 55 | 54 | 1 | 123 | 21 |

All 516 finished replies at the longer limit were correct. The other 60 reached the limit and count as failures. On the fourth panel the teacher solved 22 of 24 pairs under the original wording, 16 after partial rewrites and 17 after reordering. These are related puzzles built from twelve groups of names in each panel. This test covers only one kind of logic.

**Which of those 239 successes fit in a short student reply?** At 24 tokens, the original student matched 41. Amplifying 24 channels on its first token increased this to 72, gaining 33 and losing two. The edited model missed 167. Its seven additional successes on pairs the teacher missed do not offset those losses. On the fourth panel alone the edit gained ten teacher pairs and lost none. Only this last panel was fresh for the edit. The [unequal-budget comparison](reports/cognition.md#which-of-the-thinking-teachers-successes-fit-in-a-short-student-reply) measures answer overlap. It cannot tell us whether the student used the same reasoning.

**What did the student keep at that budget?** With 768 tokens each, the first-token edit retained six of the teacher's 111 successes across the third and fourth panels. The original student retained seven. Both versions failed to finish their work voluntarily on 287 of 288 prompts. They could still write a short answer after the work limit.

| Panel | Student timing | Pairs /72 | Teacher kept | Teacher missed | Teacher gains / losses vs original |
|---|---|---:|---:|---:|---:|
| Third | Original | 2 | 1 | 55 | 0 / 0 |
| Third | First only | 2 | 1 | 55 | 1 / 1 |
| Fourth | Original | 8 | 6 | 49 | 0 / 0 |
| Fourth | First only | 7 | 5 | 50 | 1 / 2 |

On the fourth panel, the first-token edit gained one pair and lost two. Its descriptive 95% interval ran from four lost to two gained. All 144 calculations reached the work limit. The edit had gained twelve pairs with the short template. Changing the budget also changes the instructions and enables generated work. The comparison does not isolate extra tokens as the cause.

**How did timing matter within the third panel?** We tested the signed 2.69B file on the third panel. It generated its own calculation once for each prompt. We [reused the same work](reports/cognition.md#does-the-timing-gain-survive-a-longer-calculation) and changed the timing of the same 24 rows during its answer. Every comparison below gives the student a total of 768 tokens. First only applies to the first free token after the calculation.

| Answer weights | Correct /144 | Pairs /72 | Teacher pairs retained /56 | Teacher pairs missed | Teacher gains / losses vs original |
|---|---:|---:|---:|---:|---:|
| Original | 50 | 2 | 1 | 55 | 0 / 0 |
| Double throughout answer | 48 | 1 | 1 | 55 | 1 / 1 |
| First only | 50 | 2 | 1 | 55 | 1 / 1 |
| Later only | 48 | 1 | 1 | 55 | 0 / 0 |

First only gained one pair and lost one against the original. The interval for its net change was −3 to +3 pairs, resampling groups of names. The student reached the 741-token work limit on 143 questions. Only one reply closed its own work, and that answer was wrong. The original and First only both finished every answer within budget. A finished answer could still be wrong.

The student with First only solved 17 pairs under the direct template. With the longer template it lost sixteen of those and picked up one new pair. The [duration test](ACTIVATIONS.md#where-does-extra-work-start-to-cost-correct-answers) separates the change in system instruction from the amount of generated work.

### Did the longer instruction or the extra work hurt?

**The largest drop appeared before any calculation.** On the third panel the [prefix comparison](reports/cognition.md#when-does-the-same-work-prefix-start-to-hurt) kept the answer allowance at 24 tokens. With the brief instruction and no work, first-token amplification solved seventeen pairs. Adding the model’s standard guidance without any calculation reduced that to four. Both inputs ended with the same answer boundary. The guidance adds 121 tokens, changes the instructions and includes special delimiters. This experiment cannot distinguish those factors.

| Third panel | Original /72 | First only /72 | First only with work from opposite instruction /72 |
|---|---:|---:|---:|
| Brief instruction, no work | 12 | 17 | – |
| Extended instruction, no work | 2 | 4 | – |
| Extended, 4 tokens of work | 4 | 5 | 5 |
| Extended, 16 tokens | 1 | 1 | 2 |
| Extended, 64 tokens | 4 | 5 | 2 |
| Extended, 128 tokens | 4 | 3 | 1 |

Every draft reached 128 tokens. The shorter trials used prefixes of the same draft. Opposite borrows work from the paired question and serves only as a control. At the two longest prefixes, using the student’s own work did better than borrowing the opposite work. Scores remained low and did not change consistently with length.

**The initial drop repeated on the fourth panel.** Moving from the brief instruction to the extended one with no calculation cost eighteen correct pairs and added two, taking the score from 22 to six. The student kept six of the teacher's 55 successes, down from nineteen. With four tokens of its own work the student solved four pairs, with sixteen it solved none, with 64 it solved two and with 128 it solved four. The opposite-rule control solved four, one, zero and three respectively. A benefit from extra calculation remains unproven.

**Shortening the instruction alone was insufficient at 768 tokens on the third panel.** In the [same long runner](reports/cognition.md#does-a-shorter-instruction-preserve-more-reasoning-at-768-tokens) the brief instruction led to 142 premature stops and two work limits. The extended instruction led to one voluntary closure and 143 limits. Both solved two pairs with first-token amplification, with no solved pair shared between instructions. The brief version solved two of the teacher’s 56 and missed 54. Across all prompts it used 2,976 generated or reserved tokens versus 106,884 with the extended instruction.

We [checked the 142 early stops](reports/cognition.md#did-a-complete-answer-appear-before-the-premature-stop) without changing the original scores. Thirty gave exactly the correct answer, 41 gave the answer under the opposite instruction and 71 gave neither. Accepting early stops as final replies would have reduced complete pairs from two to zero.

### Can we trace the instruction failure to a gate?

**Changing the gate recovered more correct first choices than changing the clue responses alone.** The last feed-forward layer contains 24 channels with two inputs. The gate controls how strongly the other input, the up projection, contributes to the answer. We [exchanged those inputs](reports/cognition.md#which-final-activations-change-with-the-longer-instruction) at the last prompt position. In every comparison the recipient used the extended system instruction and the donor used the brief one. Neither generated any work. The question and answer boundary were identical except in the opposite-rule control.

| Panel | Unchanged | Gate | Up | Both | Gate under opposite rule | Nearby channels |
|---|---:|---:|---:|---:|---:|---:|
| Development | 2 | 15 | 1 | 15 | 0 | 2 |
| Replication | 3 | 17 | 4 | 19 | 3 | 3 |
| Third | 4 | 9 | 5 | 16 | 0 | 4 |
| Fourth | 6 | 18 | 5 | 18 | 0 | 6 |

Each number counts pairs out of 72 where the first token matched both correct names in the full vocabulary. All arms used the same doubling of the 24 up responses. On the two check panels, changing the gate alone gained nineteen pairs and lost two, raising the total from ten to 27. Changing both inputs raised it to 34. The reverse experiment took gate responses from the extended prompt and placed them into the brief one. Correct first-token pairs fell from 38 to ten. This identifies a point at which the instructions can disrupt the choice. We have not shown which earlier layers created the error.

**Can the smaller model do this by itself?** We [changed 24 gate rows](reports/cognition.md#can-we-store-the-gate-correction-in-the-smaller-model) in layer 25 of the 2.69B file. The 120B teacher selected 128 solved pairs from the first two panels. We trained the student to reproduce its own short-instruction gate response on the same question under the extended instruction. One common direction was added to twelve rows and subtracted from the other twelve, then packed to four bits. All other bytes stayed fixed. The files still have 2,692,905,984 parameters and occupy 1,572,387,744 bytes each.

On the two check panels, the root mean square error of the gate response fell from 0.800 to 0.293 and from 0.809 to 0.304. Averaging the target over the two opposite rules gave errors of 0.642 and 0.608. Exchanging them made errors worse than the original. The new weights also disturbed the short-instruction responses by 0.198 and 0.176. This is a prediction about an internal signal. We score complete answers separately and count lost teacher successes.

### Did the stored gate improve complete answers?

**Yes, under the extended instruction with the work field closed immediately.** On two check panels the gate edit gained nineteen correct pairs and lost four. The net gain repeated across both panels. The original and edited files used the same first-token amplification, with no second prompt or answer prefix. Both had 24 tokens for the answer.

| Instruction | Panel | Original /72 | Edited /72 | Gained | Lost | Teacher successes kept | Teacher successes missed |
|---|---|---:|---:|---:|---:|---:|---:|
| Extended | Third | 4 | 10 | 8 | 2 | 7 of 56 | 49 |
| Extended | Fourth | 6 | 15 | 11 | 2 | 13 of 55 | 42 |
| Brief | Third | 17 | 15 | 1 | 3 | 13 of 56 | 43 |
| Brief | Fourth | 22 | 23 | 3 | 2 | 20 of 55 | 35 |

The 120B teacher had 768 tokens. Under the extended instruction, the edited student kept twenty of the teacher’s 111 successes, up from ten. That change includes fourteen gains and four losses. The [paired measurements](reports/cognition.md#can-we-store-the-gate-correction-in-the-smaller-model) give descriptive 95% intervals of three to nine and two to seventeen for the net gains on all pairs, resampling the twelve groups in each panel. The student still solved fewer pairs than the unmodified gate with the brief instruction. With that shorter instruction the edit gained four pairs and lost five, so it fails strict preservation.

**Did the distinction between the two rules matter?** A control used the average of the two short targets for each pair. It solved just two pairs in each panel under the extended instruction. Relative to that control, matching each rule to its own target gained eight pairs and lost none on the third panel. On the fourth it gained fifteen and lost two. Across both panels, eighteen of the 23 gains and both losses were on teacher successes.

Exchanging the two rule targets in training dropped the score to zero under the extended instruction. All three fits used the same prompts, positions, number of parameters and storage. The intervention is sensitive to which rule the example calls for. It still operates within a single puzzle family.

| Gate fit across both panels | Extended pairs /144 | Brief pairs /144 | Extended teacher overlap /111 |
|---|---:|---:|---:|
| Original | 10 | 39 | 10 |
| Matched rule | 25 | 38 | 20 |
| Average of opposite rules | 4 | 35 | 4 |
| Exchanged rules | 0 | 13 | 0 |

On separate short controls, the gate edit raised the score from 29 to 30 of 48 one-question logic problems, gaining two and losing one. Neither file solved any of 48 riddles or completed any of 24 tool requests. The same twelve verdicts yielded ten correct in each file. Both runs used 2,384.05 MiB of GPU buffers and 83,072 bytes of host switching state. On this mix of 732 prompts the original took 15.11 seconds and the edit took 15.20 seconds, excluding loading. Each timing is one measurement.

After all three fits, a fresh load of the original model reproduced the initial reply records on all 732 prompts in every scheduling condition.

### Which individual recoveries could we predict?

On the two check panels, the gate exchange identified **sixteen of the nineteen pairs the weight edit recovered** under the extended instruction. It also predicted three gains that did not happen. We counted the same question under both rules and required both first tokens for the swap and both complete answers for the stored edit.

| Panel | Predicted gains | Actual gains | Same gains | Predicted losses | Actual losses | Same losses |
|---|---:|---:|---:|---:|---:|---:|
| Third | 6 | 8 | 5 | 1 | 2 | 0 |
| Fourth | 13 | 11 | 11 | 1 | 2 | 1 |

This [comparison](reports/cognition.md#did-the-swaps-identify-the-exact-pairs-that-changed) came after the replies. It provided little warning about damage, missing three of four losses. On the same panels, exchanging only clue responses identified none of the nineteen recoveries. The [prospective test](ACTIVATIONS.md#can-gate-swaps-predict-exactly-which-complete-replies-the-edit-will-recover) records the activation predictions before generating full replies on the fifth panel.

**Fifth-panel forecast recorded before decoding.** The gate swap predicts ten specific gains and two losses among 72 pairs. The clue-only control predicts one gain and the nearby control predicts none. The test was set in advance. To pass, at least five of the ten predicted gains must occur, and the gate swap must identify at least half of all actual gains and more than either control.

The teacher supplied the training filter. The student's own short responses supplied the internal targets. The [fifth panel](ACTIVATIONS.md#will-the-frozen-gate-transfer-to-a-fifth-logic-panel) tests the frozen files on new name sets. The main comparison gives both teacher and student 768 tokens for independent work. A gain from answering immediately after a longer instruction cannot establish that the student can perform that work.

### When does the student stop looking for evidence?

**The selected adapter answered immediately on 23 of 24 requests with a missing measurement.** The remaining request reached the limit. On the [same independent catalog](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) the recipient made 19 valid first web calls, 17 for the right month. The conditional gate matched those counts. Across all 120 requests requiring tools, both kept the same 13 successful searches, including ten of the teacher's 20. The balanced adapter completed just one and the skewed control completed none.

The recipient already had a separate weakness. When the supplied measurement belonged to the wrong month, the intact 3.22B student made 24 web calls in 24 cases. The recipient made zero, as did every rule edit tested here. Calling the tool still requires choosing the right month and using the response correctly. These tests use a fixed catalog and a 24-token limit per reply.

### Which part of searching did the weight edit restore?

**A targeted edit restored the web verb on all 24 missing measurements. It completed zero searches.** We measured how changing the adapter outputs would shift the preference for a web call with missing versus supplied evidence. This identified one direction in each of four adapter layers. The [rank-seven export](reports/cognition.md#can-removing-a-single-direction-per-layer-recover-search) is 516,832 bytes, down from 590,560. These are adapter sizes on the same 2.69B recipient.

On a separate catalog the change in the logit margin for starting a search was +1.747 with missing evidence and +0.128 with complete evidence. The contrast was +1.620 with a 95% interval from +1.195 to +2.055 across twelve topics. Layers 4 and 7 individually increased the margin on missing measurements by +0.794 and +0.984. At layer 25 the change was about +0.54 in both conditions. That layer had little effect on the difference.

| File | Predicted starts /24 | Valid calls /24 | Correct month /24 | Searches solved /120 | Reading /24 | Direct rules /96 |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B recipient | 16 | 19 | 17 | 13 | 17 | 19 |
| Original adapter | 3 | 0 | 0 | 0 | 14 | 22 |
| Search direction removed | 24 | 2 | 0 | 0 | 18 | 16 |
| Low sensitivity removed | 3 | 0 | 0 | 0 | 14 | 22 |
| Smallest singular component removed | 1 | 0 | 0 | 0 | 14 | 22 |

The [first-action replay](reports/cognition.md#why-did-a-predicted-web-start-fail-to-produce-a-valid-command) reproduced all 144 parsed actions and lengths for each adapter. Of the 24 missing measurements with a supplied card, 20 responses joined the verb directly to a calendar month. Eighteen of these named the correct month. Two more had other formatting errors. Both valid calls requested the wrong month. A correct month embedded in an invalid command earns zero credit.

This result identifies separate problems in starting a search and writing a usable request. It also exposes a confound. The search direction accounted for 25.7% to 53.5% of the squared adapter update at each layer, compared with at most 2.1% in either control. The [follow-up](ACTIVATIONS.md#can-a-complete-command-survive-the-weight-edit) matches the amount removed and tests whether supervision through the end of the command preserves the argument and format.

### Does the smaller adapter keep more of the teacher's reasoning?

**The rank-four interaction adapter kept 36 of 92 teacher successes at 768 tokens. The unedited 2.69B recipient kept 33.** On logic the edit gained ten teacher answers and lost four. On letters it gained seven and lost ten. Ten families improved on balance, ten declined and four tied. The [95% interval for the net change](reports/cognition.md#how-sensitive-are-the-gains-to-which-puzzles-we-sampled) spans seven fewer to fourteen more. This result remains inconclusive.

| Deliberating file | Correct /96 | Teacher kept /92 | Both instructions /48 | Complete sets /24 | Batched seconds |
|---|---:|---:|---:|---:|---:|
| 2.69B recipient | 33 | 33 | 3 | 0 | 119.2 |
| Rank-eight parent | 29 | 29 | 8 | 2 | 129.4 |
| Rank-four interaction | 37 | 36 | 6 | 2 | 139.7 |
| Rank-four complement | 33 | 33 | 5 | 1 | 124.3 |
| Rank-four SVD | 28 | 28 | 6 | 1 | 141.2 |
| Rank-seven search | 29 | 29 | 4 | 1 | 126.1 |
| Whole command | 24 | 23 | 2 | 0 | 101.3 |
| Whole command sign control | 36 | 36 | 7 | 2 | 150.7 |

The rank-four file kept eleven teacher successes its rank-eight parent missed and lost four that the parent had kept. Its two complete sets were both letter problems. The smaller adapter took longer in this batched run. It also completed zero searches in the 24-token independent tool test.

The rank-seven search edit and its parent both kept 29 teacher answers. Only 15 were the same. The edit lost both complete families its parent had solved and gained a different one. In direct generation across the 1,152 name rotations, it scored 317 correct with two correct instruction pairs, down from 364 correct and 16 pairs. There is no evidence here of preserving all the parent's capabilities.

### What survived in the half we set aside?

**The other four directions kept 33 teacher puzzle answers and finished 14 independent searches.** The starting 2.69B model kept 33 and finished 13. The totals hide eight teacher puzzle answers gained and eight lost. Across the 24 puzzle families, eight improved, seven declined and nine tied. The exploratory 95% interval for the net change runs from eight fewer to eight more answers. Equal totals give us no assurance of preserving the same skills.

The complement kept all 13 searches that the starting model completed and added one. It kept 11 of the teacher's 20 successes on this catalog. On the first catalog it kept zero of 27. These are short tests at 24 tokens per turn. It also got 17 of 24 reading decisions right with evidence supplied on the independent catalog. A single extra search is weak evidence, especially after looking at several edits.

The four directions chosen for sensitivity to the interaction between a rule and its clues kept 36 teacher puzzle answers and solved zero searches. Keeping the four largest singular directions instead kept 28 and solved zero searches. All three adapters add 147,456 parameters and 295,648 bytes to the same 1.57 GB student. Their different behavior warrants testing how to combine the responses in one file. These comparisons leave the base model size unchanged.

### Could removing the same amount in another direction work just as well?

**The search direction mattered for starting a call.** On the separate catalog, changing it produced 24 predicted starts on 24 missing measurements. Removing the same amount of the weight update along a different direction produced none. Both files had zero starts when the measurement was supplied. The change in the missing-versus-supplied margin was 2.508 logit units greater for the search edit, with a 95% interval of 2.232 to 2.815 across twelve topics. The [equal-size controls](reports/cognition.md#does-the-choice-of-direction-matter-at-equal-removal-energy) matched the squared amount removed within 0.001 percentage point per layer after rounding.

The first attempt at recomputing the search projection stopped when rounded factors differed. On a subsequent run one layer reproduced the original factors exactly. At the other three layers the relative differences in the weight updates ranged from 0.065% to 0.316%. The absolute cosine between the direction inferred from the saved weights and the newly computed direction exceeded 0.99999 at all four sites. All comparisons used the original frozen file, whose decisions and margins replayed exactly on both catalogs.

The whole-command edit was selected using the likelihood of every token of the correct request and the answer when evidence was already present. On the separate catalog it produced 24 predicted starts when evidence was missing and one when it was supplied. Its sign control produced one and zero. The whole-command edit increased the margin with supplied evidence slightly more than with missing evidence. Starting calls more often can therefore reflect an increased tendency to search even when the answer is available.

### Did targeting the full command recover usable searches?

**Yes, for one evidence condition on one catalog.** The whole-command edit produced a valid web call on all 24 requests with the right card and a missing measurement. It selected the correct month 20 times and completed 13 searches across ten topics. It solved zero of the other 96 requests requiring tools. Both controls and the original adapter completed zero searches. These are [strict calls from the deployed files](reports/cognition.md#does-the-choice-of-direction-matter-at-equal-removal-energy), with no supplied prefix, syntax correction or change to the scoring rules.

| Independent catalog, 24 tokens per reply | Valid calls /24 | Right month /24 | Solved /120 | Teacher searches kept /20 | Reading /24 | Direct puzzles /96 |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B recipient | 19 | 17 | 13 | 10 | 17 | 19 |
| Original rank-eight adapter | 0 | 0 | 0 | 0 | 14 | 22 |
| Search start | 2 | 0 | 0 | 0 | 18 | 16 |
| Search start sign control | 0 | 0 | 0 | 0 | 15 | 16 |
| Whole command | 24 | 20 | 13 | 11 | 15 | 16 |
| Whole command sign control | 0 | 0 | 0 | 0 | 15 | 16 |

The unedited recipient and the whole-command file solved eleven of the same searches. Each solved two the other missed. The edit kept every correct first lookup the recipient had made and added three, yet it lost two reading successes. The teacher completed 20 searches, including five with a misleading measurement and two requiring both tools. The edited student never issued a web call when given a measurement for the wrong month.

On the first catalog the teacher completed 27 searches. None of these students completed any. Neither the whole-command edit nor its control solved a complete puzzle family in direct mode. The whole-command edit repeated the same name on all four versions of eleven of twelve logic families.

Both files scored 16 of 96 on the original direct puzzles. In the [name rotations](reports/cognition.md#does-the-answer-track-the-role-or-the-name) the whole-command file answered 339 of 1,152 correctly and its sign control answered 411. It got both versions of a clue change right 20 times in 576 pairs, compared with 149 for its control. On changes to the instruction the two files got five and two pairs right, respectively. The evidence supports recovering a specific lost tool action within this student. It leaves a large gap to the teacher and provides no evidence for equivalence.

**Deliberation exposed a further loss.** With 768 tokens the whole-command file retained 23 of 92 teacher successes. Relative to the recipient it gained ten and lost twenty. The exploratory 95% interval for the difference was nineteen fewer to one fewer correct answer. On logic it gained eight and lost eight. On letters it gained two and lost twelve. The file therefore fails the reasoning requirement even though it recovered searches.

The matched sign control retained 36 of 92. Comparing the whole-command file directly with that control, the search repair gained eleven teacher answers and lost 24. Three families improved, thirteen declined and eight tied. The exploratory 95% interval across families was a loss of two to 23 answers. Comparing the sign control with the recipient instead gives a gain of three with an interval from ten fewer to sixteen more. The control itself completed zero short searches.

Including the adapter, each of these deployments uses 2,693,164,032 parameters and 1,572,904,576 bytes across two model files. Both reported 3,408.4 MiB of server buffers. The whole-command run generated 69,183 tokens in 101.3 batched seconds. The sign control generated 57,039 in 150.7 seconds. These are single runs on the GB10 and exclude model loading.

### Can one adapter keep both responses?

**The first test succeeded on internal responses.** We fit one fixed adapter to reproduce the command edit on tools and its sign control on puzzles. The [five fitted files](reports/cognition.md#can-a-fixed-adapter-reproduce-two-different-responses) use the same four layers of the 2.69B student. No task label or second model is needed at inference.

| File | Starts when needed /24 | Starts with evidence /24 | Correct space /24 | Correct stop /24 | Logic token /48 | Letter token /48 |
|---|---:|---:|---:|---:|---:|---:|
| Command edit | 24 | 1 | 24 | 24 | 24 | 25 |
| Sign control | 1 | 0 | 2 | 12 | 24 | 34 |
| Rank-seven fit | 24 | 1 | 24 | 24 | 25 | 34 |
| Rank-seven mean | 24 | 0 | 24 | 16 | 23 | 25 |
| Reversed fit | 7 | 0 | 8 | 12 | 24 | 25 |
| Rank-four fit | 24 | 1 | 24 | 24 | 24 | 30 |
| Rank-four mean | 23 | 0 | 24 | 17 | 24 | 23 |

We tested each decision separately. The model saw the command verb when predicting a space and the full command when predicting a stop. Puzzle scores compare two possible tokens. The rank-seven fit kept the stronger response on both tasks, including one unnecessary search. Its advantage on puzzles came mainly from letter problems. Getting 25 of 48 binary choices right on logic leaves little evidence of a gain there.

**Exchanging one layer changed different parts of a request.** Substituting layer 25 from the reversed fit into the main fit reduced starts from 24 to three. The opposite exchange raised them from seven to 24. Exchanging layer 7 instead reduced correct stops from 24 to 15 and raised them from 12 to 23 in the other direction. Exchanging layer 17 reduced correct spaces from 24 to 18 and raised them from eight to 24 in the reverse direction. These changes establish causal effects in this pair of files. The layers also affected other decisions.

On common inputs from the unedited student, the rank-seven fit's squared error was 0.33% of the difference between the two original updates for tools and about 0.01% for puzzles. The mean control was close to 25% on each. These are errors in layer outputs. They cannot tell us how often a model will complete an independent search or solve a problem. The probe panels have been used before and different prompt formats could explain the separation. The same technique still needs a test with closely matched prompts and a different student.

### Did the combined file finish the task?

**It retained the same narrow search skill.** The rank-seven fit and the command edit each solved the same 13 of 120 independent searches in 24 tokens per turn. They kept the same 11 of 20 teacher successes and the same 15 of 24 reading answers. Their parsed actions agreed throughout 134 of the 144 episodes. The remaining ten differences changed none of these outcomes.

All 13 successful searches began with the correct card and a missing measurement. In this group the fit made 24 valid web calls, selected 20 correct months and finished 13 decisions. It solved none of the other 96 searches and missed all 27 teacher searches on the first catalog. Supplied evidence on that first catalog gave 12 correct reading decisions against 14 for the command edit.

The [control files](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) show a tradeoff on the independent catalog. The rank-seven fit retained two more teacher searches than the mean and two fewer teacher reading decisions. The reversed fit completed only one search. Within each rank the fit and mean have identical deployment budgets. These are small counts on previously examined cases.

| File | Searches /120 | Teacher searches /20 | Reading /24 | Teacher reading /15 |
|---|---:|---:|---:|---:|
| Starting 2.69B | 13 | 10 | 17 | 15 |
| Rank-seven fit | 13 | 11 | 15 | 13 |
| Rank-seven mean | 11 | 9 | 17 | 15 |
| Reversed fit | 1 | 1 | 16 | 14 |
| Rank-four fit | 13 | 11 | 16 | 14 |
| Rank-four mean | 11 | 9 | 17 | 15 |

Reducing the adapter from 516,832 to 295,648 bytes preserved all 13 searches and added one correct reading decision. The two fits took identical actions throughout 138 of 144 episodes. Against its own mean the rank-four fit gained three searches and lost one. Both fits missed all 27 teacher searches on the first catalog. This comparison reuses the same 2.69B student and test cases. The underlying 1.57 GB file is unchanged.

**The short puzzle test did not show an advantage over averaging.** The 120B teacher itself answered 23 of 96 puzzles correctly with 24 tokens, compared with 92 at 768. The following results use the same 24-token limit for every row. Answering both instructions requires two correct answers with the same clues. The two instructions demand different answers.

| Deployment | Correct /96 | Kept /23 | Both instructions /48 | Both clue versions /48 |
|---|---:|---:|---:|---:|
| 120B teacher | 23 | 23 | 2 | 5 |
| Starting 2.69B | 19 | 12 | 0 | 8 |
| Rank-seven fit | 17 | 11 | 0 | 7 |
| Rank-seven mean | 17 | 9 | 0 | 1 |
| Reversed fit | 16 | 7 | 0 | 0 |
| Rank-four fit | 16 | 10 | 0 | 6 |
| Rank-four mean | 15 | 8 | 0 | 1 |

None of the five new files answered a single letter puzzle correctly. The earlier forced choice supplied two candidate tokens and any shared prefix. Free generation requires the entire answer. The fit responded to changes in the clues more often than the mean, but never solved both versions of a changed instruction.

### Did the combined adapter meet both targets?

**Neither rank-seven adapter passed the [joint test](ACTIVATIONS.md#can-a-single-fixed-update-preserve-both-responses).** We required at least 36 of the 120B teacher's puzzle answers at 768 tokens and 11 of its successful searches at 24 tokens per turn. The fit fell two answers short. The mean missed two searches.

| Deployment | Teacher puzzles /92 | Both instructions /48 | Complete families /24 | Teacher searches /20 |
|---|---:|---:|---:|---:|
| Starting 2.69B | 33 | 3 | 0 | 10 |
| Whole command | 23 | 2 | 0 | 11 |
| Whole command sign control | 36 | 7 | 2 | 0 |
| Rank-seven fit | 34 | 6 | 1 | 11 |
| Rank-seven mean | 37 | 7 | 2 | 9 |

The fit kept 22 of the starting student's 33 teacher answers, gained 12 and lost 11. Against the mean it kept 21 in common, gained 13 and lost 16. The [paired 95% interval](reports/cognition.md#how-sensitive-are-the-gains-to-which-puzzles-we-sampled) for that difference runs from 16 fewer to ten more. On the independent search catalog the fit shared eight teacher successes with the mean, gained three and lost one. These changes do not establish a reliable advantage.

### Did the fit just learn two system messages?

**Changing one token in the same prompt still changed which update the adapter followed.** We paired an exhibit question with a new puzzle, asked for item A or B, and repeated the comparison with the items in reverse order. The two requests within each order differed by one token. We used the same system message and supplied no external task label to the adapter.

At the final prompt position we compared the four layer updates on identical unedited inputs. The [projection scale](reports/cognition.md#does-one-changed-token-switch-the-response-of-the-adapter) puts the puzzle update at zero and the command update at one. The gap measures how far the fit moved toward the command update when asked for the record instead of the puzzle.

| Prompt arrangement | Rank-seven fit | Rank-seven mean | Reversed fit | Rank-four fit |
|---|---:|---:|---:|---:|
| Original system messages, one item | 0.969 | 0.000 | −0.969 | 0.969 |
| Common system message, one item | 0.788 | 0.001 | −0.788 | 0.788 |
| Both items, record first | 0.618 | 0.002 | −0.618 | 0.618 |
| Both items, puzzle first | 0.696 | 0.001 | −0.696 | 0.696 |
| Average over both orders | 0.657 | 0.002 | −0.657 | 0.657 |

The rank-seven fit exceeded its mean control by 0.655 in the paired condition. The 95% interval resampling twelve families was 0.609 to 0.700. The change in system instructions reduced the separation, and including both items reduced it further. A clear effect survived both changes. The rank-four fit had a similar gap but larger errors on the requested puzzle update. This measures routing in the four projections on the original inputs. Whether the deployed student answers both requests correctly is a separate test.

### Did switching the adapter change the answers?

**The internal switch survived, but the fitted student solved only one of 48 pairs in both display orders.** The starting student solved three. We gave each model 24 tokens per reply. Each pair required a correct exhibit response and a correct puzzle answer, repeated with the two items in the opposite order. The exhibit response was a first lookup or an answer from supplied evidence. We did not execute the lookup in this test.

| Model | Both reply formats /48 | Both answers correct /48 |
|---|---:|---:|
| 120B teacher | 16 | 0 |
| Starting 2.69B | 26 | 3 |
| Rank-seven fit | 28 | 1 |
| Rank-seven mean | 33 | 0 |
| Rank-four fit | 28 | 2 |
| Rank-four mean | 33 | 1 |
| Intact 3.22B | 31 | 4 |

The [reply format check](reports/cognition.md#does-the-model-switch-reply-formats) asks only whether the record reply was a valid action and the puzzle reply named a candidate or gave three lowercase letters. We added this check after seeing the teacher's results. The mean control often switched reply formats despite its nearly constant internal projection. The fit's single extra success over the mean came from one of twelve families. The estimated 95% interval for the difference includes zero.

The [breakdown by display order](reports/cognition.md#can-the-deployed-file-answer-either-request-in-the-same-context) shows a problem with this test as a measure of teacher retention. The teacher requested the right month on 24 of 24 lookups when the puzzle came first, versus 3 of 24 when the record came first. With no complete teacher pairs across both orders, a retention percentage is undefined. We cannot infer that the smaller model reasons better.

### What must the rule edits preserve?

**The original rank-eight adapter lost seven of the student's eight game wins.** On the [broader test](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) the 120B teacher won 24 games and the intact 3.22B student won 20. Attaching the adapter to the compressed student left it with one win. On 112 reasoning pairs it retained 33 of the teacher's 95 successes, down from 39. Both answers in each pair had to be right. Three teacher pairs improved and nine were lost. The largest drop came on interpreting evidence, with one gain and four losses. The starting student and this edit both missed every teacher logic and riddle pair.

These are separate from the shorter rule-switch puzzles. The same adapter that increased the number of correctly answered instruction pairs on that narrow test caused substantial losses elsewhere. We will compare each repair against the student before any adapter was attached.

The whole-command edit also failed this check. It kept 29 of 95 teacher reasoning pairs, with two gains and twelve losses relative to the starting student. It kept none of the four previously solved ordering pairs. On evidence decisions it gained one and lost six. It won two games, retaining just one previous win and adding another.

The rank-four complement kept 34 of 95 teacher pairs and two game wins. Its three gains and eight losses included five lost evidence decisions. It kept the same number of ordering pairs but only one of the four was the same. The tie in puzzle totals and the extra independent search on the earlier tests did not predict this decline.

The [two search catalogs](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) expose different weaknesses before any rule edit. At 24 tokens per turn the intact 3.22B model and the 2.69B recipient both missed all 27 of the teacher's first-catalog searches. With the evidence supplied, the intact model kept 16 of 18 teacher reading successes and the recipient kept 11. This separates an existing search failure from a reading loss after compression.

**On the independent catalog both models kept ten of the teacher's 20 searches, but only seven were the same.** Moving from the intact model to the recipient gained three and lost three. Counting all correct searches, including those the short-budget teacher missed, the score fell from 28 to 13 out of 120. The teacher itself completed 117 at the longer limit. These are different tests of the same capability.

The recipient also kept eight of 24 teacher game wins on the main panel and six of 12 on the second. Each [half-rank adapter](ACTIVATIONS.md#can-we-keep-the-interaction-between-rule-and-clues-in-half-the-adapter) faces the same checks. The reduction concerns the adapter alone. All three use the same 1.57 GB base.

### Can the student detect the instruction and still choose the wrong name?

**Yes. The fitted gate responded in the right direction on all 24 matched pairs on each panel.** With the same clues, a request for one true statement always elicited a stronger response than a request for three. On the replication panel the average responses were 0.832 and 0.193 against targets of one and zero. The remaining response on requests for three can still push the answer the wrong way.

The [physical edit](reports/cognition.md#can-a-gate-combine-the-requested-count-with-evidence-for-a-name) improved the first-token choice from 24 to 32 of 48 on discovery and from **24 to 28 of 48** on replication. Six replication decisions improved and two regressed. The edited student got all four versions right in two of 12 discovery families and **zero of 12** replication families. These earlier probes motivated the edit. They give the model a choice between two tokens and do not measure independent answers.

The unquantized correction and the reloaded 1.57 GB file agreed on every win and loss across the two panels. Removing the 24 channels or rounding the block again left every baseline decision unchanged. Using the opposite gate gave 17 of 48 on replication and adding both gates together gave 22.

Giving the model a perfect gate raised the replication score to 31 of 48. Supplying the correct direction for the name instead raised it to 38, but eight previously correct decisions were lost. Supplying both gave 47. These assisted comparisons suggest that improving the name estimate and suppressing the edit when it is unnecessary both matter. The separate 96-question evaluation withholds both hints and requires complete answers.

### Does the model need to learn every token of the command?

**In the 14B-guided file both fits learned the same 23 commands out of 48 on a separate check set.** The [experiment](reports/cognition.md#can-teaching-each-command-token-protect-complete-decisions) changes scales only in the last feed-forward output. At each position we ask for the expected token to beat its strongest competitor. The control does this at the first token only and protects the original preferences at the remaining positions. Both fits use three rounds of edits with quantization after each round.

Training every token gave 42 complete commands on the training set against 38 when training the opening. On the check set both fits gained the same 13 commands and lost the same three from a starting score of 13. Our prediction of an advantage for training every token failed here. Both also kept the original four of 32 short reasoning answers on supplied prefixes. The original and both edits scored zero of 16 complete reasoning pairs on that check.

**The tie repeated after changing the guide from 14B to 8B.** On the same check set the 8B-guided file went from 12 to 26 commands out of 48 under both edits. Those two edits agreed on 21 successes. Training every token gained 16 and lost two. Training the opening gained 17 and lost three. All three 8B-guided files kept the same six correct answers and one complete pair on the reasoning check with supplied prefixes.

Across guides, each method fixed five commands that both starting files missed. Three fixes were common to all four edits. All three called for a web measurement. All four edits also lost the same previously correct answer with both records present. These are check questions from a familiar task. Both guides use the same underlying student and tool demonstrations.

**The tie broke on the local 2.69B cut.** On the 48 check commands the starting file completed seven. Training every token reached ten. Training the opening reached 16, including all ten successes from the other edit. This tests command production on supplied prefixes. The independent search test requires the model to choose and carry out the search itself.

The two starting files had identical weights in the edited projection. The measured weight changes were more similar when we changed the training target within one file than when we changed guides. The table compares the actual differences from the original projection after reloading. A cosine of one means the same direction. Reproduce with `./torch-run scale_geometry.py --commands`.

| First edit | Second edit | Different scale changes /73,728 | Scale cosine | Decoded weight cosine |
|---|---|---:|---:|---:|
| 14B every token | 8B every token | 73,326 | 0.30797 | 0.29785 |
| 14B opening | 8B opening | 73,323 | 0.36504 | 0.35709 |
| 14B every token | 14B opening | 72,998 | 0.67345 | 0.66839 |
| 8B every token | 8B opening | 72,645 | 0.73472 | 0.74653 |

| Independent catalog, 24 tokens | Searches /120 | Teacher searches kept /20 | Both directions /60 | Reading /24 | Previous search losses | Previous reading losses |
|---|---:|---:|---:|---:|---:|---:|
| 120B reference | 20 | 20 | 5 | 15 | – | – |
| 14B-guided source | 8 | 6 | 0 | 4 | – | – |
| 14B every token | 13 | 7 | 3 | 7 | 1 | 1 |
| 14B opening only | 13 | 6 | 3 | 6 | 1 | 0 |
| 8B-guided source | 8 | 7 | 0 | 1 | 0 | 0 |
| 8B every token | 19 | 6 | 3 | 2 | 5 | 1 |
| 8B opening only | 15 | 5 | 2 | 7 | 5 | 1 |
| Local cut | 1 | 0 | 0 | 8 | 0 | 0 |
| Local every token | 2 | 1 | 0 | 10 | 0 | 1 |
| Local opening only | 5 | 2 | 0 | 10 | 0 | 3 |

**All six edits completed more searches.** At 14B guidance, eleven of the 13 completed searches were the same between fits. With 8B guidance, the every-token fit came within one search of the teacher's total, but matched just six of the teacher's 20 successes. The original file matched seven. Under the short limit none of the six edits solved any of the teacher's five complete comparison pairs.

On the local cut both edits kept the one previous search success. Training the opening gained four more and lost three previously correct reading decisions. Training every token gained one more search and lost one reading decision. Both reached ten correct reading decisions overall. These local edits change scales inside the existing file and save no additional bytes.

At 2.08B both edits completed zero of 48 check commands. Neither completed a search in the independent catalog or passed a reading control. Training every token correctly started five check commands but finished none.

Training every token gained the same five independent searches across guides. Training the opening gained four in common. Only three searches were new successes for all four edits. All three supplied the card, required a web lookup and asked whether the measurement was **less than** the cutoff. Across all four edits there was one shared improvement on both directions of a comparison. No new reading success repeated across guides with either fit. Each file still occupies 1,572,387,744 bytes. We are [changing the cutoff](ACTIVATIONS.md#does-the-verdict-follow-the-numerical-cutoff) while keeping the measurement fixed to test whether these gains depend on the comparison wording.

### Which training targets travel between checkpoints?

**The most repeatable finding is a problem with the training target.** A repair that reconstructs ordinary activations primarily learned what two questions share. The [matrix comparison](reports/cognition.md#does-the-alignment-survive-removing-dominant-components) favored the shared part in all 26 layers at 3B, 34 at 8B and 40 at 14B. Removing the four largest components in each layer preserved that result. We now test the change caused by a new premise separately, and follow each individual decision through the edit. The 100 layers are correlated measurements within three related checkpoints.

**A direct test on separate students.** The [projection experiment](reports/cognition.md#does-the-projection-repair-transfer-to-separate-students) selects channels independently in each original checkpoint. It removes one quarter of each feed-forward layer, then refits the surviving output weights. One version learns from the original layer inputs. The other learns from the states produced by earlier repairs. Both fit the original feed-forward output at each layer. These are temporary BF16 models. The 120B model supplies a separate reference for complete answers.

The original 3B checkpoint solved three of 128 new pairs under a 24-token limit. The cut solved none. Fitting on the repaired states also produced three successes. **All three were different from the original successes.** They came from one skill on one panel. Fitting on intact inputs reduced the internal error on 102 pairs compared with the cut, but solved just one pair. It beat the repaired-state fit on average internal error on both panels, contrary to our prediction. The small number of initial successes motivated a [matched 768-token follow-up](ACTIVATIONS.md#what-changes-with-a-longer-reasoning-budget).

**The 8B replication showed the same split between internal and behavioral scores.** Fitting on intact inputs beat fitting on previously repaired inputs on both new sets. Compared with the cut, the intact-input fit reduced error on 101 of 128 pairs at 8B and 102 at 3B. It solved zero complete pairs at 8B and one at 3B. Error measures how closely the final hidden state follows the original model when a premise changes. Lower error is useful for screening a candidate. We need a separate test of which answers survive.

The sequential repair produced 39 correct individual answers out of 256 at both sizes. Every pair required the answer to change. Many individual successes came from giving the same answer twice, getting one side right. The original checkpoints also exhibited this behavior. The following counts use the [two direct panels](reports/cognition.md#does-the-projection-repair-transfer-to-separate-students) with the same 24-token limit. Kept requires the exact same pair as the original checkpoint.

| Checkpoint | Original pairs /128 | Cut pairs | Sequential repair | Original pairs kept | Correct singles from identical replies |
|---|---:|---:|---:|---:|---:|
| 3B | 3 | 0 | 3 | 0 | 31 of 39 |
| 8B | 4 | 0 | 1 | 0 | 34 of 39 |

**The 14B result was better on one set.** The original 13.51B text model solved 16 of 128 pairs. Removing a quarter of every feed-forward layer reduced it to 10.99B and four pairs. Fitting on intact inputs brought that to eleven. Only six of those eleven were original successes. Two had survived the cut. The repair recovered three grid pairs and one evidence pair, all on set 1. On set 2 it recovered none of the four original successes. The repaired model also lost two pairs solved by the cut, both of which the original had missed.

| 14B source | Original /64 | Cut | Intact-input fit | Original pairs kept by fit | Recovered after cut | New successes beyond both |
|---|---:|---:|---:|---:|---:|---:|
| Set 1 | 12 | 3 | 9 | 6 | 4 | 3 |
| Set 2 | 4 | 1 | 2 | 0 | 0 | 2 |

**The 120B reference sets a separate bar.** With 24 direct tokens it solved 30 of the same 128 pairs. The [per-skill breakdown](reports/cognition.md#does-the-projection-repair-transfer-to-separate-students) shows 20 grid, five ordering and five supplied-evidence pairs. It solved no balance pairs under this limit. The 14B original kept ten of those 30. The cut kept three. Fitting on intact inputs kept five, gaining three and losing one against the cut. That leaves 25 teacher successes missing. None of the 3B repairs kept a teacher pair. The 8B sequential repair kept one. The [longer test](ACTIVATIONS.md#what-changes-with-a-longer-reasoning-budget) uses a balanced subset to check how much the short limit matters.

**One prediction failed on all six comparisons.** We expected fitting on the sequentially repaired inputs to preserve changes in the final hidden state better. Fitting on intact inputs had lower aggregate error on both sets at all three sizes. Compared with the unmodified 14B cut, it reduced that error on 111 of 128 pairs. The advantage in internal reconstruction is consistent across the checkpoints. The recovery of complete answers is still inconsistent. These are BF16 comparisons in memory and use related checkpoints.

**One channel ranking does repeat under a narrower test.** We [ranked channels independently](reports/cognition.md#does-the-pair-average-fit-transfer-to-distinct-checkpoints) using activation energy multiplied by the squared length of the channel’s output weights. At a fixed three-quarter width, the ranked cuts beat a random cut on pairs with a calculation supplied. Both first differing answer tokens had to be right. At 3B, 8B and 14B the scores were 9, 13 and 15 of 32 against 0, 1 and 4. On a separate panel without supplied work, the ranked cuts scored 0, 0 and 3 of 64 against 0, 3 and 1. We are [crossing the calculation with the question](ACTIVATIONS.md#does-the-ranked-cut-follow-the-question-or-the-supplied-calculation) to test full answers under matched conditions.

**The standalone 2.08B file also failed with more time.** It solved zero of the 95 reasoning pairs the teacher solved, won zero of 24 games, and completed zero of 120 independent searches and zero of 24 reading controls with 768 tokens. The reference completed 117 searches and 24 reading controls. This [physical cut](reports/cognition.md#can-choosing-removals-on-the-current-residual-preserve-more-reasoning) came from the locally trained student. It is a different experiment from the in-memory refits above.

**Reversing an edit exposed a trade-off.** In the [14B-guided 2.69B file](reports/cognition.md#can-reversing-the-late-exchange-restore-reading-without-giving-up-searches), restoring the original layer 25 group reduced web openings from 80 of 120 to zero. Reading rose from four of 24 to six. Successful searches fell from eight to zero. The group affects the tendency to search. We still need a way to preserve the decision about when to search.

That trade-off repeated with 8B guidance. Reversing the layer 25 exchange lowered web openings from 118 to 39. Reading went from one to eight and completed searches fell from eight to two. The earlier layer 7 reversal left 102 openings, one reading success and five completed searches.

**The evidence changed the model’s preference in the predicted direction.** We [adjusted the existing scales](reports/cognition.md#can-a-final-projection-distinguish-conflicting-evidence-from-sufficient-evidence) in the last feed-forward output of each 2.69B file. On all 12 exhibits with each guide, the change made a web call more attractive with conflicting evidence relative to sufficient evidence. The effect beat both controls and shrank when we moved the activation change to the opposite observation. It repeated after changing the names, wording and distractors. The two panels use the same underlying measurements and the two files share a student and tool demonstrations.

**The model still searched less when a search was needed.** The relative gap grew because the preference fell further on the sufficient side. With 8B guidance, opening a web call only on the conflicting side went from zero to eleven of 24 pairs on the original catalog and stayed at one on the changed prompts. We separately ran the exported models through complete tasks on the independent catalog. The table uses the 24-token limit. Teacher successes kept counts the exact same searches out of the 20 completed by the 120B reference.

| Guide | Change | Searches /120 | Teacher successes kept /20 | Reading /24 |
|---|---|---:|---:|---:|
| 14B | Original | 8 | 6 | 4 |
| 14B | Separate targets | 6 | 4 | 7 |
| 14B | Lower both equally | 9 | 5 | 7 |
| 8B | Original | 8 | 7 | 1 |
| 8B | Separate targets | 4 | 1 | 8 |
| 8B | Lower both equally | 8 | 7 | 2 |

The 8B-guided edit lost all eight original searches and gained four different ones. The simpler control kept all eight in that file. At 14B the control improved the total but lost one teacher success. None of the edits saved bytes. We are [checking complete actions on the exact diagnostic prompts](ACTIVATIONS.md#can-the-model-complete-both-sides-of-the-same-evidence-decision).

**Raising the common preference helped less than predicted.** We [predicted](ACTIVATIONS.md#can-a-common-increase-recover-the-missing-searches) the new targets would beat all three alternatives on paired openings with changed names. At 14B the new edit scored 14 of 24 against 12 originally, 11 with the first edit and seven with the common increase. At 8B it scored two against one, one and two. A tie with the simpler control fails that prediction.

The independent searches went from eight to four at 14B and eight to six at 8B. Each file retained just two of the 120B teacher’s 20 short-budget successes. The [task-by-task comparison](reports/cognition.md#can-a-final-projection-distinguish-conflicting-evidence-from-sufficient-evidence) exposes a failure hidden by the totals. Both original files solved the same three searches. Both edited files also solved three searches in common. **None of those three were the original three.** Both files lost all three original shared successes, and only one of the new three was new to both files. The simpler common increase alone completed seven searches in each file.

### Did different guides produce the same correction?

The parent files had byte-identical final output projections in the feed-forward layer. After independent fitting, 73,220 of 73,728 scale changes differed. The table compares the direction of the two changes after subtracting that common starting matrix. A cosine of one indicates the same direction. The second measurement decodes the weights to BF16 before subtraction. Reproduce these exploratory comparisons with `./torch-run scale_geometry.py` after both conditional exports.

| 14B guide | 8B guide | Scale cosine | Decoded weight cosine |
|---|---|---:|---:|
| Separate targets | Separate targets | +0.27473 | +0.29520 |
| Separate targets | Reversed targets | −0.27473 | −0.29487 |
| Separate targets | Lower both | −0.07878 | −0.11333 |
| Lower both | Separate targets | −0.06225 | −0.10346 |
| Lower both | Lower both | +0.37226 | +0.38378 |

The two separate-target edits point partly in the same direction. The two simple controls align more closely still. Reversing the target reverses the fitted direction by construction before rounding.

### Can we copy the correction without fitting it again?

**The internal effect transferred in both directions.** We [recorded a prediction](ACTIVATIONS.md#does-the-same-physical-edit-work-after-changing-the-guide) before copying the final feed-forward output projection between the two files. The web preference gap between conflicting and sufficient evidence increased for all 12 exhibits in each direction on both panels. The average increase was smaller than a fresh fit in all four comparisons, as predicted. Moving the activation change to the opposite observation reduced the effect in every comparison. Replacing the original activations reproduced the original margins.

Each model has 2,692,905,984 parameters and occupies 1,572,387,744 bytes. The copied matrix exactly matches its donor. An independent byte check confirmed that only the existing scale fields changed in each recipient. These are two differently compressed versions of one checkpoint. The 8B and 14B labels identify the guides used to select channels.

| Recipient | Donor | Gap increase on catalog | Gap increase on new names | New names with own fit | Paired openings on new names, before → after |
|---|---|---:|---:|---:|---:|
| 14B guide | 8B guide | +0.730 | +0.725 | +1.226 | 12 → 0 |
| 8B guide | 14B guide | +0.727 | +0.770 | +1.458 | 1 → 0 |

**Both files stopped opening web calls on the changed prompts.** The [diagnostic scores](reports/cognition.md#can-a-final-projection-distinguish-conflicting-evidence-from-sufficient-evidence) explain how this happened. With the 14B-guided recipient, mean web log odds fell from −0.48 to −4.73 on conflicting evidence. They fell even more on sufficient evidence, from −1.22 to −6.20. The model separated the situations more strongly while putting both on the same side of the decision.

We then tested a hypothetical rule that requests the web above a chosen score. For each exhibit, we chose the cutoff on the other eleven original exhibits and applied it to the two comparisons under the exhibit’s new name. This classified 18 of 24 pairs for the 14B-guided recipient and three for the 8B-guided recipient. Even choosing one cutoff directly on all 24 test pairs allowed at most 20 and eight respectively. The model never used these rules. This retrospective calculation measures information in the scores. It does not demonstrate successful tool use.

**Both files also lost independent searches.** The following counts come from the deployed models at 24 tokens, with no cutoff added. The 120B teacher completed 20 searches and 15 reading controls under that limit. The two transfers improved reading totals but shared no reading successes. Neither solved a new search. The 8B-guided file retained four of its eight original successes. The other retained none.

| Recipient | Completed searches /120 | Same teacher searches /20 | Reading /24 | Complete commands on supplied prefixes /48 |
|---|---:|---:|---:|---:|
| 14B guide | 8 → 0 | 6 → 0 | 4 → 10 | 13 → 6 |
| 8B guide | 8 → 4 | 7 → 3 | 1 → 6 | 12 → 7 |

The lesson for selecting edits is to measure the change between conditions, the absolute score in each condition and the complete action separately. An edit can improve the first measurement across every exhibit while making the required action disappear. The two transfers test one layer within one student family. Neither establishes general transfer to a different architecture.

### What else repeated across edits?

**A prediction about where compression breaks a decision held twice.** We [traced six saved checkpoints](INQUIRY.md#which-step-introduced-the-copying-error) on two versions of the same retrieval problem. The organized model chose the right month in 24 of 24 distracted cases twice. The physical cut reduced that to 12 and two. All 34 lost choices picked the precise distractor token. The same layer became much more sensitive to the distraction after cutting. This result helps locate the damage in one student.

**We recovered some autonomous searches twice and lost reading ability twice.** Training the [whole command](INQUIRY.md#can-the-student-learn-an-entire-command-at-fixed-width) recovered three of the same 120B successes with both 14B and 8B reasoning supervision. The two files also lost four of the same reading successes. Both finished eight of 120 searches. Neither finished both comparison directions on any one search problem. The two sources of reasoning supervision share tool demonstrations and the same recipient.

**The extra searches came with a reasoning cost.** On the [unaided test](INQUIRY.md#did-the-search-gain-preserve-unaided-reasoning) both edits lost thirteen of the original seventeen complete pairs. They kept entirely different sets of four.

**A one-block follow-up improved searches twice.** We [repeated the selection procedure](INQUIRY.md#can-one-exchange-prevent-the-next-unnecessary-search) on those two files. It chose different layers. Searches rose from eight to fifteen with the 14B-guided file and from eight to nine with the 8B-guided file. Both edits lost correct opening requests. The first also lost all four reading successes on the independent catalog. Neither meets our preservation criteria.

**Protecting previous decisions changed the choice of weights.** The [first constrained search](INQUIRY.md#can-we-protect-existing-decisions-during-selection) kept six more reading decisions than the same-size tool-only selection on each of two catalogs. It also failed to improve independent searches. Allowing the earlier full-command model to deliberate eliminated its eight short-budget search successes.

**A more aggressive cut broke the short-budget task.** All three [2.08B deployments](INQUIRY.md#what-survived-another-20-percent-reduction-in-file-size) used 20.2% less storage than the 2.69B files. None generated a valid first action in the two short-budget catalogs. Matching earlier errors improved the internal measurement on all 32 work pairs compared with local selection. It recovered zero complete token pairs.

**A second control worked with both teachers.** After training the same student to make opposite responses to a premise change, we found a [large common weight adjustment](INQUIRY.md#what-changed-when-we-switched-teachers). We could isolate the effect of reversing the instruction in all 26 layers with either teacher. Using the 14B teacher to choose six layers gave little advantage in locating that effect with the 8B teacher.

**A repeatable failure on new questions.** On [64 new pairs](INQUIRY.md#what-did-the-64-new-pairs-show), the student trained to follow a teacher's response changed its predictions more strongly than the student trained to do the opposite. It changed them in nearly the same direction. The extra movement increased total error with both teachers. For future fits we will measure direction, size and successful decisions separately.

**A repeatable way to choose individual blocks.** [Testing block exchanges in the actual recipient](INQUIRY.md#can-a-compressed-student-choose-better-blocks-for-itself) reduced divergence from the training teacher by 40.2% with 14B supervision and 71.4% with 8B supervision. Both beat a control that tried random exchanges in the same layers. Neither file completed a search under the short budget. [Reversing a single exchange](INQUIRY.md#did-undoing-one-exchange-repair-the-search-decision) recovered four reference searches on one catalog and zero on the other. Both catalogs still showed a complete loss of reading.

**Separate tool choice from using the right argument.** We [changed the training targets](INQUIRY.md#can-the-student-tell-which-record-is-missing) to the correct opening tokens from verified 120B demonstrations. On twelve check questions the deployed student opened both kinds of request correctly ten times. It got the complete web request right zero times. [Adding an irrelevant measurement](INQUIRY.md#why-did-the-web-requests-fail) led it to abandon seven previously correct requests in a separate catalog.

**A repeatable activation effect can point to a poor weight edit.** In the [month selection experiment](INQUIRY.md#which-layer-influences-the-choice-of-month), borrowing a clean layer 23 activation recovered eight correct tokens on one panel and seven on the repeat. Weakening that projection recovered zero. Weakening layer 8 recovered two and five with a supplied prefix. When the [exported model had to generate the entire request](INQUIRY.md#did-the-exported-model-stop-copying-the-distractor), the gain disappeared.

**The same relative layer failed to transfer.** We [mapped the compressed model's strongest site](INQUIRY.md#do-the-same-layers-matter-on-other-students) to the original 3B, 8B and 14B checkpoints before testing them. Only one of six comparisons beat both neighbors. No model repeated the result. All three uncut models already solved every distracted next-token question with the supplied prefix.

**Which weights caused the tool failures?** We [separated losing adapter inputs from changing the main network](INQUIRY.md#which-weights-account-for-the-lost-searches). On the independent catalog, 32 of the 34 lost searches still worked when only the adapter inputs were removed. [Exchanging nine blocks](INQUIRY.md#did-the-larger-student-choose-the-right-nine-blocks) recovered five of those 32. The larger student's selection tied a random control on total searches and failed the reverse test.

**The first improvement on complete answers failed to repeat.** The [14B response edit](INQUIRY.md#did-the-student-learn-to-follow-a-changed-premise) raised retention of the 120B reference's solutions from 16 to 26 of 95 on the first panel. On [different questions](INQUIRY.md#did-the-reasoning-gain-survive-a-repeat) retention fell from eight to five of 48. Both files won zero games on both panels. We cannot recommend the edit for deployment. A [second teacher](reports/cognition.md#does-the-writer-procedure-transfer-to-another-teacher) tests the same procedure on the same students.

**The channel map helps with tool calls.** [Matching the tool adapter to retained channels](INQUIRY.md#can-the-student-reuse-a-tool-adapter-after-a-different-cut) beat a one-block shift by 17 of 120 tasks in each of two closely related files. Keeping old indices was a stronger control. It already aligned 374 of 624 blocks and preserved at least as many of the 120B reference's successes as the new mapping.

**Can measurements from two students guide surgery on a third?** On each checkpoint we compared the weight correction fitted to what paired questions have in common with one fitted to what changes between them. The latter is more concentrated near the end of the model. The percentages measure the share of the squared size of each correction in roughly the last fifth of the layers.

| Model | Last layers | Common part | Changed premise | Agreement with the other two students |
|---|---:|---:|---:|---:|
| 3B | 5 of 26 | 45.2% | 66.1% | 9 of 13 |
| 8B | 7 of 34 | 44.7% | 62.1% | 11 of 17 |
| 14B | 8 of 40 | 39.6% | 50.7% | 10 of 20 |

For each adjacent pair of layers we asked which has the larger ratio of change to common correction. The other two students [predicted that choice](reports/cognition.md#can-two-students-choose-where-a-third-should-keep-more-channels) in 30 of 50 pairs. Always choosing the later layer agreed with the target in 29 of 50. Using the other students corrected eight choices and spoiled seven. That leaves little evidence that the other students add information beyond depth. This comparison is exploratory.

The [physical test](ACTIVATIONS.md#can-two-students-choose-where-a-third-should-keep-more-channels) gives the chosen layer more channels and its neighbor fewer. Each model uses its own activations to select individual channels. This tests whether the **allocation** transfers. The reference for the fit is each intact student. No teacher answers enter these edits.

**First target, 3B.** The allocation chosen using 8B and 14B gave lower final-layer error than the reverse, either fixed depth choice and the 3B model's own rule on both new panels. It gave higher error than dividing the channels evenly on both. The prediction against uniform width failed. Only the second panel's interval for that comparison excluded zero.

| Allocation at the same parameter count | Error on panel 1 | Error on panel 2 | Intact token pairs kept /8 |
|---|---:|---:|---:|
| Uniform | 0.7364 | 0.7669 | 1 |
| Chosen by 8B and 14B | 0.7512 | 0.7988 | 1 |
| Reverse the choice | 0.7863 | 0.8238 | 2 |
| Later layer | 0.7697 | 0.8153 | 3 |
| Earlier layer | 0.7680 | 0.8195 | 3 |
| Chosen by 3B | 0.7629 | 0.8139 | 3 |

Lower error means the last block responded more like the intact model when a premise changed. The token test supplies the common answer prefix. The intact checkpoint got both first differing tokens right on only four of 64 pairs per panel. The uniform cut and the allocation chosen by the other students each kept a different one of those eight successes. This is too little evidence to select a deployment. The [work exchange](INQUIRY.md#where-does-the-first-loss-appear-during-generation) measures complete answers separately.

**Second target, 8B.** Here the 3B and 14B profiles chose a cut that solved seven token pairs across the two panels. Only three of those were among the eight pairs solved by the intact model. The uniform and reversed cuts kept zero. Giving more channels to the earlier layer in each pair also kept three intact successes. Those three had no overlap with the three preserved by the transferred allocation.

| 8B allocation | Error on panel 1 | Error on panel 2 | Token pairs solved /128 | Intact pairs kept /8 |
|---|---:|---:|---:|---:|
| Uniform | 1.0627 | 1.0839 | 0 | 0 |
| Chosen by 3B and 14B | 1.2076 | 1.1822 | 7 | 3 |
| Reverse the choice | 1.0397 | 1.0689 | 0 | 0 |
| Later layer | 1.0654 | 1.0825 | 0 | 0 |
| Earlier layer | 1.1097 | 1.1274 | 3 | 3 |
| Chosen by 8B | 1.1136 | 1.1830 | 5 | 1 |

**At both sizes the transferred rule left more internal error than uniform width on both panels.** At 8B the reversal had the lowest error of any cut on each panel and failed every token pair. The transferred rule kept more intact pairs than uniform width on both 8B panels. This behavioral result failed to repeat across sizes. The [next test](ACTIVATIONS.md#can-a-transferred-allocation-preserve-complete-answers) lets each model generate complete answers with no answer prefix.

**The first [complete-answer test](reports/cognition.md#can-a-transferred-allocation-preserve-complete-answers) went against borrowing layer widths.** We gave the 3B checkpoint a channel allocation selected from 8B and 14B measurements. On the 14-pair pilot it kept zero of the 13 pairs solved by the 120B teacher. With the same total channels, a uniform cut kept one. Closing the work field and supplying the response label raised uniform retention to four and left the transferred allocation at zero. This tests one allocation rule in memory on a small development panel. The full 3B checkpoint retained ten with the same closing procedure.

The clearest repeatable improvement on complete tasks comes from [when we use the tool adapter](INQUIRY.md#does-the-same-adapter-help-before-and-after-the-student-thinks). Asking for a command immediately instead of first generating work with that adapter raised tool completions from 2 to 41 of 120 at 3.22B and from 6 to 44 at 2.69B. The same 24 tasks improved at both widths. This procedure changes how we run the model. It saves generated tokens and leaves the weights the same size.

The most useful test of a new edit is to make separate predictions about activations and behavior. Change one premise, include cases where the answer should stay fixed, swap the relevant internal signals, and repeat the test on unseen examples. Then train the selected layers and a comparable set of other layers at the same cost. Reload both files and count which teacher successes survive. The [assignment experiment](INQUIRY.md#what-still-goes-wrong-after-two-successful-game-moves) illustrates why we keep the last comparison.

| Test | What repeated | What remains uncertain |
|---|---|---|
| [Reduce sensitivity to evidence order across three checkpoints](reports/cognition.md#does-relative-depth-beat-equally-late-layers) | Using four fixed relative layer positions, the same fitting rule reduced order sensitivity on a third catalog at 3B, 8B and 14B. Reversing the weight change increased it at every size. | It beat four, nine and seven of nine other layer groups at the same average depth. At 3B and 8B neither direction solved a complete group. At 14B both directions solved two of twelve. |
| [Reconstruct internal changes across two physical cuts](INQUIRY.md#can-we-recover-the-response-to-a-changed-premise-at-a-smaller-width) | In every one of 26 layers at both 2.69B and 1.71B, the full rank-eight correction was closer to fitting the average error than to fitting the response to a changed premise. Both internal predictions recorded after the 2.69B trial held at 1.71B. | Reading improved from 2 to 11 of 24 at 2.69B and fell from 7 to zero at 1.71B with the full correction. The fits use the same exercises and related students. |
| [Decide whether to search before generating work](INQUIRY.md#does-the-difference-survive-when-we-match-work-length) | Across two widths, removing the adapted prefix recovered 35 of the same first commands and lost none twice. Immediate commands also had the highest total for complete tool tasks at both widths in the separate stage comparison. | Seven first-command changes went in opposite directions. Our prediction that base work would outperform adapted work at equal length failed at 2.69B. |
| [Find layers sensitive to where the relevant card appears](reports/cognition.md#does-the-same-site-selection-reduce-the-size-of-the-order-effect-at-both-widths) | Swapping activations at four selected layers reduced the absolute order bias for 12 of 12 exhibits at 3.22B and 11 of 12 at 2.69B. On an independent catalog the figures were 10 and eight. | The first result was exploratory. The [second test](ACTIVATIONS.md#do-the-same-layer-selection-rules-reduce-sensitivity-to-card-order-at-both-widths) used fixed layer choices and the same measurement at both widths. The effect was much smaller at 2.69B. |
| [Train the weights at those sites](reports/cognition.md#can-a-card-order-intervention-guide-the-weight-edit) | The selection rule chose layers 17, 20, 22 and 24 at 3.22B and 11, 16, 20 and 22 at 2.69B. | Training there increased average absolute order bias from 5.08 to 5.77 at 3.22B and reduced it from 0.57 to 0.46 at 2.69B. Even a small bias can mean two wrong decisions. |
| [Change teachers for short-answer training](reports/transfer.md#does-a-larger-teacher-yield-a-better-student) | On the same 1,534 training problems, the 120B teacher's student beat the 14B teacher's student by 9.6 and 9.5 percentage points across two seeds on 768 test questions. | The teachers also differed in architecture, training and precision. This comparison used a different learning method. We have yet to change teachers for the activation repair. |
| [Use the student's own work to locate a decision](INQUIRY.md#where-does-the-search-decision-go-after-the-student-generates-work) | Both searches chose layers 23, 24 and 25 among four sites. Both fixed-size edits improved the weakest action score over a random set. | Neither fit solved any complete three-way comparisons after work. The students share a starting checkpoint and the random layers were the same at both widths. |
| [Reuse selected attention heads at 2.45B](reports/binding.md#did-the-chosen-attention-heads-help-on-the-same-cases-twice) | Training the same heads in two runs helped on nine of the same 48 test families compared with training equal numbers of random heads. There were zero repeated losses. Each success required all eight decisions. | One family changed in opposite directions and 21 changed in only one run. Both models shared the comparison sites. The gains came from reading supplied records. This used answer keys and tested decisions in isolation. |

**Does a stronger teacher help on the same problems twice?** We [matched each test item across two training seeds](reports/transfer.md#did-changing-teachers-help-on-the-same-questions-twice). Changing from 14B to 120B supervision gained the same 80 short answers twice and lost the same 18. Problems asking for the difference between two totals accounted for 47 of the 80 gains. On 256 harder pairs, with both answers required, there was one repeated gain and three repeated losses.

The 120B teacher solved 243 short questions that the 14B teacher missed. Both students trained with the 120B teacher solved 83 of these. On 41 of the 83, both students trained with the 14B teacher failed. The two 120B-trained students both missed 139 of those 243 questions. This separates repeatable improvement from how much of the teacher's extra ability survived.

**Can we predict the result of narrowing a different checkpoint?** We [recorded two predictions](ACTIVATIONS.md#does-fitting-the-pair-average-work-on-separately-trained-checkpoints) in commit `2d54cd0` before the first native fit. We cut each of the three models independently, using its own intact activations as the reference. We hold the selection rule, fraction removed, training pairs, token positions and repair budget in rank per layer fixed. The checkpoints have different widths and depths, so the number of fitted parameters varies.

**Both predictions held on all three [native checkpoints](reports/cognition.md#does-the-pair-average-fit-transfer-to-distinct-checkpoints).** We narrowed each model's feed-forward layers by one quarter and fitted three independent rank-eight repairs. The full fit used the entire discrepancy with the intact model. The other two fits used either what the paired questions had in common or how they differed. Each model was its own reference.

| Native model | Full vs average cosine | Full vs change cosine | Layers closer to average | Response error after fitting average | After fitting change |
|---|---:|---:|---:|---:|---:|
| 3B | 0.954 | 0.018 | 26/26 | 99.95% | 100.20% |
| 8B | 0.805 | 0.024 | 34/34 | 98.13% | 99.75% |
| 14B | 0.751 | 0.026 | 40/40 | 95.80% | 99.69% |

We measured response error at the start of the model's work on 32 held-out pairs. Each percentage uses the error of that checkpoint's own uncorrected cut as its denominator. The gap favoring the average rose from 0.25 to 1.62 to 3.89 percentage points. The effect shrank on the direct panel at 8B, where the average fit left slightly more error than the change-only fit. The checkpoints share one family. The 3B checkpoint also supplied the starting weights for our earlier local files. These comparisons cannot isolate scale from training, depth or width.

The [comparison after removing leading components](reports/cognition.md#does-the-alignment-survive-removing-dominant-components) checks whether one large weight direction explains the effect. Removing the leading four of eight directions per layer from the comparison took out 81–82% of the squared norm of the full fits. All 100 layers still favored the pair average. At 14B the remaining cosines were 0.514 with the average and 0.006 with the change alone. No deployed weights were changed by this measurement.

**The activation measurements and token checks disagreed.** On a separate panel of 64 pairs the random cut produced more change error than the activation-selected cut in all three models. At 8B it also got 29 first tokens right out of 128, compared with seven for the selected cut. After supplying verified calculations on the 32-pair panel the selected cut solved 13 pairs and the random cut solved one.

| Native model | Excess change error from random removal | Original pairs /64 | Random cut | Selected cut | Selected plus average | Selected plus change | Selected plus full |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3B | 36.7% | 3 | 0 | 0 | 1 | 0 | 1 |
| 8B | 24.4% | 2 | 3 | 0 | 0 | 1 | 0 |
| 14B | 7.2% | 12 | 1 | 3 | 5 | 2 | 5 |

These counts require the correct first differing answer token on both questions, with the preceding answer tokens supplied. At 14B the selected cut with the average fit improved from three to five pairs. The intact model solved twelve. This experiment establishes a repeatable property of the fitted corrections. It leaves autonomous reasoning, tool use, and transfer across architectures unresolved.

**Does it matter which questions we pair?** We kept the training questions fixed and [changed just their partners](reports/cognition.md#does-a-repair-need-the-correct-counterfactual-partner) within each skill and difficulty. At 3B the true pairing matched the full weight update much more closely than either shift. Cosine similarity was 0.954 against 0.484 and 0.535. On 64 fresh pairs, the error in the response to a changed premise was 100.49% of the uncorrected cut's error, compared with 101.67% and 102.12% for the shifts. True partners beat both controls on these two measurements. All three fits left more error than the cut itself.

The intact 3B model solved only one complete pair in this direct token test. None of the three fits kept it. Each solved one other pair. This leaves too few intact successes to tell us which fit better preserves decisions. It also illustrates the risk of measuring a reasoning model at a single token without giving it time to work.

**The 8B checkpoint repeated only the weight similarity prediction.** Cosine similarity to the full fit was 0.805 for true partners against 0.456 and 0.472 for the shifts. The change error was 100.96% of the cut's error with true partners, worse than both shifts at 100.32% and 100.16%. None of the three fits kept either of the intact model's two successful pairs. The true pairing and the four-place shift solved the same single new pair. Matching the original weight update more closely has yet to give us a reliable way to choose a repair.

The [longer trial](reports/cognition.md#does-matching-the-right-partners-help-when-the-student-can-think) repeats those comparisons on complete answers with 768 tokens of work and no answer prefix. We took pairs one and five in each family from the repeat panel. The 120B teacher solved 13 of these 14 pairs.

**The uncut native 3B model finished eight of 28 answers. Its cut finished three.** Each completed answer was correct. The intact model solved two complete pairs, both grids, and its cut kept one of those. Both missed all the teacher's successes outside grid navigation. The deployed 3.22B file solved ten of fourteen pairs on this slice with an answer reservation. It also uses different weights, precision and inference software. The [stopping trial](reports/cognition.md#how-many-timeouts-can-the-same-model-recover) holds the file and runtime fixed and gives each intervention exactly the same work to read.

## What can the model answer before time runs out?

**The same intervention recovered complete answers at both widths.** On any question still in the work field at token 741 we kept the generated work fixed. We compared ordinary decoding, replaying the same prefix, supplying the closing marker, and supplying the closing marker plus the response label. All schedules fit within 768 tokens, including any tokens supplied by the controller. We gave no new evidence and made no weight changes.

| Ending | Intact answers /28 | Intact pairs /14 | Teacher kept /13 | Cut answers /28 | Cut pairs /14 | Teacher kept /13 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 8 | 2 | 2 | 3 | 1 | 1 |
| Replay | 8 | 2 | 2 | 3 | 1 | 1 |
| Close work | 18 | 8 | 8 | 7 | 3 | 3 |
| Close and supply response label | 24 | 11 | 10 | 12 | 4 | 4 |

The full intervention recovered 16 of 20 individual timeouts before the cut and nine of 25 afterward. Two teacher pairs improved in both files. Neither file lost an original pair. These are alternative endings for the same attempts. This pilot cannot separate the benefit of earlier reasoning from the model's ability to answer directly once prompted.

**Applying the same controller exposed six teacher successes lost to the cut.** The narrower file kept four of the intact file's ten, losing two each in ordering and evidence, one in balance and one in logic. It kept both grid pairs, one balance pair and one riddle pair. Neither file solved the teacher's rule pair. The 3B comparison shares a source checkpoint and fourteen pairs. We still need evidence across checkpoints, independent questions and complete tool tasks.

## Where does the first loss appear during generation?

**On the first 3B panel, restoring the model that wrote the work helped more than restoring the model that answered.** We [crossed the two stages](reports/cognition.md#does-narrowing-hurt-the-work-or-the-final-answer) on 14 pairs outside the stopping pilot. The 120B teacher solved 12. Within each pair the four attempts contributed equal lengths of work, ranging from 486 to 741 tokens across pairs. We gave the reader the original question, the assigned work, the same closing marker and response label, and 24 tokens to answer.

| Writer | Reader | Correct /28 | Pairs /14 | Teacher kept /12 |
|---|---|---:|---:|---:|
| Narrowed | Narrowed | 12 | 5 | 5 |
| Narrowed | Intact | 14 | 6 | 6 |
| Intact | Narrowed | 21 | 10 | 9 |
| Intact | Intact | 22 | 10 | 9 |

Both readers retained the same nine teacher pairs with intact work. The narrowed reader gained four and lost none compared with its own work. The intact reader using the narrowed writer's work gained only one over the fully narrowed version. Both readers timed out on all 28 questions with blank work, so that control cannot separate needing work from needing more time to answer.

**The second 3B panel repeated the writer effect.** On 14 different pairs, replacing the narrowed writer with the intact writer gained five teacher successes and lost one. The narrowed reader again went from five to nine of the teacher's twelve pairs. Restoring the reader alone changed none of the five retained pairs. Both readers each scored 19 of 28 answers with intact work and 11 with narrowed work. Both again timed out on all blank trials. The [predictions](ACTIVATIONS.md#does-narrowing-damage-the-work-or-the-final-answer) were fixed before either run. Both panels come from the same question generators and checkpoint.

**Across both panels, replacing the writer recovered nine of the teacher's successes and lost one.** The narrowed model kept 10 of 24 with its own work and 18 with intact work. The gains split evenly between ordering, evidence and riddles. The loss was a grid problem. Holding the number of pairs per skill fixed, the descriptive 95% interval for the net gain was five to eleven pairs. Pooling all teacher pairs gave three to thirteen. Restoring only the reader recovered one ordering pair and lost none. The models missed all four of the teacher's logic pairs in every aligned condition.

**The reader followed misleading work too.** We exchanged work with the other member of each pair while keeping the question fixed. Of the narrowed reader's 40 correct answers with intact work across both panels, 39 became the other question's answer. Work can contain candidate answers. This shows that the text strongly influences decisions, and leaves open how much the reader recomputed. Supplying intact work at inference would still require the larger model.

## Did the 14B teacher improve the standalone writer?

**It improved next-token predictions on 16 of 16 pairs. The improvement in complete answers remains uncertain.** The [writer experiment](reports/cognition.md#can-a-larger-teacher-repair-the-compressed-writer) gave the 14B checkpoint the 2.69B student's own partial work. We trained one multiplier for each feed-forward output row on 64 pairs. After folding the changes into existing scale fields, all four files contained 2,692,905,984 parameters and occupied 1,572,387,744 bytes each. No teacher is needed for inference.

| Training feedback | Divergence from 14B | Response error | Independent tool tasks /120 | Reading /24 |
|---|---:|---:|---:|---:|
| No new training | 0.5880 | 1.3071 | 1 | 8 |
| 14B on the correct question | 0.3265 | 1.2540 | 1 | 7 |
| 14B on the other question | 0.3267 | 1.2501 | 0 | 8 |
| 3B on the correct question | 0.3732 | 1.2307 | 1 | 8 |

The first column of scores measures next-token divergence in nats on work from the original cut. The second measures error in how predictions change when the question changes but the partial work stays fixed. Lower is better on both. The independent catalog gives each model 24 tokens per turn. The 120B reference completed 20 tool tasks and 15 reading controls. None of the four files kept a single one of those 20 tool successes.

**Changing the question produced nearly the same weight edit.** Compared with the untrained file, 14B supervision reduced divergence by 44.5% on the correct question and 44.4% on its partner. Each won on eight pairs. The 95% interval for the advantage of the correct premise ran from −0.0024 to +0.0028 nats. The correct 14B fit beat the 3B fit on 14 pairs for divergence and seven for response error.

The [exported weight changes](reports/cognition.md#do-two-teachers-produce-the-same-weight-changes) for the two 14B conditions had cosine similarity 0.9868. Changing to 3B feedback gave 0.7674. Every one of the 26 layers favored the other 14B condition. The work may already reveal the problem's details, so similar predictions need not imply that the teacher ignores the question. The [follow-up](ACTIVATIONS.md#does-fitting-the-response-to-a-changed-premise-help-the-writer) directly fits the difference between the teacher's predictions with the work held fixed.

**Autonomous test.** Using its own work throughout, the 14B-guided export solved 22 of 112 pairs and retained 21 of 95 successes by the 120B model. Relative to the original cut it gained 14 and lost nine, a net change of +5 with a 95% interval of −4 to +14 pairs. It won zero of 24 games. Its 3,408 MiB of GPU buffers matched the original cut. One batched run took 312 seconds compared with 334 for the cut.

| Teacher successes by skill | Original cut | 14B-guided file | Gained | Lost |
|---|---:|---:|---:|---:|
| Balance /16 | 2 | 2 | 2 | 2 |
| Ordering /16 | 1 | 1 | 1 | 1 |
| Grid /16 | 8 | 9 | 4 | 3 |
| Revised evidence /16 | 4 | 9 | 7 | 2 |
| Logic /14 | 0 | 0 | 0 | 0 |
| Riddles /14 | 0 | 0 | 0 | 0 |
| Rule induction /3 | 1 | 0 | 0 | 1 |

The gain on revised evidence accounts for the full net increase. The extra grid success offsets the lost rule pair. The intact local 3.22B file kept 59 teacher pairs and won 20 games. The earlier [row-scale fit](INQUIRY.md#can-a-better-fit-in-every-layer-still-make-the-whole-model-worse) kept 23 teacher pairs at the same size as the new file. A larger training teacher has yet to beat that baseline.

## Did the student learn to follow a changed premise?

We kept the 2.69B student's partial work fixed and gave the teacher two questions differing in one premise. We trained the student to match the 14B teacher on the original question. Three variants also asked for a specific change in prediction when the premise switched. The [prediction we recorded in advance](ACTIVATIONS.md#does-fitting-the-response-to-a-changed-premise-help-the-writer) was that training on the actual change would beat both controls and ordinary training on each panel.

| Training target | Response error on first 16 pairs | Response error on new 16 pairs |
|---|---:|---:|
| Original cut | 1.3071 | 0.7555 |
| Ordinary training | 1.2540 | 0.7687 |
| Actual teacher change | 1.2197 | 0.7974 |
| Zero change | 1.2249 | 0.7730 |
| Reversed teacher change | 1.1904 | 0.7607 |

**Training on the reversed change beat training on the actual change on 11 of 16 pairs in each panel.** Lower error means a closer match to the actual change. Ignoring the changed question entirely scores one. On the new panel, the original cut had the lowest pooled error. The 95% paired interval for the advantage of reversed over actual training ranged from −0.0111 to +0.0701 on the first panel and +0.0069 to +0.0978 on the second.

**How much does a single pair matter?** One pair accounted for 51.9% of the teacher's squared change on the new panel. We [removed each pair in turn](reports/cognition.md#does-fitting-the-response-to-a-changed-premise-help-the-writer). The advantage of the reversed target over the actual target survived every omission on both panels. The comparison with the original cut could change sign on the new panel.

This fails the proposed training rule. There is no evidence here that reversing the teacher improves autonomous reasoning. The [teacher swap](ACTIVATIONS.md#does-the-writer-procedure-transfer-to-another-teacher) separates how strongly the student reacts from how much of that reaction points in the teacher's direction on 64 additional pairs. It also measures the overlap in gains and losses on complete answers.

**What changed in the weights?** The two updates [point in similar directions](reports/cognition.md#do-opposite-teaching-signals-push-weights-in-opposite-directions) when measured from the original cut. Cosine similarity was +0.9115. Measuring from the file trained to suppress the change gave −0.6298. Every one of the 26 layers switched sign. Half the difference between the two updates had 21.5% of the length of their average. This shows the signed target moved the stored weights measurably. We still need to check how those changes affect the model's decisions.

**Tool use exposed a shortcut risk.** On the independent catalog the actual, zero and reversed targets completed zero, three and five of 120 searches respectively. All eight successes across the last two files involved a supplied card, a missing measurement and the same direction of comparison. No file solved the task in both directions. Reading with all evidence present fell from 8 of 24 in the original cut to five, four and three respectively. Each test used 24 tokens per turn.

**Complete answers improved on the development set.** The actual target produced 28 correct pairs on 112 problems, retaining 26 of the 95 pairs solved by the 120B reference. Each pair requires two correct answers. Relative to the starting cut it gained 17 reference successes and lost seven. The descriptive 95% interval for the net gain was +1 to +19. Against ordinary 14B training it gained 13 and lost eight, with an interval of −4 to +14. Against the earlier row-scale repair it gained 11 and lost eight, with an interval of −5 to +11. These comparisons use a panel that has informed many experiments.

| Reference successes | Original cut | Ordinary 14B | Actual change | Gained vs original | Lost vs original |
|---|---:|---:|---:|---:|---:|
| Balance /16 | 2 | 2 | 2 | 2 | 2 |
| Ordering /16 | 1 | 1 | 2 | 2 | 1 |
| Grid /16 | 8 | 9 | 12 | 6 | 2 |
| Revised evidence /16 | 4 | 9 | 9 | 7 | 2 |
| Logic /14 | 0 | 0 | 0 | 0 | 0 |
| Riddles /14 | 0 | 0 | 0 | 0 | 0 |
| Rule induction /3 | 1 | 0 | 1 | 0 | 0 |

The actual target lost 69 reference pairs and all 24 games. The uncut local 3.22B file retained 59 pairs and won 20 games. The new file still contains 2,692,905,984 parameters in 1,572,387,744 bytes. The benchmark used 3,408 MiB of GPU buffers and 315 seconds of batched inference. The [replication](reports/cognition.md#does-the-writer-procedure-transfer-to-another-teacher) tests a separate 56 pairs and 12 games, with the 120B model having solved 48 pairs and won all 12 games.

## What changed when we switched teachers?

The student, questions, partial work, optimizer and training budget stayed fixed. We changed the teacher and repeated the training three ways. We asked the student to reproduce the teacher's response to a changed premise, to make the opposite change, or to make no change. All three also trained on the ordinary prediction. We compared the actual exported weights.

| Training teacher | Similarity of opposite edits measured from original cut | Similarity measured from zero-change fit | Layers switching sign |
|---|---:|---:|---:|
| 14B | +0.912 | −0.630 | 26/26 |
| 8B | +0.910 | −0.723 | 26/26 |

Cosine similarity is one for parallel changes and minus one for opposing changes. Both [predicted signs](ACTIVATIONS.md#do-opposite-teaching-signals-push-weights-in-opposite-directions) repeated. The part of the edit that changed sign had only about 22% of the length of the shared part with either teacher. We can use the zero-change fit to distinguish the part sensitive to the instruction. The experiment does not establish whether that part improves reasoning.

**Could we predict where to edit?** We picked six layers using only the 14B fit. They carried [22.6% of the squared change sensitive to sign](reports/cognition.md#do-opposite-teaching-signals-push-weights-in-opposite-directions) with the 8B teacher. The lowest six carried 21.2% and the last six 20.9%. The predicted ordering held. A uniformly random set of six out of 26 layers would average 23.1%, so this selection has little practical value so far.

**Did the student follow the new premise better?** On the [two earlier panels of 16 pairs](reports/cognition.md#does-changing-teachers-reverse-the-result-on-the-earlier-panels), the 8B teacher's actual target gave errors of 1.6056 and 0.8002. The reversed target scored 1.5583 and 0.7988. Lower is better. Both intervals for the difference included zero. Omitting a single pair could reverse the ordering on the second panel. The [primary comparison](reports/cognition.md#does-the-writer-procedure-transfer-to-another-teacher) uses 64 additional pairs.

## What did the 64 new pairs show?

**The [prediction](ACTIVATIONS.md#does-the-writer-procedure-transfer-to-another-teacher) failed with both teachers.** We kept the student's partial work fixed while changing a premise. We measured how the predicted next words changed across multiple positions. A perfect match to the teacher scores zero error. A student that ignores the premise entirely scores one. Each value is for the reloaded 2.69B file compared with the teacher it trained on.

| Teacher | Ordinary training | Actual change | Zero change | Reversed change | Extra error of actual over reversed, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 14B | 0.9317 | 0.9125 | 0.8914 | 0.8777 | +0.0047 to +0.0995 |
| 8B | 0.8510 | 0.8399 | 0.8241 | 0.8189 | +0.0035 to +0.0502 |

The actual target did beat ordinary training on average. The zero and reversed controls both did better still. The two teachers share a model family, a student and these questions. The descriptive intervals use paired resampling within skill and difficulty.

**Was the error caused by moving in the wrong direction?** We broke down the [squared error](reports/cognition.md#why-can-following-the-teacher-more-closely-increase-error) after inspecting the results. The table subtracts reversed training from actual training. The last two components add to the change in squared error, up to rounding.

| Teacher | Change in response length | Change in cosine similarity | Error along teacher | Error perpendicular to teacher | Total squared error change |
|---|---:|---:|---:|---:|---:|
| 14B | +0.0649 | −0.0047 | −0.0268 | +0.0891 | +0.0623 |
| 8B | +0.0623 | +0.0001 | −0.0338 | +0.0687 | +0.0350 |

The student made a larger change and got closer along the direction we wanted. It moved even farther away in other directions. The interval for the change in cosine included zero with each teacher. Reversing the training target can therefore reduce this error without teaching the student to reason better. Correct autonomous answers remain the deciding test.

**Could we tell which teacher supervised each student?** For each reference we [compared its similarity to the two students](reports/cognition.md#can-we-identify-the-training-teacher-from-a-response-to-a-new-premise). With actual-change training, the student trained on that reference had slightly lower cosine similarity to it in both cases. The mean disadvantage was 0.00388. Omitting any one pair kept that disadvantage between 0.00273 and 0.00621. The effect is small and went against our prediction.

## Did the reasoning gain survive a repeat?

**No.** On the 56-pair repeat the response edit recovered two teacher successes and lost five. The net change was −3 with a descriptive 95% interval of −7 to +2 pairs. The first panel had shown a net gain of ten. The two sets use different questions from the same generators. Earlier experiments used both panels.

| Teacher successes in each skill | First cut | First response fit | Repeat cut | Repeat response fit |
|---|---:|---:|---:|---:|
| Balance | 2 | 2 | 0 | 1 |
| Ordering | 1 | 2 | 0 | 0 |
| Grid | 8 | 12 | 6 | 3 |
| Revised evidence | 4 | 9 | 2 | 1 |
| Logic, riddles and rules combined | 1 | 1 | 0 | 0 |
| **All retained** | **16/95** | **26/95** | **8/48** | **5/48** |

Grid navigation and revised evidence accounted for nine of the ten net gains on the first panel. Both went backwards on the repeat. The edited file answered 24 of 112 individual repeat questions correctly compared with 25 for the cut. Requiring both answers exposes losses that individual totals can hide. Both models used 3,408 MiB of GPU buffers. Batched inference took 203 seconds for the response fit and 173 seconds for the cut.

**Ordinary 14B training also kept eight of 48.** Only four of those were the same problems the cut solved. The ordinary fit won four new ones and lost four others, finishing with four grid and four revised-evidence successes. The response fit gained one and lost four relative to ordinary training. Its first-panel advantage of five over ordinary training therefore reversed to a deficit of three. Only three teacher successes survived in all three files on the repeat.

**One narrower prediction held.** Before the edited file ran on the second set we [predicted](ACTIVATIONS.md#which-teacher-decisions-are-recoverable-after-compression) that a partial solution was more likely to become a full solution than a pair with both answers wrong. The first panel gave 12 recoveries from 18 partially solved pairs and five from 61 fully missed pairs. On the repeat it was one of seven against one of 33. Matching by skill left a difference of 40.3 percentage points on the first panel and 14.0 points on the second. Only four skills and 23 pairs contributed to the second matched comparison. Two recoveries are far too few to infer a reliable mechanism.

Of 17 recovered pairs on the first panel, the uncut 3.22B student already solved 15. It solved both recovered pairs on the repeat. The starting cut had returned two nonempty answers on every gained and lost pair on both panels. The [paired comparisons](reports/cognition.md#which-teacher-decisions-are-recoverable-after-compression) track which changes coincided with a different stopping procedure.

## Which stage changed the answers?

**Changing who generated the work had the larger estimated effect on both panels.** We selected grid navigation and revised evidence because those two skills drove the reversal. We used the [same 48 pairs](reports/cognition.md#did-changing-the-writer-or-the-reader-drive-the-reversal) the 120B teacher solved. We let either the original cut or the edited model generate partial work and let either model read it to finish the answer. Each pair received the same work length in all four combinations. A successful pair needs two correct answers.

| Panel | Both stages original | Edited writer only | Edited reader only | Both stages edited |
|---|---:|---:|---:|---:|
| Main, 32 pairs | 9 | 12 | 10 | 12 |
| Repeat, 16 pairs | 11 | 6 | 10 | 6 |

Switching writers gained an estimated 2.5 pairs on the main panel and lost 4.5 on the repeat, averaging over the two readers. Switching readers gained half a pair and lost half a pair respectively. These directions matched our [prediction](ACTIVATIONS.md#did-changing-the-writer-or-the-reader-drive-the-reversal). The 95% intervals for the writer ranged from −3.5 to +9.0 and −9.5 to +0.5 pairs. Both include zero.

**The first 96 tokens were seldom enough.** Closing the work at the training limit gave the original model two pairs and one pair respectively. The edited model solved none on either panel. Allowing the matched amount of work, averaging 453 and 437 tokens, substantially improved both. Substituting the paired question's work at the same length reduced the original model to zero pairs on each panel and the edited model to zero and one. These interventions can include a candidate answer in the work. They measure how the answer depends on that text. They cannot establish how the model derived it.

**Equal totals concealed different successes.** We also regenerated full answers without intervention. On the main panel both runs showed a net gain of nine pairs. The first run gained 13 and lost four. The second gained ten and lost one. Seven gains and one loss involved the same pairs twice. On the repeat panel the net losses were four and three, with one common gain and four common losses. Regrouping these same prompts can change which problems the models solve.

## Can the student reuse a tool adapter after a different cut?

The original and new 2.69B cuts retain 24 blocks of 256 channels per layer in 26 layers. Both descend from the same 3.22B checkpoint. They share 542 of 624 blocks. Only 374 of the shared blocks occupy the same position. We put the tool adapter's columns back in the parent's coordinates, filled missing positions with zero and gathered the new cut's columns. We verified the saved factors and their outputs on test inputs.

| Adapter placement | Original cut, strict /120 | Edited, strict /120 | Original, teacher kept /20 | Edited, teacher kept /20 | Original, both directions /60 | Edited, both directions /60 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 1 | 0 | 0 | 0 | 0 | 0 |
| Shift by one block | 2 | 5 | 2 | 5 | 0 | 0 |
| Keep old indices | 14 | 19 | 11 | 13 | 2 | 5 |
| Match the channels | 19 | 22 | 10 | 13 | 0 | 4 |

Here original means the new cut before 14B response training. The older model the adapter was trained for solved 51 tasks, retained 18 teacher successes and solved 15 pairs. The [controlled transfer](reports/cognition.md#can-a-compressed-writer-reuse-the-tool-adapter-through-the-channel-map) preserved only part of that capability.

**Does matching help?** Against shifting the columns by one block, both files gained 18 searches and lost one. Against keeping old indices, the gains were smaller. The net changes were +5 and +3, with exploratory 95% intervals of 0 to +10 and −3 to +10 from resampling the twelve exhibits. The mapped adapter won fewer complete pairs of opposite comparisons on both files than keeping old indices. The [prediction](ACTIVATIONS.md#can-a-compressed-writer-reuse-the-tool-adapter-through-the-channel-map) of more paired successes than the shifted control held for the edited file and tied at zero on the untrained cut.

The mapped adapter added 1,916,928 parameters and 3,837,632 bytes. The model and adapter together occupied 1,576,225,376 bytes. GPU buffers rose from 3,407.9 to 3,411.5 MiB. Batched tool inference took 10.1 and 10.9 seconds with the adapter. These runs loaded the adapter for tool tasks in separate processes. They do not establish performance with one resident model switching modes.

**The short policy limits what we can infer.** At 24 tokens per turn the 120B teacher solved only 20 searches. With 768 tokens it solved 117. [Longer student runs](reports/cognition.md#can-the-compressed-writer-use-its-full-tool-budget) compare each file against that stronger reference.

## Which weights account for the lost searches?

The tool adapter works much better on the 2.69B network it learned on. Moving it to the newer cut removed some of its inputs and changed what the surviving channels compute. We separated those steps and ran each file with the same tools and 24 tokens per turn.

| Independent catalog | Searches /120 | Teacher kept /20 | Both directions /60 | Reading /24 | Grounded /120 |
|---|---:|---:|---:|---:|---:|
| Earlier network and original adapter | 51 | 18 | 15 | 13 | 66 |
| Earlier network, missing inputs masked | 50 | 18 | 14 | 15 | 65 |
| Earlier network, similar weight size masked | 47 | 17 | 14 | 15 | 61 |
| Earlier network, random inputs masked | 48 | 17 | 15 | 15 | 65 |
| Newer network, same surviving adapter | 19 | 10 | 0 | 11 | 22 |

We [masked 82 blocks of adapter inputs](reports/cognition.md#is-the-tool-loss-caused-by-the-missing-adapter-inputs), removing 13.09% of the squared weight of the adapter's effective update. This lost two searches and gained one. The alternate masks each used 82 different blocks. We verified that the surviving adapter weights at both endpoints of the network change were identical when expressed in the parent's coordinates.

**The network change mattered more on both catalogs.** Of the 34 searches the original solved and the newer cut missed on the independent catalog, 32 survived the missing-input mask. Those included all eight lost successes shared with the 120B teacher. The order of these interventions matters. A channel's activations can change when an earlier layer changes, even if its own weights remain identical.

On the first catalog, the corresponding sequence was 24 successful searches, then 21 with the mask and three after the network change. Of the 23 original successes ultimately lost, 18 survived the mask. Both catalogs supported the [prediction made before masking](ACTIVATIONS.md#is-the-tool-loss-caused-by-the-missing-adapter-inputs). Both use the same models and short budget. Repeating this result with a different student remains an open test.

We reconstructed all 236 tensors in each file from their common parent and verified identical headers. Only the choice of feed-forward channels differed. We are [testing four layers chosen by the larger student's activations](reports/cognition.md#can-four-layers-from-the-larger-student-predict-which-blocks-to-restore) against three controls. Each substitution exchanges nine blocks with no change to file size. The independent catalog has informed development, and the stronger 768-token teacher solves 117 of the 120 searches.

## Did the larger student choose the right nine blocks?

**The selection failed our bidirectional test on both catalogs.** We used the 3.22B student's sensitivity to evidence order to pick four layers. We exchanged the feed-forward channels that differed at those layers between two 2.69B networks. The same adapter was restricted to the shared channels throughout. Each choice exchanges exactly nine blocks out of 624 at fixed model size.

The newer network solved 19 searches. The earlier one solved 50, including 32 that the newer one missed. We counted which of those 32 came back after restoring the selected blocks to the newer network. We also started with the earlier network and counted which of the same 32 disappeared after the opposite exchange. The [prediction](ACTIVATIONS.md#can-four-layers-from-the-larger-student-predict-which-blocks-to-restore) required more recoveries and more disappearances than every control.

| Selection | Searches after restoring /120 | Recovered /32 | Disappeared /32 | Both directions /60 after restoring | Teacher kept /20 after restoring |
|---|---:|---:|---:|---:|---:|
| Larger student | 24 | 5 | 8 | 4 | 13 |
| Similar depth | 18 | 2 | 6 | 2 | 12 |
| Least sensitive | 18 | 2 | 12 | 2 | 9 |
| Random | 24 | 4 | 15 | 1 | 10 |

The random substitution damaged eight searches previously correct in both networks when we applied it to the earlier model. The larger student's choice damaged none of those shared successes in either direction. That is worth checking on other tasks. It was a secondary observation on one catalog with one random draw. The [full measurements](reports/cognition.md#can-four-layers-from-the-larger-student-predict-which-blocks-to-restore) separate each direction and record memory and time.

**The first catalog gave a different ranking.** The earlier network solved 21 searches, the newer one three. They shared one success. The selected layers recovered just one of the 20 lost searches and cost two other successes relative to the newer network. The random control gained ten overall. Both catalogs were used for development and both tests gave 24 tokens per turn.

| Selection | Searches after restoring /72 | Recovered /20 | Disappeared /20 | Teacher kept /27 after restoring |
|---|---:|---:|---:|---:|
| Larger student | 2 | 1 | 4 | 1 |
| Similar depth | 5 | 2 | 4 | 1 |
| Least sensitive | 8 | 2 | 2 | 1 |
| Random | 13 | 8 | 7 | 8 |

**What would count as progress?** The queued tests repeat the exchange with the stronger 768-token reference. We will also [run the selected and depth-matched files without the adapter](ACTIVATIONS.md#does-restoring-nine-blocks-preserve-unaided-reasoning) and count any lost reasoning pairs and games. No bytes were saved by the exchange.

**The next search uses the actual recipient.** We [measure how much a particular block matters for the teacher's predictions](ACTIVATIONS.md#can-measured-block-exchanges-transfer-a-teachers-decisions-at-fixed-width) with the rest of the compressed model in place. Each round proposes specific channels to put back and others to take out. Only a measured improvement on the training examples can advance. The matched control chooses blocks at random in exactly the same layers and has the same number of attempts.

## Can a compressed student choose better blocks for itself?

**The search found a much closer match to the teacher's predictions. The first deployment lost every reading success.** We took the 2.69B model and let the loss against a larger teacher guide which groups of 256 channels to exchange. We tested each proposed set with the model running and rejected any set that failed to improve the fitting score. A control tried the same numbers of exchanges in the same layers with random block choices.

At each step we varied the contribution of each block to see how it affected predictions at the end of the model. The resulting gradient predicts the effect of a tiny change. It can be misleading when a block disappears entirely. For example, the second round with 14B supervision predicted that exchanging eight blocks would reduce divergence by 1.308. Trying it increased divergence by 2.272. The measured test rejected the proposal.

**On the 100 check positions**, the [reloaded file](reports/cognition.md#can-measured-block-exchanges-transfer-a-teachers-decisions-at-fixed-width) reduced next-token divergence from the 14B teacher by 40.2% relative to the local cut. The check positions were withheld from this search. They had already been used to choose the original cut. Smaller scores mean closer predictions.

| File | Blocks changed | Work starts | Answer decisions | Tool decisions | Overall |
|---|---:|---:|---:|---:|---:|
| Local cut | 0 | 0.2557 | 1.4209 | 1.2638 | 0.9915 |
| 14B gradient | 9 | 0.1654 | 0.8401 | 0.7531 | 0.5929 |
| Matched control | 13 | 0.2094 | 1.7051 | 0.6699 | 0.8538 |

Compared with the original cut, the gradient file improved all 32 work starts and 27 of 32 answer decisions. Compared with the control, its average improvement across all 100 positions was 0.2610, with a descriptive 95% interval of 0.1420 to 0.3769. The control did better on average at tool positions.

**The deployed model got stuck searching.** Across the two catalogs with 24 tokens per turn, the edited file made a web request first on all 240 cases. It repeated the identical request on all 240, then tried a third request on 225. It answered none of the 48 reading cases correctly. The original file read 25 correctly. On the independent catalog the number of correct first requests increased from one to 16, while completed searches fell from one to zero. [Counting repeated calls](reports/cognition.md#which-accepted-exchange-caused-the-unconditional-web-request) exposes the failure.

All three files have 2,692,905,984 parameters, occupy 1,572,387,744 bytes and used 3,407.9 MiB of runtime buffers. The extra requests raised batched inference time on the independent catalog from 5.5 to 15.0 seconds. No adapter was loaded.

## Did another teacher select the same blocks?

**The procedure transferred more reliably than the specific choices.** From the same starting 2.69B model, the 8B teacher led to 23 net exchanges. The 14B teacher led to nine. Of the eight initial proposals from each, three involved the same layers. All three restored the same blocks. Only one removed the same block as well. It exchanged block 7 for block 23 in layer 8, counting from zero.

The final files had one removal and three restorations in common. Independent uniform selections with the same counts of exchanges per layer would average [0.33 shared removals and one shared restoration](reports/cognition.md#do-two-training-teachers-select-the-same-individual-blocks). This supports looking for common mechanisms in the starting model. The comparison uses only one starting model.

| File compared with the 8B teacher | Work starts | Answer decisions | Tool decisions | Overall |
|---|---:|---:|---:|---:|
| Local cut | 0.9239 | 1.4279 | 9.2777 | 4.0926 |
| 8B gradient | 0.1742 | 1.5172 | 1.7503 | 1.1714 |
| Matched control | 0.8057 | 1.6518 | 7.1235 | 3.3509 |

The 71.4% reduction in overall divergence hides a small increase at answer decisions. Each teacher supplies a different target distribution. Only comparisons within each table measure progress toward that teacher.

**The two failures looked different.** The 8B-guided file completed zero searches. Of its 240 first actions, 126 failed the parser and 113 reached the token limit. Only one was a completed answer. The 14B-guided file repeated the same request on every case.

## Did the students inherit these tool failures?

**The 8B model itself ran out of tokens on all 240 opening turns. The 14B model never repeated the same request.** We [ran the native training teachers](reports/cognition.md#can-the-training-teachers-issue-valid-actions-at-the-short-budget) with the same prompt, evidence, tools, parser and 24 tokens per turn. The native models ran in BF16 and the students used the quantized deployment runtime. This comparison cannot isolate the effect of quantization.

| Model | Invalid first actions | Unfinished first actions | Repeated requests | Searches, first /72 | Searches, independent /120 | Reading /48 |
|---|---:|---:|---:|---:|---:|---:|
| Native 14B | 0 | 0 | 0 | 0 | 38 | 29 |
| 14B-guided student | 0 | 0 | 240 | 0 | 0 | 0 |
| Native 8B | 0 | 240 | 0 | 0 | 0 | 0 |
| 8B-guided student | 126 | 113 | 0 | 0 | 0 | 1 |

The 14B model solved 18 of the 20 independent searches solved by the 120B reference under this limit. Its student lost all 18. The 8B case tells us little about retaining tool use at this budget because there were no teacher successes to retain. The [next comparison](ACTIVATIONS.md#can-a-block-exchange-learn-to-change-actions-with-evidence) takes tool decisions from verified 120B demonstrations and varies the teacher only for the reasoning positions.

## Does the model change its action when the evidence changes?

**On the same 24 questions the 120B teacher completed 22 groups under the longer policy and none under the short one.** Each group has three independent trials. With the evidence supplied the model has to give the verdict, card number and measured magnitude. With one record missing it has to request the correct card. With a measurement from the wrong month it has to look up the right month. Both searches have to end with a supported verdict. The [comparison across policies](reports/cognition.md#can-one-student-switch-between-three-actions-for-the-same-question) uses the independent catalog.

| Model and budget per turn | Unfinished opening /144 | Searches /120 | Reading /24 | All three trials /24 | Both directions /12 |
|---|---:|---:|---:|---:|---:|
| 120B, 24 tokens | 0 | 20 | 15 | 0 | 0 |
| 120B, 768 tokens | 0 | 117 | 24 | 22 | 11 |
| Starting 2.69B, 24 tokens | 0 | 1 | 8 | 0 | 0 |
| Starting 2.69B, 768 tokens | 91 | 0 | 3 | 0 | 0 |

The 2.69B model lost all 117 of the teacher's longer-policy searches. It timed out on 91 opening turns and produced 18 invalid openings. Even on the 24 cases with everything supplied, it got only three right. The longer policy also changes the prompt and enables a work field. This comparison cannot isolate the effect of token count. The short tests can catch broken commands, but only the longer policy gave us complete teacher groups to conserve.

## Can the student tell which record is missing?

**The 2.69B student learned a pattern that helps start requests on the training layout. It still failed to use all three actions correctly.** We trained on the opening tokens of verified 120B demonstrations. The matched condition assigns the right token to each evidence state. The pooled control gives each state the same mixture of the three tokens for that question. Both use the same 14B predictions on the reasoning positions and the same search budget. We tested both with their own randomized block controls.

Twelve check questions cover six exhibits in two comparison directions. These exhibits were withheld from the search for swaps, though the starting cut had seen them in other contexts. The [opening-token check](reports/cognition.md#can-a-block-exchange-learn-to-change-actions-with-evidence) uses the reloaded weights. Cost averages the negative log probability of the correct token. Lower is better. Both requires correct opening tokens for the two different lookups on the same question.

| File | Exchanges | Cost | Verdict /12 | Database /12 | Web /12 | Both /12 | All three /12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starting cut | 0 | 2.5110 | 8 | 0 | 2 | 0 | 0 |
| Matched | 9 | 1.1757 | 0 | 11 | 11 | 10 | 0 |
| Matched random control | 9 | 1.8251 | 4 | 0 | 8 | 0 | 0 |
| Pooled | 9 | 1.1025 | 1 | 12 | 8 | 8 | 1 |
| Pooled random control | 24 | 1.6447 | 6 | 0 | 4 | 0 | 0 |

**Both [predictions favoring matched supervision](ACTIVATIONS.md#can-a-block-exchange-learn-to-change-actions-with-evidence) failed.** Pooled supervision yielded a lower average cost and one complete triple. Five of the first eight proposed exchanges were identical. The gain in starting both requests could reflect existing behavior in the parent or a shortcut in the layout. Every file has the same parameter count and file size.

At 24 tokens per turn, no file in this comparison completed a search on the first catalog. On the independent catalog, the matched edit completed four searches, its random control five, the pooled edit one and its random control one. The matched edit kept three of the 120B reference's 20 successes. Both gradient files lost the starting model's only successful search. Across the catalogs the matched file lost 24 of the starting model's 25 reading successes and the pooled file lost ten.

## Does the matched edit help when the student has time to think?

**The matched edit recovered three complete searches, leaving 114 of the teacher's successes unsolved.** We gave each model the same deliberation prompt, evidence tools and up to 768 tokens per turn on the independent catalog. This changes the prompt and the budget together relative to the short trials. Each row below uses the longer setting.

| File | Opening cutoffs /144 | Searches /120 | Reading /24 | Complete triples /24 |
|---|---:|---:|---:|---:|
| 120B teacher | 0 | 117 | 24 | 22 |
| 2.69B starting cut | 91 | 0 | 3 | 0 |
| 2.69B matched | 58 | 3 | 8 | 0 |
| 2.69B pooled | 75 | 1 | 4 | 0 |

All three matched searches were also solved by the teacher. Reading gained seven successes and lost two of the starting cut's three. The matched file made six correct opening requests. The pooled file made eleven and completed only one search. Both lost all three of the original correct requests. No student here solved a [complete triple](reports/cognition.md#can-one-student-switch-between-three-actions-for-the-same-question) in which the same question required reading, a database request or a web request depending on the supplied evidence.

## Can the student learn an entire command at fixed width?

After finding [where the copying error emerged](INQUIRY.md#which-step-introduced-the-copying-error), we gave the [block search](ACTIVATIONS.md#does-training-the-request-argument-protect-the-decision-after-cutting) a score that pays attention to the actual request. It still had to predict the teacher's next token on reasoning problems. We also scored the opening command token, the rest of the command including termination and the first digit distinguishing the two possible months. The tool demonstrations came from verified 120B runs. The reasoning predictions came from a separate teacher.

Each question has four versions with exactly two cards. The model has to read, request a missing card or look up a measurement with or without a distractor. Six training exhibits determined which groups of weights to exchange. Six others were held out of that search. The second search in each comparison used the same score and nominated layers but randomly chose which blocks to exchange. All files have 2,692,905,984 parameters, occupy 1,572,387,744 bytes and used 3,407.9 MiB of buffers in the short test.

**With 14B reasoning supervision, the score improved and both searches fixed the same seven month errors.** On the [reloaded files](reports/cognition.md#does-training-the-request-argument-protect-the-decision-after-cutting), the selected file lowered the combined check loss from 1.1335 to 0.5097. Its random control reached 0.8186. Both went from five to twelve correct distracted digits out of twelve with the prefix supplied, preserving all twelve clean choices. The control tied the targeted method on that prediction. Neither file generated all four correct action sequences for any one question.

**Switching to 8B reasoning supervision repeated both findings.** The check loss fell from 1.2179 to 0.5993, compared with 0.8650 for its random control. Both files again got all twelve distracted digits. On the same initial student the two teachers [nominated identical sets of eight block exchanges](reports/cognition.md#do-full-command-edits-repeat-across-reasoning-teachers). The two searches tried exactly the same one, four and eight exchanges in the first round. Four beat eight by 0.0021 with 14B supervision. Eight beat four by 0.0112 with 8B supervision. By the end, the selected files had restored eleven and fifteen blocks respectively, with six restorations in common.

**Giving no prefix changes the result.** The independent catalog uses different names and measurements. These are autonomous searches with 24 tokens per turn. Kept counts the same searches as the 120B reference solved. Reading tests supported answers when all evidence is already present.

| File | Clean requests /24 | Distracted requests /24 | Searches /120 | Kept /20 | Reading /24 |
|---|---:|---:|---:|---:|---:|
| 120B reference | 17 | 6 | 20 | 20 | 15 |
| Local cut | 1 | 0 | 1 | 0 | 8 |
| 14B full command | 11 | 8 | 8 | 6 | 4 |
| 14B random control | 9 | 7 | 0 | 0 | 0 |
| 8B full command | 16 | 19 | 8 | 7 | 1 |
| 8B random control | 4 | 7 | 1 | 0 | 2 |

The 14B-guided file preserved the one local search success and gained seven. The number of literal copies of the misleading month rose from one to three as the student attempted more requests. Reading gained one and lost five. All eight searches already had the card. No search requiring the database succeeded.

The [decision after a correct lookup](reports/cognition.md#what-happens-after-a-correct-first-web-request) exposed another failure. With no misleading observation, the 14B-guided file finished seven of seven correct requests for “at least” and zero of four for “less than”. Each of the four failures cited the right numbers but returned the wrong verdict. It finished just one of eight after a correct distracted request. Its random control followed every correct first request with another unnecessary lookup.

**The direction prediction failed on the 8B repeat.** With no misleading observation, the student finished four of eight correct requests in each direction. With a distractor, it requested the right month 19 times and copied the misleading month zero times. After all 19 correct requests it immediately repeated the same request. It completed none of those searches. Its eight successes came from clean web trials. It lost the original cut's only search success and seven of eight reading successes.

Both edited files gained three of the very same teacher searches over the starting cut and their respective randomized controls. Both lost four of the same teacher reading successes compared with the starting cut. The 120B reference at the longer budget completed 117 searches. A comparison against that capability needs the longer budget for the edited files too.

The [name-switch test](ACTIVATIONS.md#can-the-student-follow-a-changed-exhibit-name-in-identical-evidence) uses fresh prompts with the same evidence for two questions that need different requests. It tests whether the student follows a changed subject in both card orders. The records recur, so this assesses a new combination of familiar material.

## Does the gain survive a longer tool budget?

**The 14B-guided full-command file completed zero searches with deliberation enabled.** This comparison changes both the response mode and the budget. The [first-action breakdown](reports/cognition.md#can-a-subset-of-the-same-exchanges-preserve-earlier-reasoning) shows how often a model used the entire budget before making a first move. Both modes use the same 120 independent search tasks and 24 additional reading controls. These runs precede the single-exchange follow-up.

| Model | Tokens per turn | First actions cut off | Right request | Searches | Reading |
|---|---:|---:|---:|---:|---:|
| 120B reference | 24 | 0 | 29 | 20 | 15 |
| Local cut | 24 | 0 | 1 | 1 | 8 |
| 14B full command | 24 | 0 | 19 | 8 | 4 |
| 120B reference | 768 | 0 | 117 | 117 | 24 |
| Local cut | 768 | 76 | 3 | 0 | 3 |
| 14B full command | 768 | 95 | 2 | 0 | 5 |

The 14B-guided edit also changed which reading problems the deliberating student could solve. It gained five and lost the original three. A larger budget alone cannot tell us whether the student can decide when to end its work and use the tool.

## Did the search gain preserve unaided reasoning?

**No.** Each of 112 problems has two versions requiring different answers. Every system had a budget of 768 tokens per question. The student reserves space for its final answer and the reference uses its own stopping behavior. The 14B-guided edit gained two individual answers overall while solving four fewer pairs. It also failed all 24 interactive games.

| File | Individual /224 | Pairs /112 | Teacher pairs kept /95 | Games /24 |
|---|---:|---:|---:|---:|
| 120B reference | 196 | 95 | 95 | 24 |
| Local cut | 53 | 17 | 16 | 0 |
| 14B full command | 55 | 13 | 13 | 0 |
| 8B full command | 51 | 15 | 14 | 0 |

Which pairs changed with 14B supervision? Each cell counts problems according to how many of their two answers were correct [before and after editing](reports/cognition.md#did-the-edited-file-preserve-the-same-reasoning-pairs).

| Before editing | Neither after | One after | Both after |
|---|---:|---:|---:|
| Neither | 65 | 4 | 7 |
| One | 2 | 15 | 2 |
| Both | 3 | 10 | 4 |

The edited student gained nine complete pairs. Of its original seventeen it kept four and lost thirteen, including twelve that the reference solved. None of those thirteen losses had a missing or unfinished reply. Five gave identical answers to both versions, while eight gave different answers and still failed. The student gained four balance pairs and lost one.

**The 8B-guided file also kept four of seventeen and lost thirteen, including twelve reference successes.** Two of its lost pairs had a missing or unfinished response. It gained eleven new pairs. Both files failed all logic and riddle pairs and all 24 games.

| Original skill | Solved before | Retained with 14B | Retained with 8B | Same losses | Same new wins |
|---|---:|---:|---:|---:|---:|
| Balance | 2 | 1 | 0 | 1 | 0 |
| Ordering | 1 | 0 | 0 | 1 | 1 |
| Grid movement | 8 | 3 | 4 | 1 | 3 |
| Corrected evidence | 4 | 0 | 0 | 4 | 0 |
| Rule induction | 2 | 0 | 0 | 2 | 0 |

The [paired comparison](reports/cognition.md#which-reasoning-pairs-survived-both-edits) found zero original pairs retained by both files. Nine were lost twice. Both edits solved the same four new pairs and the reference solved all four. The checkpoint, tool demonstrations and evaluation questions are shared. These counts describe two edits of one student.

## Can one exchange prevent the next unnecessary search?

The 8B-guided student repeated a correct request on all nineteen distracted trials where it had asked for the right record. We [tested the transition from searching to answering](ACTIVATIONS.md#can-one-block-teach-a-student-to-stop-after-the-right-lookup). We showed the model the same problem before and after a verified lookup and required the command to change. In training it had to preserve every previously correct command and decisive month digit. We tried eight separate block exchanges, then eight random alternatives in the same layers. Each file could accept one exchange or keep the starting cut.

**Only the eighth ranked proposal met both training conditions.** Seven lowered the loss and one preserved all the required successes. Their intersection swapped out group 6 and restored group 16 at layer 8. A separate, equally sized random control selected a change in layer 15. The [reloaded results](reports/cognition.md#can-one-block-teach-a-student-to-stop-after-the-right-lookup) count the initial request and final answer together, with a verified history supplied before the second action.

| 8B supervision | Clean sequences /12 | Distracted sequences /12 | Check loss |
|---|---:|---:|---:|
| Starting file | 3 | 1 | 0.4652 |
| Layer 8 exchange | 3 | 2 | 0.4004 |
| Random control | 3 | 1 | 0.4676 |

The exchange gained one sequence and lost none. This is a small diagnostic effect. Layer 8 had also emerged in an [earlier scale experiment](INQUIRY.md#which-layer-influences-the-choice-of-month) with a different student file. The two studies change different weights and use related prompts.

**With no history supplied, one of nineteen repeated searches became a success.** On the independent catalog at 24 tokens per turn we followed the same nineteen questions where the original file immediately requested the record again.

| Edit | Repeated again | Solved | Wrong answer | Lost first request | Other | New repeats on different questions |
|---|---:|---:|---:|---:|---:|---:|
| Layer 8 | 11 | 1 | 5 | 2 | 0 | 3 |
| Random control | 16 | 0 | 2 | 0 | 1 | 0 |

Of the five wrong answers after the layer 8 change, two had the right numbers and wrong verdict and three cited incorrect evidence. Three newly correct first requests all turned into repeated calls. The student kept its original eight completed searches and gained one that the 120B reference also solved. Reading stayed at one of 24. The random control finished eight searches. Neither edit solved a search in both comparison directions.

**With 14B supervision the same selection rule chose a different layer.** All eight proposals lowered training loss. Only the third preserved the required successes. It exchanged group 5 for group 18 at layer 4. None of the random candidates qualified, so the control reproduced the starting file byte for byte.

| 14B supervision | Clean sequences /12 | Distracted sequences /12 | Check loss |
|---|---:|---:|---:|
| Starting file | 0 | 2 | 0.4272 |
| Layer 4 exchange | 3 | 5 | 0.2994 |
| Random control | 0 | 2 | 0.4272 |

**The sequence count improved for different reasons.** Both edited files gained distracted sequences with the history supplied. The 8B-guided file corrected both steps in its one new success. The 14B-guided file corrected only the opening request in all six new successes across the two conditions. Exactly the same final answers were correct before and after the layer 4 change.

**On the independent catalog, neither file passed the [preservation test](ACTIVATIONS.md#can-one-block-teach-a-student-to-stop-after-the-right-lookup).** All models had 24 tokens per turn. The two students started from different files of exactly 2,692,905,984 parameters and 1,572,387,744 bytes. These exchanges save no further space.

| Model | Distracted searches /24 | All searches /120 | Same searches as reference /20 | Reading /24 |
|---|---:|---:|---:|---:|
| 120B reference | 5 | 20 | 20 | 15 |
| 8B starting file | 0 | 8 | 7 | 1 |
| Layer 8 | 1 | 9 | 8 | 1 |
| 8B random control | 0 | 8 | 7 | 1 |
| 14B starting file | 1 | 8 | 6 | 4 |
| Layer 4 | 6 | 15 | 6 | 0 |
| 14B random control | 1 | 8 | 6 | 4 |

Layer 4 gained eight searches and lost one. It solved both comparison directions on two clean problems. One of its original three repeated searches became a success, but five different questions acquired the repetition error. It lost one correct distracted opening and all four reading successes. Layer 8 lost two correct distracted openings. The edits shared zero newly solved questions and only two final search successes. All fifteen and nine successes respectively were among the 117 the reference solved with 768 tokens. The longer reference run gives context for the short budget and cannot establish equal performance.

The first catalog requires a database lookup in all 72 searches. At 24 tokens per turn, the 120B reference completed 27. The local cut, both full-command files and all their edits and controls completed zero. With the evidence supplied, the reference scored 18/24 and the local cut 17/24. The 8B-guided file stayed at 5/24 after the exchange. The 14B-guided file fell from 15/24 to 7/24.

## Can we protect existing decisions during selection?

**The 14B-guided search protected some earlier reading decisions. It still failed the full test.** We tried subsets of its eleven net exchanges in the 2.69B file. We rejected any change that lost an exact training answer, a previously correct preference on both versions of a reasoning problem or a complete tool command. No worked solution was supplied. For a preference we tested only the first token that separates the paired answers. The [exact answer check](ACTIVATIONS.md#can-a-subset-of-the-same-exchanges-preserve-earlier-reasoning) tests every token including termination.

Eight of eleven single exchanges preserved all required decisions. Five of those also reduced training tool loss. Of 26 combinations tested, all reduced loss and **only one preserved every required success**. Three combinations failed despite their components passing individually. Changes at layers 7, 12 and 15 each passed alone. Combining 7 and 12 passed. Adding 15 to either or both lost a command. This establishes a failure of combining individually acceptable edits. A linear shift across a decision boundary could still explain it.

We compared the protected selection with the best tool loss at the same number of exchanges. Both swapped group 7 for 8 at layer 7. The protected choice swapped 7 for 25 at layer 12. The other swapped 6 for 31 at layer 25. Both exchanges in this latter file were also present in the 8B-guided full-command file.

| File | Exact answers /32 | Earlier answers lost | Earlier commands lost /7 | Reading, first /24 | Reading, independent /24 | Searches, independent /120 |
|---|---:|---:|---:|---:|---:|---:|
| Local cut | 7 | 0 | 0 | 17 | 8 | 1 |
| Full edit, eleven exchanges | 4 | 3 | 3 | 15 | 4 | 8 |
| Protected, two exchanges | 7 | 0 | 1 | 17 | 6 | 1 |
| Tool loss, two exchanges | 7 | 0 | 3 | 11 | 0 | 2 |

The [new reasoning check](reports/cognition.md#can-a-subset-of-the-same-exchanges-preserve-earlier-reasoning) used harder problems and different wording. Both two-exchange files kept the same seven answers, including just one complete pair. That leaves little evidence for a reasoning advantage. On the first catalog the protected model kept the same seventeen reading successes, while the tool-only choice lost six. Neither completed any of its 72 searches. On the independent catalog the protected choice kept six of the original eight reading successes. The other kept zero. They requested the web 27 and 118 times respectively on the 120 search tasks. All autonomous results here use 24 tokens per turn.

**The 8B repeat found no combination that passed.** Of fifteen individual exchanges, five retained the required successes and three also lowered training loss. All 26 tested combinations reduced the loss. Every one broke at least one required decision. Combining the changes in layers 0 and 7 lost an exact reasoning pair and a command even though both changes passed separately.

The protected and unrestricted selections at one exchange both chose layer 7. They produced the identical file as the separate layer 7 experiment below. The three exports had identical bytes and produced identical action sequences on all 240 short-budget trials. We treat them as a single model for the longer tests. Independent verification of this procedure still requires different starting students.

## Which exchange made the student search so often?

**The layer 25 exchange had the larger effect in every paired comparison.** This result concerns one particular group exchange in the final feed-forward layer of the 2.69B student. We tested the layer 7 exchange, the layer 25 exchange and both together. Both full-command files contain these two changes. The [prediction and test](ACTIVATIONS.md#do-two-shared-exchanges-teach-a-conditional-request) used two versions of each question. One supplies the wrong month's measurement, requiring a web request. The other supplies the right one, requiring an answer.

| Wording | Change | Push to search with wrong month | Push to search with right month | Difference |
|---|---|---:|---:|---:|
| Original | Layer 7 | +0.377 | +0.094 | +0.283 |
| Original | Layer 25 | +2.203 | +2.004 | +0.199 |
| Reworded, cards reversed | Layer 7 | −0.249 | −0.293 | +0.044 |
| Reworded, cards reversed | Layer 25 | +2.141 | +1.842 | +0.299 |

Values measure changes in log odds for beginning a web request relative to answering or requesting the database. The difference measures sensitivity to the evidence. Layer 25 pushed toward the web even when there was nothing left to look up. The same twelve exhibits recur under both wordings.

**We could move most of this effect between opposing evidence states.** We recorded the change in the last projection's output at the final prompt token, then applied it to the paired question. We did this with and without the earlier layer 7 edit. The [four comparisons](reports/cognition.md#do-two-shared-exchanges-teach-a-conditional-request) retained 99.2% to 99.9% of the original mean push toward searching. All 48 prompts in each comparison retained at least 75%. This supports a shared tendency to search. The smaller evidence-sensitive part still needs explanation.

**With the exported file, layer 25 alone led to 99 additional web openings and zero additional completed searches.** All four files used 24 tokens per turn and the same tools. On 72 questions the database was the necessary first step. None of the files issued a database request first.

| Independent catalog | Web openings /120 | Correct requests /120 | Completed searches /120 | Unnecessary web calls on reading /24 | Reading solved /24 |
|---|---:|---:|---:|---:|---:|
| Local cut | 11 | 1 | 1 | 3 | 8 |
| Layer 7 | 21 | 2 | 1 | 3 | 8 |
| Layer 25 | 110 | 23 | 1 | 19 | 1 |
| Both | 118 | 27 | 2 | 19 | 0 |

The layer 7 file gained one reading success and lost one. The layer 25 file lost seven. On the separate first catalog, reading scored 17, 17, 10 and 11 in the same row order. The activation test measured the first token in the reconstructed network. The exported file used a different inference engine, so the exact counts can differ.

**Reversing the exchange in the full file exposed a trade-off.** Starting from the 14B-guided file with eleven exchanges, we restored the original group at either layer 7 or layer 25 while keeping all other choices fixed. We [retested both exported files](reports/cognition.md#can-reversing-the-late-exchange-restore-reading-without-giving-up-searches) on six held-out exhibits in both comparison directions. Each count requires every token through termination to match the verified command.

| File | Read and answer /12 | Database /12 | Clean web /12 | Distracted web /12 | Previous commands lost /13 |
|---|---:|---:|---:|---:|---:|
| Full file | 6 | 1 | 1 | 5 | 0 |
| Restore layer 7 group | 5 | 0 | 1 | 1 | 8 |
| Restore layer 25 group | 7 | 0 | 0 | 0 | 8 |

Restoring the layer 25 group increased reading by one on this check and erased all successful tool commands. It also gained one exact reasoning answer, moving from four to five of 32. Neither reversal solved a complete reasoning pair. The autonomous comparisons test whether these effects survive free generation.

## Did removing the shared action bias help?

**It changed which weights we tried. The new edit failed its first comparison with random exchanges.** A model can raise the probability of a web request equally in every situation. To ignore that effect when [proposing exchanges](reports/cognition.md#which-exchanges-respond-to-a-change-of-evidence), we subtracted the pooled training signal from the matched signal. We still used the original full score to accept or reject proposals.

We checked that the ordinary search repeated its first eight proposals in the same order. Predicted scores differed by at most 0.000372 between runs. The new search nominated eight different exchanges out of 4,992 possibilities. Its final file differed from the starting cut by one exchange.

For each check question we asked whether the model could match three openings to three evidence states if it knew each opening must be used exactly once. We then dropped that hint and checked whether the model actually chose all three correct opening tokens. The last two columns use complete tasks on the independent catalog with 24 tokens per turn.

| File | Matched with hint /12 | All three unaided /12 | Searches /120 | Reading /24 |
|---|---:|---:|---:|---:|
| Starting cut | 8 | 0 | 1 | 8 |
| Matched | 3 | 0 | 4 | 0 |
| Pooled | 9 | 1 | 1 | 0 |
| Contrast | 8 | 0 | 5 | 6 |
| Contrast random control | 9 | 0 | 6 | 9 |

The new search beat the matched search on the assisted test, tied the starting cut and trailed its own random control. Even on the original layout, the exported file completed zero of twelve database requests and zero of twelve web requests. These are development results from one student and one reasoning teacher.

## Why did the web requests fail?

**The model could select a tool and still ask for the wrong record.** We [replayed the same 36 prompts](reports/cognition.md#did-the-student-count-cards-instead-of-identifying-the-missing-one) in the deployment runtime. For the matched file, opening-token correctness agreed with the internal check on every prompt. Ten of twelve database requests had the right argument. None of the twelve web requests did. On the pooled file, three opening scores changed across runtimes and three complete web requests were correct.

The training layout had two cards when the relevant card was missing and three when it was present. Adding one irrelevant card to the missing-card case cut correct database openings from 11 to six with matched training and 12 to eight with pooled training. Removing a distractor from the web case reduced correct openings from 11 to nine and eight to three respectively. On the matched file, putting the relevant card last among two reduced web openings again, from nine to six. Card count and order influenced the result.

On the [independent catalog](reports/cognition.md#does-an-irrelevant-observation-change-the-month-requested), 24 questions require the month printed on the supplied card. Compare asking the question alone with adding a real observation for an irrelevant month. Both versions require a web request for the same month.

| Model | Correct without observation /24 | Correct with wrong observation /24 | Switched from right to irrelevant month |
|---|---:|---:|---:|
| 120B, 768 tokens | 24 | 24 | 0 |
| Native 14B, 24 tokens | 24 | 24 | 0 |
| Matched, 24 tokens | 11 | 4 | 7 |
| Matched random, 24 tokens | 12 | 8 | 0 |
| Pooled, 24 tokens | 7 | 12 | 0 |

The matched file requested the irrelevant month in 19 of 24 cases, including all seven previously correct cases it lost. The [activation test](ACTIVATIONS.md#where-does-the-wrong-month-enter-the-request) supplies the common start of the request to isolate the choice of month. Success there would still require confirmation on autonomous searches.

## Which layer influences the choice of month?

**Layer 23 carried a reproducible signal. The smaller intervention effect at layer 8 hid a more useful weight change.** We gave the 2.69B matched model the start of a web request up to the first token where the right and misleading months diverge. Each question appeared with and without the misleading observation. We then [swapped activations](reports/cognition.md#where-does-the-wrong-month-enter-the-request) in both directions at one projection at a time. The other run supplied only the projection output at the final prefix position.

Layer 23's feedforward projection had the strongest average effect among 52 sites. Layer 8 had the smallest absolute effect among feedforward projections. We froze both choices before repeating the interventions with changed exhibit names, month assignments, card numbers, card order and wording. The underlying public observations recur. Positive numbers below mean the clean activation increased preference for the right token or that the reverse swap reduced it. The control swaps opposite comparisons that require the same month.

| Layer and panel | Clean into distracted | Reverse | Mean | Absolute control |
|---|---:|---:|---:|---:|
| 23, original | 1.964 | 3.172 | 2.568 | 0.072 |
| 23, repeat | 1.714 | 2.469 | 2.091 | 0.156 |
| 8, original | 0.010 | −0.010 | 0.000 | 0.029 |
| 8, repeat | 0.042 | −0.008 | 0.017 | 0.034 |

The layer 23 mean exceeded the control on every exhibit in both panels. Borrowing the clean activation raised correct choices on distracted questions from **4 to 12 of 24** and **1 to 8 of 24**, losing none. Layer 8 recovered zero this way. The reverse swaps reduced the average margin at layer 23 without changing which clean questions the student answered correctly. The clean activation comes from a second run where we already removed the distractor.

The separate [weight test](ACTIVATIONS.md#where-does-the-wrong-month-enter-the-request) changed the entire projection at every position. We required the correct token to win over the full vocabulary and restored the original weights and predictions after each site's tests.

| Projection change | Original clean /24 | Original distracted /24 | Repeat clean /24 | Repeat distracted /24 |
|---|---:|---:|---:|---:|
| Unchanged | 16 | 4 | 18 | 1 |
| Layer 23 ×0.75 | 16 | 4 | 18 | 1 |
| Layer 23 ×1.25 | 16 | 4 | 18 | 0 |
| Layer 8 ×0.75 | 16 | 6 | 18 | 6 |
| Layer 8 ×1.25 | 16 | 2 | 20 | 0 |

**Our prediction favoring layer 23 failed.** Attenuating layer 8 preserved every clean success and recovered two distracted choices on one exhibit and five on three other exhibit identities in the repeat. These are small counts. The experiment distinguishes where a difference between inputs appears from what happens if we weaken the same projection throughout a sequence.

We [exported three files](reports/cognition.md#does-the-quiet-projection-improve-complete-requests) to test complete requests without supplying the command prefix. Each changes 73,728 scale values in a single matrix. All occupy 1,572,387,744 bytes. The follow-up choice of layer 8 used both panels, so it needs independent replication.

## Did the exported model stop copying the distractor?

**It copied the misleading month less often and made other mistakes instead.** Weakening layer 8 cut copies from 19 to seven. The count of other wrong months rose from one to seven. On six trials the model made no web request at all. It got four requests right before and after, losing one previous success and gaining one. On clean inputs it lost five correct requests.

The [independent catalog](reports/cognition.md#does-an-irrelevant-observation-change-the-month-requested) uses 24 tokens per turn here. The first five numeric columns count first commands. The last two count completed searches across all five lookup conditions and the subset that also worked for the 120B reference.

| File | Clean right /24 | Distracted right /24 | Copied /24 | Other month /24 | No web /24 | Searches /120 | Teacher successes kept /20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matched baseline | 11 | 4 | 19 | 1 | 0 | 4 | 3 |
| Layer 8 ×0.75 | 6 | 4 | 7 | 7 | 6 | 3 | 3 |
| Layer 23 ×0.75 | 10 | 4 | 19 | 1 | 0 | 4 | 2 |
| Layer 8 ×1.25 | 12 | 3 | 21 | 0 | 0 | 3 | 2 |

All three edits lost at least one search that the matched baseline had completed. None passed the [preservation test](ACTIVATIONS.md#does-the-quiet-projection-improve-complete-requests). These four files have identical parameter counts and used the same 3,407.9 MiB of runtime buffers. This comparison tests how to edit a fixed-size student.

## Do the same layers matter on other students?

For the [transfer test](ACTIVATIONS.md#do-the-month-interventions-transfer-to-uncut-students), we fixed two positions from the compressed model and mapped them to each original checkpoint by relative depth. We verified that the tokenized questions, prefixes and answer choices match exactly. The same panels isolate changes between models. The 3B checkpoint is a parent of the compressed student. All three models belong to the same family.

| Checkpoint | Early layer | Late layer | Late neighbors |
|---|---:|---:|---|
| 3B | 8 | 23 | 22 and 24 |
| 8B | 11 | 30 | 29 and 31 |
| 14B | 12 | 36 | 35 and 37 |

We ask three separate questions. Does the late activation swap move the score in both predicted directions? Is the mapped layer a stronger influence than both immediate neighbors? Does the same weight edit improve actual token choices without costing any previously correct choices? A model already getting every choice right cannot show an improvement on that panel.

**The location prediction failed on the repeat at all three sizes.** The [three uncut checkpoints](reports/cognition.md#do-the-month-interventions-transfer-to-uncut-students) chose the correct token on all 24 distracted questions in both panels. Supplying a clean activation could not improve those scores. Weakening the early projection cost the 3B model one of those answers on the first panel. With the prefix supplied, all three models had enough information to choose correctly. This diagnostic leaves the ability to construct a complete request untested.

| Checkpoint | Late swap, original | Late swap, repeat | Beat both neighbors, original | Beat both neighbors, repeat |
|---|---:|---:|---|---|
| 3B | +0.189 | −0.122 | No | No |
| 8B | +0.013 | −0.035 | No | No |
| 14B | +0.159 | −0.008 | Yes | No |

The numbers measure the mean effect in both swap directions in logits. Positive favors the requested month when the model receives the clean activation, or favors the distractor in the reverse experiment. The late effect on the compressed file was +2.568 and +2.091. Comparing each model with its own controls avoids assuming these scores have the same scale between checkpoints.

## Which step introduced the copying error?

**The physical cut caused the largest drop on both panels, as [predicted](ACTIVATIONS.md#at-what-stage-does-the-student-start-copying-the-wrong-month).** We reloaded the checkpoints in order, held the tokenized inputs fixed and reproduced the activation results at both ends. Each panel has twelve exhibits tested in two comparison directions. Both panels reuse the underlying observations. Each model receives the start of a web request up to the point where the correct month and the distractor differ.

| Checkpoint | Original right /24 | Repeat right /24 | Original copied /24 | Repeat copied /24 |
|---|---:|---:|---:|---:|
| Original 3B | 24 | 24 | 0 | 0 |
| Trained, 8,352 channels | 22 | 24 | 0 | 0 |
| Packed in original order | 22 | 24 | 0 | 0 |
| Reordered in 19 layers | 24 | 24 | 0 | 0 |
| Cut to 6,144 channels | 12 | 2 | 12 | 22 |
| Nine block exchanges | 4 | 1 | 20 | 23 |

The two early errors on the first panel picked other tokens. Reordering recovered both and gained two clean choices on each panel at the same file size. The width cut then lost both comparison directions on six exhibits in the first panel and eleven in the repeat. Every lost choice became a copy of the misleading token. Without the distractor the same cut lost five and four choices respectively. The nine later exchanges cost another eight and one distracted choices.

The [bidirectional swap at layer 23](reports/cognition.md#at-what-stage-does-the-student-start-copying-the-wrong-month) moved the month margin by +0.379 and −0.046 before the cut, then +1.405 and +1.996 afterward. Borrowing the clean signal rescued two and eight choices in the initial cut. The strong effect emerged as performance deteriorated. It tells us the damaged model is sensitive to what arrives at layer 23. The width cut changed all 26 layers, so this cannot identify which missing weights caused the damage.

This is one sequence of edits. The first step combines training with earlier architectural changes. Packing adds padding and changes numerical precision. Reordering changes which weights share quantization groups. The result motivates checking for the onset of copying after every physical cut in another student. Correct next tokens still need confirmation on complete tool tasks.

## Did undoing one exchange repair the search decision?

**The strongest exchange affected the tendency to search even when the evidence was complete. Reversing it failed to restore the ability to tell when to search.** We [tested each of the nine exchanges](ACTIVATIONS.md#which-accepted-exchange-caused-the-unconditional-web-request) in the 14B-guided file twice, once on its own in the starting model and once by undoing it in the edited model. We chose the strongest and weakest effects using only training examples, then rebuilt and reloaded both files at the same size. These two development catalogs had already revealed the failure.

The strongest exchange replaced block 0 with block 31 in the last feedforward layer, layer 25. Undoing it lowered the log odds of a web request by 1.80 with complete evidence and 1.85 with an observation for the wrong month. The second case actually needed a search. The two effects were nearly equal. The [full trace](reports/cognition.md#which-accepted-exchange-caused-the-unconditional-web-request) also shows why adding the effects of individual edits can mislead. Together they increased the average log odds of an inappropriate request by 4.96. The sum of their separate effects was 7.14.

| 2.69B file | Check divergence | Premature web requests, first /96 | Premature web requests, independent /96 | Repeated requests /240 | Searches, first /72 | Searches, independent /120 | Reading /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starting cut | 0.9915 | 0 | 10 | 11 | 0 | 1 | 25 |
| Nine exchanges | 0.5929 | 96 | 96 | 240 | 0 | 0 | 0 |
| Undo layer 25 | 0.4473 | 43 | 96 | 132 | 0 | 4 | 0 |
| Undo layer 23, weakest | 0.6129 | 96 | 96 | 234 | 0 | 0 | 0 |

The layer 25 rollback still started with a web request on all 144 independent cases. It repeated fewer requests. Its four completed searches were among the 20 solved by the 120B reference at 24 tokens per turn. It missed the other 16, lost the starting cut's one success and missed all 27 reference searches on the first catalog. The prediction that the strongest rollback would reduce premature requests and recover reading on **both** catalogs failed.

## Can we reuse the larger student's layer numbers?

**Yes, for one particular decision.** Both versions see the same evidence. We measure how moving the relevant card changes the preference for answering versus looking up a measurement. Smaller values mean less sensitivity to position. Two equally wrong choices can also have a small gap.

| Independent catalog | Original gap | Swap at own sites | Swap at other width's sites | Refit at own sites |
|---|---:|---:|---:|---:|
| 3.22B | 1.040 | 0.244 | 0.382 | 1.782 |
| 2.69B | 0.603 | 0.542 | 0.431 | 0.389 |

Each student's own selection beat no swap, the original random set and the quiet layers. It beat eight of eight additional random sets at 3.22B and seven of eight at 2.69B. Using layers 17, 20, 22 and 24 from the larger student reduced the bias for 11 of 12 exhibits in the smaller student. Only the four layer numbers crossed between students in this comparison.

The refit column measures an actual weight change. Training the selected layers made the larger student's order bias worse on both catalogs and the smaller student's better on both. The activation test alone did not predict that difference.

**One repeatable finding concerns how the layers interact.** On the twelve training pairs, adding up the effects of the four selected layers [overestimated their combined effect](reports/cognition.md#do-the-effects-of-four-layers-add-up) at both widths. At 3.22B the individual reductions in the signed order gap summed to 4.46 log odds, compared with 2.95 measured together. At 2.69B the figures were 1.33 and 0.61. In the quiet and random control sets the discrepancy was at most 0.07. The layers were selected on these pairs, so the next test is whether this discrepancy holds on fresh pairs.

## Can we turn the exchange into a useful weight edit?

**The gain repeated on two catalogs at 3.22B. It failed to transfer reliably to 2.69B.** We [fitted the effect of a swap](ACTIVATIONS.md#can-a-weight-change-reproduce-a-paired-activation-swap) using twelve training pairs. Each pair showed the same records in opposite orders. The exported model sees one prompt at a time. We used the same method at both widths, choosing the four layers and fitting the weights separately in each.

The table counts correct answers backed by both records and exactly the required calls in order. Each turn allowed 24 tokens. Zero uses the original adapter with padding to match file size and rank. Reading supplies both records on the independent catalog.

| Student | Strength | First /72 | Independent /120 | Reading /24 |
|---|---|---:|---:|---:|
| 3.22B | Reverse | 4 | 27 | 9 |
| 3.22B | Zero | 8 | 32 | 12 |
| 3.22B | Half | 14 | 40 | 17 |
| 3.22B | Full | 17 | 43 | 18 |
| 2.69B | Reverse | 25 | 49 | 13 |
| 2.69B | Zero | 24 | 51 | 13 |
| 2.69B | Half | 27 | 44 | 12 |
| 2.69B | Full | 29 | 37 | 10 |

At 3.22B the full edit kept all eight strict successes on the first catalog and added nine. On the independent catalog it kept 31, lost one and added twelve. Six additions required a measurement alone and six required both tools. The unpadded original scored 9 and 33. Padding alone changed the outputs slightly. On the first catalog the teacher completed 27 strict decisions, of which the padded student kept six and the edited student kept thirteen.

At 2.69B the first catalog shows the danger of optimizing one score. The strict count increased by five while correct grounded answers allowing extra calls fell from 37 to 30. The student kept only 13 of the teacher's 27 strict successes, down from 18. On the independent catalog the full edit kept 29 of the control's 51 successes, lost 22 and added eight.

**How widely did the gain repeat?** At 3.22B, eight of twelve exhibits improved their strict scores and four were unchanged on each catalog. At 2.69B on the independent catalog, one exhibit improved and nine declined. Resampling whole exhibits gave a 95% interval of +5.0 to +14.2 percentage points at 3.22B and −17.5 to −5.0 at 2.69B on that catalog. These intervals concern the twelve exhibits. They do not measure uncertainty across model families or retraining runs.

The [first-token measurements](reports/cognition.md#does-translating-an-activation-exchange-directly-into-weights-work) also diverged. On the independent catalog the full edit lowered the larger student's order sensitivity from 1.108 to 0.653 and increased the smaller student's from 0.617 to 0.815. The fits added 7,188,480 and 5,750,784 bytes respectively. We are [checking the choice of layers and the original file size](ACTIVATIONS.md#does-the-fit-require-the-selected-layers-and-extra-rank) and [repeating the protocol on three distinct checkpoints](ACTIVATIONS.md#can-the-search-and-weight-fit-transfer-to-different-checkpoints). This experiment has yet to establish that reasoning survives.

## Which of the teacher's tool decisions survived?

On the independent catalog, the 120B teacher completed 20 of 120 tasks with the required calls when limited to 24 tokens per turn. It supplied correct grounded answers on 23 tasks and passed 15 of the 24 reading controls. The table tracks the exact tasks it completed. A student can score higher overall while losing many of the teacher's successes.

| Deployment | Strict /120 | Teacher kept /20 | Teacher missed | Grounded /120 | Reading /24 |
|---|---:|---:|---:|---:|---:|
| 3.22B padded control | 32 | 11 | 9 | 36 | 12 |
| 3.22B full edit | 43 | 15 | 5 | 55 | 18 |
| 2.69B padded control | 51 | 18 | 2 | 67 | 13 |
| 2.69B full edit | 37 | 12 | 8 | 38 | 10 |

The 3.22B edit retained all eleven teacher successes that the control had solved and added four. The 2.69B edit lost six and recovered none. Each comparison uses a single placement of the two cards per task. A [paired replay](ACTIVATIONS.md#does-the-model-complete-the-same-task-in-either-card-order) exchanges them throughout the interaction.

**The short policy gives a weak teacher reference.** On 87 of the 120 tasks the teacher's first reply [failed the command parser](reports/cognition.md#how-does-the-teacher-start-each-task-at-24-tokens). All 87 ended after six tokens. None reached the limit. Of 72 tasks requiring the card lookup first, 64 started with an invalid reply. The recorded action codes cannot identify what the teacher intended.
**With deliberation the same 120B teacher solved 117 of 120 tool tasks.** It also passed 24 of 24 reading controls, both inequalities in 58 of 60 tool pairs and all twelve conditions for 11 of 12 exhibits. Its [three failures](reports/cognition.md#how-does-the-teacher-start-each-task-at-768-tokens) all began with invalid commands. The prompt and allowance both changed. The 24-token table above measures short commands only.

The 3.22B student trained on both evidence orders [completed two of those 117 tasks](reports/cognition.md#does-the-student-answer-before-looking-up-the-evidence) at the longer allowance. It answered immediately in 107 of the 120 cases that required a lookup and never requested a catalog card. It passed ten of the 24 reading controls. The 2.69B student also retained just two of 117. It answered immediately on 95 tasks, requested no cards and passed sixteen reading controls.

**The two students answered prematurely on the same 84 tasks.** Their two strict successes apiece were on different tasks. At 24 tokens they had shared 28 strict successes. Both students come from the same checkpoint, so this replication tests sensitivity to width.

We held each response format and budget fixed while changing the extra system guidance. At 3.22B, adding the guidance to the direct prompt gained nine strict successes and lost seven. Removing it from the deliberating prompt lost both successes and produced 117 invalid first commands. At 2.69B, adding it to the direct prompt gained twelve and lost twelve. Removing it during deliberation yielded 120 invalid first commands. The guidance alone cannot explain the difference between the two policies.

## Did the tool adapter introduce this failure?

**At 3.22B the adapter changed the dominant failure from running out of tokens to answering too early.** On 120 lookup tasks with the same 768-token allowance, the original deployment ran out of tokens on 104 first replies. The adapted model answered immediately on 91 of those same questions. The [median first reply](reports/cognition.md#does-the-tool-adapter-change-the-way-the-student-fails) fell from 768 tokens to 43.5. The original solved six tasks. The adapter lost those six and solved two others.

At 2.69B, training eliminated 32 first-turn timeouts, 27 of which became immediate answers. It improved reading from zero to sixteen of 24. Yet correct initial searches fell from 18 to two of 120. Only one of those two had also been correct in the baseline. The original completed one task and the adapted version completed two different ones. Neither width preserved any of its original strict successes under deliberation. This comparison tests two related models on a single catalog.

With the 24-token direct format the very same adapter lost three of the original 28 strict successes, kept 25 and gained 14. A useful improvement under one response format can disappear under another. Both comparisons use local catalog records and a frozen set of public measurements.

## Does the student stop searching because the answer label changed?

**Both students lost most of their strict tool decisions after generating work, even with the same two-token response label.** We held the extra guidance and the 24-token command limit fixed. In the [four conditions](reports/cognition.md#do-the-students-still-search-after-generating-their-own-work) the student had to choose its own sources. Each row includes the same 120 lookup tasks and 24 reading controls.

| Student | Previous work | Tools without label | Tools with label | Reading without label | Reading with label |
|---|---|---:|---:|---:|---:|
| 3.22B | Empty | 35 | 41 | 4 | 17 |
| 3.22B | Generated | 2 | 1 | 10 | 9 |
| 2.69B | Empty | 36 | 44 | 3 | 9 |
| 2.69B | Generated | 0 | 5 | 17 | 17 |

With the label fixed, each student lost 40 previously correct tool decisions. The smaller student gained one other decision and improved at reading. At 3.22B, 124 of 144 first-turn work sequences matched across the two labelled and unlabelled runs. At 2.69B, 126 matched.

We then [replayed the same work](reports/cognition.md#how-much-generated-work-changes-the-first-search) with the label fixed. Each count requires the correct first source and argument on 120 lookup tasks. This diagnostic stops before calling the tool.

| Student | No work | First four tokens | First sixteen | Full work | Full work reversed |
|---|---:|---:|---:|---:|---:|
| 3.22B | 68 | 49 | 10 | 1 | 47 |
| 2.69B | 71 | 39 | 15 | 5 | 42 |

Both students failed all 72 requests for a catalog card after the first sixteen tokens or the full sequence. Reversing the tokens kept length fixed and restored many first searches. This rules out length alone as an explanation in these runs. Reversal produces unnatural text and can also disrupt useful information. Repeating the original sequence gave identical parsed actions, arguments and token counts on all 144 requests at each width, including 24 reading controls.

## Does the same adapter help before and after the student thinks?

**At 3.22B the effect of the command adapter reversed with the source of the student's work.** We [switched the same adapter](reports/cognition.md#which-stage-needs-the-tool-adapter) on or off during two stages. The student generated up to 48 work tokens. It then reread the prompt and the work and had 24 tokens for a command. Within each row both command variants received identical first-turn work. Subsequent turns followed their own calls.

| Model generating work | Base issues commands /120 | Adapter issues commands /120 | Change in complete tasks |
|---|---:|---:|---:|
| Base | 18 | 39 | +21 |
| With adapter | 11 | 2 | −9 |

The difference between these effects was 25 percentage points. It was positive on all twelve exhibits. Resampling exhibits gave a 95% interval from +20.8 to +28.3 points. This comparison also changes work length and content. It leaves open which of those differences matters.

**The extra work has yet to pay for itself.** With the same guidance and label, asking the adapted student for an immediate command solved 41 tasks. Using the base for work and the adapter for commands kept 32 of those, lost nine and gained seven. Reading rose from 17 to 20 of 24. All 290 turns in that condition reached the 48-token work limit, including reading and later calls. This comparison uses a different schedule from the teacher's 768-token trial.

**At 2.69B the interaction repeated with one important difference.** Switching on the adapter for commands after base work raised completions from zero to 25. After adapted work it left the total unchanged at six. Four successes changed in each direction. The difference between effects was 20.8 percentage points, with a 95% interval from +10.0 to +31.7. Here the command adapter helped reading more after adapted work, the opposite of the 3.22B result.

At the smaller width immediate commands solved 44 tasks. Base work followed by an adapted command kept 18, lost 26 and added seven. It passed four reading controls compared with nine for immediate commands. All 319 turns used the full 48 work tokens. Under these conditions the immediate command policy was both cheaper in generated tokens and more accurate on tool tasks at both widths.

**Which change helped the same tasks twice?** When the adapter generated both work and commands, switching to immediate commands improved the score from 2 to 41 at 3.22B and from 6 to 44 at 2.69B. It rescued the same 24 complete tasks at both widths and cost no task at both widths. When the base generated the work, switching to immediate commands rescued only two of the same tasks and lost one twice. The larger repeatable benefit comes from avoiding work generated with this adapter.

## Does the difference survive when we match work length?

**At 3.22B the source of the work mattered even at equal length.** In the [exchange trial](reports/cognition.md#does-the-source-of-the-work-still-matter-at-equal-length) we kept the command adapter active throughout scoring. We supplied either no work or a prefix generated with the adapter off or on. Each question had three versions requiring a card request, a web request or a verdict. Within each group we cut all six work sequences to the same length, between 12 and 18 tokens.

| Work supplied at 3.22B | Card /24 | Web /24 | Reading /24 | Correct first commands /72 |
|---|---:|---:|---:|---:|
| None | 23 | 22 | 18 | 63 |
| Base student, matched length | 24 | 13 | 8 | 45 |
| Adapted student, matched length | 1 | 1 | 0 | 2 |

The base prefix beat the adapted prefix on all twelve exhibits. With the adapted prefix the student issued 69 verdicts in 72 trials, even though 48 trials required a lookup. These are first commands with arguments scored. The tools did not execute. The prompts use new aliases and wording with the same underlying observations.

**The prediction for the 2.69B student was only partly right.** We recorded the expected ranking in commit `d6c989f` before testing that width. Immediate commands came first again. Matched base prefixes came third. Here the matched lengths ranged from 11 to 36 tokens.

| Work supplied at 2.69B | Card /24 | Web /24 | Reading /24 | Correct first commands /72 |
|---|---:|---:|---:|---:|
| None | 24 | 20 | 11 | 55 |
| Base student, matched length | 21 | 1 | 0 | 22 |
| Adapted student, matched length | 0 | 13 | 11 | 24 |

The difference between the two work sources was −2.8 percentage points at 2.69B, with a 95% interval from −13.9 to +8.3. The similar totals hide very different behavior. Base prefixes helped with card requests at both widths. At the smaller width they also suppressed web requests and verdicts.

Compared with using adapted prefixes, issuing commands immediately recovered the same 35 first commands at both widths. No command was lost at both widths. Seven effects went in opposite directions. These students descend from the same checkpoint. The [follow-up comparisons](reports/cognition.md#does-the-source-of-the-work-still-matter-at-equal-length) change the layers used for training, the training targets and the degree of compression.

**The random-site controls repeated both the ranking and its failure.** Across all six files with nonempty matched work, immediate commands had the highest total. With worked-step training, adapted prefixes beat base prefixes at both widths. The answer-only fits closed work so early that every matched length was zero. Their identical inputs provide no evidence about source effects.

| Training | Width | Immediate /72 | Base prefix /72 | Adapted prefix /72 |
|---|---|---:|---:|---:|
| Random layers, both orders | 3.22B | 63 | 62 | 39 |
| Random layers, both orders | 2.69B | 50 | 21 | 25 |
| Worked steps | 2.69B | 33 | 20 | 22 |
| Worked steps | 1.71B | 7 | 2 | 6 |

These are descriptive rankings on the same 72 first commands. Two leads were a single command. All six models share a checkpoint. The small totals at 1.71B make clear how much capability remains to be recovered. The results support retaining an immediate command control when testing a new model. They give us little reason to prefer a particular set of layers.

## Did the fixed-size edit recover the decision to search?

**The first 3.22B edit tied the original and the random-site control on complete triplets.** Each triplet requires a correct first token in three versions of a request. A missing card requires one tool, a mismatched measurement requires another, and complete evidence requires a verdict. The [selected edit](reports/cognition.md#can-a-fixed-size-weight-edit-recover-the-decision-to-search) changed 265,836 input coefficients in layers 12, 17, 19 and 21. The file remained 4,796,096 bytes. No output factor changed.

On the two transfer panels, the selected edit improved the weakest decision margin by 0.052 on average relative to the original. It trailed the random fit by 0.005, with a paired 95% interval from −0.050 to +0.042. Both fits and the original solved four of 24 triplets. Reversing the correction solved five. Individual activation effects again overestimated the joint effect on the training questions, 0.052 versus 0.005. The test closes the work field immediately. A [separate experiment](ACTIVATIONS.md#can-we-restore-search-after-the-student-generates-its-own-work) uses the student's own generated work.

At 2.69B the same procedure selected layers 0, 4, 16 and 17. It changed 178,203 coefficients and kept the adapter at 3,837,632 bytes. The weakest margin improved by 0.078 over the original and 0.117 over the random fit. It beat the random fit on all twelve exhibits. The original and all three edits still solved just one of 24 triplets. Supplying the response label directly solved eight.

## Where does the search decision go after the student generates work?

**The location changed with the intervention.** We [repeated the layer search](reports/cognition.md#can-the-search-signal-be-restored-after-the-student-generates-work) with a fixed closing token. We measured how much of the response to a missing record we could restore from an empty work field after the student generated its own work. Neither selection shared any layers with the earlier response-label search at the same width.

| Student | Layers selected | Edit versus original | Edit versus random sites | Completed triplets before and after |
|---|---|---:|---:|---:|
| 3.22B | 22, 23, 24, 25 | +0.085 | +0.083 | 0 → 0 of 24 |
| 2.69B | 20, 23, 24, 25 | +0.143 | +0.171 | 0 → 0 of 24 |

The changes measure the weakest first-token margin in each triplet. The 95% intervals against random sites were +0.039 to +0.125 and +0.036 to +0.312 when resampling the twelve exhibits. These intervals cover only variation among exhibits. The margin started at −7.91 and −8.79 respectively. Small positive changes left the students far from choosing the right command in all three conditions.

## Does training the full command teach the student when to search?

**Both students made more useful searches and more unnecessary ones.** We [trained the complete next command](ACTIVATIONS.md#can-the-student-recover-a-teacher-command-after-generating-work) after the student's own work, using 192 prompts derived from 24 verified teacher trajectories. We changed the input factors at the four selected sites in each model. The adapters stayed at 4,796,096 and 3,837,632 bytes respectively. The [exported models](reports/cognition.md#can-the-student-recover-a-teacher-command-after-generating-work) generated all responses afresh and called the tools themselves.

**What did the teacher contribute?** Using the training generator's metadata, we independently reconstructed every one of the 192 targets from the records and task rules. This run measures how the student learns the actions. It cannot isolate a benefit specific to the larger teacher. The comparison between teachers on short-answer problems used separate predictions, including the teachers' errors.

| Student | Tokens per turn | Correct first search /120 | Complete /120 | Lost and gained | Unneeded calls /24 | Reading /24 | Teacher successes kept |
|---|---:|---:|---:|---|---:|---:|---:|
| 3.22B | 24 | 64 → 77 | 39 → 47 | Lost 3, gained 11 | 0 → 11 | 20 → 8 | 17 of 20 |
| 2.69B | 24 | 71 → 82 | 44 → 42 | Lost 14, gained 12 | 1 → 15 | 17 → 7 | 9 of 20 |
| 3.22B | 768 | 2 → 13 | 2 → 5 | Lost 2, gained 5 | 0 → 6 | 10 → 9 | 5 of 117 |
| 2.69B | 768 | 2 → 22 | 2 → 3 | Lost 2, gained 3 | 0 → 10 | 16 → 1 | 3 of 117 |

Arrows compare the original and edited adapter within each response format. Teacher retention refers to the edited model. At 24 tokens the two students [gained eleven of the same correct first searches](reports/cognition.md#did-the-same-decisions-change-at-both-widths-with-24-tokens) and just two of the same complete solutions. They lost five of the same reading controls and gained none. At 768 tokens both students lost both original complete solutions. They [gained five of the same first searches](reports/cognition.md#did-the-same-decisions-change-at-both-widths-with-768-tokens) and shared no new complete solutions.

**Can the student switch actions on the same question?** Keep the question and comparison direction fixed. Test an immediate verdict with complete evidence, a catalog request when we replace the relevant card, and a web request when we replace the measurement. The [24-token trials](reports/cognition.md#does-the-next-action-follow-one-changed-record-at-24-tokens) showed a drop from nine to five correct sets of first decisions at 3.22B and from ten to three at 2.69B. Only the unedited 2.69B adapter completed any three-way sets, with four of 24. At [768 tokens](reports/cognition.md#does-the-next-action-follow-one-changed-record-at-768-tokens) the teacher completed 22 sets. Both students completed zero before and after the edit.

Unaided reasoning also changed differently. At 3.22B, the edit raised the score from 29 to 31 pairs by adding five and losing three. The total of eight game wins concealed three losses and three gains. At 2.69B it lost four of the original 22 pairs and gained none. The two students kept 30 and 18 of the teacher's 95 pairs respectively. The [next edit](ACTIVATIONS.md#can-we-keep-the-search-update-away-from-complete-evidence) uses the 96 training states where the evidence was already sufficient to limit the effect of the search update.

## Can protecting verdicts restore reading without losing search?

**At 2.69B we recovered specific reading decisions. The edit also suppressed most of the new search response.** On 96 training prompts with sufficient evidence, we [removed the part of the learned update](ACTIVATIONS.md#can-we-keep-the-search-update-away-from-complete-evidence) that acted on the student's activations immediately before answering. The four updated layers, adapter rank and file size stayed fixed.

| Test | Original | Full command training | After protection |
|---|---:|---:|---:|
| Reading at 24 tokens /24 | 17 | 7 | 14 |
| Correct first searches at 24 tokens /120 | 71 | 82 | 81 |
| Complete tasks at 24 tokens /120 | 44 | 42 | 44 |
| Reading at 768 tokens /24 | 16 | 1 | 17 |
| Correct first searches at 768 tokens /120 | 2 | 22 | 5 |
| Complete tasks at 768 tokens /120 | 2 | 3 | 4 |
| Unaided pairs /112 | 22 | 18 | 18 |
| Game wins /24 | 0 | 0 | 0 |

At 24 tokens, protection recovered seven of ten lost reading controls and five of fourteen lost complete tasks. It retained nine of twelve new complete tasks. The total of 44 hides nine losses and nine gains relative to the original. At 768 tokens, it recovered all fifteen lost reading controls and solved one new one. Unnecessary first calls on reading controls fell from ten to zero. The student missed 113 of 117 tool tasks completed by the teacher. The same four original reasoning pairs remained lost.

**A small change in weight norm can remove most of the measured response.** Averaged across the four layers, the [filtered update](reports/cognition.md#can-we-keep-the-search-update-away-from-complete-evidence) retained 93.69% of the input weight change by norm. On fixed training states it retained 0.79% of the adapter output change for verdicts and 6.66% for requests. Uniform scaling to the same norm retained about 94% on both. Protecting a mixed set of states also suppressed both responses. These measurements suggest substantial overlap. Independent tool trials of the controls and a wider student are needed to tell whether choosing the verdict states specifically matters.

## Did restoring the request response help the exported student?

**At 2.69B we reconstructed part of the lost response on different questions. Neither fit improved complete tool use.** We [fitted a correction](ACTIVATIONS.md#can-the-lost-search-response-be-rebuilt-while-protecting-verdicts) on request states while keeping the verdict and guard inputs protected. One fit used individual targets. The other used the average target at the same correction norm. The adapter stayed at 3,837,632 bytes.

| Test | Protected | Individual | Average |
|---|---:|---:|---:|
| Relative request error on new prompts | 0.967 | 0.681 | 0.689 |
| Relative verdict change on new prompts | 0.042 | 0.122 | 0.124 |
| Complete first-token triplets /24 | 0 | 0 | 0 |
| Complete tasks at 24 tokens /120 | 44 | 42 | 41 |
| Reading at 24 tokens /24 | 14 | 12 | 13 |
| Complete tasks at 768 tokens /120 | 4 | 2 | 3 |
| Reading at 768 tokens /24 | 17 | 16 | 14 |
| Unaided reasoning pairs /112 | 18 | 18 | 19 |
| Game wins /24 | 0 | 0 | 0 |

The [new panel](reports/cognition.md#can-the-lost-search-response-be-rebuilt-while-protecting-verdicts) uses 72 prompts with different aliases, wording and record assignments. It reuses the same observations. On fixed inputs we want lower values in both relative measures. The correction reduced the error on requests but also increased the unwanted change on verdicts. The first-token margin on the weakest decision improved by 1.50 with individual targets and 1.40 with the average. Reversing the correction reduced the margin by 1.26. This confirms that direction matters for the margin.

In the separate live trials on the earlier catalog, the two corrections produced the same 80 correct first searches at 24 tokens. The individual fit completed one additional task compared with the average. At 768 tokens the average completed one more. Neither fit added any complete tasks to those solved with protection alone.

The original narrow student solved 22 unaided pairs. The 120B teacher solved 95 pairs, won all 24 games and completed 117 of 120 tool tasks at 768 tokens. Neither correction qualifies for deployment.

## What changes without the tool adapter?

**The layer selection failed its first check on the native 3B model.** We reran the procedure on the BF16 checkpoint without the local tool adapter. It chose layers 19, 23, 24 and 25. On the independent catalog, exchanging all four increased the average absolute order gap from 0.667 to 2.366. Every one of nine random sets did better. Transferring the original layer numbers from the adapted student lowered the gap to 0.556.

**On a separate native 8B checkpoint, the same selection rule did well at locating an effect.** It chose layers 19, 22, 26 and 27. Swapping activations there reduced the independent gap from 0.807 to 0.327, improved all twelve exhibits and beat all nine random sets. Yet the corresponding weight edit reduced the gap only to 0.610, close to the random fit at 0.619.

**The native 14B checkpoint reversed the 8B result.** Its local selection included the last two layers, 38 and 39, along with 3 and 17. Exchanging all four increased the gap from 1.187 to 2.967. Transferring the adapted 3.22B layer positions by relative depth reduced the gap to 0.855. This helped eleven of twelve exhibits but beat only four of nine random groups.

| Native checkpoint | Original gap | Local exchange | Transferred positions | Local weight fit | Random weight fit |
|---|---:|---:|---:|---:|---:|
| 3B | 0.667 | 2.366 | 0.556 | 0.992 | 0.286 |
| 8B | 0.807 | 0.327 | 0.755 | 0.610 | 0.619 |
| 14B | 1.187 | 2.967 | 0.855 | 2.166 | 2.156 |

The table uses the independent catalog. Transferred positions improved the average gap at all three sizes, though the estimated changes at 3B and 8B were compatible with zero. With actual weight changes, the local selection lost to the random fit at 3B and showed no clear advantage at 8B or 14B.

**A third catalog tests how much the exact positions matter.** At 3B the [weight fit at transferred positions](reports/cognition.md#does-relative-depth-beat-equally-late-layers) reduced the gap from 0.587 to 0.408. It beat four of nine fits with the same average layer depth. Both before and after the edit, the model requested a missing measurement in both card orders on all twelve exhibits but passed zero of 24 paired verdicts. This is evidence against using the gap alone to pick a weight edit.

At 8B the same fit reduced the gap from 0.699 to 0.279 and beat all nine fits at equal average depth. Neither the original nor the edited model gave the right first verdict in both orders on any of 24 comparisons. The four individual interventions also overpredicted the combined reduction of the signed gap at both sizes. The overestimate was much larger at 3B (0.749) than at 8B (0.071). We have a repeatable reason to measure groups directly. We have no evidence for a fixed correction factor.

At 14B the same fit reduced the gap from 0.935 to 0.767 and beat seven of nine controls. Correct first actions in all six versions of an exhibit rose from one to two of twelve, but the reversed fit also scored two. The sum of single-layer effects predicted a signed reduction of 0.070. The measured change was −0.096. The smaller absolute gap coexists with a change in the opposite direction on the signed measure.

On the earlier independent catalog, the original 3B and 8B checkpoints and their local fits scored zero of 24 comparisons requiring the correct first verdict in both orders. At 14B, the original scored seven, the local fit five, its sign reversal thirteen and the random fit sixteen. The random fit increased order sensitivity despite improving verdicts. A small gap alone is a poor selection criterion. These native checkpoints differ from the deployed files in precision and runtime as well as adapter state.

The [next test](ACTIVATIONS.md#can-two-layers-share-the-original-adapter-budget) requires the student to change its action when we replace the correct measurement with an irrelevant one. We measure all six pairs of candidate updates on the same base. The two chosen updates must fit in the original number of adapter parameters.

## Can we recover the response to a changed premise at a smaller width?

**Fitting what the two questions had in common did more for sensitivity to the changed premise than fitting their difference directly.** The 3.22B model solved 61 of 112 reasoning pairs. The physical cut to 2.69B kept 12, lost 49 and added two. We used the intact model as a [reference for the internal computation](reports/cognition.md#can-a-narrow-model-recover-changes-in-the-residual-stream). The 120B teacher remains the behavioral target. This fit uses no 120B answers.

We measured the error in the narrower student's activations at each layer on 64 pairs of exercises. One edit tried to reproduce only how the larger model responds to the changed input. A second tried to correct only the error shared by both questions. A third tried to correct both. Each layer sees the effect of the edits already fitted to earlier layers.

| Edit at 2.69B | Mean error remaining | Change error remaining | First differing token with calculation /32 | Reading /24 | Tool tasks /120 |
|---|---:|---:|---:|---:|---:|
| None | 100% | 100% | 11 | 2 | 2 |
| Change only | 99.5% | 99.9% | 12 | 3 | 1 |
| Pair average | 24.3% | 90.8% | 14 | 9 | 3 |
| Both | 24.4% | 91.1% | 14 | 11 | 2 |

The first three measurements use 32 other pairs. We measure activation error at the end of the prompt. For the token check the model sees the verified calculation and any initial answer tokens shared by both alternatives. With the calculation removed, **every model including the intact reference failed all 32 pairs** under forced immediate answering. That test cannot identify which model reasons better unaided. The full 768-token trials let each model do its own work.

The final two columns are independent catalog results at 24 tokens per turn. The intact model passed 20 reading controls and 28 tool tasks. Correcting the shared error helped most when evidence was supplied. All three edits needed 3,837,632 bytes on top of the 1,572,387,744-byte cut. The combined deployment is 15.2% smaller than the intact file.

**What actually changed in the weights?** We [compared the effective matrices](reports/cognition.md#are-the-three-weight-corrections-different) after export. At 2.69B their norms were close, ranging from 4.82 to 5.05. The full edit had a cosine similarity of 0.926 with the pair-average edit and 0.013 with the change-only edit. The discrepancy between the sum of the two separate edits and the full edit was 101% of the full edit's norm. Fitting the entire error at rank eight put most of the weight change along the direction found by fitting the average alone.

**Both internal predictions repeated at 1.71B.** We recorded the [replication protocol](ACTIVATIONS.md#will-the-fitted-directions-repeat-at-171b) in commit `a963e8d` before the smaller fit. It uses the same intact reference and questions. The 1.71B file also has changes to its projections and normalization. This comparison tests the procedure on another deployment in the same family. It cannot isolate the effect of parameter count.

| Comparison | 2.69B | 1.71B |
|---|---:|---:|
| Similarity of full fit to pair-average fit | 0.926 | 0.925 |
| Similarity of full fit to change-only fit | 0.013 | 0.006 |
| Layers closer to pair-average fit | 26/26 | 26/26 |
| Reduction in change error from fitting the average | 9.2% | 10.8% |
| Reduction in change error from fitting the change | 0.1% | 1.5% |

Removing any one layer from the similarity calculation kept the pair-average cosine above 0.91 and the change-only cosine below 0.014. This is a check on the measurement. It says nothing about whether we can safely remove that layer. The fits used equal rank but different targets and could differ in how much of each target the rank limit allowed them to capture.

The 1.71B deployment with the adapter occupied 1,065,896,544 bytes, 42.6% less than the intact file. Even with verified calculations supplied, the full fit got the first differing token right on both questions in just one of 32 pairs. The unedited file and both separate fits scored zero pairs. Internal similarity has yet to predict preserved reasoning.

**The reading benefit reversed at 1.71B.** On the same independent catalog with a 24-token command budget, both the pair-average and full edits kept three of ten original tool successes, added none and lost every correct reading decision. The change-only edit retained the same ten tool successes and lost one reading decision. No file at this width solved both comparison directions for any lookup. The 120B teacher completed 20 tool tasks with this short budget and 117 with its longer policy.

| 1.71B deployment | Correct first requests /120 | Complete tool tasks /120 | Reading /24 | Short-budget teacher successes missed /20 |
|---|---:|---:|---:|---:|
| Unedited | 23 | 10 | 7 | 17 |
| Change only | 21 | 10 | 6 | 17 |
| Pair average | 8 | 3 | 0 | 19 |
| Both | 7 | 3 | 0 | 19 |

**The pair-average edit recovered nine of the 49 reasoning pairs lost in the cut.** In a separate runtime, each model had 768 tokens to solve each question with no supplied calculation or answer prefix. The 120B teacher solved 95 pairs and won 24 games. The 3.22B model solved 61 pairs and won 20 games.

| 2.69B deployment | Pairs /112 | Gained vs cut | Lost vs cut | Net and 95% interval | Teacher successes missed /95 | Games /24 | GPU buffers MiB | Batched seconds |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Unedited | 14 | – | – | – | 81 | 0 | 3,408 | 349 |
| Change only | 13 | 6 | 7 | −1 [−8, +6] | 82 | 0 | 3,412 | 369 |
| Pair average | 20 | 12 | 6 | +6 [−2, +14] | 75 | 0 | 3,412 | 326 |
| Both | 21 | 12 | 5 | +7 [−1, +15] | 75 | 0 | 3,412 | 334 |

The other three gains on the pair-average edit came on teacher successes that both unedited local models missed. All six losses came from grid moves or revised evidence. The intervals resample whole pairs within each task family. They include zero and describe this reused development panel. A repeat on fresh pairs is needed.

**The two most similar edits shared 13 solved pairs.** The pair-average edit solved seven that the full fit missed and the full fit solved eight that the pair-average edit missed. Of the twelve gains each made against the unedited cut, seven were the same pairs. The full fit restored one pair from the intact model that the teacher missed, leaving each fit with 20 of 95 teacher successes.

**Increasing the weight on changed premises failed to improve the number of solved pairs in the [token probe](reports/cognition.md#does-weighting-changed-premises-help-at-the-same-rank).** At 2.69B the full fit left 101.3% of the original change error on 64 fresh pairs. Weighting reduced this to 99.9%. Both scored three pairs on the first differing answer token, compared with four for the intact model. Reassigning the changed targets within each group raised the error to 147.8% and scored zero. The weighted edit passed 12 reading controls out of 24, yet made zero correct first requests on 120 independent tool tasks at 24 tokens per turn.

**Extra weighting failed its internal prediction at 1.71B.** The ordinary fit left 87.6% of the original change error on the same 64 pairs. The weighted fit left 90.5%. Neither solved a pair on the direct token test. The weighted edit completed five independent tool tasks, all previously solved by the unedited model. It lost five other tool successes and all seven reading successes. At 2.69B it retained all eleven of the ordinary fit's reading successes and gained one, yet lost both successful searches.

## Can the choice of channels compensate for earlier cuts?

**Matching each question's earlier error failed the first prediction at 2.69B.** We [compared three standalone files](reports/cognition.md#can-choosing-removals-on-the-current-residual-preserve-more-reasoning) of exactly 1,572,387,744 bytes each, 15.4% smaller than the intact local file. Each contains 2,692,905,984 parameters and runs without an adapter. All three passed the physical weight, replay and rollback checks.

At each layer, the matched method chooses blocks to remove by comparing the current computation with the intact model's state on the same question. The local control ignores earlier errors. The rotated control uses the error of another training example of the same kind. The local and rotated files differ from the matched file by 65 and 40 block replacements respectively.

| 2.69B selection | Change error at start of work | At direct answer | Correct first requests /120 | Complete tasks /120 | Reading /24 |
|---|---:|---:|---:|---:|---:|
| Matched | 1.186 | 1.029 | 1 | 0 | 7 |
| Local | 1.233 | 0.956 | 1 | 1 | 8 |
| Rotated | 1.202 | 0.968 | 8 | 4 | 12 |

These errors divide the difference from the intact response by the size of that response. Lower is better. At the start of work, matching reduced error relative to the local control on 23 of 32 pairs. At the direct answer it did so on 25 of 64 pairs. Here the pooled error increased by 0.0725 with a descriptive 95% interval of +0.0130 to +0.1421. All three files passed three of 64 direct token pairs. The [follow-up](ACTIVATIONS.md#which-prompt-change-reverses-the-effect-of-matching) crosses wording, instructions and measurement position on the same new problems.

The last three columns use the independent catalog at 24 tokens per turn. The intact file completed 28 tasks and the earlier cut completed two. The rotated control retained four of the teacher's 20 successes, sharing just one with the earlier cut. These scores cover immediate commands. We evaluate unaided reasoning, games and longer tool decisions separately.

**Where we measure the effect matters.** We [used the same 32 pairs](reports/cognition.md#does-the-prompt-change-which-removal-works-best) with two wordings and two sets of instructions. Across all four settings, matching was less favorable at the answer boundary than at the start of work against both controls. Its average advantage fell by 0.0914 against local selection and by 0.0685 against rotated selection. The intervals excluded zero with both the original normalization and a single common scale. This is an exploratory result. We [specified the replication at 2.08B](ACTIVATIONS.md#does-the-measurement-position-change-what-the-cut-preserves) before running it. No model generated any work between the two positions.

**The three files shared only two of the teacher's 95 successful reasoning pairs.** At least one of the three kept 29. Compared with local selection, matching gained ten teacher successes and lost twelve. Compared with the rotated control it gained ten and lost six. The respective 95% intervals for the net changes ran from −11 to +7 and from −3 to +11 pairs. Neither comparison establishes a reliable improvement.

| Selection | Pairs /112 | Teacher kept /95 | Strict games /24 | Correct orders allowing separators /24 | GPU buffers MiB | Batched seconds |
|---|---:|---:|---:|---:|---:|---:|
| Matched | 14 | 14 | 1 | 11 | 3,408 | 378 |
| Local | 17 | 16 | 0 | 9 | 3,408 | 334 |
| Rotated | 10 | 10 | 0 | 7 | 3,408 | 375 |

**Both control files confirmed the [separator prediction](ACTIVATIONS.md#do-separators-explain-some-losses-in-the-interactive-game) on this panel.** The local file had nine extra correct orders and the rotated file had seven. Three games had the correct order with extra separators in all three files. All files were tested on the same games. The original matched result motivated this diagnostic, and official wins still require the requested format.

The [next weight test](reports/cognition.md#can-existing-quantization-scales-carry-the-correction) freezes the channel choices of the local method. It asks whether the remaining blocks can carry part of the missing output by changing scale values already stored inside each file.

## What survived another 20 percent reduction in file size?

**The three 2.08B cuts failed both short-budget catalogs.** These are standalone files with no adapter. They were each built from the same packed parent as the 2.69B files. We reduced the number of retained feed-forward groups from 24 to 14 in every layer and repeated the selection. The narrower models can choose groups that the wider files discarded.

| Deployment | Parameters | Bytes on disk | GB10 runtime buffers | Groups retained by all three selections |
|---|---:|---:|---:|---:|
| Wider | 2,692,905,984 | 1,572,387,744 | 3,407.9 MiB | 534/624 |
| Narrower | 2,079,489,024 | 1,254,497,184 | 3,096.7 MiB | 191/364 |

The reduction saved 22.8% of parameters, 20.2% of bytes on disk and 9.1% of the reported runtime buffers. These buffers include model, context cache and compute space for the catalog run. They exclude other memory used by the system. All three exported files passed tensor, checksum and rollback checks.

**The internal measure improved while paired answers failed.** At 2.08B, matching errors from earlier cuts reduced the error in the response to a changed premise relative to local selection on all 32 pairs at the start of work and on 42 of 64 direct pairs. The corresponding 2.69B counts were 23 and 25. The [comparison with the rotated control](reports/cognition.md#can-choosing-removals-on-the-current-residual-preserve-more-reasoning) was much closer. All three 2.08B files scored zero of 32 token pairs with worked calculations supplied and zero of 64 direct token pairs. The test supplies any common prefix and checks the first token that must change.

| 2.08B file | First actions cut off /240 | Invalid /240 | Valid /240 | Independent catalog batch time |
|---|---:|---:|---:|---:|
| Matched | 240 | 0 | 0 | 6.0 s |
| Local | 60 | 180 | 0 | 8.5 s |
| Rotated | 240 | 0 | 0 | 6.0 s |

The two catalogs contain 192 search trials and 48 reading trials in total. Each allowed 24 tokens per turn. Times refer to the 144 independent trials. No model made a valid first move, so these timings cannot estimate latency for successful tool use. Longer deliberation and free reasoning require separate runs.

## Can a better fit in every layer still make the whole model worse?

**Yes, for the response to a changed premise.** All four 2.69B files below have the same 2,692,905,984 parameters and occupy 1,572,387,744 bytes each. We edited only the two-byte scales already present in the down projections. The block fit gives each group of 256 channels a separate adjustment in every output row. The row fit shares a single adjustment across the row. The shifted control moves the block adjustments to other blocks in the same row.

| Scale choice | Local error relative to cut | Layers improved /26 | Response error before work | At direct answer | With calculation /32 | Direct /64 |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 100.00% | 0 | 1.2334 | 0.9565 | 4 | 3 |
| Block | 94.38% | 26 | 1.2413 | 0.9827 | 8 | 3 |
| Row | 98.79% | 26 | 1.2062 | 0.9406 | 7 | 3 |
| Shifted | 108.34% | 0 | 1.2620 | 0.9582 | 2 | 3 |

Local error tests each layer on inputs from the intact model. Response error lets all 26 edited layers interact and compares the effect of changing one premise with its effect in the intact model. Lower is better. The final columns require the first differing answer token to be right on both versions of a question. We supplied any shared answer prefix. All four files tied without a calculation.

The block fit passed the local prediction and failed both response predictions. The simpler row fit reduced response error relative to the cut on 22 of 32 pairs before work and 47 of 64 pairs at the direct answer. This comparison is exploratory. We [recorded a prediction at 2.08B](ACTIVATIONS.md#does-one-gain-per-output-row-generalize-better) before running that fit. The same method must face autonomous reasoning, games and tool use before we can judge whether it saves useful computation.

**No scale choice completed more than two of 120 independent tool tasks with 24 tokens per turn.** The block fit made 15 correct first requests against one for the starting file. It completed two tasks and lost all eight previously correct reading decisions. Shifting the fitted gains also raised correct first requests to twelve, completed two tasks and kept five readings. The row fit kept the same single complete task as the starting file. It lost two readings and added four, reaching ten of 24. The teacher completed 20 tool tasks and passed 15 reading controls at this short limit. The block fit kept one of those 20 tool successes, the shifted fit kept two and the other files kept none.

**The two scale edits recovered eight of the same teacher pairs and lost five of the same pairs.** Five shared gains came from grid navigation. Neither edit retained a teacher success in logic or riddles. Both missed 60 teacher pairs that the original cut missed as well. These edits share a parent, training inputs and test questions.

| 2.69B scale choice | Solved /112 | Teacher kept /95 | Gained | Lost | Net change with 95% interval | Games /24 | Batched seconds |
|---|---:|---:|---:|---:|---|---:|---:|
| Unchanged | 17 | 16 | — | — | — | 0 | 334 |
| Block | 22 | 21 | 13 | 8 | +5, −3 to +13 | 0 | 350 |
| Row | 25 | 23 | 14 | 7 | +7, −2 to +16 | 0 | 336 |
| Shifted block | 11 | 9 | 3 | 10 | −7, −14 to 0 | 0 | 334 |

Each file used 3,408 MiB in GPU buffers during the main test. The intact 3.22B student kept 59 of the teacher's 95 pairs and won 20 games. All three intervals for changes from the unedited cut include zero. The row fit gained nine and lost seven teacher pairs compared with the block fit.

**Where the block corrections go matters.** The block fit [kept 12 more teacher pairs](reports/cognition.md#can-existing-quantization-scales-carry-the-correction) than shifting its corrections to other blocks within each row. It gained 14 and lost two, with a 95% interval of +5 to +19 for the difference. This supports the placement of those corrections relative to scrambling them. The comparison with leaving the file alone remains inconclusive.

## Did the reasoning gain repeat on fresh questions?

**Yes, in the same student.** The [new test](reports/cognition.md#does-the-signed-repair-generalize-to-new-reasoning-pairs-and-games) uses eight new pairs per family and twelve games. We kept the original 3.22B base and tool adapter fixed, then applied the same repair without fitting again. We have yet to establish that a different student or teacher benefits.

| Model | Answers /112 | Pairs /56 | Teacher pairs kept /48 | Games /12 | Mean tokens | Batched seconds |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 98 | 48 | 48 | 12 | 390 | 571 |
| Original 3.22B | 70 | 33 | 32 | 10 | 655 | 188 |
| 3.22B tool adapter | 36 | 13 | 13 | 6 | 137 | 80 |
| Same adapter with repair | 59 | 25 | 24 | 7 | 391 | 195 |
| Unadapted 2.69B cut | 23 | 5 | 4 | 0 | 688 | 185 |

**The original student still leads the repaired file.** The repair lost ten of the original student's pairs and added two. The net change was eight fewer pairs, with a descriptive 95% interval from two to thirteen fewer. The repaired file lost three of the ten game wins and added none. The gain over the tool adapter measures recovery of an earlier loss. Tool use has its own score and fell from 39 to 35 strict completions out of 120 in the [independent comparison](INQUIRY.md#does-the-repair-transfer-to-another-student).

The physical cut reduced file size from 1,858,489,248 to 1,572,387,744 bytes. It lost 28 of the original student's 33 pairs and added none. It missed 44 of the teacher's 48 successful pairs and all twelve games. The cut and the original student took about the same wall time in these batched trials.

**The repair retained half of the teacher's successful pairs.** It gained 12 teacher successes and lost one. It kept all eight grid pairs, six of eight evidence pairs, five of eight ordering pairs, three of eight balance pairs, one of seven riddles, one of two rule pairs and none of seven logic pairs.

The student and teacher spent about the same number of tokens on average. Both had a limit of 768 per question. The teacher used its native stopping policy. The student could reserve tokens for a final answer. [Seven of the teacher's eight missed pairs](reports/cognition.md#how-many-teacher-misses-came-at-the-token-limit) included a timeout. The student solved one of those seven. On both panels every pair the repaired student solved beyond the teacher's set included a teacher timeout.

The repair kept 12 of the original 13 pairs and added 13. The net gain was 12 pairs, with a descriptive 95% interval from six to 18 more pairs when resampling within task families. Six families improved. Both files missed every logic pair. The repair kept only three of the original six game wins and added four. The model and adapter together occupied 1,863,285,344 bytes in both cases. Mean tokens exclude games. Batched time includes games and excludes startup.

The [matched controls](INQUIRY.md#could-we-simply-weaken-the-tool-adapter) compare changes of the same size on the original questions. A [fixed-length experiment](ACTIVATIONS.md#does-the-repair-improve-reasoning-at-the-same-work-length) gives each version the same 96 or 320 tokens of work to read. This separates changes in how a student writes its work from changes in how it turns that work into an answer.

## What still goes wrong after two successful game moves?

The [game records](reports/cognition.md#at-which-turn-does-the-student-lose-the-game) show that the unadapted 2.69B cut tried two distinct buttons in 15 of 24 games. Two rank-eight repairs each reached that point and finished the final reply in all 24 games. Neither won a game. The original 3.22B student won 20. Earlier records cannot tell us whether the student chose the wrong order or failed to produce a valid sequence. Subsequent trials keep the final reply privately for that check.

**Ten of the new file's 23 losses came down to separators.** The 2.69B file selected by matching earlier errors made two tests and completed a final reply 23 times. Just one reply won under the original instruction to return three letters together. Allowing spaces and commas [revealed 11 correct orders](reports/cognition.md#did-the-student-know-the-order-but-add-separators). Six more were legal permutations in the wrong order. This is a retrospective diagnostic. We keep the official score at 1 of 24. The two earlier repairs discarded their final replies, which rules out applying the same check to them.

The same file retained 14 of the teacher's 95 reasoning pairs. The previous cut also kept 14, with eight in common. The new file lost six and gained six. It completed zero of 120 independent tool tasks.

For a [separate training task](ACTIVATIONS.md#can-a-student-transfer-a-missing-assignment-to-interactive-play), the 120B teacher solved 128 of 128 parcel assignments in 32 groups. An independent solver checked the answers. We compare learning to infer the missing assignment with seeing it explicitly and with fitting other layers. The solver can supply the same labels. The [transfer test](reports/cognition.md#can-training-on-missing-parcel-assignments-improve-interactive-play) is whether the student can use two observations to win new games without help.

**The activation prediction held on both new panels. The prediction about the weight edit failed on both.** Swapping the input to the output projection at layers 19, 20, 23 and 24 affected the changing decision more selectively than swapping at layers 15, 18, 21 and 25 in ten of twelve new parcel groups and eleven of twelve train groups. We then fitted the input factors of a rank-eight adapter. Each group below requires all four first letters to be correct, including the two that should stay fixed.

| Training condition at 2.69B | New parcels /12 | Trains /12 |
|---|---:|---:|
| Starting adapter | 5 | 8 |
| Selected layers, infer missing assignment | 8 | 8 |
| Selected layers, assignment supplied | 8 | 8 |
| Control layers, infer missing assignment | 10 | 9 |

The first two edits tied on both panels. The one random set of control layers did better on both. That result gives us no basis to prefer the selected sites for training. The adapter still takes 3,837,632 bytes. A correct first letter does not establish that the student can play a complete game.

On the [independent tool catalog](reports/cognition.md#can-the-model-choose-between-zero-one-and-two-calls-at-24-tokens) with 24 tokens per turn, each selected edit completed one of 120 tasks. Neither kept any of the teacher's 20 successes under this short limit. The starting adapter and control edit completed two tasks each, keeping one teacher success each. When given the evidence, the selected edits answered 12 of 24 reading questions correctly.

## Does the repair transfer to another student?

**Both ways of reusing the repair failed at 2.69B.** We first copied the surviving columns of the 3.22B tool adapter and repair. Then we [repeated the fitting rule](ACTIVATIONS.md#can-we-learn-the-repair-again-from-a-different-student) using the narrower student's own tool adapter and activations. Both methods used the same 120B demonstrations. Each comparison starts from its own adapter. The two narrow starting files solved 22 pairs each, with 20 in common.

| Student | Pairs before /112 | Pairs after /112 | Games before /24 | Games after /24 | Independent strict tools before /120 | After /120 |
|---|---:|---:|---:|---:|---:|---:|
| 3.22B, repair fitted at this width | 29 | 49 | 8 | 13 | 39 | 35 |
| 2.69B, transferred columns | 22 | 21 | 0 | 0 | 41 | 34 |
| 2.69B, repair fitted at this width | 22 | 14 | 0 | 0 | 44 | 36 |

**The two narrow repairs [lost 11 of the same pairs](reports/cognition.md#do-the-two-narrow-repairs-lose-the-same-problems).** Nine tested ordering and two tested grid navigation. The teacher solved all eleven. On six of them both repaired files closed their own work normally on both questions. Those six losses occurred without hitting the token limit or emitting an end-of-sequence token in place of a closing marker.

On the [original panel](reports/cognition.md#did-the-repair-recover-the-same-reasoning-problems-the-tool-update-lost) the wide repair recovered 27 of 37 pairs lost during tool training. It kept 47 of the teacher's 95 pairs and 13 of its 24 game wins. The locally fitted narrow repair kept four of its own adapter's 22 pairs and added ten. It kept just 13 teacher pairs. Average generation rose from 32 to 243 tokens per question. Each narrow base plus adapter occupied 1,576,225,376 bytes, with 3,412 MiB of reported GPU buffers at twelve slots.

On the first catalog the local repair increased grounded answers from 19 to 24 out of 72. Ten of those 24 took unnecessary calls. Strict completions fell from 15 to 14. On the independent catalog it lost nine strict successes and gained one. Supplying the evidence directly reduced the need to search, yet correct reading decisions also fell from 17 to 14 out of 24. The rotation control kept 41 of 44 strict completions, added one and passed 18 reading controls.

## Could a better selector recover the missing reasoning?

**Choosing among the recorded answers would leave at least 49 of the teacher's 95 reasoning pairs unsolved at 2.69B.** We gave a [retrospective comparison](reports/cognition.md#would-choosing-among-existing-answers-be-enough) access to the answer key and allowed it to choose a different file for each question. The five narrow files were the base, the two tool adapters and their repairs. At 3.22B the three files were the base, its tool adapter and its repair.

| Files | Teacher pairs covered by one file per pair | Teacher pairs covered by one file per question | Teacher games won by any file |
|---|---:|---:|---:|
| Five at 2.69B | 43 / 95 | 46 / 95 | 0 / 24 |
| Three at 3.22B | 65 / 95 | 65 / 95 | 20 / 24 |

Every narrow file missed at least one question in each of the teacher's 14 successful riddle pairs. Even the wider set missed all 14 teacher successes in logic. The narrow file with the copied repair made two legal probes in all 24 games but never returned the correct final sequence. Its failures could involve either inference or answer format. These results apply to the recorded attempts. They do not bound what a new weight edit or a different way of generating answers could do.

## Which part of ordering can four layers restore?

**The strongest effect was on reading a list.** We used eight new six-person chains to [select four layers](ACTIVATIONS.md#can-we-restore-ordering-without-undoing-the-rest-of-a-repair) in the 2.69B model. We restored the original adapter at layers 1, 7, 9 and 11, leaving the repair active in the other 22 layers. For a control we restored layers 6, 10, 12 and 25. The sizes of the four weight changes matched within 3.5%. Both files occupied 1,576,225,376 bytes.

On [sixteen new seven-person chains](reports/cognition.md#can-the-same-four-layers-restore-ordering-in-different-files), writing means choosing the next letter after a supplied prefix when two people change places. Reading means selecting the requested entry from a supplied correct list when the requested rank changes. Each pair requires both answers. The tool columns count complete decisions with no unnecessary requests.

| 2.69B file | Write /16 | Read /16 | First catalog /72 | Independent catalog /120 |
|---|---:|---:|---:|---:|
| Original tool adapter | 13 | 13 | 15 | 44 |
| Calculation repair | 15 | 1 | 14 | 36 |
| Restore selected layers | 13 | 11 | 18 | 43 |
| Restore control layers | 15 | 1 | 15 | 39 |

The selected restoration increased the reading score by ten pairs while the writing score fell by two. All four versions missed every pair when forced to answer immediately without a list. On the independent catalog the restoration kept all 36 strict tool decisions solved by the calculation repair and added seven. Relative to the original tool adapter it lost five and gained four. With both records supplied, the selected restoration scored 14 of 24 against the original adapter's 17.

**When the student had to work out the order itself, the selected restoration recovered two of ten lost pairs and the control recovered none.** Across all seven families the original tool adapter solved 22 of 112 pairs, the calculation repair 14, the selected restoration 18 and the control 15. The teacher solved 95, including all 18 of the selected restoration's successes. Relative to the calculation repair the selected restoration kept six, added twelve and lost eight. Seven of the eight losses were teacher successes. None of the four student files won a game in 24 attempts each.

The [answer controller](reports/cognition.md#which-successes-used-the-answer-controller) mattered. On 16 of the 18 successful pairs the model emitted an end-of-sequence token during its work on at least one question. The runtime inserted the closing marker and requested an answer within the original budget. This happened on both questions for 12 pairs. The original tool adapter closed its own work on both questions in every one of its 22 successful pairs.

## What happened in the smaller arithmetic model?

We improved the 1.71B student's score from 52 to 162 complete answers out of 400 when given the calculation. Restoring one wider layer and adjusting how it reads its input added 19.6 MB to the exported model. Unaided, both files solved just 13 of 800 questions. The 120B teacher solved all 800.

In the [layer 21 experiment](INQUIRY.md#can-the-smaller-model-drive-the-wider-block-on-its-own), the same input adjustment helped the wider block much more than the narrow one. A separate [four-layer experiment](INQUIRY.md#can-we-repair-a-prediction-without-supplying-the-right-digit) added 82 correct digits on each of two sets at the same file size. **The unaided gain failed to replicate.** On 800 questions without the calculation, the teacher solved 800 and the student solved 15 after [reviewing its own answers](INQUIRY.md#can-the-model-improve-its-own-draft). The unrestricted edit lost ground on tool use.

## Which internal effects have repeated?

**The strongest evidence concerns two specific decisions.** We can change the preference for one tool over another by exchanging activations at layer 19. We can improve the final arithmetic digit by matching the input to a wider block at layer 21. These are results in related models. Neither test establishes that the surrounding weights are dispensable.

| Question | What repeated | Limit |
|---|---|---|
| [Which card is relevant?](INQUIRY.md#which-parts-of-the-evidence-decision-repeat-across-widths) | In the 1.71B model trained on worked steps, swapping layer 19 had a larger effect than swapping layer 23 in 12 of 12 new exhibit pairs. | This measures the preference for the next tool. The effect was much smaller at 2.69B. |
| [What makes the arithmetic edit work?](INQUIRY.md#can-the-smaller-model-drive-the-wider-block-on-its-own) | The same input correction helped the wider block more in eight of eight groups across two sets of 400 questions. | Earlier digits were supplied. The exported edit tied the original at 13 of 800 unaided answers. |
| [Does the student verify an intermediate result?](reports/cognition.md#which-correct-answers-follow-an-incorrect-subtotal) | After we changed the supplied subtotal, the 1.75B and 2.69B students often passed that exact error through to the answer. | This test changes the supplied work. It does not show how either model produces its own subtotal. |
| [Does sorting help at three bits?](INQUIRY.md#does-the-sorting-result-survive-fresh-tests) | Sorting the selected nineteen layers preserved requests for missing evidence. On fresh records the student made 20 correct requests out of 24. Original order and two random layer selections made at most one each. | All four versions failed every pair requiring two calls. The teacher solved nine of twelve. |
| [Does a larger activation effect predict a better edit?](INQUIRY.md#which-findings-have-repeated) | Across two training seeds, changing the wording during training improved decisions while the largest local effect weakened. In a [separate tool test](INQUIRY.md#do-the-best-activation-sites-give-the-best-edits) one random set of layers beat the selected set on strict completions on both catalogs. | The random set did worse on grounded answers on the second catalog. The ranking depends on which part of the task we score. |
| [What changes after the same first lookup?](INQUIRY.md#why-did-the-two-widths-solve-different-tool-questions) | After a successful card lookup, narrowing switched the repaired student from requesting a measurement to answering immediately on all 47 shared cases in one catalog and all 20 in another. | The observations recur across catalogs. This count excludes cases where either file failed the first lookup. |
| [Is that a change in the base computation?](INQUIRY.md#does-the-student-still-notice-the-wrong-measurement) | Suppressing the same base activations reproduced the change in the same runtime. Restoring them raised the lookup score on all 48 prompts in each of two catalogs. | Both extremes made the same action choice regardless of whether the observation matched. This tests the token starting an action. |

## How much of the evidence decision fits in one direction?

**One direction reproduced most of the effect of exchanging layer 19.** In the 1.71B file trained on worked steps we formed a direction from six pairs of subjects by contrasting matching and mismatched evidence. We [tested twelve new pairs](reports/cognition.md#how-much-of-the-card-match-travels-in-one-direction), each with its own distractor and both card orders. Exchanging only the component along that direction reduced preference for the right tool by 0.676 log odds. Exchanging the entire activation reduced it by 0.793. Exchanging just the remainder reduced it by 0.130. These effects need not add. The control reversed half the training contrasts and reduced preference by 0.064. The matched swap had a larger effect than the control on all twelve pairs.

We then edited both matrices that read this activation at every position. Removing this component reduced preference by 0.335, against 0.039 for the control. Yet the model chose the right first token **83 times out of 96**, up from 80. Correct card requests went from 35 to 39 and web requests from 45 to 44. Doubling the contribution increased the preference while the number correct fell to 78. Mean log odds and the actual top token answer different questions. The weight edits here ran in memory and the test ends at the first token.

**The effect on preference survived export, with no improvement in completed decisions.** We [added one rank-one term](reports/cognition.md#does-the-one-dimensional-effect-survive-export) to a local adapter, keeping the same 1.71B base. On twelve further pairs, removing that contribution reduced the preference by 0.376 log odds relative to its sign control. Doubling it raised the preference by 0.373 against the opposite control. Every pair moved in the predicted direction. Yet the parent, padded adapter and all four edits completed [the same four of 72 tool tasks and nine of 24 reading controls](reports/cognition.md#did-the-layer-19-direction-change-completed-actions) under the short policy. Only one of the four tool successes was also a teacher success. The first-token test shows we can steer a decision variable. It gives little guidance about successful completion on its own.

## What survives in the standalone model?

**The exported correction helps with the final operation.** On 400 questions with [the calculation supplied](reports/cognition.md#how-far-can-we-remove-the-answer-prefix-in-the-standalone-runtime), the model has to generate the entire number and stop. This panel differs from the 400-question export check. All runs used local llama.cpp. All 1.75B files occupy 1,085,524,704 bytes including the adapter.

| File | First digit /400 | Whole /400 | Pairs /200 | Subtract /200 | Add /200 |
|---|---:|---:|---:|---:|---:|
| 1.71B original | 272 | 52 | 9 | 2 | 50 |
| 1.75B width alone | 275 | 88 | 20 | 10 | 78 |
| 1.75B fitted | 279 | 162 | 56 | 35 | 127 |
| 1.75B shuffled | 278 | 37 | 2 | 6 | 31 |
| 1.75B encoded again | 276 | 86 | 19 | 10 | 76 |
| 2.69B reference | 398 | 390 | 193 | 198 | 192 |

The fitted file gained 118 whole answers and lost eight compared with the original. It did little to [correct the first digit](reports/cognition.md#is-the-first-digit-or-the-rest-of-the-number-wrong). Among 172 three-digit subtraction answers, the original got the first digit right 111 times and finished two correctly. The fitted file started 110 correctly and finished 31.

**Without the calculation the student usually adjusted the wrong total, when it responded at all to the changed number.** In the [one-pass test](reports/cognition.md#can-the-exported-block-improve-unaided-answers) the student and teacher each received up to 768 tokens. The same 400 pairs use the two arithmetic templates. Both answers in each pair must be correct to earn credit. Every pair should increase by one, because the final amount either increased by one in addition or decreased by one in subtraction.

| File | Answers /800 | Pairs /400 | Correct change /400 | Reverse change /400 | GPU buffers MiB | Batched seconds |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 800 | 400 | 400 | 0 | – | 1,700.3 |
| 1.71B original | 13 | 1 | 24 | 34 | 2,916.78 | 38.3 |
| 1.75B width alone | 9 | 1 | 31 | 31 | 2,943.55 | 38.0 |
| 1.75B fitted | 13 | 2 | 114 | 18 | 2,943.55 | 38.1 |

The fitted file lost 12 of the original's 13 correct answers and solved 12 others. On 112 pairs it [changed by the right amount](reports/cognition.md#do-unaided-answers-track-a-one-unit-change) while both answers were wrong. It missed 787 teacher answers. All three students finished every response. The teacher used a different runtime. The table excludes loading and process overhead.

The effect was localized. On [16 other inventory families](reports/cognition.md#which-arithmetic-changes-can-the-model-follow-unaided), the fitted model followed a change to the last withdrawal seven times for a unit change and five times for a larger change. It followed zero changes to earlier withdrawals, pack count or pack size. It solved none of the 128 questions. The original solved two. **The teacher solved 127 of 128, including all eight versions in 15 of 16 families.** It followed every change to earlier withdrawals, pack count and pack size. Its only miss came after a larger change to the final withdrawal.

Both the parent and the fitted model completed four of 72 [catalog decisions](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens), keeping one of 27 teacher successes, and answered nine of 24 reading controls.

## Where does the arithmetic repair start to help?

**The fitted model needed the subtotal.** We restarted generation at [three points in the calculation](reports/cognition.md#which-supplied-step-helps-the-student-finish) on the same 400 questions. The expression condition gives every operation through the equals sign before the subtotal. For subtraction it even supplies the result of the initial multiplication. The subtotal condition adds that intermediate result and a period. The student still has to write the last operation and the answer. Each run allows 128 generated tokens. These counts are separate from the 768-token evaluation above.

| File | Question alone | Through expression | Through subtotal | Complete pairs with subtotal /200 |
|---|---:|---:|---:|---:|
| Original | 7 | 9 | 48 | 6 |
| Width alone | 3 | 5 | 79 | 14 |
| Fitted input | 6 | 6 | 147 | 45 |
| 2.69B reference | 27 | 39 | 388 | 191 |

**The improvement also made the student follow mistakes.** We [changed the subtotal by three](reports/cognition.md#which-correct-answers-follow-an-incorrect-subtotal) without changing the question, expression or correct answer. Of the 147 questions the fitted file initially solved with a correct subtotal, 92 answers moved by exactly the amount of the error. Two stayed correct. The other 53 failed in different ways. With width alone, 26 of 79 answers followed the error. For the original it was four of 48. The three groups of initially correct questions differ.

The 2.69B reference student also relied heavily on the supplied value. It followed the error on 375 of the 388 questions it originally solved with the correct subtotal. Once the expression was supplied, it produced the expected subtotal and period immediately on only 32 of 400 questions. A different way of writing the work can miss that prefix check.

The edit helps the smaller model use an intermediate value. We have little evidence it helps compute that value or check it against the question. The wider student itself performs poorly at those steps. Its performance sets a limit on what we should expect to recover simply by imitating its behavior.

## Can the stronger student acquire tool use without losing reasoning?

The intact dense model solved 61 of 112 reasoning pairs and won 20 of 24 games. After removing feed-forward channels, the smaller model solved 14 pairs and won no games. Both models completed zero autonomous tool decisions in the short catalog test. Training the smaller model improved retrieval but damaged reading.

| Model | Reasoning pairs /112 | Games /24 | Tool decisions /72 | Teacher tool successes kept /27 | Reading /24 | Intact reading successes lost /16 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 95 | 24 | 27 | 27 | 18 | 0 |
| Intact dense | 61 | 20 | 0 | 0 | 16 | 0 |
| Cut | 14 | 0 | 0 | 0 | 4 | 12 |
| Cut with mapped update | 23 | 0 | 24 | 18 | 5 | 11 |
| Cut with random-site update | 20 | 0 | 26 | 20 | 1 | 16 |

The random-site update answered one reading question correctly. The intact student missed that question. The count of 16 losses is therefore consistent with one success. These [paired comparisons](reports/cognition.md#how-many-previous-successes-survive-each-tool-edit) use the same archived evidence. The reading controls supply the records directly.

We [transferred the learned update to the intact quantized model](reports/cognition.md#can-the-intact-student-inherit-tool-use-from-the-cut) by putting its input weights back in their original channel positions. We checked every retained channel against the original file. The 1,858,489,248-byte base stays unchanged. Each adapter adds 4,796,096 bytes. The combined deployment occupies 1,863,285,344 bytes. In this experiment we are accepting a larger student to find out whether better reasoning and useful tool behavior can coexist.

**The update transferred some catalog behavior and consistently damaged reading.** The unedited model completed zero catalog decisions and answered 16 reading controls on both devices. We [ran the same MCP catalog again on CPU](reports/cognition.md#does-the-cpu-run-agree-with-the-gpu-run). The edited file completed seven of the same decisions across both devices, including five the teacher solved. It lost the same nine previously correct reading controls in both runs, while gaining one different success on GPU and three on CPU.

| Intact model | Correct starts /72 | Completed /72 | Teacher completions kept /27 | Reading /24 | Earlier reading successes lost /16 |
|---|---:|---:|---:|---:|---:|
| Full update on GPU | 25 | 9 | 6 | 8 | 9 |
| Full update on CPU | 26 | 8 | 5 | 10 | 9 |
| Half strength on GPU | 0 | 0 | 0 | 15 | 6 |
| Shuffled columns on GPU | 0 | 0 | 0 | 17 | 0 |
| Random training sites on GPU | 20 | 7 | 4 | 8 | 11 |

Shuffling the trained columns removed the gain. Halving their strength also removed it. Training at random comparison sites still produced seven complete decisions. The two-decision difference gives little evidence that our site selection was essential. These are development tasks repeated on identical records. The reasoning and game results for these transfers are pending.

## Can we make the adapter leave reading alone?

**Our protection failed on different records.** We [refit the same rank-eight input factors](reports/cognition.md#can-the-adapter-preserve-the-reading-decision) using prompts with one, two or no records missing. We tried to reproduce the cut student's lookup behavior and suppress the update when the intact model already had the evidence. All adapters used the same 1.86 GB deployment. Each remained active throughout.

| Intact model | Correct starts /72 | Completed /72 | Teacher completions kept /27 | Reading /24 | Intact reading successes lost /16 |
|---|---:|---:|---:|---:|---:|
| Original transfer | 25 | 9 | 6 | 8 | 9 |
| Align lookup and protect reading | 31 | 9 | 7 | 2 | 14 |
| Preserve existing lookup and protect reading | 30 | 9 | 7 | 3 | 14 |
| Align lookup alone | 43 | 18 | 11 | 3 | 13 |
| Exchange reading and lookup targets | 0 | 0 | 0 | 9 | 9 |

The aligned, protected fit reduced the squared response of the adapter's input factors to about 0.3% of the original on the saved reading activations. That measurement freezes the activations. In a live model earlier edits also change the inputs to later layers. Four exhibits held out of this refit did little to distinguish the candidates. All four updates chose the expected type of first action on all 32 prompts, even the exchanged control. We needed complete decisions on different examples to see the differences.

## Does the order of the records change the decision?

**Moving the relevant card closer to the observation restored many correct answers.** In a [matched replay](reports/cognition.md#does-an-unrelated-card-trigger-a-redundant-lookup), we kept the same 24 questions, records and measurements. First and Last refer to the relevant card's position among three cards. Alone removes the two irrelevant cards. Each count requires a correct verdict with the right card number and measurement, without an unnecessary lookup.

| File | Alone | First | Last | Correct in both orders | Web calls when first | Web calls when last |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 17 | 17 | 16 | 16 | 0 | 0 |
| Transferred | 19 | 8 | 17 | 8 | 11 | 0 |
| Align and protect | 17 | 3 | 9 | 2 | 17 | 0 |
| Preserve existing lookup | 17 | 4 | 15 | 2 | 16 | 0 |
| Align only | 19 | 3 | 19 | 3 | 7 | 0 |
| Exchange targets | 17 | 9 | 17 | 8 | 8 | 0 |

The transferred adapter gained nine correct answers and lost none when the relevant card moved last. The gain spanned eight of twelve exhibits. The unprotected alignment gained 16 answers across ten exhibits and lost none. All five early edits showed the same direction on the same questions. The intact student lost one answer.

**An unnecessary call can hide a correct verdict.** With the observation supplied but the relevant card missing, the unprotected alignment requested the correct card first on 24 of 24 questions without distractors and 21 of 24 with distractors. It then requested the already supplied measurement on 23 of those 24 and all 21 respectively. [Allowing redundant calls](reports/cognition.md#how-many-answers-were-right-despite-an-extra-call) reveals 13 and 14 correct grounded answers. None passed the stricter test requiring the correct answer and only necessary calls.

**Close totals hid a large gap on individual questions.** On the [72 catalog decisions](reports/cognition.md#what-did-the-refits-retain-from-the-teacher), the 2.69B model with the protected four-layer edit gave 37 grounded answers. The teacher gave 39. They shared 29 successes, so the student lost ten and gained eight. Requiring the right sequence with no extra lookups reduced the scores to 24 and 27, with 18 shared. When all evidence was provided, the student kept only five of the teacher's 18 reading successes. We count each capability separately.

## Do the best activation sites give the best edits?

**The control using random layers completed more tool sequences.** We [selected four layers](reports/cognition.md#can-a-card-order-intervention-guide-the-weight-edit) on the training catalog by swapping activations across two presentations of the same evidence. On changed exhibits, exchanging the selected layers reduced the order effect by 4.097 log odds. A seeded random set increased it by 2.456. The selected layers had the larger effect on the activation measure, yet refitting them left a larger order preference than refitting the random layers.

The same verified 120B actions trained the three variants of the intact 3.22B model. Grounded requires the correct decision and sources. Strict also requires the minimal sequence of calls. Reading supplies both records. The independent catalog changes the wording and names but reuses the observations. Its task mix differs from the development catalog.

| File | Grounded /72 | Strict /72 | Reading /24 | Independent grounded /120 | Independent strict /120 | Independent reading /24 |
|---|---:|---:|---:|---:|---:|---:|
| Transferred parent | 19 | 9 | 8 | 37 | 33 | 12 |
| Both orders at selected layers | 31 | 18 | 17 | 53 | 39 | 20 |
| Last only at selected layers | 22 | 13 | 17 | 39 | 36 | 20 |
| Both orders at random layers | 31 | 29 | 18 | 48 | 45 | 23 |

On the [independent catalog](reports/cognition.md#which-decisions-differ-between-order-refits-on-the-independent-catalog-at-24-tokens), the selected and random fits shared 32 strict completions. The selected fit added seven unique successes and the random fit added thirteen. No fit solved all twelve variations of a single exhibit. The one random draw does not establish that random selection is better in general.

**The improvement in tool use repeated across runtimes.** In the [CPU replay](reports/cognition.md#does-the-cpu-run-agree-with-the-gpu-run), the selected fit completed 20 of 72 decisions and the random fit completed 28. The random fit kept 26 of the 29 GPU successes. It answered exactly the same 18 reading questions correctly on CPU and GPU. These are reruns on the same questions. The [five-layout replay](reports/cognition.md#does-an-unrelated-card-trigger-a-redundant-lookup) also required the model to request a missing card. The random fit solved every layout for eight of 24 questions. The other two fits solved none across all five layouts.

**The smaller file lost many of the original successes.** We [cut the trained models](reports/cognition.md#what-survives-if-we-cut-the-model-after-training) from 1,863,285,344 to 1,576,225,376 bytes each, including the adapter. For the random layer fit, 29 strict completions became 28. Only 18 of those successes were shared. Reading fell from 18 to seven. The smaller file kept 17 of the teacher's 27 strict completions and seven of its 18 reading successes. The selected fit went from 18 to 24 strict completions and shared just one success across widths. [Comparing individual questions](reports/cognition.md#which-decisions-differ-between-order-refits-on-the-changed-catalog) exposes the extent of the change.

## What did the tool update cost in unaided reasoning?

**The intact student lost 37 previously solved pairs and 12 games.** The adapter trained on both card orders at the four selected layers stayed active during the [entire reasoning test](reports/cognition.md#can-a-lifted-adapter-keep-the-intact-models-reasoning-and-games). The intact base solved 61 of 112 pairs. The edited file kept 24 and added five. It kept 28 of the teacher's 95 pairs and eight of its 24 game wins. Unadapted, the same base won 20 games.

| File | Balance /16 | Order /16 | Grid /16 | Evidence /16 | Logic /16 | Riddles /16 | Rule /16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 16 | 16 | 16 | 16 | 14 | 14 | 3 |
| Intact | 16 | 14 | 15 | 12 | 0 | 1 | 3 |
| Intact, both orders | 5 | 7 | 8 | 8 | 0 | 0 | 1 |
| Intact, work difference | 11 | 9 | 15 | 10 | 0 | 1 | 3 |

**The response shortened even on preserved answers.** Average length fell from 646 to 117 tokens. Of 136 individual answers the base got right, the edit retained 69 and lost 67. The edited reply was shorter in all 69 retained cases and 66 of the 67 losses. On 40 losses [both models ended their own work](reports/cognition.md#did-the-tool-update-end-reasoning-too-soon) before the controller intervened. Longer replies alone are an unreliable target for a repair.

## Can the update stay quiet during calculations?

On [64 other calculations](reports/cognition.md#can-the-tool-update-leave-calculations-alone), none of the five files chose to close its work at the start or after one or two thirds of the supplied calculation. Once the calculation was complete the unadapted model still never closed immediately. The selected tool adapter closed 54 times. This test fixes the preceding tokens. It cannot establish why free generation is shorter.

We refitted the adapter to reproduce its response at 384 tool positions and suppress it at either 256 prompt endings or 256 positions throughout calculations. A replay control tried to preserve the response at both. All three fits reproduced the tool response on the fixed inputs with about 1.4% relative error. **All three lost every one of the 18 strict tool completions on the changed catalog.** The two protective fits closed zero completed calculations and replay closed 57. Replaying the adapter on a sample of its inputs misses something essential for execution.

**Keeping the rest of the original adapter preserved much more tool use.** We [subtracted the replay fit from the work protection fit](ACTIVATIONS.md#can-we-retain-the-tool-policy-by-changing-only-the-work-component) and added just the difference to the original adapter. The two fits use identical tool targets. Their difference isolates the effect of changing the calculation targets, up to rounding. The full change was 19.1% of the original input factors' norm. Each file with its base still occupied 1,863,285,344 bytes.

| Adapter change | Grounded /72 | Strict /72 | Teacher strict kept /27 | Reading /24 | Independent grounded /120 | Independent strict /120 | Independent reading /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before | 31 | 18 | 12 | 17 | 53 | 39 | 20 |
| Full | 34 | 17 | 13 | 17 | 46 | 35 | 22 |
| Half | 36 | 19 | 14 | 17 | 51 | 38 | 20 |
| Reversed | 23 | 19 | 9 | 17 | 53 | 42 | 23 |

Grounded requires a correct answer with the correct sources. Strict also requires exactly the necessary tool calls in order. Teacher overlap covers the first catalog only.

**The apparent advantage of the intended direction failed to repeat.** At half strength the edit retained all 31 grounded answers and added five on the [first catalog](reports/cognition.md#which-decisions-differ-between-order-refits-on-the-changed-catalog). Reversing the change lost 13 and added five. On the [independent catalog](reports/cognition.md#which-decisions-differ-between-order-refits-on-the-independent-catalog-at-24-tokens) both edits lost five of 53. The half change added three and the reverse added five. Both catalogs use the same underlying monthly observations, with different questions and evidence arrangements.

**The full change recovered some unaided reasoning while costing tool completions.** On the same 224 individual questions, the original tool adapter reduced the intact student's score from 136 to 75. The repair raised it to 112. It restored 46 of the 67 lost answers, added four that both earlier versions missed and dropped 13 that the tool adapter had solved. The teacher got 45 of the restored answers and all 13 newly dropped ones right. Replies lengthened in all 46 recoveries and all 13 losses. The effect of extra time alone remains unresolved.

On [paired questions and games](reports/cognition.md#did-the-repair-recover-the-same-reasoning-problems-the-tool-update-lost), the repair recovered 27 of the 37 lost pairs and seven of the twelve lost games. It also dropped eight pairs and two games the original tool adapter had won. The net change was **29 to 49 pairs and eight to 13 games**. The repaired file kept 47 of the teacher's 95 pairs and 13 of its 24 games. Its independent strict tool score fell from 39 to 35. This is a partial repair on an existing test set at unchanged size. It needs replication on fresh problems.

## Could we simply weaken the tool adapter?

**Weakening helped, with a smaller recovery on the original reasoning test.** We [matched the size of the change](reports/cognition.md#can-the-same-size-change-test-a-different-direction) to the effective down projection separately in each layer. The scalar control retained 76.87% of the original adapter norm. The calculation repair retained 97.01%. Both moved the weights by 23.74% of the original norm. We also rotated the change to preserve both its size and the length of the resulting weights.

| 3.22B deployment | Mean tokens | Correct /224 | Pairs /112 | Teacher pairs kept /95 | Lost pairs restored /37 | Games /24 | Strict /72 | Independent strict /120 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reversed | 34 | 47 | 13 | 13 | 3 | 0 | 19 | 42 |
| Original tool adapter | 117 | 75 | 29 | 28 | 0 | 8 | 18 | 39 |
| Half change | 232 | 108 | 43 | 42 | 19 | 8 | 19 | 38 |
| Full change | 372 | 112 | 49 | 47 | 27 | 13 | 17 | 35 |
| Weaken each layer | 182 | 99 | 38 | 38 | 15 | 11 | 13 | 35 |
| Rotate the change | 136 | 75 | 28 | 28 | 5 | 8 | 20 | 39 |

The full change and the scalar control restored 12 of the same 37 lost pairs. The full change restored 15 more and weakening restored three others. Across all 112 pairs, the two files shared 31 successes. Neither solved a complete logic pair. The teacher solved 14 of 16. Mean tokens cover the individual replies, excluding games.

**The direction mattered on this panel.** The rotated version restored five lost pairs, all five also recovered by the full change. The full change restored 22 more. Against the rotation, the full change lost three strict tool completions on the first catalog and four on the independent one. The rotated control is one seeded draw. Both it and the targeted change retain 97.01% of the original adapter norm with the same deployment size.

Going from reversed through zero and half to full strength, response length never decreased on 179 of 224 questions. Full strength gave a longer response than reversed on 222. Correctness varied even among longer answers. Ten individual answers correct under reversal were lost at full strength. These are repeated measurements of one set of questions. We have [fixed a separate test](ACTIVATIONS.md#does-the-recovery-repeat-on-new-numbers-and-games) to check the repair on new problems.

## Why did the two widths solve different tool questions?

**The narrower file scored higher on the first catalog while losing all 17 of the wider file's strict successes.** Narrowing reduced the base and adapter from 1,863,285,344 to 1,576,225,376 bytes. On the [first catalog](reports/cognition.md#which-evidence-conditions-worked-at-24-tokens) all 17 wider successes required replacing a misleading measurement. The smaller file solved 11 questions with a relevant measurement and ten with none. On the independent catalog the totals were close, 35 and 34. Only 14 strict completions were common to both files.

The [second action](reports/cognition.md#after-the-same-successful-first-lookup-does-narrowing-change-the-next-action) explains much of the difference. Restrict attention to questions where an observation was supplied and both files looked up the correct card first. On the first catalog the wider file then requested the right month and the smaller file answered immediately in 24 of 24 shared cases with a relevant observation and 23 of 23 with a misleading one. The same switch occurred for 16 of 16 and four of four on the independent catalog. The correct action depends on whether the observation is relevant. Neither width made that distinction on these shared histories.

**Removing the adapter columns alone did not produce the switch.** We [zeroed the columns that would disappear](reports/cognition.md#does-removing-just-the-adapter-columns-change-the-lookup) while leaving the wide base intact. On the first catalog, all three files retrieved the same correct card in 45 of 48 cases with a supplied observation. On the independent catalog they did so in 16 of 48. On all 61 shared histories the original and masked repair requested the right month. The physically narrow file answered immediately. Those histories include 26 misleading observations where answering without the lookup is a mistake. The mask removed 6.51% of the adapter's squared weight and saved zero deployment bytes.

## Does the student still notice the wrong measurement?

**Often, even when it takes the same action either way.** In one 3.22B file we [suppressed the base activations](reports/cognition.md#can-we-reproduce-the-lookup-switch-without-changing-file-width) at all positions for exactly the channels removed by narrowing. We held the adapter, file dimensions and runtime fixed. Every trial supplied the correct first lookup. Each of 24 questions per catalog appeared twice, once with the right month's measurement and once with a misleading measurement.

Restoring all the suppressed channels raised the preference for another lookup on **48 of 48 inputs in each catalog**, including every case where the observation was already correct. On the first catalog the mean increase was about 5.28 log odds under either evidence condition. In the suppressed model, misleading evidence still raised the lookup score on 20 of 24 questions on the first catalog and 22 of 24 on the second. It never raised it enough to make the model request a measurement.

| Layers restored | First gap | Independent gap | First both correct /24 | Independent both correct /24 |
|---|---:|---:|---:|---:|
| None | 0.86 | 1.36 | 0 | 0 |
| All | 0.86 | 0.60 | 0 | 0 |
| Largest lookup preference, 6, 14, 17, 25 | 0.48 | 0.75 | 0 | 0 |
| Largest evidence distinction, 0, 7, 12, 15 | 2.69 | 2.44 | 3 | 11 |
| Random, 1, 3, 7, 9 | 1.06 | 1.39 | 8 | 15 |

Gap is the mean increase in the log odds of starting a lookup over answering when the observation is misleading. Both correct requires the right initial token type in both situations. Restoring the four layers selected for evidence discrimination increased the gap relative to full restoration on 22 of 24 pairs in the first catalog and 24 of 24 in the second. The random group still solved more pairs in both catalogs. Layer selection used the training catalog alone.

We [grouped both comparison directions by exhibit](reports/cognition.md#how-consistent-is-the-change-in-the-score-gap-across-exhibits). The increase averaged 1.83 log odds on the first catalog and 1.84 on the second. It held for 11 of 12 and 12 of 12 exhibits respectively. The descriptive 95% bootstrap intervals were 1.08 to 2.48 and 1.43 to 2.26. The same underlying measurements recur across the two catalogs.

**A fixed adjustment to the decision threshold proved brittle.** With the four layers chosen for discrimination, a [threshold set from the training scores](reports/cognition.md#can-a-training-threshold-separate-the-two-evidence-conditions) separated 21 training pairs, 15 first-catalog pairs and five independent pairs. This was an exploratory binary classification check. It did not generate a complete request. We have evidence that narrowing changes a general tendency to request information and can leave a measurable response to relevance. Preserving both and using them together remains open.

## Can we repair a prediction without supplying the right digit?

**Yes, under controlled conditions.** Using 400 training examples, we [fitted four existing rank-eight adapters](reports/cognition.md#can-the-four-layers-use-an-answer-signal-learned-from-training-alone) to approximate how the 2.69B model responds to each final digit. We used the previous activation map to choose layers 21, 23, 24 and 25. Each test question ran independently. No wider model, target digit or second version of the problem was available to guide the student.

| 400 held-out questions | Digits right /400 | Both in pair /200 |
|---|---:|---:|
| 2.69B reference student | 396 | 196 |
| 1.71B before editing | 94 | 15 |
| 1.71B edited at the last position only | 188 | 56 |
| 1.71B edited throughout and reloaded | 176 | 50 |
| Same fit with digit targets shifted by five | 65 | 8 |
| Same fit with the signal reversed | 15 | 0 |

Both operations improved at both test depths. The edited model kept the same 2,133,696-byte adapter and 1,063,762,848-byte base. We matched the reloaded adapter's predictions to the in-memory fit. Applying the edit only at the last position is a diagnostic that assumes we know the position to edit.

**The gain did not transfer to a broader test.** On [64 different problem pairs](reports/cognition.md#can-the-exported-files-finish-the-same-calculations) the original and edited versions both solved one pair with all the work supplied but no answer digits. Unaided, the score went from two pairs to one. Complete [tool decisions](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens) fell from 4 to 1 out of 72. The 120B teacher completed 27. These small counts are uncertain and give us no reason to accept the edit for deployment.

**Generation also became more expensive.** On the [unaided reasoning test](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate), both 1.71B files solved one of 112 pairs and won zero of 24 games. They solved different pairs. Each lost 94 reasoning pairs and 24 games the 120B teacher solved. Average length across the 224 individual reasoning replies rose from 36.4 to 320.0 tokens. The edited model failed to finish 51 replies, up from zero. Batched model time including games rose from 56.3 to 286.5 seconds on this GB10.

On the [distraction and rewording test](reports/cognition.md#do-the-repairs-handle-new-tasks-and-ignore-distractions), the teacher gave 128 correct replies out of 128. The original student gave 14. The edited student gave 12 and left 43 unfinished. Neither student solved all four versions of any group. The edited student used 58,082 tokens against 5,123 before editing.

## How much of the digit gain survived a fresh test?

**In the standalone runtime the gain was largest with just one digit left to generate.** We [withheld different portions of the answer](reports/cognition.md#how-far-can-we-remove-the-answer-prefix-in-the-standalone-runtime) on the same 400 new questions. Both models still received the reference calculation. The panel has 228 two-digit answers and 172 three-digit answers.

| Score out of 400 unless marked | Original | Edited |
|---|---:|---:|
| Correct last digit given all the earlier digits | 107 | 180 |
| Correct last digit followed immediately by the end marker | 107 | 156 |
| Correct final two digits and end marker | 55 | 76 |
| Correct whole number and end marker | 52 | 69 |
| Correct whole addition answer /200 | 50 | 67 |
| Correct whole subtraction answer /200 | 2 | 2 |

**The edit helped finishes and hurt starts.** With the whole answer withheld, the number of correct first digits fell from 272 to 199. The model [reached the last digit with a correct prefix](reports/cognition.md#did-generation-reach-the-right-final-position) on 171 questions before editing and 140 after. Among 127 cases where both generated the correct preceding digits, the original model finished 42 correctly and the edited model finished 64. This subset was identified after inspecting results.

The edited model gained 39 complete answers and lost 22. Complete pairs rose from 9 to 15 out of 200. On the same whole-number test the 2.69B reference student scored 390 out of 400 and completed 193 pairs. Repeated prompts produced identical sequences on 217 of 228 two-digit questions for the original file and 213 for the edited file. Small differences between runs can reflect runtime variability.

## Can the model improve its own draft?

We tested a [two-pass system](reports/cognition.md#can-a-second-pass-review-the-last-digit-of-the-students-own-answer) after seeing the mistakes on earlier digits. The unedited model writes an answer. The reviewer can replace only its last digit. It sees the actual draft through the preceding digit. We compare the original adapter with the edited adapter on identical drafts. Neither receives any correct answer digits from the evaluator.

We developed the rule on the first set and kept it fixed for 400 fresh questions from the same templates. We generated drafts again, so the first set's counts can differ from the earlier single pass. The last column counts pairs in which both answers were correct, before and after edited review.

| Set | Input | Draft /400 | Original reviewer /400 | Edited reviewer /400 | Correct pairs /200 |
|---|---|---:|---:|---:|---:|
| First | Calculation provided | 56 | 54 | 83 | 10 → 21 |
| Repeat | Calculation provided | 66 | 66 | 101 | 16 → 24 |
| First | Question alone | 7 | 7 | 13 | 0 → 3 |
| Repeat | Question alone | 4 | 4 | 2 | 1 → 1 |

**With a calculation, the edited reviewer fixed 40 answers and spoiled 13 on the first set. It fixed 48 and spoiled 13 on the repeat.** All 62 net gains across the two sets came from [addition](reports/cognition.md#how-do-the-review-results-differ-by-operation). Subtraction lost one on the first set and gained one on the repeat. No subtraction pair was solved in either set.

**Unaided, it fixed seven answers and spoiled one on the first set. On the repeat it fixed none and spoiled two.** It changed 246 drafts in that repeat. The low number of correct answers leaves considerable uncertainty about the effect. We have no reproducible evidence that review helps the student work out the answer independently.

**The [120B teacher solved all 800 questions unaided](reports/cognition.md#which-unaided-teacher-answers-did-the-two-pass-system-preserve).** The 1.71B student solved 11 before review and 15 after. It lost 785 teacher answers and 396 of 400 complete pairs after review. Both models had up to 768 tokens for the initial answer. Review added up to two tokens. The questions use two arithmetic templates, so the result measures a specific failure on these calculations.

**The reviewer made the answers more sensitive to a one-unit change in the question, in both directions.** Each pair should give answers one unit apart, with the second higher. Across 400 pairs, the draft [changed by exactly the right amount](reports/cognition.md#do-unaided-answers-track-a-one-unit-change) 20 times and the reviewer did so 56 times. But the number of changes by one in the wrong direction rose from 33 to 49. The direction counts alone provide little evidence that the reviewer learned the rule. The teacher always changed its answer by the correct amount.

The second pass takes up to two more tokens per eligible answer and requires a second adapter. On the unaided repeat, batched model calls took 17.7 seconds for the drafts and 24.3 including review. Loading and switching adapters took additional time. The local files total 1,068,030,240 bytes. The second pass has only been tested on numerical questions.

## Where does the answer become readable?

**The largest change came between layers 20 and 21.** We [measured all 26 layers](reports/cognition.md#can-the-students-identify-a-digit-from-their-own-activations) using 400 training and 400 held-out questions. A classifier receives the activation of one question at a time. Every input digit occurs with every target digit equally often. We never give it the answer digit, another question or the wider student's activations at test time.

| What we supply | 2.69B layer 20 | 2.69B layer 21 | 1.71B layer 20 | 1.71B layer 21 |
|---|---:|---:|---:|---:|
| Question only | 42 | 35 | 40 | 43 |
| Question and calculation | 65 | 125 | 81 | 83 |
| Also the earlier answer digits | 78 | 400 | 92 | 218 |

These counts are out of 400. Guessing averages 40. With the earlier digits supplied, a classifier trained on shuffled labels got 36 at layer 21 on both models. In the smaller student we could read the last input digit correctly 399 times, even though the answer digit was much harder to recover. For the answer, the smaller model's probe got 77 of 200 subtraction digits and 141 of 200 addition digits.

**The classifier and the student do different jobs.** The classifier chooses among ten digits and receives separate supervision. The model chooses from its entire vocabulary. Given the same prefix, the wider model produced 396 correct digits and the smaller model produced 94. The difference between 218 and 94 does not tell us how many complete answers we can recover.

The probe measures the input to the feed-forward down projection. Many computations occur between those measurements in neighboring layers, including attention and the interaction between feed-forward branches. The jump identifies where to intervene. It does not establish which weights caused it. Both depths share the same model files and templates.

## Can the student still represent both numbers?

**When the worked calculation explicitly gave both numbers, we could often recover them together even when a direct answer probe struggled.** We [tested three linear probes](reports/cognition.md#can-we-read-both-inputs-to-the-last-operation) on the smaller model's saved activations. We trained on one calculation length and tested on the other in both directions. These are 400 calibration examples reused for diagnosis. The table shows layer 21. The same ordering held at layers 23, 24 and 25 with the work supplied.

| Input | Both component digits right /400 | Answer digit read directly /400 | External sum /400 | Permuted sum /400 |
|---|---:|---:|---:|---:|
| Question | 8 | 33 | 35 | 43 |
| With calculation | 243 | 74 | 248 | 40 |
| Also earlier answer digits | 368 | 179 | 368 | 39 |

The external sum adds the predicted units digits of the subtotal and signed operand modulo ten. Two errors can cancel, as they did five times with the calculation alone. Relabeling the subtotal digits at random removed the advantage. With only the question, none of the answer scores beat the chance expectation of 40. This experiment distinguishes retaining the supplied inputs from producing their result. It cannot tell us whether the model itself uses the features the probes found.

**The difference repeated when we [physically ended each prompt at the measurement point](reports/cognition.md#does-the-result-survive-physically-shorter-inputs).** We trained on the original 400 examples and tested on 400 new ones at two other lengths. The following results are all from layer 21.

| Information supplied | 1.71B both inputs | 1.71B direct answer | 2.69B both inputs | 2.69B direct answer |
|---|---:|---:|---:|---:|
| Question alone | 6 | 40 | 6 | 38 |
| With calculation | 294 | 76 | 327 | 128 |
| Also earlier digits | 393 | 213 | 400 | 398 |

With the full prefix, the smaller student's activations retained both supplied numbers almost as often as the wider student's. The direct answer readout differed by 185 correct digits. At the question alone, the same linear method was weak in both models. This suggests studying how the answer becomes accessible during computation, including the work the model generates itself.

## How do the state and weights interact at layer 21?

**Combining the wider model's input and weights had a much larger effect than changing either alone.** We ran a [controlled intervention in three neighboring layers](reports/cognition.md#is-the-layer-21-change-in-the-incoming-state-or-the-weights) on the 400 fresh questions. Each model received the same calculation and earlier answer digits. We replaced the feed-forward output at just the position predicting the last digit. Everything downstream ran in the smaller model.

| State entering layer 21 | Weights used at that position | Correct digits /400 | Both /200 |
|---|---|---:|---:|
| Smaller | Smaller | 101 | 15 |
| Smaller | Wider | 159 | 32 |
| Wider | Smaller | 160 | 30 |
| Wider | Wider | 354 | 164 |

The joint gain was 253 digits. The two individual gains sum to 117. The gap of 136 measures an interaction on this accuracy scale. Transferring both at layer 20 gave 111 correct, and at layer 22 gave 292. The interaction was −6 at layer 20 and +145 at layer 22. Layer 21 gave the highest joint accuracy, while layer 22 showed a slightly larger interaction. The wider model itself scored 398. These interventions require the wider model whenever it provides the state.

**The gate makes a substantial part of the answer information accessible to a linear classifier.** For the wider model, the classifier recovered 88 digits from the input, 318 from the activated gate and 397 from the product of the gate and the other branch at layer 21. For the smaller model the same figures were 87, 152 and 206. Each figure uses the same training split and the same ten-way test. Restricting the smaller model's own output to the ten digits left its score at 101. A larger vocabulary alone cannot explain the gap.

**How much can the small model recover by itself?** Restoring the wider block at every position with the small model supplying its own inputs reached 165 of 400 and added 37,781,504 parameters including the adapter. Our same-size four-layer edit reached 183 and solved both questions in 58 of 200 pairs. This is a second gain of 82 individual digits on a fresh panel. The all-position transplant was tested in memory. The four-layer adapter was exported and reloaded.

## Can the smaller model drive the wider block on its own?

**Restoring one wider block and adapting its input gave 327 correct last digits on the first 400 questions and 341 on a fresh 400.** We [fit the input correction](reports/cognition.md#can-a-fitted-change-to-the-incoming-state-replace-the-wider-input) on 400 separate training questions and folded it into the gate and up projection weights. The smaller model then supplied every activation itself. It still received the correct calculation and all earlier answer digits.

| Set | Layer 21 width | Original /400 | Matched correction /400 | Shuffled correction /400 | Correct pairs before and after matching /200 |
|---|---:|---:|---:|---:|---:|
| First | 2,048 | 108 | 128 | 68 | 22 → 24 |
| First | 6,144 | 171 | 327 | 71 | 38 → 140 |
| Repeat | 2,048 | 96 | 128 | 60 | 15 → 21 |
| Repeat | 6,144 | 160 | 341 | 58 | 34 → 152 |

The fitted correction helped by 20 digits in the narrow block and 156 in the wider one. On the [repeat](reports/cognition.md#does-the-fitted-input-correction-repeat-on-new-questions), the corresponding gains were 32 and 181. The extra benefit of matching at the larger width was **136 and 149 digits**. Both width and input alignment matter here. The effect held for addition and subtraction at both test lengths. We reused the training cases, model files and templates. This checks generalization to new numbers within the same task.

**Closer activations alone are a poor selection rule here.** Matching each training question to its own wider state cut the distance on unseen cases to 32.3% and 32.7% of its original value. Shuffling the targets within each task and depth also reduced that distance, to 63.2% and 62.8%, while hurting both models. Our [low-rank test](ACTIVATIONS.md#can-a-low-rank-update-drive-the-two-branches-at-layer-21) measures answers separately from the amount of the correction each rank captures.

The wider block adds 37,781,504 parameters including the adapter, about 2.2% of the smaller base. We verified rollback after both tests and [reloaded the four exported files](reports/cognition.md#does-the-layer-21-repair-survive-export) into the same PyTorch evaluator.

**The width effect held in all eight [operation and length groups](reports/cognition.md#does-the-width-advantage-repeat-for-both-operations-and-lengths).** The wider block gained 25 to 46 more correct digits per 100 from the correction than the narrow block did. The extra benefit ranged from 20 to 36 complete pairs out of 50. These groups share one fitted correction and two question templates.

**The fitted block retained most of the gain after quantization.** Its score changed from 341 to 339 of 400 on reload. Complete pairs changed from 152 to 153 of 200. The wider block without a correction scored 160, encoding that block again scored 159, and shuffling the training matches scored 62. All four use the same size. The [standalone test without the reference work](reports/cognition.md#can-the-exported-block-improve-unaided-answers) found no net gain over the 1.71B original.

| Standalone student | Base parameters | Adapter parameters | Base bytes | Adapter bytes | Total bytes |
|---|---:|---:|---:|---:|---:|
| Original | 1,711,438,848 | 1,064,960 | 1,063,762,848 | 2,133,696 | 1,065,896,544 |
| Wider block or requantized block | 1,749,187,584 | 1,097,728 | 1,083,325,472 | 2,199,232 | 1,085,524,704 |

The controls add 19,628,160 bytes each over the original configuration. Each uses a local version of llama.cpp that reads a different feed-forward width for each layer. File sizes exclude the runtime itself. We have not tested this build on Apple hardware.

## Can the same answer signal work across operations?

**A classifier trained to recognize the last digit in one operation transferred much better in the wider model.** We used [the original 400 calibration examples](reports/cognition.md#can-a-channel-ranking-transfer-between-arithmetic-tasks), split into four groups of 100 by length and task. A classifier trained on one group predicts the final digit on a different group, given a correct calculation and prefix. Each example serves as a test case once per comparison. Guessing averages 40 correct.

| Layer 21 output | Change length | Change length and task | Also shift the task average |
|---|---:|---:|---:|
| Wider | 398 | 351 | 365 |
| Smaller | 206 | 52 | 72 |

The [shift](reports/cognition.md#does-shifting-the-task-average-recover-cross-task-predictions) uses task averages at the training length. At the smaller output it improved subtraction from 19 to 42 correct out of 200 but reduced addition from 33 to 30. Across layers 21, 23, 24 and 25 the wider model scored 351 to 393 on the cross-task test before shifting. The smaller model scored 47 to 52. We reconstructed the smaller output on CPU from saved activations. Both models used the same ten-class scoring rule.

**The most active channels retained much of the readable signal within a task.** When only length changed, using the 256 most active of the 2,048 channels entering the smaller down projection at layer 21 gave 190 correct, compared with 208 for all channels. Ranking by how well each channel separated answer digits gave 126, and random selection gave 82. When both length and operation changed, the same four scores were 51, 52, 49 and 45. Across lengths the two activity rankings shared 231 channels for subtraction and 239 for addition. The two answer rankings shared just 37 for subtraction and 130 for addition. Chance overlap averages 32.

These comparisons reuse training data. They measure what a fitted classifier can read. To check the effect on the model's own decisions, we have [queued a physical reduction](ACTIVATIONS.md#can-we-reduce-the-fitted-block-back-to-2048-channels) of the repaired wider block from 6,144 channels to 2,048. The test uses 400 new questions.

## What does the signal carry?

**A signal taken from an addition problem can make the smaller model finish a subtraction problem, provided the final digits match.** The reverse also worked. We held four layers fixed and [tested two sets of 64 pairs](reports/cognition.md#can-the-same-answer-signal-move-between-unrelated-problems). In each pair, changing the last number in the problem changed the last digit of the answer. Neither answer digit matched either changed input digit.

We ran the 2.69B model on a donor pair and added the difference between its internal responses, split equally with opposite signs, to the 1.71B model. We matched the size of each intervention. We supplied all the work and all but the last answer digit. A pair counted only if both predicted digits were right.

| Source of the signal | First set /64 | Second set /64 |
|---|---:|---:|
| No intervention | 7 | 7 |
| The same two problems | 61 | 61 |
| Different problems, same operation and answer digits | 60 | 63 |
| Same operation and changed input digits only | 0 | 0 |
| Other operation, same answer digits | 63 | 63 |
| Other operation, neither matches | 0 | 0 |

In each set the addition signal worked for 31 of 32 subtraction pairs. The subtraction signal worked for 32 of 32 addition pairs. Reversing the matching signal scored zero. Matching the answer gave a stronger effect than matching the input in all eight groups of each set. Groups reuse questions across interventions.

**This tells us something specific about layers 21, 23, 24 and 25.** Taken together, their outputs carry a preference for the next digit that works across these two operations. We selected a matching signal using the correct answer, so this test cannot show how the model derives the digit or whether it could select that signal unaided. Both sets used the same checkpoints and adjacent digits from one to eight. The independent classifiers above test how much of that distinction the student can make from its own state.

## Can we move the answer signal between widths?

**We can change the next digit or letter reliably when we supply the wider model's activations.** We [selected four layers](reports/cognition.md#do-activations-from-a-wider-student-help-compute-a-different-answer) on 16 pairs, then froze the selection and tested 32 new pairs. We supplied the correct calculation and any shared answer prefix. Each changed answer token differed from both changed input tokens. Each pair required two correct next tokens.

| Intervention on the 1.71B student | Correct pairs /32 |
|---|---:|
| Unchanged | 0 |
| 2.69B signal at layers 21, 23, 24 and 25 | 25 |
| Same signal reversed | 0 |
| Signal at four random layers | 4 |
| Signal at four low-response layers | 0 |
| 2.69B student itself | 30 |

At the selected layers the average preference within each pair for the correct token over the alternative increased on all 32 pairs. Reversing the signal decreased it on all 32. The intervention needs the wider model to run both questions. It could supply a preference for a particular digit or letter after the computation is already done. This experiment cannot establish that the small model learned to compute the answer.

**The [weight edit](reports/cognition.md#does-the-signal-survive-a-fixed-size-weight-edit) recovered a small part of that effect.** Refitting four rank-eight adapters on separate training examples left the file size unchanged. The selected layers scored 4 of 32 pairs. Reversed, random and low-response fits each scored zero. The four successes covered one arithmetic, one ordering and two coordinate pairs. The data come from one set of weights.

On [64 other pairs of complete questions](reports/cognition.md#can-the-exported-files-finish-the-same-calculations), both the unchanged and edited files solved one pair with the calculation supplied. Unaided, the score went from two pairs to one. The [broader tests](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) also show no clear gain in independent reasoning.

| Standalone test | 120B teacher | 1.71B before | 1.71B after |
|---|---:|---:|---:|
| Unaided reasoning pairs /112 | 95 | 1 | 1 |
| Interactive games /24 | 24 | 0 | 0 |
| [Complete tool tasks /72](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens) | 27 | 4 | 5 |
| Both versions of tool task /36 | 9 | 0 | 0 |
| [New wording and distractions /128](reports/cognition.md#do-the-repairs-handle-new-tasks-and-ignore-distractions) | 128 | 14 | 12 |
| All four versions /32 | 32 | 0 | 1 |

One extra tool task and one complete four-question group are too few to infer a benefit. The edited model lost 94 of the teacher's 95 reasoning successes. With the same 768-token limit, the changed wording and distraction test took 103.7 seconds of batched model calls after the edit versus 20.6 before it. The model generated 18,815 tokens after the edit and 5,123 before it. These are single runs.

## What did the perfect token score actually measure?

**The first differing token was always a copyable input.** An [audit of the tokenized pairs](reports/cognition.md#could-copying-the-changed-input-pass-the-token-check) found the same change in the question and the reference work on all 64 pairs, across four operations. Both models scored 64 of 64. We originally put too much weight on that result. A model can pass by retrieving a changed operand, rank or corrected value without computing its consequence.

On 60 of the 64 pairs the two changed answer tokens shared neither of the two changed question tokens. The final answer is a better place to test what survived. Even that can sometimes be copied from elsewhere in the problem. We keep complete trajectories, new problem types, games and live tool use as separate tests.

## Can the student use a calculation it cannot produce?

**The 2.69B worked model could often finish a calculation that it could not reproduce. This ability largely disappeared at 1.71B.** We [checked the same questions at several points](reports/cognition.md#where-does-the-calculation-first-go-wrong) and repeated the test with 32 new pairs. Each score requires both questions of a pair to pass. Each model has one training run per condition.

| Worked model | Set | Copyable token given the prefix | Entire calculation | Entire path through answer | Answer given the calculation | Switched with exchanged work |
|---|---|---:|---:|---:|---:|---:|
| 2.69B | Original | 32 | 12 | 12 | 30 | 28 |
| 2.69B | New | 32 | 13 | 11 | 29 | 25 |
| 1.71B | Original | 32 | 4 | 0 | 0 | 0 |
| 1.71B | New | 32 | 4 | 0 | 1 | 1 |

The key token is the first place where the two reference calculations differ. We check each prediction given the exact preceding tokens. Another valid calculation can diverge from the reference. Matching the entire path requires the work, closing marker, answer and end token. To test the answer alone we supply the full calculation and closing marker. The calculation stops before giving the answer.

**On the new arithmetic problems**, the wider model reproduced zero of eight calculation pairs and finished all eight pairs correctly when given the work. The smaller model scored zero on both measures. On corrected scores the wider model matched the full path on all eight pairs. The smaller model matched the calculations on four but the full path on none.

**The wider student often trusted an incorrect calculation.** We [kept each question fixed and exchanged the work](reports/cognition.md#does-exchanging-the-calculation-change-the-answer) between its two versions. Of the 29 new pairs that the wider student answered correctly with the right calculation, 25 switched both answers to the ones implied by the other calculation. This shows that the work influences the answer. A model that trusts it blindly can also pass this test.

### Do the exported files show the same gap?

**Yes.** We ran the [standalone files on all 64 pairs](reports/cognition.md#can-the-exported-files-finish-the-same-calculations). Both models finished all 128 replies with a single nonempty field when given the right calculation. Accepting differences in capitalization and surrounding whitespace produced the same total scores as the exact token trace.

| Worked model | Unaided /64 | Given correct calculation /64 | Gained with help | Lost with help | Followed exchanged work after a correct answer |
|---|---:|---:|---:|---:|---:|
| 2.69B | 27 | 59 | 33 | 1 | 51 of 59 |
| 1.71B | 2 | 1 | 1 | 2 | 1 of 1 |

**A wrong numerical answer can still respond correctly to a change.** In all 16 arithmetic pairs the final withdrawal rose by one. On 15 pairs the wider model's unaided answers [decreased by exactly one](reports/cognition.md#does-the-final-number-change-by-the-right-amount), although it got both answers correct on zero pairs. Supplying the calculation raised that to 16 correct pairs. The smaller model got the change right on two pairs unaided and one with the calculation. It solved no complete arithmetic pair either way.

**The response is strongest at the last step.** In [16 new inventory problems with eight versions each](reports/cognition.md#which-arithmetic-changes-can-the-model-follow-unaided), the wider model tracked a one-unit increase in the final withdrawal 13 times. It tracked a larger change of two, three, five or seven units 10 times at the end and four times earlier in the list. Seven families passed only the late version of that comparison, one passed only the early version and three passed both.

It never adjusted correctly for a change in pack count or pack size. The wider student got 8 of 128 individual answers correct and the narrower one got two. Neither solved all eight versions of any problem. These tests use the same wording as training. A correct adjustment can coexist with a wrong starting value.

## Which parts of the evidence decision repeat across widths?

**We can repeatedly change how the student distinguishes a useful record from a distractor.** We held the question fixed and exchanged internal activations between a prompt with the right exhibit card and one without it. The score is the preference for the right tool over the other tool, balanced across cases where each should win. A positive drop means the exchange weakened the distinction.

We [froze four layers selected on the 2.69B parent](reports/cognition.md#do-the-same-layers-still-matter-at-171b) and compared them with four immediate neighbors. Each group of questions crosses two exhibit names with two possible cards. On the changed catalog the fixed swap weakened the distinction in all six groups for both worked models. The neighboring swap had opposite effects at the two widths.

| Worked model | Original margin | Drop at 17, 20, 23, 24 | Drop at 16, 19, 22, 25 | Drop at 17, 19, 20, 24 |
|---|---:|---:|---:|---:|
| 2.69B | +0.838 | +0.461 | −0.273 | +0.560 |
| 1.71B | +2.724 | +1.349 | +1.510 | +2.557 |

**One layer change stood out.** Scanning each file separately on the original questions picked layers 17, 19, 20 and 24 for the wider worked model and all four 1.71B files. Compared with the original selection, only 19 replaced 23. [Including 19 in the swap](reports/cognition.md#what-happens-when-the-swap-includes-layer-19-instead-of-23) disrupted the distinction more in every group on the changed catalog and both orders of a fresh catalog in all four narrow files. The wider worked model showed a smaller, inconsistent difference. All four narrow files share a base, and reversing the cards reuses the same six groups. This comparison emerged after seeing the rankings. We designed a [new test of each layer alone and in combination](ACTIVATIONS.md#does-the-layer-19-effect-require-the-other-three-layers).

**Layer 19 had a measurable effect on its own.** In the [confirmation test](reports/cognition.md#does-the-effect-of-layer-19-depend-on-swapping-three-other-layers) we held the question fixed and exchanged only the final input to a down projection between prompts with a matching or mismatched card. We used 36 new names in 12 subject pairs, each with its own distractor. We averaged the two orders within each pair. Positive drops mean the swap weakened the model's preference for the right tool.

| Model trained on worked steps | Other layers exchanged | Drop at 19 | Drop at 23 | Difference | Pairs with larger drop at 19 |
|---|---|---:|---:|---:|---:|
| 1.71B | None | +0.994 | −0.121 | +1.115 | 12 / 12 |
| 1.71B | 17, 20, 24 | +0.625 | −0.213 | +0.838 | 12 / 12 |
| 2.69B | None | +0.255 | +0.169 | +0.085 | 9 / 12 |
| 2.69B | 17, 20, 24 | +0.193 | +0.139 | +0.054 | 12 / 12 |

The predicted difference with the three other layers exchanged was positive for both phrasings on the 1.71B student. Its 95% bootstrap interval across pairs was +0.663 to +1.016 log odds. Leaving the other layers alone increased the difference by 0.277. All four narrow files agreed on the sign of the difference for every pair in both conditions. They share the same base. The wider files varied, and the unadapted 2.69B cut reversed the comparison in 11 of 12 pairs with the other layers exchanged. A fixed ranking of the layers would miss that variation.

**The stronger signal coexisted with poor execution.** On the separate 72-question catalog replay without an exhibit card, the 1.71B worked model began with eight correct catalog requests, eight premature web requests and [56 invalid replies](reports/cognition.md#where-does-the-first-command-fail-at-24-tokens). Invalid includes unknown names and months. The 2.69B worked model made 42 correct initial requests and had no invalid replies. Choosing a tool on a supplied-card probe tests only part of the job.

## What survived direct training at 1.71B?

**The smaller student learned when to stop. Most of the reasoning is still missing.** Both widths saw the same 512 exercises and 320 verified teacher decisions. We [trained the smaller file directly](ACTIVATIONS.md#can-learning-on-the-smaller-deployment-recover-more-than-projecting-into-it) and compared it with a projected copy of the wider adapter and a fit that learned only the answers. The projected adapter reduced the error in the wider adapter's output by 97.2% on sampled inputs.

| File | Normal closures /224 | Correct replies /224 | Reasoning pairs /112 | Teacher pairs kept /95 | Complete lookups /72 | Reading /24 |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B worked steps | 218 | 58 | 22 | 22 | 17 | 12 |
| 2.69B answers only | 224 | 36 | 3 | 1 | 16 | 4 |
| 1.71B before training | 0 | 5 | 0 | 0 | 3 | 9 |
| 1.71B projected from 2.69B | 0 | 11 | 1 | 1 | 0 | 2 |
| 1.71B worked steps | 186 | 21 | 1 | 1 | 4 | 9 |
| 1.71B answers only | 224 | 23 | 0 | 0 | 6 | 9 |

The [reasoning test](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) allows 768 tokens. Normal closure means the model ended its work field itself. It can still get credit after a forced closure. Both questions must be right to earn a pair. Only one corrected score comparison survived in the smaller worked model. It lost 94 teacher successes. Neither directly trained 1.71B file passed any of the [32 fresh groups with distractions](reports/cognition.md#do-the-repairs-handle-new-tasks-and-ignore-distractions). The separate [lookup test](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens) permits 24 tokens per turn. The teacher completed 27 of 72 and the smaller worked model kept one of those 27.

The [single-token checks](reports/cognition.md#can-an-adapter-move-to-a-narrower-model) use familiar wording. The unaided test uses different questions. The [calculation comparison](INQUIRY.md#can-the-student-use-a-calculation-it-cannot-produce) above holds the questions fixed.

**The loss also appears when we change the wording and add irrelevant information.** Each fresh group has four questions. One change should alter the answer and another should leave it alone. The [120B teacher solved all 128 questions](reports/cognition.md#which-teacher-successes-survived-the-distraction-test). Each model had up to 768 tokens per question without tools. The student has a separate policy for ending its work before the deadline.

| Model | Replies /128 | Groups /32 | Inventory /8 | Order /8 | Coordinates /8 | Corrections /8 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 128 | 32 | 8 | 8 | 8 | 8 |
| Intact 3.22B | 95 | 22 | 0 | 8 | 7 | 7 |
| 2.69B cut | 38 | 5 | 0 | 0 | 0 | 5 |
| 2.69B worked | 32 | 4 | 0 | 0 | 0 | 4 |
| 1.71B worked | 14 | 0 | 0 | 0 | 0 | 0 |

Inventory arithmetic is a useful test of learning something from the teacher. Even the intact student missed at least one question in every inventory group. Ordering tests a different problem. The intact student solved every group, so the first cut removed performance we already had.

| Worked model and adapter | Parameters | Total bytes | GPU buffers MiB | Batched seconds |
|---|---:|---:|---:|---:|
| 2.69B | 2,694,822,912 | 1,576,225,376 | 3,411.53 | 46.8 |
| 1.71B | 1,712,503,808 | 1,065,896,544 | 2,916.78 | 56.3 |

The smaller deployment saved 32.4% of file bytes and 14.5% of reported GPU buffers. It took longer in this run. Seconds sum batched calls for the reasoning and game suite, including different output lengths. Buffers exclude other process memory. We changed channel selection, scales and precision along with width.

## Can we repair a missing lookup without losing earlier decisions?

**The student could distinguish the right card from an unrelated one even when it chose the wrong tool.** With no cards shown, it correctly started a catalog request for all 12 exhibits in each [comparison panel](reports/cognition.md#can-the-student-distinguish-a-matching-card-from-a-distractor). With two unrelated cards, that fell to between zero and three of 12. Yet the relative preference for a catalog request was higher for a mismatched card than for a matching one on average in every panel.

We exchanged activations between questions about the same exhibit that differed in which card was shown. The four [selected down projections](reports/cognition.md#which-activations-carry-the-evidence-distinction) were at layers 17, 20, 23 and 24. Swapping these four together weakened the distinction in all six paired groups on a different catalog and all six groups under both orders of twelve new exhibit names. The latter two checks reuse the same pairs. The quiet control changed the mean distinction by less than 0.06 log odds on each panel.

**A small change at these sites improved retrieval.** We kept the layer 0 parent and retrained 196,608 existing adapter parameters on 192 examples. We added unrelated cards to checked first actions from the teacher. To [protect earlier decisions](reports/cognition.md#can-we-change-the-first-decision-without-disturbing-earlier-decisions), we removed the components of each weight change along 256 sampled inputs from earlier calculation, logic, rule and tool lessons. A matched control learned from the same batches without that constraint. Each adapter still occupies 3,837,632 bytes.

| Measure | Layer 0 parent | Protected | Unprotected |
|---|---:|---:|---:|
| Complete tool decisions on the earlier catalog /72 | 18 | 24 | 20 |
| Teacher successes kept there /27 | 9 | 18 | 15 |
| Reading with both records supplied /24 | 11 | 5 | 2 |
| First calls on the independent catalog /120 | 54 | 83 | 79 |
| Complete tool decisions there /120 | 35 | 51 | 42 |
| Both comparison directions there /60 | 9 | 15 | 12 |
| Reading there /24 | 15 | 13 | 7 |
| Reasoning pairs /112 | 24 | 23 | 21 |
| Original reasoning successes kept /24 | 24 | 22 | 18 |

The [independent replay](reports/cognition.md#can-the-model-choose-between-zero-one-and-two-calls-at-24-tokens) uses new names, assignments and wording with archived monthly measurements. Each tool turn has 24 tokens. The protected fit retained 28 of the parent's 35 complete retrievals, lost seven and added 23. It improved from six to 15 of 24 when both the right card and the right observation were missing and a wrong observation was supplied. It dropped from 13 to eight when the correct card accompanied a wrong observation. Across all conditions neither fit passed a whole exhibit.

**The activation map alone did not predict the best edit.** The random and quiet controls both achieved perfect first-token scores with two cards on every panel. They also completed 26 and 25 of 72 earlier tool tasks, versus 24 for the mapped fit, but passed only one and three reading controls.

**The ranking reversed on the independent catalog.** The random and quiet controls made 97 and 98 correct first calls, ahead of the mapped fit's 83. But they completed only six and two of 60 opposite-direction pairs, versus 15 for the mapped fit. We [grouped each exhibit with its partner](reports/cognition.md#which-exhibit-pairs-improved-at-24-tokens) because each supplies the other's misleading observation. The mapped fit completed more opposite-direction pairs than the quiet fit in all six groups and more than the random fit in five. For individual retrievals it beat the parent in five groups and tied one. The two wordings of each comparison and the related exhibits cannot be treated as independent trials.

**The earlier calculations remain fragile.** The protected fit changed its adapter outputs by 0.011% on the fixed inputs, versus 346% for the unconstrained fit, averaging relative RMS changes over the four layers. In free generation it still lost two reasoning successes. It solved 23 reasoning pairs, compared with 21 for the unconstrained fit, 20 for the random fit and 16 for the quiet fit. All four refits and the parent completed only four of 32 [separate distraction groups](reports/cognition.md#do-the-repairs-handle-new-tasks-and-ignore-distractions). The procedure has one training seed. The short student comparison does not establish equivalence to a deliberating teacher. This edit saves no bytes.

## Can we separate noticing an error from deciding to search?

**We found a partial separation in one 2.69B student.** We supplied the first catalog lookup and asked what the model would do next. When the observation belongs to the wrong month it should search again. When the month matches it should answer. In [432 matched prompts](reports/cognition.md#does-a-change-of-wording-move-the-preference-for-another-lookup), we measured both the general preference for search and how much a mismatch increased that preference.

The unadapted cut responded to a mismatch in the wrong direction on average in all six combinations of catalog and wording. Training on worked steps reversed that sign in all six. The worked student still tended to search too often. Merely changing the question sentence raised its average preference for search in each of the three catalogs.

We [replaced the learned update at just one layer](reports/cognition.md#do-individual-layer-effects-repeat-on-the-other-catalogs) with the update from answers-only training. Layer 0 lowered the general preference for search in all six paired groups in each catalog. The average shift ranged from −0.64 to −0.81 log odds across catalogs. Sensitivity to a mismatch dropped by 0.006 to 0.070. Replacing layer 2 weakened sensitivity by 0.205 to 0.640, with a drop in 16 of the 18 groups. Both interventions affected both measures. The layer 22 control shifted the general preference by at most 0.09 on average in any catalog.

| Down-projection update | Search when missing /144 | Answer when supplied /144 | Search when wrong /144 | All three /144 |
|---|---:|---:|---:|---:|
| Worked steps | 144 | 56 | 131 | 43 |
| Replace layer 0 | 144 | 88 | 119 | 63 |
| Replace layer 2 | 144 | 105 | 86 | 52 |
| Replace layer 22 | 144 | 52 | 132 | 40 |

The layer 0 edit raised complete triples from 20 to 23, four to 15 and 19 to 25 out of 48 in the three catalogs. The cost was 12 fewer correct requests when the observation was wrong. These are first-token decisions. Each catalog has six pairs of exhibits tested in two directions and two wordings. Catalog A includes selection examples. B and C use the same archived measurements under different names and assignments. The 144 trials share inputs and cannot be counted as 144 independent replications. We [exported all three edits](ACTIVATIONS.md#do-the-three-single-layer-interventions-transfer-to-standalone-inference) for separate tool and reasoning tests.

### What happened when the student had to do its own lookups?

**The layer 0 swap shifted the balance of errors in the predicted direction. It failed the conservation test.** On the [24-token autonomous replay](reports/cognition.md#which-evidence-conditions-worked-at-24-tokens) it raised complete decisions with the right observation from four to seven of 24 but reduced successes with the wrong observation from 13 to 11. Overall the edit gained four successes and lost three, reaching 18 of 72. It kept nine of the 120B teacher's 27 successes, down from ten. The layer 2 and layer 22 swaps scored 16 and 17. These small differences cannot establish a reliable overall gain.

The [action traces](reports/cognition.md#does-the-second-action-change-with-the-evidence-at-24-tokens) show a shared failure that the forced histories concealed. When no measurement was supplied the worked parent and all three swaps requested a web observation before looking up the assigned month on all 24 questions. None of them completed that condition. Correcting how the model acts after a lookup leaves the first lookup unresolved.

**The layer 0 edit gained four reasoning pairs and lost two.** On the [longer reasoning test](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) it solved 24 of 112, versus 22 for the worked parent. The net gain came from score corrections, which rose from five to seven of 16. Both solved 11 ordering pairs and six coordinate pairs. Both scored zero on arithmetic, logic, riddles, grid rules and games. In the [separate distraction test](reports/cognition.md#do-the-repairs-handle-new-tasks-and-ignore-distractions) both completed four of 32 groups, all score corrections. Each adapter occupies 3,837,632 bytes. The layer 0 swap saved no space.

## Which findings have repeated?

**The biggest activation effect can get smaller as performance improves.** We trained the 3.22B student with either one correction phrase or eight and repeated the comparison with another seed. On [rephrased problems](reports/activations.md#does-training-move-the-signal), using varied wording raised complete pairs from 13 to 30 of 48 and from 10 to 24 of 48. The leading feed-forward block's effect on the answer margin fell from 3.33 to 2.53 logits and from 2.48 to 1.51. This repeated across two seeds on the same evaluation families. It gives us a reason to test behavior separately from the size of a local effect.

**A changed digit and its relevance to a decision appear at different places.** We changed one digit while holding the rest of the prompt fixed, then compared cases where that change should and should not reverse the answer. On [24 new families](reports/activations.md#replication-on-new-cases), swapping just the digit's activation at layer 0 reproduced almost all the effect of swapping the whole feed-forward output. The comparison-specific shifts were +2.72 and +2.79 logits respectively. Positions before the digit gave zero. The direction held with different wording.

An [exploratory follow-up](reports/activations.md#does-the-signal-depend-on-context-at-this-site) kept the receiving comparison fixed and imported the same digit change from a different context. This barely changed the effect at layer 0. At layer 7 attention the effect fell from +2.61 to +0.35 logits. The estimated difference was +2.26 with a family bootstrap interval of +1.49 to +3.10. This suggests that layer 7 already carries information about context. It does not identify where the comparison is first computed.

**We can concentrate one signal without changing the observed choices.** In one attention head we [rotated the value and output weights together](reports/activations.md#can-a-rotation-concentrate-the-signal). On new families the chosen coordinate captured 80.53% of the squared comparison signal, versus 8.73% for the strongest original coordinate and 0.14% for a random one. All 144 first-token choices survived the rotation. Removing the aligned coordinate changed seven choices and reduced complete initial-token pairs from ten to nine of 24. The rotation saved no bytes. This result concerns one head and one task.

**Organization affects what survives compression.** At the same cut size, [sorting 19 layers](INQUIRY.md#what-survived-sorting-and-a-low-rank-repair) raised supported measurement decisions from 68 to 102 of 128 and room decisions from 72 to 90 of 128. It won all 16 measurement groups and 12 of 16 room groups. Every compressed layout failed all 32 missing-evidence questions in each task. Sorting changes both the quantization groups and the choice of channels removed. A [separate game advantage](INQUIRY.md#does-sorting-help-when-the-model-has-time-to-reason) disappeared on 72 new games.

**Activation-guided edits can restore a particular behavior at fixed size.** [Four layers selected on parcel questions](INQUIRY.md#can-we-recover-a-decision-at-the-same-parameter-count) recovered 14 of 24 missing worker assignments in a diagnostic restoration, versus zero for a random placement. Removing those channels from the intact student cost six assignments. Moving capacity to those layers in the exported file gave 20 of 24 versus one for the random move. Neither move recovered any missing trains in 48 attempts. The selected move also lost 11 of 14 earlier reasoning successes. This is a local causal result with a clear transfer failure.

## Did combining the two adapters conserve their successes?

**The two [tool policies](reports/cognition.md#which-evidence-conditions-worked-at-24-tokens) solved almost disjoint sets of tasks.** With 24 tokens per turn, the worked fit solved 17 of 72 and answers only solved 16. They agreed on just two successes. When given an observation for the wrong month, the worked model solved 13 of 24 versus one. When given the right month, the scores reversed to four versus 11. The required catalog lookup remained the same.

We [exchanged six layers of the rank-eight updates](reports/cognition.md#can-we-combine-two-learned-tool-policies-at-fixed-rank) while keeping the exact adapter size. With the first lookup supplied, the selected combination took the right next step in all three evidence conditions for eight of 12 discovery subjects and zero of 12 on the second panel. When it had to use the tools itself, it kept 16 of the parents' 31 distinct wins and added one. A random six-layer choice scored 17, the six least responsive layers scored 18 and the rank-eight mean scored 16. There is no clear advantage to the selected combination.

On [paired reasoning](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate), the combination gained seven and lost six compared with worked steps. Ordering fell from 11 to six of 16 while corrections rose from five to nine. On [fresh problems](reports/cognition.md#do-the-repairs-handle-new-tasks-and-ignore-distractions) it completed five groups of four questions out of 32, up from four. All five were score corrections. The stock, arrival and displacement problems each yielded zero complete groups.

## Did short calculations help the compressed model?

**The first corrected adapter solved 22 of 112 pairs, up from 14. It kept only five of the cut's earlier successes.** All 17 new wins were problems the 120B teacher solved. The adapter missed 73 other teacher wins and lost all three arithmetic pairs and both grid rules the cut had solved. The intact student solved 61 pairs, and the teacher solved 95. The adapted student still won zero of 24 games.

The [rank-eight fit](reports/cognition.md#can-short-calculations-help-after-the-first-cut) combines synthetic, independently checked calculations with verified rule, tool and logic decisions from the 120B teacher. It adds 1,916,928 parameters and 3,837,632 bytes to the 2.69B cut. GPU buffers rose from 3,407.87 to 3,411.53 MiB. The student now closes its own work on 218 of 224 questions, up from 28. Mean generation fell from 692.6 to 39.6 tokens per question. Batched calls for questions and games took 46.8 seconds versus 348.6. The shorter replies and game histories affect the timing.

The [strict comparison](reports/cognition.md#which-teacher-successes-did-each-edit-recover) shows 11 ordering pairs, six coordinates and five corrections. The same model completed [17 of 72 short tool decisions](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens) on the changed catalog, up from zero. Only four of 36 opposite comparisons were both right. Of the teacher's 27 wins, the adapter preserved ten. Both the unadapted cut and intact student completed zero under this short policy.

**A training error affected the first attempt.** We accidentally taught the model to print a response label that the evaluator counts as part of its answer. The prefixed version scored zero pairs. [Stripping the label for diagnosis](reports/cognition.md#how-often-did-the-output-prefix-spoil-exact-answers) yielded 23 pairs. The corrected fit above learned from scratch with the proper closing sequence and uses unchanged strict scoring. The answers-only control and independent problems test whether the effect comes from the calculations and whether it transfers.

**Worked calculations beat the answers-only control on these paired exercises.** Both models saw the same training questions and teacher decisions with different supervision and different token counts. Each received 64 updates. Both answered without supplied work at test time. The answers-only model solved three grid rule pairs and no other pairs. The model trained on calculations lost all three of those wins.

| Measure | Worked steps | Answers only | Both models succeeded |
|---|---:|---:|---:|
| Reasoning pairs /112 | 22 | 3 | 0 |
| Fresh individual answers /128 | 32 | 27 | 15 |
| Fresh pairs requiring a change /64 | 11 | 3 | 2 |
| Fresh pairs requiring stability /64 | 11 | 11 | 6 |
| Fresh complete groups /32 | 4 | 0 | 0 |
| Short tool decisions /72 | 17 | 16 | 2 |
| Both comparison directions /36 | 4 | 2 | 0 |

On [128 fresh questions](reports/cognition.md#do-the-repairs-handle-new-tasks-and-ignore-distractions) the worked fit got all four combinations of a relevant change and a distraction right in four groups. All four were corrected scores. No stock, arrival order or displacement group survived in full. The two short tool scores also hide a large change in which decisions worked. Each question in the new set contributes to one change pair and one stability pair. We still need the other controls and the teacher on this set.

## Can we project a learned update into a 1.71B model?

**We transferred the internal correction, with little evidence yet that the smaller model uses its premise-specific part.** The [projection study](reports/cognition.md#can-an-adapter-move-to-a-narrower-model) replaces the first matrix of each rank-eight adapter with one fitted to the narrower model's activations. No larger model is needed after export. Each update adds 1,064,960 parameters and 2,133,696 bytes to the 1,063,762,848-byte recipient. The recipient also has earlier channel and scale edits.

We measured the correction on 128 held-out positions. Error reduction uses a prediction of zero as the baseline and averages equally over layers. The second error measure asks how well the update reproduces the change between two related questions.

| Training signal | Output error reduction | Change error reduction | Next calculation pairs /32 | Immediate answer pairs /32 |
|---|---:|---:|---:|---:|
| Unadapted | – | – | 17 | 0 |
| Ordinary | 97.5% | 48.4% | 22 | 0 |
| Paired | 97.2% | 52.2% | 22 | 0 |
| Reversed change | 96.2% | −70.4% | 22 | 0 |

The paired fit raised the calculation margin by 0.09 logits over the reversed control. The descriptive 95% interval was +0.06 to +0.11. The immediate-answer interval included zero. Supplying the actual donor correction just at the decision position gave 19 of 32 calculation pairs, the same as exchanging the corrections within each pair. All these tests supply a shared prefix and stop at one token. The standalone reasoning, game and tool tests measure full decisions.

**The short tool guard failed.** The unadapted 1.71B file completed three of 72 tool decisions and nine of 24 reading controls. Both the ordinary and paired projections fell to zero tool decisions and two reading successes. The reversed version completed one of each. GPU buffers rose from 2,914.75 to 2,916.78 MiB. The four deployments took 3.99 to 4.16 seconds for batched model calls, with different numbers of tool calls. No variant completed both comparison directions. The internal reconstruction metric has not predicted useful tool behavior.

**With 768 tokens, the paired projection solved one of 112 reasoning pairs and won no games.** The unadapted 1.71B model solved zero and won none. The only successful pair involved a correction. Neither model closed its own reasoning on any of 224 individual questions. The paired version ended early on 186 and hit the limit on 38, so the controller prompted it to answer on every question. This is a major failure of free generation despite the 97.2% reduction in the adapter's output error.

## What did the first cut cost with time to think?

**The 2.69B cut lost 49 of the intact student's 61 reasoning pairs and all 20 of its game wins.** It added two pairs. This comparison uses the [768-token runs](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) in the 19-layer ordering. The 120B teacher ends its own reasoning. Both students use the same controller, which reserves a final answer when the model has used 741 tokens without closing its reasoning.

| Model | Pairs /112 | Teacher pairs lost | Games /24 | Individual replies correct /224 | Mean tokens per reply |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 95 | 0 | 24 | 196 | 389.6 |
| Intact 3.22B student | 61 | 36 | 20 | 136 | 646.0 |
| 2.69B cut | 14 | 81 | 0 | 51 | 692.6 |

The intact student solved all 16 arithmetic pairs and 14 ordering pairs. After the cut these fell to three and zero. The intact student already scored zero on logic and one on riddles, while the teacher solved 14 of 16 in each. Some of the gap clearly predates this cut.

**Running out of thinking time and failing to deliver a final reply are different failures.** The cut reached the [thinking limit](reports/cognition.md#did-the-student-finish-thinking-before-the-deadline) on 192 of 224 questions and left only four final replies unfinished. Of 89 individual answers the intact student got right and the cut missed, 45 changed from a natural close to the thinking limit. Another 34 reached the limit in both models. These counts cannot tell us whether more time would have fixed the answers. In 15 games the cut made both legal moves but missed the final answer. In nine it made only one legal move.

The GGUF shrank from 1,858,489,248 to 1,572,387,744 bytes. Reported GPU buffers fell from 3,689.79 to 3,407.87 MiB. Batched generation time for questions and games fell from 365.8 to 348.6 seconds. Shorter games and different answer lengths also affect that comparison.

## Can we recover a decision at the same parameter count?

**On worker assignments, yes. The gain disappeared on a new departure board.** We used [parcel questions to rank all 26 layers](reports/cognition.md#can-restoring-four-layers-help-recognize-missing-evidence) in the 2.69B cut. Restoring the removed channels at layers 5, 10, 17 and 20 together brought the first token for UNKNOWN from zero to 14 of 24 on missing assignments. Each placement got all 48 supported decisions right. Restoring four random layers recovered none. Removing just the four selected sets from the intact parent cost six of its 24 missing cases. Every variant could copy all three answer labels on request.

We then [exported the weights](reports/cognition.md#can-we-protect-a-decision-by-moving-capacity-between-layers). Each **Move** file restores four layers and takes exactly 36 blocks from the same other layers. Each **Add** file restores four layers without further removals. High and low describe how much each restoration helped distinguish a missing parcel from a change to another parcel. The random group shares layer 17 with the high group. The table uses complete generated replies under the 24-token policy.

| Deployment | Missing parcels /24 | Missing assignments /24 | Missing trains /48 | Measurements /128 | Rooms /128 | Missing rooms /32 |
|---|---:|---:|---:|---:|---:|---:|
| Intact student | 24 | 24 | 13 | 110 | 111 | 32 |
| Original cut | 15 | 0 | 0 | 102 | 90 | 0 |
| Extra cut only | 7 | 0 | 0 | 100 | 83 | 0 |
| Move high | 24 | 20 | 0 | 78 | 80 | 0 |
| Move low | 0 | 0 | 0 | 110 | 102 | 0 |
| Move random | 17 | 1 | 0 | 79 | 94 | 13 |
| Add high | 24 | 14 | 0 | 93 | 83 | 0 |
| Add low | 1 | 0 | 0 | 108 | 105 | 0 |
| Add random | 19 | 0 | 0 | 79 | 94 | 21 |

All files solved all 192 answerable questions across the [three registers](reports/cognition.md#do-the-exported-files-recognize-missing-evidence). The departure board used three entries, changed the wording and asked about destinations. Even the intact student missed 35 of the 48 absent trains. The new test cannot distinguish the effects of those changes. The intact model also scored one more room answer here than when run on the room panel alone. Small changes warrant replication.

**The cost of the assignment gain was substantial.** Moving the high group lost 35 of the cut's successful measurement decisions and 21 of its successful room decisions, counting individual losses even when new wins offset them. No placement completed a tool decision on the changed catalog under the short policy. The intact model also scored zero. The 120B teacher solved [27 of 72 at 24 tokens](reports/cognition.md#different-names-assignments-and-question-wording-at-24-tokens) and [71 at 768 tokens](reports/cognition.md#different-names-assignments-and-question-wording-at-768-tokens).

The three Move files each store 2,692,905,984 parameters, including 3,538,944 padding values. They occupy 1,572,387,872 bytes, 128 bytes above the stock cut for the width list. Each used 3,416.94 MiB in GPU buffers versus 3,407.87 MiB for the stock cut. Batched generation calls across five panels took 18.28 to 19.31 seconds versus 18.87 seconds for the cut, excluding model startup and tool execution. The Add files store 2,777,840,640 parameters in 1,616,403,488 bytes. These exports require a separate per-layer loader with our local llama.cpp version. The scalar and uniform-array controls had identical tensor bytes and reproduced all five panels exactly. These checks were on the GB10.

## Did the assignment gain carry over to reasoning?

**Moving capacity to the four high layers kept just three of the cut's 14 successful pairs.** The [768-token comparison](reports/cognition.md#which-teacher-successes-did-each-edit-recover) shows why a score of 15 versus 14 is misleading. All 11 lost pairs were ones the teacher solved. Of 12 newly solved pairs, ten were earlier wins for both teacher and intact student. The other two were teacher wins that even the intact student missed. The edit lost every arithmetic and grid rule pair the cut had solved.

Both files won zero of 24 games and answered 51 of 224 individual questions correctly. Only 25 of those successes were the same questions. The edit raised the number of questions that reached the thinking limit from 192 to 204. We selected these layers for detecting missing evidence. This result cautions against using that one behavior to decide which layers to preserve for general reasoning.

The low-ranked restoration solved 19 pairs and the random placement solved 14, versus 15 for the high-ranked placement. The low-ranked move solved no missing assignments, yet got 11 of 16 coordinate pairs right. It still lost ten of the original cut's 14 reasoning pairs and won zero of 24 games. The ordering for one skill gave us little guidance on which layers would preserve others.

## Could a smaller adapter recover those assignments?

**None of the rank-eight adapters recovered a missing assignment.** We [kept just four layers of the down-projection adapter](reports/cognition.md#can-four-layers-of-lora-recover-the-same-decisions) using the same high, low and random placements as the physical edits. Each added 294,912 parameters and 590,560 bytes to the original cut. Restoring the high layers in full cost 44,015,616 extra tensor bytes and recovered 14 of 24 missing assignments. Moving capacity to those layers recovered 20 at the original parameter count.

The four-layer adapters and the full 3,837,632-byte adapter kept 192 of 192 supported answers, missed all 48 missing trains and completed zero of 72 tool decisions. The high placement got 16 of 24 missing parcels right versus 15 without an adapter. It fell from 103 to 100 of 128 measurements and from 90 to 84 of 128 room comparisons. We compare against the control in the same panel order because one measurement changed between baseline runs. This tests factors fitted to predict the intact student's internal outputs. A separate experiment below trains on teacher decisions.

## What survived sorting and a low-rank repair?

**On the new room test the 120B teacher solved 158 of 160 questions. The strongest 2.69B cut kept 99 of those successes.** It lost 29 answers with enough information and all 30 cases where the teacher recognized a missing record. The aligned adapter on the 19-layer ordering kept 96 teacher successes, up from 90 without it. The intact 3.22B model with the same ordering kept 140 and added two. Both the 2.08B and 1.71B models kept just 64. This uses the same 24-token limit for all models, with no outside evidence.

On measurements the short-budget teacher solved 85 of 128 answerable cases and recognized 29 of 32 missing readings. Forty responses to answerable questions failed the one-word format. The 19-layer cut kept only 67 of the teacher's 114 successes and added 35. Its higher score on answerable questions alone cannot establish that it reasons better than the teacher.

**With the 768-token deliberation policy the teacher solved all 160 measurement questions.** It got all 64 pairs right on each of the direction, value and distractor checks. Every group included appropriate abstention in both directions. The [matched comparison](reports/cognition.md#can-comparison-training-transfer-to-a-new-decision) keeps the short and deliberating policies separate because the prompting also changes.

**Sorting before cutting preserved more comparisons on two tests. The same cut wiped out recognition of missing evidence in all three layouts.** We tested the same 3.22B student in three channel orders before and after reducing it to 2.69B. The [measurement test](reports/cognition.md#which-measurement-decisions-survived-each-edit) led us to examine this earlier cut. We then froze a [new test with room capacities](reports/cognition.md#does-the-sorting-result-hold-with-a-new-register) in which even the questions with missing evidence show two records.

Each test has 16 groups with eight answerable questions and two with missing evidence. The short policy allows 24 tokens. Kept counts the earlier successes that survived the cut. Both requires answering correctly when the comparison reverses on identical evidence. Missing counts correct abstentions before and after the cut.

| Test | Layers sorted | Uncut /128 | Cut /128 | Kept | Both after cut /64 | Missing /32 |
|---|---:|---:|---:|---:|---:|---:|
| Measurements | 0 | 110 | 68 | 68 | 4 | 30 → 0 |
| Measurements | 19 | 110 | 102 | 87 | 39 | 32 → 0 |
| Measurements | 26 | 110 | 96 | 85 | 36 | 31 → 0 |
| Rooms | 0 | 108 | 72 | 66 | 8 | 30 → 0 |
| Rooms | 19 | 110 | 90 | 81 | 28 | 32 → 0 |
| Rooms | 26 | 109 | 99 | 89 | 37 | 31 → 0 |

With 19 layers sorted, the cut file beat the original-order cut on the answerable questions in all 16 measurement groups. On rooms it won 12, tied two and lost two. All 26 layers sorted won 12 room groups, tied three and lost one. The better layout depends on the questions. The ordering also changes which channels share a quantization block and which are removed. The uncut scores alone cannot tell us how much each mechanism contributed.

**A rank-eight adapter predicted part of the removed signal. Its effect on decisions was small.** We used the 19-layer ordering and [learned from the intact student's activations](reports/cognition.md#can-a-low-rank-prediction-replace-discarded-outputs) without supplying answer targets. On 72 separate calibration prompts the average reduction in squared error within layers was 54.9%. The adapter added 3,837,632 bytes to the 1,572,387,744-byte cut file.

| Test | Correction | Answerable /128 | Missing /32 | Restored from uncut | Further losses | New to both |
|---|---|---:|---:|---:|---:|---:|
| Measurements | Aligned | 102 | 0 | 9 | 9 | 0 |
| Measurements | Shuffled | 102 | 0 | 4 | 4 | 0 |
| Rooms | Aligned | 95 | 1 | 13 | 8 | 1 |
| Rooms | Shuffled | 86 | 1 | 10 | 14 | 1 |

The aligned adapter got six more answers right overall on rooms than the same cut without the adapter. Both adapters recognized only one missing room. Neither completed all ten answers in any group on either test. Even the best result here falls short of preserving the uncut student's judgment. These two small tests cannot establish equivalence with the 120B teacher.

## Can LoRA repair the 1.71B model?

**A small adapter recovered useful tool decisions. The activation map did not beat random placement.** We trained [rank-eight updates to the down projections](reports/cognition.md#can-a-down-projection-adapter-repair-the-smaller-model) after physically cutting the model. We used verified 120B teacher actions with fresh training names. One adapter acted on the 256 channels in each layer selected for source decisions. The other acted on 256 randomly chosen channels. Both trained 692,224 values with the same initial factors and 44 updates.

The following results use the independent runtime with 24 tokens per reply. Tools requires the correct verdict and citations with exactly the required calls. Both requires success under opposite comparisons for the same subject and evidence. Reading supplies all evidence. The changed catalog also changes the wording and threshold, using the same archived measurements. The problems repeat across models and the two directions share evidence.

| Deployment | Tools /72 | Both /36 | Reading /24 | Changed tools /72 | Changed both /36 | Changed reading /24 | Rule maps /16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.08B before reduction | 40 | 15 | 13 | 17 | 0 | 10 | 9 |
| 1.71B protected | 11 | 0 | 7 | 3 | 0 | 9 | 4 |
| Re-encoded without edits | 12 | 0 | 7 | 3 | 0 | 8 | 4 |
| Source LoRA | 26 | 4 | 5 | 11 | 1 | 9 | 5 |
| Random LoRA | 28 | 5 | 5 | 12 | 1 | 10 | 6 |
| Source merged | 22 | 0 | 6 | 8 | 0 | 9 | 4 |
| Random merged | 22 | 0 | 6 | 7 | 0 | 8 | 4 |

Both separate adapters retained all eleven tool successes of the 1.71B file. Each still lost 21 of the 2.08B model's 40 successes. Neither solved a short unaided pair or game. At 24 tokens the 120B teacher got eight tool decisions and no complete pair on the original panel. With deliberation at 768 tokens it completed 70 decisions and 34 pairs. The short run cannot establish conservation of the teacher's reasoning.

**At the longer budget, the two starting students failed on the first action.** For the 2.08B parent, 93 of 96 opening replies failed the action parser and three reached the 768-token limit. For the protected 1.71B file before adding LoRA, 86 failed the parser and ten reached the limit. Both scored zero on the 72 autonomous decisions and the 24 reading controls. The long policy expects a final action after a reasoning delimiter. These records cannot distinguish a missing delimiter from an invalid final action. The separate and merged adapter results above are for the short policy only.

**Keeping the adapter separate cost 2,133,696 bytes and 2.03 MiB in GPU buffers.** Each merge kept the original file size of 1,063,762,848 bytes and 2,914.75 MiB in GPU buffers. Both merged files lost every complete comparison pair. The separate adapters took 23.9 and 24.2 seconds in batched generation across the two tool panels, position probes, unaided questions, rules and games. The merged files took 22.9 and 22.8 seconds. These single runs produced different replies.

**Position is a candidate shortcut.** On the [first-action probe](reports/cognition.md#does-the-position-of-the-evidence-change-the-first-action), the earlier new-name scale fit answered immediately on zero, four and seventeen of 24 reading prompts as the relevant card moved from first to middle to last. Its lessons had always put the correct supplied card last. A [controlled follow-up](ACTIVATIONS.md#does-changing-only-the-order-of-the-lessons-help) varies that position in both LoRA fits. Further evidence of generalization needs independent tasks.

### What happened when the card moved during training?

**Both placements improved reading and still lost tool decisions.** We [varied only the supplied card's position](ACTIVATIONS.md#does-changing-only-the-order-of-the-lessons-help) in 88 reading demonstrations. Both adapters went from five to ten successes on 24 original reading controls. Each solved eight of the 24 matched first-action pairs at every position. With the original lessons, both had solved four when the changed card was first.

| Placement | Tools /72 | Both /36 | Reading /24 | Changed tools /72 | Changed reading /24 | Whole maps /16 |
|---|---:|---:|---:|---:|---:|---:|
| Source | 26 → 25 | 4 → 3 | 5 → 10 | 11 → 10 | 9 → 11 | 5 → 6 |
| Random | 28 → 26 | 5 → 4 | 5 → 10 | 12 → 8 | 10 → 11 | 6 → 6 |

The source placement lost one earlier tool success. Random lost three and gained one. Both still solved just one paired comparison on the changed catalog and zero short unaided pairs or games. The original merged adapters had each retrieved both sets of required evidence in 23 of 36 pairs. In 21 they then gave two affirmative verdicts. The other two pairs lacked two valid verdicts. This motivated a [separate intervention on the verdict](ACTIVATIONS.md#where-does-the-verdict-follow-the-comparison).

### Is there still a response to the comparison inside the model?

**Yes, even where the model never gets all four decisions right.** We [crossed two numeric thresholds with opposite questions](reports/cognition.md#where-does-the-verdict-follow-the-comparison) and subtracted the effect of changing an irrelevant question. That gives a measure of how the evidence and the requested comparison jointly influence the first token. Always answering YES cannot raise it.

In the protected 1.71B file we located 256 channels per layer using the 2024 records. We exchanged their final activations between the opposing questions. The resulting reduction in the interaction averaged 1.496 log-odds units on those records and 0.357 on the 2023 records with new names and wording. Swapping 256 random channels reduced it by 0.030 on the second set. The mapped effect was larger on all twelve records. The paired difference was 0.327, with a descriptive 95% interval of 0.212 to 0.482 across records. Only one random placement was tested.

The unmodified 1.71B file got 25 of 48 first tokens on the second set and no complete four-question group. The activation result identifies a signal we can affect. We still need the edited model to use it consistently in autonomous decisions.

### Can we train the signal we found?

**The two fits that emphasized the verdict each solved seven complete pairs on the original catalog. Neither solved more than one on the changed catalog.** We [trained four more rank-eight adapters](reports/cognition.md#does-training-the-chosen-columns-change-the-comparison) on the protected 1.71B model. We changed the thresholds in the 120B demonstrations and recalculated the verdicts from their measurements. We compared the 256 channels per layer selected for the verdict with the same number selected at random. In two fits, half of the final-answer loss went to choosing YES or NO.

| Fit and placement | Tools /72 | Both /36 | Reading /24 | Changed tools /72 | Changed both /36 | Changed reading /24 | Whole maps /16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thresholds, random | 26 | 4 | 10 | 8 | 1 | 11 | 8 |
| Thresholds, mapped | 17 | 1 | 7 | 5 | 0 | 11 | 7 |
| Verdict emphasis, random | 27 | 7 | 7 | 8 | 1 | 10 | 7 |
| Verdict emphasis, mapped | 24 | 7 | 5 | 3 | 0 | 3 | 2 |

The random and mapped fits with verdict emphasis lost 23 and 28 of the 2.08B parent's 40 tool successes, respectively. All four fits scored zero on 112 short unaided pairs and 24 games. This is one random placement and one training seed.

With the right history supplied, the two fits with verdict emphasis got the first token right on all four questions for 12 and 11 of the 12 subjects used to select channels. **All four fits failed to complete even one group on the second set of twelve subjects.** The new set changed the observations, names and wording together. These probes and the [autonomous trials](reports/cognition.md#autonomous-decisions-after-the-edit-at-24-tokens) give us no reason to favor training the channels with the largest measured causal effect.

### How much depended on two words?

**Changing “less than” to “below” broke every complete group across all eight files.** We [varied the sentence, year and comparison phrase separately](reports/cognition.md#which-change-breaks-a-comparison). With the correct evidence history supplied, each group needs two thresholds crossed with opposite comparisons. The “at least” prompts stay identical across the two columns. The other prompts differ only in the strict comparison. Answers need both the right verdict and the right citations.

The table uses the 2023 observations and the second sentence form.

| File | Less than /48 | Complete /12 | Below /48 | Complete /12 |
|---|---:|---:|---:|---:|
| 2.08B | 44 | 10 | 31 | 0 |
| 1.71B unedited | 25 | 0 | 24 | 0 |
| Thresholds, random | 40 | 5 | 30 | 0 |
| Thresholds, mapped | 26 | 0 | 24 | 0 |
| Verdict emphasis, random | 46 | 10 | 30 | 0 |
| Verdict emphasis, mapped | 36 | 2 | 29 | 0 |

With “below”, no file completed a group on either year under either sentence form. This includes the 2.08B model before the final cut. Under “less than”, the 1.71B random adapter with verdict emphasis matched the larger model's ten complete groups in this comparison. Familiar phrasing can conceal losses in generalization. The supplied history removes any need to choose or call a tool.

### Why did the longer tool policy fail?

On the [96 opening requests](reports/cognition.md#does-the-student-reach-the-final-action), the 2.08B and 1.71B models ended without a closing marker 93 and 86 times, respectively. The remaining three and ten replies timed out. The recorded action and length matched the earlier runs on all 96 requests in both models. Removing the general reasoning note alone produced no valid actions. Supplying the three-token marker and answer prefix with the note restored 90 parseable replies for the larger student and twelve for the smaller one. Without the note the same prefix yielded 88 and 49. The latter two runs requested the right record 65 and 32 times out of 72. These tests never executed a tool call and supplied no answer content.

## Does sorting by decision give us a useful target?

**Yes for locating an effect. Deletion still hurts.** In the 2.08B file we [sorted 3,584 channels per layer](reports/cognition.md#can-we-separate-channels-by-the-decision-they-affect) using our own code. One block of 256 channels was selected for deciding which source to request. A second, disjoint block was selected for following a changed rule. The remaining channels were ordered by the stronger of their two normalized effects. The inverse restored all three matrices in every layer. Sorting alone changed none of 120 leading tokens.

We froze the order and exchanged one block of activations at a time between paired prompts. The source block affected the source decision more than the rule block in all six card groups. This held after subtracting the effect of two irrelevant cards. The rule block affected the rule decision more than the source block on all eight new maps. We grouped the three starts on each map and controlled for the same change when it occurred after the requested step. The small card panel has been used for other development checks.

| Block removed in every layer | Lookup pairs kept /24 | Original rule tokens kept /59 | New correct tokens | Whole rule sets kept /7 |
|---|---:|---:|---:|---:|
| Source | 0 | 43 | 0 | 2 |
| Rule | 0 | 0 | 0 | 0 |
| Lowest estimated effect | 22 | 45 | 4 | 2 |
| Seeded random | 0 | 11 | 4 | 0 |
| Highest answer sensitivity | 0 | 0 | 0 | 0 |

Removal affects all token positions, while the exchanges measured just the last prompt token. **Small effects there can hide a contribution elsewhere.** Temporary activation masks and physically narrower matrices agreed exactly. These are first-token tests before export. The two source and rule blocks have distinct effects but neither can be deleted safely. A [rank-eight adapter experiment](ACTIVATIONS.md#can-a-small-down-projection-adapter-teach-a-checked-deduction) uses the rule block to learn a different deduction task and compares a random placement and a copying control.

## Do the mapped blocks survive a larger cut?

**Protecting both blocks helped on two tests and still lost most tool decisions.** We [reduced the feed-forward width](reports/cognition.md#can-we-fold-the-two-protected-blocks-into-a-smaller-file) from 3,584 to 2,048. Reserving both blocks changed which 4,299 channels survived across the 26 layers. A seeded control changed the same number in each layer. Every 1.71B file uses 1,063,762,848 bytes, down 15.2% from 1,254,497,184 bytes. GPU buffers fell from 3,096.7 to 2,914.8 MiB.

Each model ran independently with 24 tokens per reply. The projection repair estimates how much the removed channels would have contributed to the output. The final row restricts that correction to 64 dimensions in each layer, then merges it into the smaller file. All scores below use the reloaded runtime.

| Model | Rule answers /288 | Maps /16 | Tool decisions /72 | Parent tool wins lost /40 | Reading /24 | Unaided pairs /112 | Games /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.08B before | 262 | 9 | 40 | 0 | 13 | 1 | 0 |
| 1.71B protected | 242 | 4 | 11 | 30 | 7 | 0 | 0 |
| 1.71B sensitivity | 245 | 2 | 6 | 35 | 9 | 0 | 0 |
| 1.71B matched random | 239 | 3 | 7 | 35 | 10 | 1 | 0 |
| 1.71B protected, rank 64 | 142 | 0 | 0 | 40 | 0 | 1 | 0 |

The protected file kept ten earlier tool wins and added one. It also had the lowest reading score of the three unrestricted repairs. None of these comparisons establishes that protecting a block preserves broad reasoning. With 768 tokens per answer, the 120B teacher solved 95 of the 112 unaided pairs and all 24 games. See [the longer-budget comparison](#does-sorting-help-when-the-model-has-time-to-reason).

**Two diagnostics overstated capability.** All three unrestricted repairs passed all 24 first-token lookup pairs. The rank-64 projection retained 98.8% of the full correction's squared response at the last prompt position, averaged across layers on 72 separate calibration examples. It still failed 23 of those 24 first-token pairs. That failure was already present before the lower-precision encoding. These measurements cannot substitute for complete decisions.

### Can the same teacher lessons restore autonomous tool decisions?

**No variant recovered the parent’s 40 tool decisions.** We [repeated the scale fit](ACTIVATIONS.md#can-a-post-compression-scale-fit-rescue-complete-decisions) for every unrestricted repair. Training examples, update count, supervision and the 52 normalization vectors were matched across placements. No extra weights are needed at inference.

| 1.71B selection | Tool decisions before → after /72 | Earlier wins lost | New wins | Reading before → after /24 | Whole maps before → after /16 |
|---|---:|---:|---:|---:|---:|
| Protected | 11 → 5 | 7 | 1 | 7 → 16 | 4 → 5 |
| Sensitivity | 6 → 9 | 3 | 6 | 9 → 10 | 2 → 1 |
| Matched random | 7 → 16 | 3 | 12 | 10 → 8 | 3 → 3 |

The protected refit gave the strongest reading and rule results here. It had the fewest correct autonomous decisions. The random refit kept only eleven of the parent’s 40 successes, adding five others. All three missed every short unaided pair and game. The ordering of these results changed after the refit. One seeded control cannot establish a general advantage for random selection.

**The teacher's reply policy changes the target.** On [the same 72 trials](reports/cognition.md#does-the-model-seek-the-right-month-on-its-own), the 120B teacher got eight complete decisions with 24 tokens and 70 with 768 tokens and deliberation enabled. In the longer run it retrieved the right card first on every trial. All 72 answers were grounded and correct, but two included an unnecessary lookup. Reading rose from 19 to 24 out of 24. The short policy suppresses the teacher's performance even when it finishes within the deadline. We compare models at the same policy and keep the longer result as the capability target.

### Where did the tool decisions go?

**The protected file often chose the right tool and supplied the wrong argument.** In a [replay of the first request](reports/cognition.md#which-action-fails-after-the-larger-cut), the 2.08B model named the right record 65 times out of 72. The 1.71B model did so 32 times. It named a different record 21 times, omitted the name 13 times, added extra text four times and went straight to a web request twice.

Giving both models the correct card changed the comparison. The smaller one requested the right observation 39 times out of 48, compared with 36 for its parent. With all required evidence supplied, the smaller model gave only 34 complete correct answers out of 72, compared with 54 for its parent. Fixing the first request alone would still leave a large gap. Repeating the opening prompt changed the recorded action or length in one of 96 cases for the protected file and none for its parent. Only the autonomous runs count as complete decisions.

### Does practicing with new names help?

**The model became more likely to ask for a record, even when it already had the answer.** We [changed the training names on every pass](reports/cognition.md#can-changing-names-teach-a-smaller-model-to-request-the-right-record) while keeping the teacher's verified procedure and refitting 52 normalization vectors in the protected 1.71B file. On a separate set of twelve names, the model ranked every token in the right request first ten times when given the correct preceding tokens. The original did so three times. Training with fixed or reassigned names did so twice. Keeping just twelve vectors, selected by individual activation effects or at random, scored five each.

With no hints, the new-name model requested the correct record in 48 of 72 trials, up from 32. It completed 20 decisions, up from eleven, retaining ten and adding ten. Just two of 36 paired comparisons succeeded in both directions. On the 24 reading controls, unnecessary lookups rose from two to sixteen. The remaining eight opening replies were invalid. Seven eventual answers were correct with citations, but none passed without an unnecessary lookup. The protected model had passed seven. On the unaided panel the new model solved no short pairs or games. It completed five of sixteen rule maps, up from four. This is a tradeoff between asking for missing evidence and recognizing sufficient evidence.

## Where does deduction break down?

**None of the tested models produced a complete correct truth table under the short policy.** The [staged deduction test](reports/cognition.md#which-step-fails-in-a-four-statement-deduction) changes one statement and checks both a case where the answer must change and one where it must stay fixed. With 768 tokens to work, the 120B teacher solved 67 of 96 questions including 13 of 24 complete groups. Under the single short reply policy the same teacher got 15 answers and no complete group. The 2.08B refit got 19 and no complete group. Matching the teacher when both fail would say little about conservation.

With correct counts supplied, both chose the right holder 96 times. When given the correct four truth rows, the teacher counted them all correctly 80 times and the refit never did. The refit also failed to produce four readable rows in a single trial on its own. The result mixes difficulty following the format with mistakes in deduction.

### Could verified intermediate steps help?

[Wei and colleagues](https://arxiv.org/html/2612.32252v1) mined the large Lean formalization for exercises. They used 8,058 checked demonstrations from 4,139 theorems. For Qwen3.8-27B, the mean single-attempt success rate across four formal proof benchmarks rose from 15.41% to 34.50%. More attempts also reached a complete submission under the output limit. The study does not establish transfer to unaided puzzles or tool use. We can check each step of a deduction deterministically, test complete solutions separately from the format and measure losses on independent tool decisions.

### Did LoRA improve deduction?

**The higher score hides an almost constant answer within each group.** In the [rank-eight experiment](reports/cognition.md#can-a-rank-eight-down-projection-update-teach-deduction), we trained only the weights connected to each selected block of 256 channels. Both the mapped and random adapters gave the same letter to all four variants in 22 of 24 groups. The unmodified student did so in 17. Each group needs three different letters.

| Placement | Direct answers /96 | Changing pairs /24 | Stable pairs /24 | Verified deductions /96 | Whole rule maps /16 | Tool decisions /72 |
|---|---:|---:|---:|---:|---:|---:|
| No adapter | 19 | 1 | 2 | 0 | 9 | 40 |
| Rule block | 34 | 0 | 12 | 0 | 7 | 40 |
| Random block | 30 | 0 | 10 | 0 | 2 | 33 |
| Rule block, copying control | 30 | 0 | 10 | 0 | 2 | 24 |

The copying control saw each target string in the prompt when practicing truth rows and counts. At evaluation, the three adapters had to generate them independently. All 96 tables became readable in each arm. None was entirely correct. The copying control even gave more exact rows, 48 of 384, than the rule fit at 18 or the random fit at 24. Partial row accuracy alone is a poor guide to solving the puzzle.

The mapped placement preserved more of the earlier rule and tool performance than this one random placement. It still lost six successful tool trials and gained six others. The 2,772,672-byte adapter sits alongside the original student.

## Should we fit the scales after compression?

**Fitting directly in the 2.08B model recovered more tool decisions than copying the same 52 vectors from its 2.69B donor.** The [controlled comparison](ACTIVATIONS.md#does-the-timing-of-the-scale-fit-matter) used identical training examples, batches, optimizer and 24 updates. We reused verified answers from the 120B teacher. All 2.08B files retained the same channel order and projections. Training all 52 vectors directly changed 146,400 values, with no increase in file size.

These are results from running each exported file with 24 tokens per turn. Every lookup decision requires exactly the necessary calls, accurate arguments and a correct answer with both citations. The 72 questions use different wording from the training examples. A complete map requires all 18 rule answers to be right. Each unaided pair requires a correct answer both before and after a changed premise.

| Model | Clean /96 | Two cards /168 | Two requests /24 | New lookups /72 | Reading /24 | Maps /16 | Unaided pairs /112 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 65 | 99 | 9 | 8 | 19 | 0 | 21 |
| 2.69B donor | 89 | 101 | 22 | 49 | 22 | 5 | 2 |
| 2.08B before | 86 | 30 | 0 | 1 | 11 | 4 | 1 |
| Copy all 52 | 82 | 61 | 7 | 11 | 15 | 3 | 1 |
| Fit six selected sites | 87 | 74 | 9 | 11 | 12 | 4 | 0 |
| Fit six random sites | 83 | 74 | 14 | 19 | 10 | 3 | 1 |
| Fit all 52 | 88 | 86 | 18 | 40 | 13 | 9 | 1 |

**What survived?** The full fit kept 88 of the donor's 89 clean successes and all 30 of its complete rule starts. On the [new lookup trials](reports/cognition.md#does-the-model-seek-the-right-month-on-its-own), it kept 33 of the donor's 49 successes, lost 16 and added seven. It solved 19 of 24 with no measurement, 14 with the right month supplied and seven with the wrong month. When a change of subject made the displayed measurement irrelevant, it got both answers right on just four of 24 pairs. It missed nine of the donor's reading successes.

**What explains the improvement?** Training after compression helped. We found little evidence that the six sites selected by activation changes were special. The random six tied them on two cards and did better on new lookups. The full fit adjusted many more weights. A single random draw cannot establish that random selection generally works better.

**What about reasoning?** The one unaided pair solved by the full fit differed from the one solved before training. It missed all 21 of the teacher's successful pairs and both of the donor's. On the 72 lookup questions it missed four of the teacher's eight successes. The teacher frequently [followed an irrelevant card](reports/cognition.md#which-source-does-the-model-try-first) under this short policy. The 768-token comparisons are separate. The smaller model has yet to demonstrate conservation of reasoning.

## Can a smaller file preserve the decisions?

**The 2.08B model retained most of the 2.69B model’s clean tool decisions. It still lost reasoning successes.** The smaller files all contain 2,079,489,024 parameters in 1,254,497,184 bytes, down 22.8% in parameters and 20.2% in file size. We ran every file after export. All scores here use 24 tokens per reply. Evidence requires the right tools, arguments, decision and citations without redundant calls. Each complete start needs six related rule answers right. Each whole map needs three complete starts.

| Selection and repair | Evidence /96 | Parent evidence lost /88 | Teacher evidence lost /65 | Rule answers /288 | Starts /48 | Maps /16 | Unaided pairs /112 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.69B parent | 88 | 0 | 5 | 245 | 32 | 6 | 2 |
| Individual sensitivity, cut only | 11 | 78 | 56 | 229 | 23 | 1 | 1 |
| Individual sensitivity, output refit | 86 | 2 | 5 | 249 | 33 | 4 | 1 |
| Individual energy, cut only | 9 | 79 | 57 | 194 | 19 | 0 | 0 |
| Individual energy, output refit | 85 | 5 | 6 | 260 | 36 | 6 | 0 |
| Group sensitivity, output refit | 57 | 32 | 20 | 253 | 30 | 5 | 1 |
| Group energy, output refit | 75 | 14 | 10 | 248 | 33 | 5 | 0 |
| Random channels, output refit | 0 | 88 | 65 | 0 | 0 | 0 | 0 |

**What did sorting contribute?** Holding the output refit fixed, individual sensitivity gained 31 evidence successes and lost two compared with group sensitivity. Individual energy gained twelve and lost two compared with group energy. Both individual methods did better on complete rule starts. Ranking channels individually lets us keep useful members of a group even when their neighbors go. The membership and the way weights share quantization scales both change in this comparison.

**What did the output refit contribute?** Holding the sensitivity order fixed, the refit gained 76 evidence decisions and lost one. Holding the energy order fixed, it gained 76 and lost none. With random channels it failed on every evidence question. These refits predict the output of the removed channels using the ones we kept. They use no extra parameters at inference.

**Why this falls short.** The sensitivity repair kept all 60 clean decisions that both the parent and short-budget teacher solved, but lost two of six complete parent maps. The energy repair scored six maps by losing two and gaining two. None of the smaller files won a game under the short policy. The 120B teacher solved only 21 pairs and won no games under that policy. The longer comparisons below show why we need to measure the smaller files at 768 tokens too.

## Does the smaller model still know which evidence matters?

**All four repairs lost ground on the harder tests.** We repeated the same measurements with [an extra card](reports/cognition.md#does-the-student-notice-whose-card-is-missing), [changed records](reports/cognition.md#does-the-answer-follow-the-changed-record) and [competing subjects in both orders](reports/cognition.md#does-the-decision-follow-the-right-subject-in-either-card-order). All three columns require a correct grounded decision and exactly the necessary calls. Lost and Added compare individual changed-record trials with the parent. Teacher lost counts two-card successes by the 120B model that the student missed under the same short policy.

| Model with output refit where applicable | Extra card /96 | Changed records /384 | Lost | Added | Two cards /168 | Teacher lost /99 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 52 | 220 | – | – | 99 | – |
| 2.69B parent | 36 | 328 | – | – | 55 | 69 |
| Individual sensitivity | 16 | 274 | 64 | 10 | 30 | 86 |
| Individual energy | 17 | 307 | 33 | 12 | 35 | 86 |
| Group sensitivity | 11 | 209 | 123 | 4 | 28 | 84 |
| Group energy | 24 | 231 | 97 | 0 | 21 | 89 |

The strongest clean result came from individual sensitivity. It lost 24 of the parent’s successes on the extra-card questions and added four.

**Both individually sorted models often [stopped one search too early](reports/cognition.md#after-finding-the-right-card-does-the-model-request-the-measurement).** In 24 trials where neither displayed card applied, the sensitivity model requested the right card 17 times and the energy model 18 times. Each answered immediately after retrieving the right card on 16 trials. Neither followed a correct first request with the required request for a measurement, and both scored zero. The parent completed both requests in 17 trials and gave 13 correct grounded decisions.

Elsewhere we also count 288 correct grounded teacher answers on the changed records. Of those, 220 used exactly the necessary calls. The table above uses this stricter criterion throughout.

## Does a transfer restore the second lookup?

**The model responds to a missing measurement more often than it responds to an irrelevant one.** We borrowed 52 normalization vectors from the 2.69B model trained with an extra card. We substituted them [one at a time](ACTIVATIONS.md#can-a-compressed-model-learn-when-to-make-the-second-request) in the 2.08B sensitivity model, then ranked their effects. We wrote three separate files of exactly the original 1,254,497,184 bytes. We checked the changes against the activation interventions and rolled each one back.

First we supplied the correct catalog request and response. In the [replication with different subjects and wording](reports/cognition.md#can-a-borrowed-scale-restore-a-missing-lookup), the unedited file started a lookup on 4 of 12 questions with no measurement. The six selected sites raised that to 8, compared with 6 for random sites and 4 for the least responsive sites. All 52 together scored 11. The improvement varied by catalog. The six selected sites scored zero on the first set and all 52 together scored 9.

All versions started an answer in all twelve cases when the right measurement was present. **None started a lookup when the wrong month was shown** on either set. These tests measure the first token only. They give us no evidence that the models can reliably distinguish a relevant measurement from an unrelated one.

**In the deployed files, the full transfer recovered seven of the 24 failed two-lookup decisions.** We replayed the earlier two-card questions with the models in charge of every action. Of the 31 additional successes overall, the net gains were 19 on reading, five on a single request and seven on two requests. The 2.69B donor was chosen after seeing its score on these questions. These are development results. All replies here have a 24-token limit.

| Model | Clean /96 | Two cards /168 | Two requests /24 | Rule starts /48 | Maps /16 | Unaided pairs /112 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 65 | 99 | 9 | 2 | 0 | 21 |
| 2.69B parent | 88 | 55 | 13 | 32 | 6 | 2 |
| 2.69B donor | 89 | 101 | 22 | 30 | 5 | 2 |
| 2.08B before transfer | 86 | 30 | 0 | 33 | 4 | 1 |
| Six selected sites | 85 | 36 | 0 | 33 | 4 | 1 |
| Six random sites | 86 | 34 | 0 | 33 | 4 | 0 |
| All 52 sites | 82 | 61 | 7 | 32 | 3 | 1 |

The full transfer gained 35 two-card decisions and lost four relative to the unedited 2.08B model. It missed 75 of the teacher's 99 successes. On clean evidence it lost six and gained two. It lost one complete rule map and traded its sole unaided pair for a different pair. **None of the 21 pairs the teacher solved at this budget survived in the smaller files.** We need the longer comparison to assess the reasoning cost.

**Changing the wording and subjects exposed a larger gap.** On [72 new decisions](reports/cognition.md#does-the-model-seek-the-right-month-on-its-own) that required a lookup, the 2.69B donor got 49 right. At 2.08B the unedited file and the six selected sites each scored one. Six random sites scored zero. The full transfer kept the original success and added ten. It scored 8 of 24 with no measurement, 3 of 24 with the right month shown and zero with the wrong month. The donor got 13 of 24 in that last condition. On the separate reading control, the full transfer scored 15 of 24 against 22 for the donor.

The full transfer [used about 1,863 MiB](reports/cognition.md#what-does-the-transfer-cost-at-inference) of peak resident memory on three GB10 CPU threads. The donor used 2,167 MiB. Sixteen generated tokens took 1.21 seconds in each of two runs against 1.62 and 1.61 seconds for the donor. These timings exclude loading.

**The teacher also struggled under this short policy.** Its [first action](reports/cognition.md#which-source-does-the-model-try-first) was a search for a distractor's month on 54 of 72 trials. It retrieved sufficient evidence on 16, made 11 grounded decisions and used exactly the required calls on eight of those. The full transfer solved three of these eight. It missed five and solved eight others. The longer comparison is essential before interpreting a higher total as a gain over the teacher.

## Does sorting help when the model has time to reason?

**In a separate experiment on the larger 3.22B student, sorting helped on a small set of games.** We sorted zero, 19 or all 26 feed-forward layers by activation energy before encoding their output weights. All three Q3 files retained all active channels. Each occupied 1,858,489,248 bytes and used 3,689.8 MiB of GPU buffers. The models had 768 tokens per reply with external research tools switched off.

| Model | Pairs /112 | Teacher pairs lost /95 | Games /24 | Teacher games lost /24 |
|---|---:|---:|---:|---:|
| 120B teacher | 95 | 0 | 24 | 0 |
| Trained Q4 | 67 | 31 | 16 | 8 |
| Q3 original order | 65 | 32 | 16 | 8 |
| Q3 nineteen layers sorted | 61 | 36 | 20 | 4 |
| Q3 all layers sorted | 65 | 33 | 20 | 4 |

Each sorted file gained five game wins and lost one against the original order. They shared 19 wins on these same games. Of the six hidden mappings, full sorting solved four under all four labelings, partial sorting solved three and original order solved none. These trials reuse the mappings across labels and change the requested sequence. A [new game panel](ACTIVATIONS.md#can-the-student-reuse-a-mapping-for-two-goals) uses six new sets of labels and requires two different final sequences for each mapping.

Each reasoning pair requires both answers to be right after one premise changes. Full sorting kept 60 of the original 65, lost five pairs that the teacher got right and gained five others, four of which the teacher got right. Partial sorting lost six and gained two. Three losses were on evidence questions. All three Q3 files missed all sixteen logic pairs.

Elapsed time in the batched model calls for all 224 questions and 24 games was 369.3 seconds for the original order, 365.8 seconds for partial sorting and 352.2 seconds for full sorting. These single runs generated different replies, so they cannot establish a speed advantage.

**The 120B teacher solved all 36 pairs in the [follow-up](reports/cognition.md#does-sorting-help-on-new-game-labels-and-two-goals).** It used the same two exploration moves under both goals in every pair. It completed all 72 games in 321.5 seconds of batched generation, using 38,054 tokens. The trained Q4 student before reordering won 52 games. It solved both goals for 18 mappings. On 17 of the other 18, it failed to submit two legal sequences. On the remaining mapping it gave conflicting answers. The original-order Q3 file won 58 games and solved both goals on 23 mappings. It kept 13 of the 18 Q4 successes, lost five and added ten. The other 13 mappings lacked two legal answers. **Sorting all 26 layers tied the original order at 58 wins.** It solved both goals on 24 mappings. Relative to the original order it retained 18 complete mappings, lost five and gained six. The gains varied across names. There were more complete mappings for three sets of button names, fewer for two and no change for one. The largest changes were a gain of four and a loss of four. Sorting nineteen layers yielded 60 wins and 24 complete mappings. It kept 19 of the 23 original mappings, lost four and added five. Two label sets improved, two declined and two tied. Neither sorting scheme reproduced the size of the first game advantage.

## Does finer sorting help?

**Yes for the rule test, with an important limit.** We [ranked each of 6,144 channels](ACTIVATIONS.md#can-individual-channels-replace-whole-groups) in every feed-forward layer of the same 2.69B model. We moved each gate and input row together with its matching output column and kept 3,584 channels per layer. We used our own code. We checked the inverse of every permutation, measured the effects of sorting alone and reversed every weight edit.

| Order before cutting | Rule tokens after sorting /72 | After cut /72 | Complete sets after cut /12 | After output refit /72 | Complete sets after refit /12 | Lookup pairs after refit /24 |
|---|---:|---:|---:|---:|---:|---:|
| Individual, answer sensitivity | 63 | 54 | 6 | 62 | 8 | 24 |
| Individual, activation energy | 64 | 49 | 2 | 62 | 7 | 24 |
| Random channels | 62 | 0 | 0 | 4 | 0 | 13 |
| Whole groups, answer sensitivity | 64 | 0 | 0 | 63 | 7 | 24 |
| Whole groups, activation energy | 64 | 0 | 0 | 64 | 9 | 24 |

Before any edit, the model got 64 rule tokens, eight complete sets and 24 lookup pairs right. A permutation preserves the computation in exact arithmetic. Here [sorting alone](reports/cognition.md#does-sorting-individual-channels-protect-the-computation) changed the leading token once in 120 probes for sensitivity, twice for random ordering and never for the other three. After the cut, **all five orders scored zero lookup pairs**. We then used activations from 144 training replies to predict the contribution of the removed channels from those we kept. We folded this prediction into the remaining output weights.

After this repair the strongest result on these probes came from keeping whole groups selected by energy. The sensitivity order preserved more rule behavior without repair. These are first-token results on decoded weights in memory. The smaller files below used a different repair.

**The rule result repeated despite a change in ordering.** We stopped the first export because recomputing the sensitivity order changed its checksum. In [two further measurements](ACTIVATIONS.md#can-we-deploy-the-individually-sorted-models), 108,020 of 159,744 positions changed. Only 55 of the 93,184 retained channels crossed the cut. The largest shift was 60 ranks. The other four orders reproduced exactly.

The repeated intervention using the first of those two measurements scored 55 of 72 rule tokens before the output refit and 63 after it, against 54 and 62 originally. The other four methods matched their original totals. These are repeats on the same prompts. We saved the exact order and fitted weights locally for a separate export check.

## What survived at 1.25 GB?

**The earlier repair using normalization scales recovered much less tool use.** Both methods removed ten groups of 256 channels in each feed-forward layer. Both produced zero correct evidence decisions and zero correct rule answers immediately after removal. We gave each file the same 72 updates to the same 52 normalization vectors using verified teacher replies. All results below come from running the exported files at 24 tokens per turn.

| File | Evidence /96 | Previous evidence successes lost /88 | Teacher evidence successes lost /65 | Rule answers /288 | Complete starts /48 | Whole maps /16 |
|---|---:|---:|---:|---:|---:|---:|
| 2.69B original order before further removal | 88 | 0 | 5 | 245 | 32 | 6 |
| 2.08B selected by answer sensitivity, refitted | 21 | 68 | 56 | 216 | 14 | 0 |
| 2.08B selected by activation energy, refitted | 40 | 52 | 41 | 204 | 14 | 0 |

**The first token gave a misleading impression of recovery.** Both repairs passed 24 of 24 lookup pairs on the earlier first-token test. On 48 separate trials requiring a web measurement, the sensitivity repair returned an invalid reply in every case. It kept just 20 of the original 88 evidence successes and added one. Across all 96 trials it produced 52 invalid replies. The energy repair produced eleven invalid replies and 45 wrong decisions. Neither repaired file solved a single pair on the short unaided test or won a game.

**The resource savings are real.** Each reduced model has 2,079,489,024 parameters and occupies 1,254,497,184 bytes. GPU buffers fell from 3,407.9 to 3,096.7 MiB. Before the second scale fit, we ran a fixed CPU workload in both file orders with three GB10 threads. Peak resident memory fell from 2,167.0 to 1,863.1 MiB. Generating sixteen tokens after warmup took 1.62 to 1.63 seconds for the starting file and 1.21 seconds for each smaller one. These measurements cover one machine and one prompt.

## Can it identify the right record in either order?

**The repair helped when the right record came second.** We [reversed two cards and changed which exhibit was requested](reports/cognition.md#does-the-decision-follow-the-right-subject-in-either-card-order). When the measurement was missing and the right card came second, the original-order model passed one of 24 trials. The six-site repair passed 16. When the right card came first, the score went from 14 to 18. Each pass requires a correct decision grounded in both sources with exactly the necessary tool calls.

| Model at 24 tokens per turn | Missing measurement /48 | Both readings supplied /96 | Neither card applies /24 | Teacher successes missed /99 |
|---|---:|---:|---:|---:|
| 120B teacher | 36 | 54 | 9 | – |
| Original order, refitted | 15 | 27 | 13 | 69 |
| Nineteen layers sorted, refitted | 23 | 41 | 12 | 56 |
| All layers sorted, refitted | 24 | 28 | 0 | 68 |
| Original order, six selected sites refitted again | 34 | 44 | 16 | 47 |
| Original order, six random sites refitted again | 26 | 35 | 21 | 54 |
| Original order, all sites refitted again | 26 | 53 | 22 | 46 |

**Totals hide different mistakes.** Refitting all sites led to 101 successes, two more than the short-budget teacher. It still lost 46 cases that the teacher solved. When both readings were supplied, the six selected sites passed 28 of 48 with the matching card first and 16 of 48 with it second. No model including the teacher passed all eight reading variants for even one group. The twelve groups reuse six pairs of new exhibits, two comparison instructions and the same public observations.

On the separate [unaided tests](reports/cognition.md#did-the-card-edits-preserve-unaided-reasoning-and-play), the six-site repair solved three of 112 pairs and won none of 24 games. The teacher solved 21 pairs and won no games under the same short limit. Under the longer 768-token policy the teacher solved 95 pairs and won all 24 games. The short comparison misses most of what we aim to conserve.

## How much of the loss comes from removing channels?

**All three arrangements lost most of their short-answer successes when we narrowed the feed-forward layers.** We repeated the same 112 paired problems in every arrangement. Refitting scales on tool decisions and rule maps did little for these other skills. Each score requires two correct answers after changing one premise.

| Layers sorted by channel energy | Before removal | After removal | After scale fit |
|---|---:|---:|---:|
| None | 5 | 1 | 2 |
| Nineteen | 7 | 1 | 1 |
| All 26 | 6 | 2 | 1 |

The two uncut files in original and fully sorted order won one game each. The other seven files won none. The low starting scores under this deadline limit what the comparison can tell us about reasoning with time to think.

The trained 3.22B Q4 file before reordering solved five pairs and won one game under the short policy. With 768 tokens and a reserved final answer, that same file solved 67 pairs and won 16 games. Of the longer teacher’s 95 successful pairs, it kept 64 and lost 31. It also solved three that the teacher missed. Logic accounted for fourteen of the losses and riddles for ten. This gap was present before the new weight edits.

At 768 tokens the uncut Q3 model in original order solved 65 pairs and won 16 games. It [lost five pairs and gained three](reports/cognition.md#which-reasoning-losses-persist-with-more-time) relative to trained Q4. The identical game scores hide four wins lost and four added. Q3 missed 32 teacher pairs and eight teacher games. Both students solved zero of sixteen logic pairs. The teacher solved fourteen.

This first step lowered file size from 2,143,632,288 to 1,858,489,248 bytes by changing the encoding of feed-forward output weights. It retained all active channels and added padding. The Q3 run used 3,689.8 MiB in GPU buffers against 3,961.4 MiB for Q4. Timed generation calls took 369 and 434 seconds respectively, with different output lengths and game trajectories.

**A second reduction saved another 317,890,560 bytes and broke both first-token tests.** Starting from the refitted original order, we made two 2,079,489,024-parameter files of 1,254,497,184 bytes each. We chose which groups to remove using either [sensitivity to the teacher’s replies or activation energy](reports/cognition.md#can-answer-sensitivity-guide-another-width-reduction). The methods agreed on 144 of the 260 removed groups. On separate training examples, sensitivity predicted about 60% less disturbance than energy. Both files went from 24 correct lookup pairs to zero and from 64 correct rule tokens to zero out of 72. Exact agreement between a temporary intervention and the smaller weights confirms that the files implemented the intended change. It offers no guarantee that the change preserves intelligence.

## Can a small repair protect the useful decision?

**Training six activation sites on complete actions repaired much of the loss from an unrelated record.** We kept the original-order file and changed 17,069 existing scale values. We selected three attention and three feed-forward sites by measuring the effect of a small activation change at each site. The [selection test](reports/cognition.md#can-the-model-tell-whose-card-it-sees) asks whether a supplied card belongs to the subject of the question. A direct step in that direction harmed tool choice. We kept the choice of sites and restarted from the original weights.

For the [second repair](reports/cognition.md#can-the-selected-sites-learn-a-full-tool-decision), each clean teacher action was paired with a copy containing a genuine but irrelevant card. We reused the same answer because the requested subject was unchanged. The teacher supplied the original replies. We gave all three fits the same 24 updates and the same 144 rule answers. Each file remained 1,572,387,744 bytes.

| Original-order file | Values changed | Clean /96 | Extra card /96 | Changed records /384 | Rule starts /48 | Whole maps /16 |
|---|---:|---:|---:|---:|---:|---:|
| Starting file | 0 | 88 | 36 | 328 | 32 | 6 |
| Six selected sites | 17,069 | 88 | 80 | 325 | 30 | 4 |
| Six random sites | 17,139 | 88 | 69 | 326 | 33 | 7 |
| All 52 sites | 145,518 | 89 | 82 | 319 | 30 | 5 |

Each evidence success requires a grounded answer with exactly the necessary calls. On the extra-card test, the selected sites reduced [wrong tools and wrong arguments](reports/cognition.md#where-did-the-tool-sequence-first-go-wrong) from 32 cases to two. The refitted file kept 32 previous successes, lost four and added 48. It kept 49 of the direct 120B teacher’s 52 successes. The random sites retained 39, and all sites retained 51.

**No fit met the conservation goal.** Even the random sites, which kept all 32 starts and added one, lost ten previous answers on changed records. There is only one random selection. The extra-card test motivated the repair, and the training examples put the extra card before the useful card. That is why we [varied card order](ACTIVATIONS.md#which-of-two-cards-is-relevant) in the test above.

The comparisons below describe the earlier fits, before this additional training.

## Did organizing the weights help?

**The strongest recovery came from refitting normalization scales. Sorting helped on some tasks and hurt on others.** We sorted feed-forward channels by activation energy in zero, nineteen or all 26 layers using our own code. Each change moved the matching gate and input rows and output columns together. It changed which weights shared a quantization group and which channels survived removal. We then gave each smaller file identical teacher replies, batches and 72 training steps, adjusting only 52 existing scale vectors.

| Sorted layers | Evidence /96 | Changed records /384 | Rule starts /48 | Whole maps /16 | Direct teacher answers missed /288 |
|---|---:|---:|---:|---:|---:|
| None | 14 → 88 | 29 → 328 | 5 → 32 | 0 → 6 | 28 |
| Nineteen | 12 → 93 | 10 → 282 | 5 → 25 | 0 → 0 | 22 |
| All 26 | 20 → 89 | 50 → 309 | 1 → 29 | 0 → 3 | 33 |

Arrows show before and after the scale fit. All three contain 2,692,905,984 parameters in 1,572,387,744 bytes. The GB10 reported 3,407.9 MiB of GPU buffers for each file. Generating 192 replies on the earlier evidence panel took 4.71 to 4.74 seconds, excluding startup and tool service time. The [matched comparison](reports/cognition.md#does-sorting-change-what-we-can-repair) uses 24 tokens per action, the original source formatting and complete responses. The last column counts correct grounded answers by the short-budget teacher that the repaired student missed on changed records. The teacher gave 288 correct answers on those 384 trials. With a longer budget it solved all 48 starts and 16 maps on the separate rule test.

After the repair, **all three students used exactly the required tools on every changed-record trial**. Decisions still differed. Compared with original order, sorting nineteen layers lost 56 correct answers and added ten. It lost twelve complete rule starts and added five. Sorting every layer lost 41 correct answers and added 22. It lost nine starts and added six. On the two-step questions, original order passed every check for five of twelve exhibits, nineteen layers passed one and full sorting passed three.

**A valid but irrelevant record broke the clean tool-use result.** We reran the same 96 questions with [a card for another exhibit](reports/cognition.md#does-the-student-notice-whose-card-is-missing) added to the prompt. Each student lost 52 previous successes. Only the fully sorted model gained any new ones, adding two. The teacher lost thirteen. The extra card changed which tools the students requested, even when the right card was already available.

| File | Clean /96 | Extra card /96 | Two-step pairs with extra card /12 | Extra-card teacher successes missed /52 |
|---|---:|---:|---:|---:|
| 120B teacher, 24 tokens | 65 | 52 | 4 | – |
| Original order, refitted | 88 | 36 | 4 | 32 |
| Nineteen sorted, refitted | 93 | 41 | 4 | 31 |
| All sorted, refitted | 89 | 39 | 0 | 35 |

The [formatting check](reports/cognition.md#does-an-extra-zero-change-the-answer) printed one observation as 7.0 in place of 7. All three students then cited the right card and measurement on all 384 trials. They got 355, 304 and 323 decisions right respectively. For original order, 28 previously unparseable replies on this observation became valid. It gained 27 correct answers and none of the other 352 trials changed. These trials reuse a small set of records. The next two sections examine the nineteen-layer model in detail.

## Can a 1.57 GB file recover reasoning after removal?

**Refitting only the normalization scales improved the 2.69B student's evidence score from 12 to 93 of 96 and its rule score from 5 to 25 of 48.** These are complete generated answers from the reloaded file. The file still occupies 1,572,387,744 bytes. The comparison uses another year's observations and different maps from the training set. We had already seen results from these test families while developing earlier models.

| Model | Tokens per turn | Minimal /96 | Two-step /12 | Card only missing /12 | Web only missing /12 | Reading /12 | Starts /48 | Whole maps /16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 24 | 65 | 9 | 0 | 10 | 10 | 2 | 0 |
| 120B teacher | 768 | 93 | 12 | 9 | 12 | 12 | 48 | 16 |
| Organized 3.22B plus padding | 24 | 44 | 0 | 0 | 8 | 12 | 34 | 6 |
| 2.69B joint reduction | 24 | 12 | 0 | 0 | 0 | 4 | 5 | 0 |
| 2.69B attention scales | 24 | 46 | 0 | 3 | 3 | 10 | 16 | 1 |
| 2.69B feed-forward scales | 24 | 88 | 10 | 10 | 10 | 10 | 17 | 1 |
| 2.69B both scales, 120B targets | 24 | 93 | 12 | 10 | 12 | 11 | 25 | 0 |
| 2.69B both scales, parent targets | 24 | 44 | 0 | 0 | 10 | 10 | 29 | 1 |

Minimal requires the right evidence, exactly the necessary calls and a correct answer. Each of the four source columns counts exhibits passing both opposite comparisons. A rule start requires six correct replies. A whole map requires eighteen.

The equal totals of 93 conceal **three teacher successes lost and three gained** against the longer teacher run. The student missed one success of the direct teacher and added 29. It kept all twelve evidence successes of its reduced starting point. On rules it kept four starts, lost one and gained 21. Compared with the organized 3.22B student it kept 18 starts, lost 16 and gained seven. It completed no entire map. We have a useful repair on this development panel and a remaining gap in unaided reasoning.

We used 190 decisions from successful 120B tool sessions and 288 verified rule answers to adjust how strongly each residual channel enters attention and the feed-forward network. The [full edit](reports/cognition.md#can-changing-normalization-gains-recover-several-skills-together) changed 151,579 existing scale values. Every other byte stayed fixed. After reloading, all 120 first-token score vectors matched the corresponding activation intervention exactly. The attention and feed-forward rows above apply the two halves of that same fit separately.

The 478 training prompts had no exact matches among 480 held-out tool states and rule questions. All three 2.69B files with either the original scales or a full scale fit used 3,408 MiB of GPU buffers on the GB10. The 120B-guided model spent 4.73 seconds generating 192 replies in the evidence test. The unedited version spent 2.45 seconds on just 96 replies, with no successful lookups. This is time spent on different amounts of work. It excludes startup and the evidence services.

**Only 87 of 2,262 next-token targets differed in the training control.** We gave the original, uncut Q3 student the same prefixes, including earlier tokens in each teacher reply. We used its preferred next token at each position and repeated the fit with the same batches and learning schedule. With the 120B targets the model gained 50 evidence successes over this control and lost one. On rule starts it gained one and lost five. The control also saw teacher histories, so this comparison isolates the choice of next-token labels. It does not measure the value of the entire teacher data collection.

## Can the student follow a changed record?

On the [changed catalog test](reports/cognition.md#does-the-answer-follow-the-changed-record), the refitted student made **exactly the required requests on all 384 trials**. That includes making no requests when both records were provided. It gave 282 correct, grounded answers. The direct 120B teacher gave 288. The student lost 22 answers the teacher got right and added 16 the teacher missed. The teacher used extra calls on 68 correct answers. These are short replies with 24 tokens per action, which left the teacher little room to think.

| File | Exact calls | Right card and value | Grounded correct | Correct with exact calls |
|---|---:|---:|---:|---:|
| 120B teacher | 288 | 380 | 288 | 220 |
| Organized 3.22B | 186 | 185 | 175 | 175 |
| Joint reduction before refitting | 96 | 30 | 10 | 10 |
| Refitted with uncut student targets | 172 | 159 | 126 | 126 |
| Refitted with 120B targets | 384 | 352 | 282 | 282 |

The 384 trials reuse twelve public observations in two editions of a new catalog. A change to a card sometimes reverses the decision and sometimes leaves it fixed. With both records missing, the refitted student got both editions right on 12 of 24 questions requiring a reversal and 16 of 24 requiring a stable answer. Only one of twelve exhibits passed every two-step check. The short teacher run passed 12 and 18 respectively and completed no exhibit. **Correct tool use has transferred more reliably than the judgment that follows it.**

All 32 measurement errors by the 120B-guided student involved one observation printed as 7. It copied the threshold from the question. [Printing 7.0](reports/cognition.md#does-an-extra-zero-change-the-answer) repaired all 32 citations and 21 decisions. One of the other 352 answers changed from wrong to right. The student now cited the correct records in all 384 cases but still made 80 wrong decisions. This check was chosen after seeing the original errors. It does not establish how other numbers will behave.

## Do the fitted scales work in another ordering?

**The same 52 vectors can be copied exactly, but their effect depends on the rest of the model.** We moved all 151,579 changes from the nineteen-layer fit into the other two reductions. The [transfer control](reports/cognition.md#does-sorting-change-what-we-can-repair) passed the byte and activation checks. The original order scored 42 of 384 on changed records with transferred scales and 328 with its own fit. Fully sorted scored 38 and 309. Transferred scales yielded 16 and six rule starts respectively, with no whole maps. Fitting in place yielded 32 and 29 starts.

## Can we identify the right card more reliably?

We crossed two subjects and two supplied cards. If the subject matches the card, request the web observation. If the subject changes, request the missing card. This separates the effect of a match from an overall preference for one tool. We [tested all 52 normalization sites](reports/cognition.md#can-the-model-tell-whose-card-it-sees) in the original-order model and chose the three attention and three feed-forward sites that individually increased this distinction most. All edits kept the file size unchanged.

**The selected sites together pushed the model to ask for almost every card.** On the replication panel the original model chose the right first token in 23 of 24 trials. The edited one requested the catalog on all 24 and got twelve right. Reversing the intervention made it ask for the web on every trial. In the separate test with an unrelated card, the selected model made 46 unnecessary initial catalog requests in 48 trials with the right card available.

| Original-order file | Clean /96 | Unrelated card /96 | Changed records correct /384 | Correct with exact calls /384 | Rule starts /48 |
|---|---:|---:|---:|---:|---:|
| Before the step | 88 | 36 | 328 | 328 | 32 |
| Six selected sites | 66 | 14 | 317 | 228 | 32 |
| Six random sites | 87 | 21 | 333 | 313 | 32 |

The random sites also used the gradient direction, with the same step size. Both edits kept the total at six whole maps of sixteen. Neither is an improvement across capabilities. The [next test](ACTIVATIONS.md#can-those-sites-learn-a-complete-decision) starts again from the original-order fit and trains the selected sites, random sites and all sites separately on complete verified actions paired with distractors.

## Earlier reduction to 1.26 GB

With the same answer deadline, reducing the Q4 file from 2.14 GB to 1.26 GB cost 59 of 67 successful reasoning pairs. The smaller file gained one new pair. Game wins fell from 23 of 24 to zero. The 120B teacher solved 95 pairs. The 3.22B student matched 64 of them and the 1.96B student matched nine.

## Can we physically shrink the sorted student?

The first three [narrower exports](reports/cognition.md#can-we-remove-packed-channels-from-the-selected-nineteen-layer-ordering) contain **2,692,905,984 parameters in 1,572,387,744 bytes**. Removing nine groups from each layer eliminates 552,075,264 stored parameters, including the empty padding. Every remaining weight kept its encoded value. The parent used 1,858,489,248 bytes. The original trained Q4 file used 2,143,632,288 bytes.

The [three-thread CPU test](reports/cognition.md#do-the-narrower-files-run-on-cpu) measured peak resident memory of about 2,440 MiB for the sorted parent and 2,014 to 2,167 MiB for the smaller files. Sixteen tokens took 4.64 to 4.68 seconds for the parent and 3.09 to 4.15 seconds for the smaller files. The teacher was running on the same machine, so repeat these timings before making a hardware decision.

The [single-request comparison](reports/cognition.md#do-single-requests-give-the-same-answers) found **a change even with identical weights**. The sorted parent answered 18 of 24 first-pass rule questions correctly with GPU batching and 12 with one CPU request at a time. The two runs gave identical answers on 17 questions. The questions come from only four maps. With a single slot on GPU the parent solved 15 of 24. It agreed with the single CPU run on 18 answers and the batched GPU run on 20. Small score differences can depend on how we run the file.

All three reduced files lost the one complete six-answer set the parent solved on CPU. Accounting for interactions between groups gave 10 correct answers out of 24, losing three parent answers and gaining one. Removing groups by individual contribution gave 11, losing six and gaining five. Ranking by activation energy gave nine, losing nine and gaining six. **The energy ranking passed a different six-answer set.** Its total of one complete set conceals the change.

The [activation estimate](ACTIVATIONS.md#can-a-whole-group-of-channels-disappear) gave the joint method a slight advantage over the isolated method on the coordinates used for selection. On other output coordinates, the average estimated loss was 12.660% for joint selection and 12.621% for isolated selection. Neither estimate measures the percentage of intelligence retained.

A [within-layer comparison](reports/cognition.md#what-does-sorting-change-within-the-same-layer) found that sorting by activation energy lowered the estimated signal lost during removal in **26 of 26 layers**, under all three selection methods. With joint selection it fell from 17.500% in original order to 11.127% after sorting. This calculation starts from each layer’s own compressed output. It cannot see changes in behavior caused by the initial rounding, including the lost web requests below.
**Sorting reduced the estimated loss in every layer and still failed to preserve reasoning.** At the [same reduced size](reports/cognition.md#does-sorting-help-the-smaller-model-keep-the-same-successes), the original order kept 5 of its 33 complete rule starts, sorting nineteen layers kept 5 of 34, and sorting all layers kept 1 of 30. None added a new start. Sorting all layers preserved more reading pairs, eight of twelve against four for the others. All three scored zero on web pairs. These are direct answers with 24 tokens per turn.

A [controlled intervention](reports/cognition.md#what-changes-when-the-chosen-blocks-stop-contributing) reproduced every first-token logit of each of the three smaller files on 120 prompts in BF16. Within the nineteen-layer parent, suppressing just the selected channels of layer 9 cut successful paired lookup decisions from ten to one on the first panel and twelve to zero on the second. Whole-model removal left zero successes on either panel. These checks test the start of a response. The deployment measurements above require complete answers.

### Can we choose a better ordering on the reduced model itself?

We [switched one layer at a time](reports/cognition.md#does-selecting-layers-again-help-at-the-smaller-width) between the two real 2.69B files, then chose nineteen layers by how the changes affected rule answers and lookup decisions. The new selection exchanged three layers in each direction. It recovered four of twelve lookup decisions in the first panel and three in the second. Both the previous selection and a random choice scored zero in each. But in the second panel correct first letters on rules fell from 21 to 16 of 36.

**Only one of 24 web questions ended in a grounded answer** with the new ordering. Two started with the correct request. No exhibit passed both directions. The file kept three of the previous five complete rule starts, lost two and gained one. It lost all four successful reading pairs. A random selection passed nine reading pairs and five rule starts. Only two of those five were the same starts the previous selection passed. Selecting layers by a short internal test is insufficient for this reduction.

## Can one row change which tool the student chooses?

**One row recovered nine two-step pairs and cost three web-only pairs.** On the organized Q3 file the [unassisted test](reports/cognition.md#can-the-model-request-a-new-record-and-use-it) requires the model to call the catalog with the right exhibit name, request the measurement for the month on the card, then answer correctly. A pair requires both opposite comparisons. The direct teacher and edited student each passed nine of twelve two-step pairs. They shared eight, with one unique to each. The deliberating teacher passed all twelve.

| Direct replies | Two-step /12 | Card only missing /12 | Web only missing /12 | Reading /12 | Rule starts /48 | Minimal successes /96 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 9 | 0 | 10 | 10 | 2 | 65 |
| Organized Q3 | 0 | 0 | 8 | 12 | 34 | 44 |
| Conditional edit | 9 | 0 | 5 | 12 | 34 | 58 |
| Mean direction | 11 | 0 | 0 | 8 | 34 | 40 |
| Conditional, no space | 6 | 0 | 8 | 12 | 34 | 57 |
| Mean direction, no space | 1 | 0 | 0 | 8 | 34 | 22 |

**The second spelling kept all 44 prior successes and gained 13.** With no leading space the first piece of the catalog command occurs in none of the 382 training and evaluation prompts. Editing it therefore leaves the input embeddings unchanged until the student generates that token. This version gained six complete two-step pairs and one additional correct answer. It retained the [same 34 complete rule starts](reports/cognition.md#which-previous-successes-did-each-edit-preserve). The spelling also changes the learned direction and the size of the correction, so the difference cannot be attributed solely to input effects.

The initial conditional edit preserved exactly the same 34 rule starts and all twelve reading pairs. With only the card missing, it asked for the right card on 23 of 24 trials, then ran out of tokens on 21 of those. The direct teacher also scored zero complete pairs there because it requested the observation again. Its 21 grounded answers included redundant calls.

The [one-row test](reports/cognition.md#can-one-weight-row-restore-a-missing-catalog-request) explains why a small change could matter. Given the first piece of the command, the unedited student already predicted every remaining piece on 47 of 48 questions. It never started that command unaided. The training signal came from 47 successful 120B requests on other exhibits. It targeted only the first token. The edit used the student's last hidden states to raise that token when the card was missing and leave its score alone in other situations. We changed only a single 2,520-byte row of a shared input and output table. The file stayed the same size.

The mean-direction control got more two-step pairs and lost all eight web-only successes. This shows why we need the matched cases. The [extra-card test](ACTIVATIONS.md#does-the-student-notice-whose-card-is-missing) checks whether the model merely reacts to the presence of any card. These results concern one tool interface on a development panel. They leave open whether the change transfers to other wording or to a different kind of research.

The reduced 2.69B model still completed zero two-step pairs after the conditional edit. With each prior token given, it predicted the first piece in 46 of 48 cases, the rest of the command word and name in all 48, and the stop token in zero. We then fit a [second row for stopping](ACTIVATIONS.md#can-the-reduced-model-finish-a-catalog-request) on the original 47 commands.

**Fixing the end of the command restored 46 of 48 requests but zero two-step pairs.** In the standalone model all 24 two-step cases now started with the right catalog request. None obtained the second required record. In the 24 cases with the observation already present the model made 22 correct catalog requests, but just one case ended in a grounded answer without an extra call.

| Reduced model | Exact first catalog calls /48 | Two-step pairs /12 | Reading pairs /12 | Rule starts /48 |
|---|---:|---:|---:|---:|
| Joint removal | 0 | 0 | 4 | 5 |
| First token only | 0 | 0 | 6 | 5 |
| First token and conditional stop | 46 | 0 | 0 | 5 |
| First token and mean stop | 46 | 0 | 0 | 5 |

The same number of requests succeeded with the mean stop control. Neither version preserved reading. With the [alternate spelling](ACTIVATIONS.md#does-reading-the-edited-token-account-for-collateral-losses), the 2.69B model completed the same number of individual evidence tasks as its original file, twelve of 96.

## Does the sorting result survive fresh tests?

We [fixed the layer groups and comparison rules](ACTIVATIONS.md#can-the-nineteen-layer-result-predict-behavior-on-new-records-and-maps) before running the new files. The [new evidence test](reports/cognition.md#can-the-model-request-a-new-record-and-use-it) changes all twelve exhibit names, cards, months and events. The [unaided rule test](reports/cognition.md#which-rule-successes-survive-on-sixteen-new-maps) changes all sixteen maps. These are fresh instances of familiar tasks. The table shows the 24-token direct tests.

| File | Requests /24 | Grounded answers /24 | Web pairs /12 | Reading pairs /12 | Rule sets /48 | Whole maps /16 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 24 | 22 | 10 | 10 | 2 | 0 |
| Trained Q4 | 23 | 22 | 10 | 7 | 29 | 2 |
| Q3 selected nineteen | 20 | 20 | 8 | 12 | 34 | 6 |
| Q3 original order | 1 | 1 | 0 | 11 | 33 | 5 |
| Q3 sort all | 0 | 0 | 0 | 12 | 30 | 4 |
| Q3 random nineteen A | 0 | 0 | 0 | 12 | 31 | 5 |
| Q3 random nineteen B | 1 | 1 | 0 | 12 | 26 | 2 |
| Mixed sort seven | 23 | 21 | 9 | 5 | 20 | 1 |

At the same 24-token deadline the 120B teacher completed **nine of twelve pairs requiring both calls**, with 21 of 24 individual answers correct. All seven student files scored zero pairs. With only the web record missing, the selected file retained seven of the teacher’s ten pairs and solved one the teacher missed. With both records supplied, it retained all ten and added two. With only the card missing, the teacher retrieved it first on all 24 questions and answered 21 correctly. It redundantly fetched the already supplied observation every time. The [action breakdown](reports/cognition.md#which-step-fails-when-the-card-is-missing) separates unneeded calls from wrong answers. With deliberation on the original catalog, the teacher solved 95 of 96 questions without wasted calls.

At the [longer deadline on the new records](reports/cognition.md#how-much-did-the-longer-answer-budget-buy), the teacher made 93 correct decisions on 96 questions, all with the minimum calls. It solved all twelve pairs needing both calls and passed every condition on nine exhibits. Direct answers produced 86 correct decisions and 65 with minimum calls. The two protocols used 25,804 and 1,952 generated tokens respectively. Deliberation and deadline both changed.

**The teacher solved all 288 rule questions and all 48 complete starts with 768 tokens.** With direct answers it solved two complete starts. The selected nineteen-layer file solved both and added 32. The [rule table](reports/cognition.md#which-rule-successes-survive-on-sixteen-new-maps) separates this short-answer test from the teacher's longer reasoning mode.

**Layer placement mattered for fetching a missing observation.** With the card supplied, the selected nineteen-layer file solved eight pairs against zero for either random placement. Each pair requires both opposite comparisons, the right record and the exact measurement. It retained seven of the trained file’s ten pairs and gained one. When both sources were missing, it timed out on all 24 questions. No student completed a pair requiring catalog retrieval.

The selected file gained eight complete rule sets over trained Q4 and lost three. It also missed two successes from random placement A and one from B. That fails the [joint comparison](reports/cognition.md#do-the-selected-nineteen-layers-beat-random-placements) even though the totals rose. Against original order it gained just one net set. On the new evidence test, GPU buffers measured 3,690 MiB and generation took 3.95 seconds, compared with 3,961 MiB and 5.52 seconds for trained Q4. Different call sequences affect these timings.

## Sorting changed whether the student asks for evidence

We [organized the weights directly](ACTIVATIONS.md#which-layers-decide-whether-to-request-a-missing-observation). On the 3.22B trained student, we changed the output of each feed-forward layer in turn and measured how that affected the decision to request a missing observation. We then changed the precision of seven down projections. Layers 2, 10 and 12 received four bits. Layers 4, 5, 7 and 8 received two. The rest kept three. These are nominal bit widths and layers start at zero.

We [tested the exported files](reports/cognition.md#does-the-deployed-file-actually-call-the-right-tool) on twelve exhibits in two comparison directions. Every question below provides a card and requires a web observation. A successful request names the right month. A successful answer also gives the right verdict, card and measurement with no extra call. The reworded questions change the thresholds and reuse the same records.

| Sorted layers | Q3 requests /24 | Q3 reworded /24 | Mixed requests /24 | Mixed reworded /24 |
|---|---:|---:|---:|---:|
| None | 0 | 2 | 7 | 5 |
| Seven selected | 0 | 0 | 24 | 24 |
| Other nineteen | 23 | 18 | 11 | 0 |
| All twenty-six | 1 | 0 | 20 | 18 |

**The effect of sorting depends on where we put the bits.** With the mixed allocation, sorting the seven selected layers raised correct requests from 7 to 24 at identical size. With uniform Q3_K, sorting those seven in isolation made no difference. Sorting the other nineteen alone recovered 23 requests. With all layers sorted, choosing precision by numerical error or at random produced zero correct requests in either wording. These are exploratory comparisons on the same sources. A permutation can change which weights round together. It cannot make a linearly inseparable representation separable by itself.

The uniform Q3 file with **only the other nineteen layers sorted** retained more of the independent rule skill. It solved **74 of 96** complete sets against 75 for trained Q4. It kept 68 of those 75, dropped seven and gained six. On the web questions it completed 23 of 24 answers in the original wording and 17 after rewording. It passed all eight lookup and reading questions on six exhibits, sharing only three of the trained file’s six successes. Its direct run used 3,690 MiB of reported buffers and 4.16 seconds of generation.

The seven-layer mixed file got 19 and 23 final answers right. Trained Q4 got 22 and 23. Both passed the [same six of twelve exhibits](reports/cognition.md#which-successes-hold-across-both-versions) when we required both wordings, both directions and correct reading with and without the observation. Neither solved a complete pair when the catalog card also had to be found.

The [unrelated rule test](reports/cognition.md#what-happens-to-an-unrelated-rule) exposes the cost. Trained Q4 solved 75 of 96 six-answer sets. The seven-layer mixed file kept 45 of those and gained three. **It sacrificed 30 previously correct sets to finish at 48.** This fails the conservation criterion.

Mixed files use 1,858,286,496 bytes. Uniform Q3 files use 1,858,489,248. Both store 3,244,981,248 parameters including padding, up from about 3.22B in the 2,143,632,288-byte trained file. On the 96-question panel, reported GPU buffers fell from 3,961 to 3,690 MiB. Summed generation time rose from 3.87 to 4.50 seconds for the seven-layer mixed version. These single runs include different numbers of follow-up turns.

## What did training itself cost?

The [broader 768-token test](reports/cognition.md#did-training-preserve-independent-reasoning-and-interactive-play) found **67 of 112 pairs correct before and after training**. Five successes disappeared and five new ones appeared. The student lost two corrections, an ordering, a coordinate problem and a grid rule. It gained three riddles, a coordinate problem and a grid rule. Both versions solved 64 of the 120B teacher’s 95 successes. The trained student missed 14 teacher logic pairs, ten riddles, three orderings, two corrections, one coordinate problem and one grid rule. Game wins fell from 23 to 16 of 24. The teacher won all 24.

## Compression changed when the model looks for evidence

The [missing-source test](reports/cognition.md#can-the-model-decide-which-records-are-missing) gives each model the same card catalog and frozen USGS observations. On 24 questions that supply the card and omit the observation, the trained 3.22B file made **24 correct web requests**. The 13.3% smaller sorted file made **one**. In the other 23 cases it submitted an answer without the required observation. At this 24-token deadline, the trained file completed 10 of 12 opposite comparison pairs. The smaller file completed zero.

Supplying both records reversed the ranking. The trained file got seven pairs with no extra calls, and the sorted file got nine. When the catalog card was missing, neither retrieved it correctly. This isolates one ability lost during compression and another already missing before compression.

The [three-bit edits](reports/cognition.md#can-three-bit-weights-preserve-a-changed-decision) held storage fixed. Fitting the response to a changed input changed 7,475 weight values and lowered the calibration objective by 0.17% on average across layers. On the separate 96-start test it recovered one of the 12 lost sets and dropped one previously shared success. None of the three edits restored web requests in the missing-source test. Reducing a local projection error by a small amount gave little control over which decisions survived.

## How far are we from the teacher?

The [120B teacher with deliberation](reports/cognition.md#how-much-generation-did-the-decision-take) solved all 192 questions on the first 16 maps. All **48 sets of four** were correct. At the 24-token deadline in direct mode it solved 74 questions and two complete sets. The change involves both the reasoning mode and the output limit. The teacher finished every reply under both limits.

The trained 3.22B student in direct mode solved 37 of the teacher’s 48 sets. After [sorting and compressing](#does-organizing-the-weights-protect-what-the-model-learned) it solved 34. These direct answers averaged two generated tokens including the end token. The deliberating teacher used 169.3 per answer. The sorted version still missed **14 of 48** teacher successes. The matched 768-token student runs are separate tests.

## Can the student learn when to change its mind?

A 3.22B dense student learned a specific operation from 288 verified teacher answers. On [16 unfamiliar maps](reports/cognition.md#does-the-student-react-only-to-relevant-changes), changing the fourth instruction should change the answer after six steps and leave it alone after three. For each start we require all four answers, including both originals. Reusing a correct original answer for both versions could score 144 of 192 with **zero** complete sets.

| Q4 file | Edit | Correct /192 | Stable /48 | Changed /48 | Both /48 | All starts /16 |
|---|---|---:|---:|---:|---:|---:|
| 3.22B | Unchanged | 22 | 9 | 0 | 0 | 0 |
| 3.22B | Full update | 178 | 47 | 38 | 37 | 8 |
| 3.22B | Activation fit | 174 | 48 | 35 | 35 | 6 |
| 3.22B | Matched norm | 167 | 47 | 30 | 29 | 6 |
| 2.45B | Unchanged | 52 | 16 | 1 | 0 | 0 |
| 2.45B | Full update | 80 | 26 | 1 | 1 | 0 |
| 2.45B | Activation fit | 85 | 27 | 2 | 2 | 0 |
| 2.45B | Matched norm | 78 | 24 | 2 | 2 | 0 |

All answers here used 24 tokens or fewer. The file sizes were 2.144 GB and 1.552 GB. These are separate training runs from different starting widths. The smaller student was narrowed before training. The next experiment compresses the larger student after it learns the operation. The 120B teacher supplied correct answers that also match the answer key, so we cannot attribute the gain specifically to imitating a teacher.

The [activation-guided edit](reports/cognition.md#can-the-same-edit-teach-a-rule-and-spare-other-decisions) reduced the disturbance to next-token predictions on separate working prefixes at 3.22B from 0.0382 to 0.0094 in total variation. On [independent replies](reports/cognition.md#does-route-distillation-survive-q4-export) the full update kept all 13 reading successes and gained six. The fitted update lost one and gained one. Neither solved an independent search at this short deadline. Reducing the effect of training on other activations can also suppress useful changes.

## Does organizing the weights protect what the model learned?

We [sorted the trained model directly](reports/cognition.md#does-sorting-preserve-a-rule-learned-before-compression), without Theta. Each layer groups channels by how strongly they activated on earlier calibration data. All trained attention weights stayed identical. Compression of feed-forward outputs reduced the file from **2.144 to 1.858 GB**. All three smaller files are the same size. Padding raised the parameter count from 3.222B to 3.245B. On the short GPU test, total reported buffers fell from 3,338 to 3,066 MiB. Generating the 288 route replies took 7.10 seconds for the parent and 5.95 to 6.10 for the smaller files. The runs had different background workloads, so this is a timing observation only.

On the original 16 maps, compression in the original order kept 28 of the trained file’s 37 complete sets and gained two. Shuffling intact blocks kept 28 and gained three, even though every stored value matched after reversing the shuffle. Activation sorting kept 31, lost six and gained three. It reduced the estimated projection error in 23 of 26 layers.

On [24 new maps with the change at different positions](reports/cognition.md#what-if-the-revised-instruction-moves), the trained 3.22B file solved 54 of 72 complete sets of four. The original 3.22B file solved one and the trained 2.45B file solved two. The following comparisons use 24 tokens per reply.

| Smaller file | Exact /288 | Complete sets /72 | Kept | Lost | New | Whole maps /24 |
|---|---:|---:|---:|---:|---:|---:|
| Original order | 255 | 50 | 46 | 8 | 4 | 9 |
| Whole blocks | 255 | 51 | 46 | 8 | 5 | 9 |
| Activation energy | 259 | 55 | 49 | 5 | 6 | 12 |

Sorting improved the complete-set score by five relative to the same compression in original order. The exploratory 95% interval for this difference spans −1.39 to +15.28 percentage points. **The sorted file scored one higher than the trained parent while losing five of its successes.** Four of those five were also lost by both controls. All four came from questions about steps two and six when table six changed. The [next comparison](ACTIVATIONS.md#holding-the-answer-fixed-as-the-edit-moves) changes the fifth or sixth table on the same map while keeping both correct answers identical.

At this deadline the 120B teacher got 145 of 288 individual answers correct and passed only five sets of four. The trained 3.22B file kept all five. Each compressed file missed one, including the sorted version. On the first 16 maps the teacher passed two sets of four, and the sorted file kept both. The students practiced this task on separate examples and the teacher provided its training answers with deliberation. **These direct scores measure a learned skill under a short deadline. They cannot establish general intelligence or parity with the deliberating teacher.**

The [matched test on 32 more maps](reports/cognition.md#does-the-location-of-the-correction-matter) requires six correct answers for each start. The trained parent passed 75 of 96. Both compressed controls passed 67. Sorting passed 69, keeping **63 of 75** parent successes, losing 12 and adding six. On the starts the parent solved, ten failures involved the fifth step and ten involved the sixth, with overlap. The earlier concentration at step six did not repeat under matched conditions.

Against compression in the original order, the sorted file lost seven sets and gained nine. Each order won on seven of 32 maps. The difference was +2.08 percentage points with an exploratory 95% interval of −7.29 to +11.46. Sorting has shown a small directional benefit on these panels. It has yet to reliably preserve complete decisions.

On the separate reading check, the sorted file kept all 19 reading successes and gained two. The other compressed files each kept 18. On the development routes, sorting lost 11 of 270 trained successes and gained six. The intact-block shuffle lost seven and gained six. No file completed independent search at the short deadline.

The [longer live check](reports/cognition.md#can-a-smaller-file-still-use-the-same-tools) of the **original student before route training** shows how totals can conceal damage. The same compression in original order kept 63 of 67 reasoning pairs and gained two. Three of the four losses involved evidence and one involved rule induction. It kept 20 of 23 game wins. The three newly trained and compressed files have separate live checks.

## Can we shrink the model by protecting its response to a changed clue?

We [removed 3,232 channels from each feed-forward layer](reports/cognition.md#which-changed-activations-should-survive-narrowing), cutting the 3.22B student to **2,447,539,200 parameters**, down 24.04%. We first reproduced all the feed-forward weights from the earlier 2.45B comparison. We then gave more weight to channels that respond when one premise changes. A second version used the same 6,400 observations per layer but contrasted unrelated questions of the same kind.

On 32 new pairs, matching the changes reduced the error at sensitive positions by 0.135 percentage points against the unrelated control. Both panels favored matching on average, but only 16 of 32 pairs improved. The exploratory 95% interval runs from a 0.32-point improvement to a 0.04-point worsening. Against the earlier 2.45B file, the two panels disagreed about the direction. **We cannot yet identify a reliable advantage.**

We verified that the temporary activation intervention reproduced the reloaded model’s scores and that removing it restored the source. On a [separate set of 16 pairs](reports/cognition.md#does-the-effect-depend-on-which-layers-we-replace), matching gave worse predictions than the unrelated control at the end of the question on 15 pairs. No pair improved at both the end of the question and the end of the supplied work. These measurements use supplied work from the 3.22B source. The goal remains independent performance against the 120B teacher.

### Did the smaller files retain the same correct answers?

All three [standalone Q4 files](reports/cognition.md#what-does-a-narrower-file-cost-to-run) occupy 1,552,260,000 bytes, 27.59% below the 3.22B source. On three GB10 CPU threads the peak resident memory fell from 3,050 MiB to 2,148 MiB, down 29.6%. Generating 16 tokens after the same uncached prompt took 2.60 and 2.11 seconds for the source, 1.75 and 1.81 seconds with matched changes, and 1.99 and 1.75 seconds with unrelated changes. Two runs per model under concurrent load give limited timing evidence.

On [288 routing questions](reports/cognition.md#do-the-smaller-files-preserve-both-parts-of-a-route-instruction), each model had 24 tokens. A trio requires three correct answers to closely related questions. One changes only the starting letter and one changes only the stopping point. There are 24 independent families. The trios overlap.

| File | Correct | Source successes retained /81 | Teacher successes retained /138 | Trios solved | Source trios retained /32 | Teacher trios retained /152 |
|---|---:|---:|---:|---:|---:|---:|
| 3.22B source | 81 | 81 | 57 | 32 | 32 | 10 |
| 2.45B earlier fit | 45 | 17 | 25 | 8 | 0 | 6 |
| 2.45B matched changes | 68 | 29 | 41 | 15 | 0 | 3 |
| 2.45B unrelated changes | 91 | 38 | 58 | 35 | 1 | 10 |

Matching improved accuracy by 7.99 percentage points against the earlier fit but reduced it by 7.99 points against unrelated changes. Only three of the 24 families improved against the latter. Its exploratory 95% interval ran from −11.81 to −4.17 points, resampling whole families. The unrelated control gained 3.47 points against the source, with an interval from −2.78 to +9.72.

**The highest total concealed a loss of 31 of 32 successful trios.** The unrelated control covered 12 families with at least one successful trio, down from 19 for the source. Its higher total gives little evidence for preserving the original decisions. With a separate 768-token deliberation budget the teacher solved all 288 questions. The long test compares the students at that same limit.

On the separate [research tasks](reports/cognition.md#can-the-narrower-files-still-use-tools) with evidence supplied, each 2.45B file retained seven of 13 source successes, lost six and gained five. Neither the source nor these smaller files completed an independent search under the 24-token limit.

## How much usable supervision did the 120B teacher give us?

The [120B deduction test](reports/cognition.md#does-the-120b-teacher-solve-the-controls) asks when changing a single clue should change a decision and when it should leave the decision alone. Each group requires four correct answers. With 768 tokens per question the teacher solved 67 of 96 new questions and 13 of 24 complete groups. It answered every finished question correctly. The other 29 timed out.

On the separate training split, 98 of 192 questions finished, including 12 complete groups. We can use 48 decisions from complete groups or [recover another 24](ACTIVATIONS.md#can-unfinished-teacher-groups-still-supply-useful-pairs) by keeping complete pairs from partial groups. All 72 answers came from the teacher. A matched control repeats 24 decisions that were already in the complete groups. The answer key would have given exactly the same labels on the complete groups, so we cannot isolate a benefit of teacher imitation from that comparison.

We trained all three variants on both student sizes. All six rank-eight fits passed checks that the original weights stayed unchanged. Retention must be measured separately after merging and exporting the edited weights.

We [reloaded the first paired edit at each size](reports/cognition.md#can-the-reloaded-student-reverse-only-the-right-decisions) and scored unseen clue structures with 24 tokens per reply. Each group requires a pair where a clue must reverse the decision and a pair where the same change must leave it alone.

| Size | Before /96 | Edited /96 | Kept | Lost | New | Reversals /24 | Stable /24 | Complete /24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3.22B | 20 | 32 | 7 | 13 | 25 | 3 | 6 | 0 |
| 1.96B | 21 | 29 | 10 | 11 | 19 | 1 | 6 | 0 |

The edit improved individual answers in four of six structural groups at each size. The exploratory 95% interval on the change was −6.25 to +31.25 percentage points for 3.22B and −5.21 to +18.75 for 1.96B. Neither edited file solved a complete group. The longer trials give each student the same 768-token limit used for the teacher.

## Can corrections fit inside a smaller deployment?

The 3.22B Q4 export stores half its feed-forward output projections at eight bits and half at five. We [repacked those 26 matrices](reports/cognition.md#can-unused-channel-slots-carry-a-correction) at lower precision. Four standalone models passed reload checks. Each occupies **1,858,489,248 bytes, down 13.30%**. Fitting the 256-channel blocks added 96 slots per layer, increasing physical parameters by 0.71% to 3,244,981,248.

The 96 channels selected for correction accounted for a median 11.11% of estimated activity-weighted error per layer. A random 96 accounted for 1.10%. The joint fit predicted a larger error reduction than fixing each selected channel independently in 25 of 26 layers. This estimate uses the same 65,536 positions as the fit, recorded on the original ancestor. We still need to see what survives on the trained model. The original file solved 67 reasoning pairs and won 23 games under the live deadline.

In [two CPU passes](reports/cognition.md#what-did-the-repacked-files-cost-to-run), peak resident memory fell from 3,050 MiB to about 2,440 MiB, a 20% drop. All five files ran the same 31-token request and generated 16 tokens. The original took 4.95 and 5.47 seconds. The joint correction took 5.14 and 5.34 seconds. These measurements under concurrent load give no clear speed advantage.

On [180 fresh short routes](reports/cognition.md#which-direct-answers-survive-repacking), the smaller file **with empty correction slots** answered 47 correctly, up from 38. It kept 31 and lost seven. It retained both complete three-start groups and added two. Its net gain of 5.00 percentage points had an exploratory 95% interval of 1.67 to 8.89 points, resampling 20 whole families. This panel was also used for the 3.43B precision comparisons. The model had three tokens to reply.

| Steps | Original /60 | Empty slots /60 | Kept | Lost | New |
|---|---:|---:|---:|---:|---:|
| Two | 16 | 26 | 16 | 0 | 10 |
| Four | 4 | 2 | 2 | 2 | 0 |
| Six | 18 | 19 | 13 | 5 | 6 |

The gain is concentrated on two-step problems. It occurred before adding any correction. A correction must outperform this control and protect the answers that repacking lost.

On the [24-token GPU tests](reports/cognition.md#can-a-smaller-file-still-use-the-same-tools), empty slots and random corrections each scored 96 routes against 81 for the original. Ranked and jointly fitted corrections each scored 85. They retained one or two more previous successes than the controls, but added only 11. None of the five models completed an autonomous search. With evidence supplied, the original and both targeted corrections each solved 13 of 24 tasks. Empty slots solved 15 and random corrections solved 16. The targeted corrections have yet to justify their use on this panel.

The ranked corrections scored 41 of 180. Against empty slots they kept 38, lost nine and gained three. Changing the question slightly tells us more. On the same tables, ask the student to change just the start, then just the stopping point. Count a set only when all three answers are right. On this [exploratory check](reports/cognition.md#does-repacking-preserve-responses-to-both-instructions), the original solved six sets. Empty slots solved eight but kept only three of the six. Ranked corrections solved five and kept four. No file solved all four questions when we also changed both instructions together.

The [separate activation experiment](reports/cognition.md#did-the-corrections-preserve-the-response-to-a-changed-premise) used 32 new pairs and the same partial work for both questions. Ranked corrections reduced error at sensitive positions by 0.264 percentage points compared with random corrections, with an exploratory 95% interval of 0.08 to 0.46. Joint corrections reduced it by 0.270 points, with an interval of 0.12 to 0.44. We verified that substituting the activation outputs exactly reproduced changing the weights.

The ordering reversed when the files answered independently. Joint corrections scored 41 of 180, keeping 30 original successes and losing eight. Random corrections scored 47, keeping 31 and losing seven. Ranked corrections also scored 41. Moving the internal probabilities closer on supplied work did not translate to preserving more of the answers.

## Does the way we group weights matter?

We [reordered the 9,216 feed-forward channels in each of 26 layers](reports/cognition.md#does-sorting-feed-forward-weights-help) of the 3.43B model directly, without Theta. All five orders passed the inverse and pre-compression output checks. A permutation by itself preserves linear separability. What changes is which weights share the same quantization scale.

Grouping the most active channels together **increased** activity-weighted reconstruction error by 15.61% on average. Distributing them across groups reduced it by 4.35%, with improvements in 24 of 26 layers. Shuffling units at random reduced it by 3.52%. The small difference between those two reductions is exploratory. We used one random seed.

All five files occupy 1,228,004,352 bytes each. The 42.8% reduction from the 2,146,507,680-byte Q4 reference comes from compression. Sorting saves no additional space. The question is whether it preserves [more of the original answers](reports/cognition.md#do-precision-choices-survive-a-single-user-export) at that size.

**The first answer test went in the opposite direction from the error measure.** On 180 repeated short routes, grouping by activation energy improved exact replies from 10 to 18. It kept six, lost four and added 12. All 18 were six-step questions. It solved no complete group of three starts. Of the 39 successes of the Q4 reference, aligned Q2 kept four and the energy order kept 11. The latter still lost 28 Q4 successes. This is a three-token CPU test on reused development families. It cannot establish general reasoning gains or match the teacher’s deliberation budget.

Grouping channels by similar output weights reduced activity-weighted error by 1.14% but scored eight exact replies. It kept five successes from aligned Q2 and gained three. The two ways of sorting shared only three correct replies. Weight error alone would have ranked them in the wrong order on this panel.

| Same 180 routes | Exact | Q4 successes kept /39 | Q4 successes lost | Complete triples /60 |
|---|---:|---:|---:|---:|
| Q4 reference | 39 | 39 | 0 | 2 |
| Aligned Q2 | 10 | 4 | 35 | 0 |
| Activation energy | 18 | 11 | 28 | 0 |
| Weight profiles | 8 | 2 | 37 | 0 |
| Dispersed energy | 11 | 4 | 35 | 0 |
| Random units | 2 | 0 | 39 | 0 |
| Whole blocks | 11 | 5 | 34 | 0 |

Shuffling intact 256-channel blocks recovered the original stored weights exactly after reversing the order. The runtime kept all ten aligned Q2 successes and added one. The order of the computation can matter even with identical stored values. Relative to this control, grouping by activation energy lost four successes and gained 11. The exploratory 95% interval for the gain in accuracy ran from 0.00 to 7.78 percentage points across 20 resampled families. None of the Q2 orders solved a complete three-start group.

Despite its low estimated error, the random ordering lost all ten correct replies from aligned Q2. Distributing the most active channels across groups kept seven, lost three and gained four. It preserved only four Q4 successes, tying the aligned count.

On 180 fresh questions, sorting by activation energy kept **10 of 42** Q4 successes, compared with four for aligned Q2. It scored 14 overall against 12 for aligned Q2, a difference of 1.11 percentage points with an exploratory 95% interval from −2.22 to +3.89. All 14 successes were at six steps.

There is a simple shortcut. Always choosing the first output from the final table scores 20 of 180. Using the requested table and ignoring the start scores 60. This limits what we can infer from isolated successes. On the [check that varies both instructions](reports/cognition.md#does-sorting-preserve-responses-to-both-instructions), the 3.43B Q4 model solved nine sets of three on the repeated questions and two on the fresh ones. Both aligned Q2 and activation sorting lost all of them. These overlapping sets are exploratory, and the test still gives only three reply tokens.

A separate precision edit upgraded four projections chosen by their effects on the answer. On 180 new questions, [the mapped edit](reports/cognition.md#do-precision-choices-survive-a-single-user-export) kept all 12 successes of aligned Q2 and added six. It retained seven of the Q4 file’s 42 successes. All 18 correct replies came from the six-step questions, with no complete group of three starts.

We then [let each layer choose its own order](ACTIVATIONS.md#should-every-layer-use-the-same-ordering) using 12 groups of three questions. Preserving the response to a changed starting letter favored grouping similar output weights in 19 of 26 layers. On 20 other families, the [combined weight edit](reports/cognition.md#can-each-layer-protect-the-effect-of-a-changed-premise) exactly matched the logits from the activation intervention. Both rollback checks passed.

The reconstruction gave 16 correct first tokens out of 180 against nine for aligned Q2, 13 for minimizing total output error and seven after shuffling assignments. The proposed edit kept eight, lost one and added eight. Fifteen of its 16 successes came at six steps. No policy solved a complete three-start group. The scores use weights decoded into BF16 and must be checked separately on the exported files.

The exported layer-by-layer order gave 17 correct CPU answers on the repeated panel against ten for aligned Q2. It retained eight, lost two and gained nine. It kept eight of 39 Q4 successes. Sixteen successes came at six steps. It lost every Q4 set that required both instructions. The two control exports scored 11 for minimizing total output error and five after shuffling assignments.

On 180 fresh CPU questions, the per-layer order scored 17 against 12 for aligned Q2, 14 for the whole-block shuffle, seven for minimizing absolute error and one for shuffling the layer choices. It kept nine of 42 Q4 successes and lost 33. All 17 came at six steps. The difference from aligned Q2 was 2.78 percentage points with an exploratory 95% interval of −0.56 to +6.11. The whole-block shuffle and activation energy tied at 14 but shared only six successes.

On the [separate GPU test](reports/cognition.md#how-much-survives-deployment), sorting every layer by activation energy scored 76 of 288 routes against 73 for aligned Q2. It lost 32 aligned successes and added 35. Reading with the evidence supplied fell from 20 of 24 to 12, losing eight and gaining none. Grouping similar output weights scored 49 routes and 19 reading tasks. Neither order solved an independent research task with the short deadline.

## What survived the 1.96B cut in live use?

The smaller Q4 file kept eight of the larger student’s 67 successful pairs and gained one coordinate pair. It lost 59 pairs, including 56 the teacher also solved. The change in overall pair accuracy was −51.79 percentage points. The exploratory 95% interval from 2,000 resamples of the 112 pairs was −61.61 to −41.96 points. These fresh questions were generated separately from the previous replay. The two panels had the same total scores but different losses and gains.

| Fresh test | 120B | 3.22B deadline | 1.96B deadline |
|---|---:|---:|---:|
| Correct replies /224 | 196 | 147 | 34 |
| Unfinished replies /224 | 26 | 1 | 16 |
| Correct pairs /112 | 95 | 67 | 9 |
| Same pairs as teacher /95 | 95 | 64 | 9 |
| Games with two legal moves /24 | 24 | 24 | 6 |
| Games won /24 | 24 | 23 | 0 |
| Text parameters | – | 3,221,978,112 | 1,956,805,632 |
| Q4 file, bytes | – | 2,143,632,288 | 1,255,136,160 |
| GPU buffers, MiB | – | 3,961 | 3,097 |
| Generation calls, seconds | 1,044.0 | 437.4 | 262.6 |

The smaller student saved 41.45% of the file bytes and 21.81% of the reported GPU buffers. Timings are single observations on the GB10. The teacher used its native decoding policy, tokenizer and batching with the same 768-token limit. Failed games can end early and reduce total generation time. All student figures measure independent runs of standalone files. See the [matched comparisons and game stages](reports/cognition.md#does-reserving-the-answer-work-on-fresh-questions).

Ordinary generation gave the 1.96B file zero correct individual replies. The deadline cut unfinished replies from 218 to 16. It recovered seven coordinate pairs, one ordering pair and one correction pair. Of the 86 teacher pairs still missing, 84 included a completed wrong answer. In 17 games it made a legal first move and then gave an invalid second move.

### Did restoring the most sensitive layers help?

We [changed one premise while keeping the partial work fixed](reports/cognition.md#where-does-compression-change-the-response-to-a-premise). On each of 16 new pairs we asked how closely the 1.96B model followed the change in the larger student’s next-token predictions. We restored layers 13, 11, 10 and 16 together, selected by testing each layer separately on eight earlier pairs. Temporary changes to block outputs gave exactly the same logits as changing the weights. The source model passed rollback checks.

| Temporary restoration | Error on new pairs | Pairs improved /16 |
|---|---:|---:|
| None | 0.02811 | – |
| Four selected | 0.02410 | 10 |
| Four weak | 0.02317 | 12 |
| Four random | 0.02744 | 13 |

The selected layers improved the average response, mostly in ordering problems. We found no clear advantage over either control. For the weak group, the four separate changes on the discovery pairs summed to a slight worsening of 0.00011. Restored together, they reduced error by 0.00232. The scoring rule itself can contribute to this mismatch. On [16 more pairs](reports/cognition.md#do-the-four-restorations-combine-as-expected), adding the four selected changes to the vocabulary scores before measuring error predicted a worsening of 1.143 points on a 100-point scale. Restoring them together improved the score by only 0.011 points. Restoring four weak sites together improved it by 0.300 points. The scoring rule alone cannot explain the mismatch. Individual effects did not identify a reliable group to restore.

The restored blocks increase model size. We then [trained four fixed-size edits](reports/cognition.md#did-the-fixed-size-edit-recover-the-response-to-a-changed-premise) on the same 48 pairs and checked each merged model after reloading it. Every model retained 1,956,805,632 text parameters and 3,913,638,624 bytes of BF16 weights. The training target was the larger student’s next-token probabilities. The paired objective added a penalty for failing to distinguish the two premises.

| Update on 16 other pairs | Mean distribution distance | Error at sensitive positions | Pairs with lower distance | Pairs with lower premise error |
|---|---:|---:|---:|---:|
| Original | 0.14205 | 0.02108 | – | – |
| Paired on selected layers | 0.11609 | 0.02127 | 16 | 7 |
| Ordinary on selected layers | 0.11527 | 0.02104 | 16 | 8 |
| Paired on weak layers | 0.12333 | 0.01932 | 14 | 9 |
| Paired on random layers | 0.11733 | 0.02031 | 16 | 6 |

The paired update on selected layers moved predictions closer to the larger model on all 16 pairs. On nine of them the error in responding to a changed premise did not improve. None of the four updates showed a clear improvement in that error, and the selected layers showed no advantage over either control. This is a test of how the model uses supplied partial work. The separate deployment tests measure independent generation.

We [reloaded the paired edit in Q4](reports/cognition.md#what-survives-the-conditional-update-after-q4-export). At the same deadline, both versions solved nine of 112 pairs and won zero games. The edit kept only three of the original nine pairs, lost six and gained six. It still missed 86 of the teacher’s 95 successes. On the short tool test it lost five of the original 12 successful routes and gained none.

## What changed in the live test?

The [fresh panel](reports/cognition.md#does-reserving-the-answer-work-on-fresh-questions) uses two independent launches of the same Q4 file. If the model is still working after 741 tokens, the controller supplies three tokens to open the answer field and allows up to 24 tokens for the answer. It has no access to the answer key, the teacher or future tokens.

| Measure | Ordinary | Live deadline |
|---|---:|---:|
| Correct replies /224 | 84 | 147 |
| Unfinished replies /224 | 122 | 1 |
| Both replies correct /112 | 33 | 67 |
| Games reaching two legal tests /24 | 0 | 24 |
| Games won /24 | 0 | 23 |
| Generated and inserted tokens | 164,430 | 191,060 |
| Question calls, seconds | 342.4 | 333.6 |
| Game calls, seconds | 41.3 | 103.8 |
| GPU buffers, MiB | 3,961 | 3,961 |

The deadline recovered 63 correct replies from the 122 timeouts. Every previously correct reply stayed correct. The gain of 34 pairs has an exploratory 95% interval of +22.32 to +38.39 percentage points. Of those 34 gains, 15 involved corrections and 12 involved ordering. Logic stayed at 0 of 16 and riddles at 1 of 16.

The [logic check](reports/cognition.md#why-do-logic-decisions-still-fail) shows why the deadline alone falls short. All 32 questions originally timed out. With a deadline, the model named one of the candidates in 31 replies and got six right. It changed names in ten of the 15 pairs where both responses were legal. It never gave two correct answers in a pair. A follow-up changes one name under two conditions to test whether the student can tell when the change matters.

**The first logic map failed to replicate.** For the 3.22B student, layers 21, 0, 22 and 2 had the largest average effect on the discovery set. After accounting for the stable condition, that average fell from +0.0449 to −0.0213 logit units on separate structures. Only two of six structural groups gave a positive effect. The layers selected for weak effects averaged +0.0247 on replication. We have no evidence yet that the chosen sites are better places to teach this skill. The [weight comparison](ACTIVATIONS.md#can-a-teachers-decision-changes-survive-a-four-matrix-edit) keeps all three selections fixed.

In ordinary play 23 games timed out before the first move and one before the second. With a deadline the model made two legal tests in every game. It then had to infer the remaining mapping and choose a three-button sequence. The two runs took 383.7 and 437.4 seconds of generation. Playing through the games required more turns. The timings are single observations on the GB10. Some CPU work on conversions overlapped the ordinary run.

## How much of the teacher’s reasoning did the deadline recover?

With the same cap, the 120B teacher got 196 of 224 replies right and solved 95 complete pairs. It left 26 individual replies unfinished. The teacher won all 24 games. The 3.22B student won 23 under the deadline and lost one after two legal tests. We can only measure retention of successes it demonstrated under this policy.

The 3.22B export [matched 32 teacher successes](reports/cognition.md#which-fresh-teacher-successes-did-the-deadline-recover) before the deadline and 64 with it. Of the 34 pairs gained, 32 recovered teacher successes. The other two were grid rules the teacher missed. Counting all 67 student successes as matches would overstate retention by three.

| Skill | Teacher /16 | Also solved without deadline | Also solved with deadline | Still missing |
|---|---:|---:|---:|---:|
| Arithmetic | 16 | 14 | 16 | 0 |
| Ordering | 16 | 2 | 14 | 2 |
| Coordinates | 16 | 14 | 15 | 1 |
| Corrections | 16 | 1 | 16 | 0 |
| Logic | 14 | 0 | 0 | 14 |
| Riddles | 14 | 1 | 1 | 13 |
| Grid rule | 3 | 0 | 2 | 1 |
| Total | 95 | 32 | 64 | 31 |

Every one of the 31 missing teacher pairs had at least one completed incorrect answer. The deadline fixed many timeouts, but the student still solved only one of the teacher’s 28 logic and riddle successes. The logic intervention targets this gap. Corrections here use supplied evidence. These scores cannot establish independent research or tool use.

## What did the earlier tests show?

Cutting the Q4 file from 2.14 GB to 1.26 GB cost most of the model’s route successes. The best of five smaller files solved 32 of 288 routes against 81 for the source. On the original 112 pairs, reserving the last 27 tokens in offline replay raised the 3.22B model from 41 to 67. The 3.43B file rose from 28 to 71. The teacher solved 96 on that panel. The identical 67 totals on the original and fresh panels cover different questions.

In native precision with ordinary generation, training took the 3.43B model from 22 to 39 correct reasoning pairs out of 112. The narrower 3.22B model solved 41 after the same training. The 120B teacher solved 96. Most of the measured improvement came with training. Neither student solved a complete logic pair, a riddle pair or a game.

Reordering the same 2.45B student before Q4 export changed which research decisions it could solve. With the original instructions and an example, the starting order solved 8 of 24. Grouping channels by their response to a changed premise gave 14. Grouping by activation energy gave just one. None of these orders preserved the larger model’s ability to reverse a decision under new conditions.

The strongest route result with one pass held up after export to a 1.55 GB file. The 2.45B student solved 271 of 288 routes in Q4, against 273 in native BF16 and 288 for the deliberating 120B teacher. The research result did not survive. With shorter tool instructions and a final-answer example, the exported student made three correct decisions out of 24, down from 18 before export. The native student also failed all 112 unrelated question pairs in deliberation mode. These results do not justify a larger training rental.

## What did the 41% file reduction cost?

The [case-by-case comparison](reports/cognition.md#which-correct-decisions-survived-the-smaller-file) follows the first 3.22B file through five attempts at 1.96B. Each run allows 24 tokens per response. Routes require following a sequence of mappings. Reading supplies the necessary evidence. Every model in this table failed all 24 independent research decisions under the original instructions. This source cannot show preservation of successful autonomous research.

| Q4 model | File GB | Routes /288 | Of source’s 81 kept | Lost | New | Reading /24 | Reasoning pairs /112 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starting 3.22B | 2.144 | 81 | 81 | 0 | 0 | 13 | 4 |
| 1.96B question calibration | 1.255 | 32 | 11 | 70 | 21 | 12 | 1 |
| Generated positions | 1.255 | 17 | 9 | 72 | 8 | 2 | 2 |
| Mixed | 1.255 | 12 | 4 | 77 | 8 | 3 | 2 |
| Mixed with local refit | 1.255 | 18 | 6 | 75 | 12 | 7 | 1 |
| Mixed with reference states | 1.255 | 13 | 4 | 77 | 9 | 4 | 2 |

Even the best route total hides extensive turnover. The question-calibrated model kept just 11 of 81 original routes. It kept seven of 13 reading successes and gained five different ones. Under the same 24-slot tool setup the reported GPU buffers fell from 3,338 to 2,473 MiB. This is a 41.4% smaller file and a 25.9% reduction in the measured buffers. Neither figure demonstrates preserved intelligence.

The [two sequential refits](reports/cognition.md#can-later-layers-compensate-for-earlier-compression) changed only the output projections of the mixed model. Both passed the independent reload and rollback checks. On 32 new pairs, matching the reference model’s internal responses reduced the average next-token distance after the question from 0.313 to 0.102. After a supplied working prefix it increased from 0.134 to 0.143. When asked to rank two candidate answers, the initial model preferred the correct answer on both members of six pairs. The local refit managed two and the reference-state refit four. Closer predictions at the end of the prompt were a poor guide to this decision.

**The smaller file saved 41.45% of the bytes and lost 58 of 67 reasoning successes.** In the [matched offline replay](reports/cognition.md#which-pairs-did-compression-lose-under-the-same-offline-deadline), the mixed 1.96B export kept nine pairs and gained none compared with its 3.22B source. The 120B teacher also solved 56 of the 58 lost pairs. The change in accuracy was −51.79 percentage points with an exploratory 95% interval from −60.71 to −42.86.

Extra thinking time did not rescue the 1.96B mixed model. With 768 tokens it solved zero of 112 reasoning pairs, losing all 41 successes of the source. Both models lost all 24 games the teacher won. The smaller model reached the 741-token deadline on 216 of 224 questions. Reserving the last 27 tokens for the answer in offline replay recovered two ordering pairs and seven coordinate pairs. It still missed 87 of the teacher’s 96 successes, compared with 31 misses for the source under the same replay. These results apply to the mixed variant. The five variants have only been compared together at the short deadline.

We are also testing whether the [same storage budget](reports/cognition.md#can-full-width-do-better-at-the-same-file-size) can buy better decisions if we keep all the channels but store individual weights with fewer bits. The reference for that test is the trained 3.43B checkpoint. It has a different starting score from the 3.22B model.

The [first precision experiment](reports/cognition.md#which-projections-should-get-four-bits) found a repeatable effect on token scores. We tried higher precision at each of 26 feed-forward outputs and chose layers 4, 6, 10 and 11 on 12 training families. On 20 other families, the four changes together improved the correct letter’s advantage over the alternatives by 0.207 logit units. The random choice changed it by −0.063 and the four weakest by +0.003. Temporary changes to the activations and direct edits to the weights agreed. Both rollback checks passed.

The mapped edit got 19 of 180 first tokens right, against nine before the edit, seven for random placement and 11 for weak placement. All four versions failed to get every start right on even one of the 60 triples. These are first-token tests with the quantized weights decoded into BF16. The teacher solved all 180 tasks with deliberation. The result suggests where precision can matter, but it falls far short of conserving the ability to follow the route.

The [actual GGUF export](reports/cognition.md#do-precision-choices-survive-a-single-user-export) kept all ten of the Q2 file’s correct answers and gained eight on the same 180 routes. Both files finished all replies. Restoring four projections added 26,542,080 bytes and raised exact answers from 10 to 18. An exploratory interval for the increase spans +2.22 to +6.67 percentage points across 20 families.

Seventeen of the 18 successes were at the last step in the prompt. The edited model answered two distinct starting letters correctly in only one of 60 groups. It never answered even two requested depths correctly for the same start. These checks allow for the possibility that it guessed from the final table. The result gives no evidence of reliable multi-step reasoning. The equal-size comparison gave eight correct routes to random placement, 13 to weak placement and 18 to mapped placement. The difference between mapped and weak was +2.78 percentage points with an exploratory 95% interval from 0.00 to +5.56. All three failed every group requiring three correct starts. With the calibration shuffled, Q2 got 11 right against ten for the aligned calibration. Moving to aligned kept only four of those 11. The new 180 routes remain a separate check.

The full 3.43B Q4 reference solved 39 routes under the same three-token limit. The mapped file was 41.55% smaller but kept only seven of those 39 successes. It lost 32 and gained 11. All seven retained successes were six-step routes. Of the eight answers gained by restoring the four projections to Q2, only three recovered a Q4 success. The two files have the same parameter count. This test isolates an aggressive precision change under a very short deadline.

The [answer deadline](#when-does-the-student-have-enough-information-to-answer) is a separate change to inference. A longer route comparison will use the same 288 questions with the teacher’s 768-token cap. It will track losses against the source on identical cases. These are reused tasks.

## When does the student have enough information to answer?

We [compared the two versions of each problem](reports/cognition.md#can-the-same-unfinished-work-support-a-final-answer) using the first 3.22B Q4 file. In the standard run, 111 questions reached a final response and 113 ran out of time. Each unfinished reply was still in the working field at 741 tokens. We then supplied three fixed tokens to open the answer field and allowed up to 24 answer tokens. We kept the other 111 replies unchanged.

**The model answered 52 of the 113 unfinished questions correctly.** It gained 26 complete pairs and lost none. The net gain was 23.21 percentage points with an exploratory 95% interval of 15.18 to 31.25. Keeping all previously finished replies protected their scores by design. We spent additional computation to run the replay and measured the live cost separately above.

| Skill | Ordinary /16 | Replay /16 | Teacher /16 | Teacher pairs still missing |
|---|---:|---:|---:|---:|
| Arithmetic | 15 | 16 | 16 | 0 |
| Ordering | 3 | 15 | 16 | 1 |
| Coordinates | 15 | 15 | 16 | 1 |
| Corrections | 3 | 12 | 16 | 4 |
| Logic | 0 | 0 | 15 | 15 |
| Riddles | 2 | 4 | 14 | 10 |
| Grid rule | 3 | 5 | 3 | 0 |

The Q4 model still missed 31 teacher successes. Logic and riddles account for 25. It solved two grid rules the teacher missed. The ordinary Q4 model failed all 24 games, and the replay did not test them. The [live test](ACTIVATIONS.md#can-an-answer-deadline-work-in-a-live-deployment) uses independent generations and includes games.

### Does the advantage of the narrower file hold up?

The two files switched places under the answer deadline. In ordinary generation the smaller file gained 17 pairs and lost four relative to the wider file. The difference was +11.61 percentage points with an exploratory 95% interval of +3.57 to +19.64. With the deadline, the smaller file gained five and lost nine. The difference was −3.57 points with an interval of −9.82 to +2.68. The replay does not establish a winner or equivalence. Both files ran at 12 slots with the same native token sequences.

| Q4 file | Ordinary pairs | Ordinary timeouts /224 | Replay pairs | Teacher pairs kept in replay /96 | Games in original /24 | Ordinary seconds | GPU buffers MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3.43B | 28 | 128 | 71 | 69 | 0 | 382 | 3,967 |
| 3.22B | 41 | 113 | 67 | 65 | 0 | 381 | 3,961 |

The 3.43B model had 133 replies still working at token 741. Five of those would have been correct without intervention. It kept those five and added 79 correct answers among the 128 original timeouts. The replay solved four logic pairs, up from zero, but still missed 11 of the 15 that the teacher solved. Both models used extra computation for these offline checks. Timings above include only the ordinary question and game calls.

### Can we change the answer by changing the work?

Both versions of 105 pairs were still working after 384 tokens. On those same pairs [asking for an answer](reports/cognition.md#when-does-the-model-have-a-usable-answer) at zero, 96 and 384 working tokens gave four, six and 56 complete successes. The ordinary run finished 38 of those pairs correctly within 768 tokens.

Of the 56 pairs solved at 384, [exchanging the two working prefixes](reports/cognition.md#can-the-paired-work-reverse-two-correct-answers) caused both answers to reverse on 53. The recipient question stayed fixed. Using work from another pair of the same skill did this eight times, all on binary corrections. On arithmetic, all 16 pairs reversed with paired work and none with unrelated work. This establishes a dependence on the generated text. That text may already contain the answer. Locating the internal computation and preserving it through a weight edit remain open problems.

The 3.43B file had 95 pairs still working at 384 tokens. Its own work solved 50. Of those 50, swapping the paired work reversed 41 and unrelated work reversed nine. The test uses the same questions and selects a different set of open replies for each model. Among 66 identical-input comparisons at 96 tokens in this file, two changed outcome category. Different batching or cache state can affect the result. No identical-input changes were observed among the eight repeats at 384.

The [next intervention](ACTIVATIONS.md#which-layers-carry-a-changed-working-prefix-into-the-answer) uses 48 new pairs and supplies only the shared leading digits of the response. It swaps internal outputs in the answer field and separately checks whether the number already appeared in the work.

### Did the smaller student read a printed answer?

We [swapped attention outputs](reports/cognition.md#which-layers-carry-a-changed-working-prefix-into-the-answer) between two versions of the working text, keeping the question fixed. The late attention layers had the strongest effect on the first panel. On the second panel, swapping layers 18–25 reduced preference for the correct final digit by 24.55 logit units in the 3.22B student and 20.07 in the 1.96B model.

This was a reading test with substantial help. The 1.96B model preferred the correct final digit in 67 of 68 cases when given the larger student’s work and the common leading digits. The complete answer already appeared in 64 of those working texts. These scores cannot tell us whether the smaller model can perform the calculation or generate the answer without help. We then [changed the printed answer itself](reports/cognition.md#does-a-printed-answer-drive-the-final-decision) and asked for the entire answer without supplying any leading digits.

On two new panels, 70 of 96 questions met both conditions. The 3.22B model was still working at token 384 and had already written the correct number in full. Both models read that same text. We restricted the controlled comparison to 45 cases where we could also change the same number of unrelated digits.

| Whole answer on the matched cases | 3.22B | 1.96B |
|---|---:|---:|
| Correct with original work | 45/45 | 45/45 |
| Correct after changing unrelated digits | 45/45 | 45/45 |
| Correct after replacing the printed answer | 1/45 | 1/45 |
| Switched to the substituted wrong number | 44/45 | 44/45 |

The two readers switched on exactly the same questions. In a separate check that supplied the common leading digits, swapping late attention outputs at the answer positions reproduced nearly the entire effect on the final digit’s score. Swapping early attention outputs had little effect. This identifies a pathway for reading an answer already in the work. It gives no assurance the calculation survived narrowing. The fixed-size training comparison targets an earlier stage of generation.

### What did quantization change?

The [native and Q4 versions](reports/cognition.md#which-successes-survive-the-change-in-width-or-format) each solved 41 pairs in ordinary deliberation. Only 35 were the same. Q4 lost six teacher successes and gained five others plus one extra grid rule. The 2,143,632,288-byte file used 3,961 MiB in reported GPU buffers at 12 slots. The ordinary question and game calls took 381 seconds on the GB10. Export changed the runtime as well as the weight precision.

## What did the original model lose?

The [checkpoint comparison](reports/cognition.md#where-does-reasoning-change-along-the-compression-path) gives each model the same 768-token limit. A pair requires both versions of a problem to be correct. A reply that reaches the limit fails. Empty counts completed replies without a final answer. We ran the unedited 3B reference after seeing the smaller student struggle.

| Checkpoint | Correct /224 | Empty | Limit | Pairs /112 | Teacher pairs lost | Games /24 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 197 | 0 | 25 | 96 | – | 24 |
| Unedited Ministral, 3.43B text parameters | 71 | 0 | 151 | 22 | 74 | 0 |
| Matched training, 3.43B | 100 | 0 | 112 | 39 | 57 | 0 |
| First 3.22B export | 98 | 0 | 113 | 41 | 55 | 0 |
| 2.45B before route training | 25 | 102 | 65 | 10 | 86 | 0 |
| 2.45B after relabeled route training | 5 | 163 | 39 | 0 | 96 | 0 |

The unedited model answered 71 of its 73 completed questions correctly, but the other 151 questions exhausted the budget. That ratio depends on which problems it finishes. The first 3.22B export solved 41 pairs, including all 16 arithmetic pairs and all 16 coordinate pairs. It gained 20 pairs and lost one relative to the unedited model. The [net gain in complete pairs](reports/cognition.md#did-the-first-export-solve-questions-the-original-could-not-finish) was 16.96 percentage points, with an exploratory 95% interval of 9.82 to 25.00. Of its 37 new individual successes, 35 had previously run out of time. It also lost ten individual successes, nine of which hit the limit. The first export changed both width and training.

### How much did narrowing contribute?

The equally trained 3.43B control gained 19 pairs and lost two against the original model. The [two trained models](reports/cognition.md#which-successes-survive-the-change-in-width-or-format) saw the same 1,947 demonstrations in the same order. Both used the full attention update. The narrower one also used 65,536 tokens to select and refit its feed-forward channels. We added the control after seeing the first result.

They shared 36 successes. Narrowing gained five pairs and lost three, a net +1.79 percentage points with an exploratory 95% interval of −2.68 to +6.25. The narrower model answered two fewer individual questions correctly. All 15 newly correct individual replies had timed out in the full-width run, and 16 of its 17 lost successes timed out in the narrower run. These data show no clear advantage from narrowing. They also leave room for a loss.

On the [teacher’s 96 successful pairs](reports/cognition.md#how-much-of-the-reasoning-gap-is-unfinished-work), 46 of the 55 misses by the 3.22B model involved only timeouts. Nine included a completed error, eight of them on riddles. Even fixing every unfinished response while preserving the completed ones would recover at most 87 teacher successes. The corresponding ceiling was 86 at full width after training and 94 before training. Those are bounds. We will [measure what extra time buys](ACTIVATIONS.md#would-more-time-recover-the-missing-teacher-successes) in a separate 2,048-token run.

Neither trained width solved a complete logic or riddle pair. The teacher solved 15 of 16 logic pairs, 14 of 16 riddle pairs and all 24 games. The 3.22B export lost 55 of the 120B teacher’s successes. The later 2.45B transplant kept only ten of the 41 pairs, after several changes to training and width. Following the route edit, the smaller model lost all ten pairs it previously solved. None of those ten losses can be attributed to Q4. The models in this comparison all ran before GGUF conversion.

The first 3.22B export has 6.04% fewer parameters than the equally trained 3.43B control. The actual Q4 files are 2,143,632,288 and 2,146,507,680 bytes. That saves only 0.13%. The converter could not apply its usual 256-value blocks to the 8,352-column matrices. It stored 13 feed-forward output matrices in Q5_0 and 13 in Q8_0. We need to choose widths with the actual deployment format in mind.

### What changed when we calibrated on generated work?

We [narrowed the 3.22B export directly](reports/cognition.md#which-activations-should-guide-a-smaller-deployment), before later search and route training. For each width we compared the same number of positions at the end of the prompt and at the start of the model’s own generated work. The two measurements below compare the complete next-token distribution of the saved student with that of the 3.22B model. Lower is closer.

| Parameters | Q4 file bytes | Calibration | After question | After supplied prefix |
|---|---:|---|---:|---:|
| 2.45B | 1,552,260,000 | Questions | 0.1900 | 0.2015 |
| 2.45B | 1,552,260,000 | Generated positions | 0.5142 | 0.0874 |
| 2.45B | 1,552,260,000 | Mixed | 0.1603 | 0.0874 |
| 1.96B | 1,255,136,160 | Questions | 0.2427 | 0.3838 |
| 1.96B | 1,255,136,160 | Generated positions | 0.6340 | 0.2280 |
| 1.96B | 1,255,136,160 | Mixed | 0.3279 | 0.1988 |

At both sizes, calibrating on generated positions was closer on 14 of 16 pairs after a supplied working prefix and farther away on all 16 pairs after the question. The two widths share the same 32 questions. All six BF16 edits matched the corresponding temporary substitutions. The 1.96B export used 41.4% fewer file bytes than the starting Q4 model.

We reproduced both original 1.96B edits exactly, then [gave the two sets of positions equal weight](reports/cognition.md#does-combining-the-positions-help-at-both-points). Compared with using questions alone, the 2.45B mixed edit came closer at both points on 12 of 16 pairs. The 1.96B mixed edit came closer after a supplied prefix on 14 of 16 pairs but farther away on all 16 at the end of the question. This follow-up used more distinct positions. These BF16 measurements cannot tell us whether a model can start and finish the solution independently. We [test that separately in Q4](reports/cognition.md#can-the-smaller-files-answer-without-a-supplied-prefix).

With 24 tokens per answer, the Q4 source solved four of 112 pairs, all grid rules. The 2.45B file calibrated on generated positions kept those four and gained one ordering pair and one correction pair. It missed 14 of the 19 pairs the 120B teacher solved under the same limit. Its route score fell from 81 to 51 out of 288. Mixed calibration gave five pairs and 45 routes despite bringing predictions closer at the end of the question.

At 1.96B, none of the three files solved more than two pairs. The mixed edit kept just one of the four grid rules. The source and all six smaller files failed every game and every independent research decision. The source solved 13 of 24 reading controls when given the evidence. At 1.96B the question, generated and mixed edits solved 12, two and three respectively. A smaller average prediction error after a supplied prefix was a poor guide to which model could read the evidence. The 768-token comparison is separate.

## Can we transfer a larger model’s response to a changed premise?

In [the new test](reports/cognition.md#does-the-student-learn-when-a-change-should-alter-the-decision), changing one digit must reverse one answer and leave another alone. We repeat each group using different answer letters. Out of 128 groups, the 14B donor got all eight answers right on 51 and the starting 2.45B student on nine. The 14B donor got zero of 32 groups right on an entry rule. The wording states a necessary condition without explicitly saying it is sufficient. We are treating that part as provisional.

The [first transfer](reports/cognition.md#does-the-transferred-effect-help-on-other-tasks) fit the 14B model’s relative preference for A versus B. Mean absolute error on the effect of an attention swap fell from 1.108 to 0.348 logits. The exported model gave only 306 valid replies in 1,024 attempts, down from 911, and solved zero complete groups. Adding the intervention loss produced 273 valid replies and zero complete groups. Its error was 0.350, almost identical to the 0.352 obtained by predicting no change on any prompt. This objective could reward improving the relative odds of two letters even if the student preferred a third token over both.

We then rewarded placing probability on either valid option during training. No model had a constraint on its output at test time. The follow-up reached 20 complete groups, gaining 13 and losing two against the starting student. That is +8.59 percentage points, with an exploratory 95% interval of +3.12 to +14.84. All 1,024 replies used a valid letter.

| Training signal with option loss | Complete groups /128 | Sum /32 | Correction /32 | Entry /32 | Difference /32 |
|---|---:|---:|---:|---:|---:|
| Starting student before this training | 9 | 0 | 2 | 0 | 7 |
| Options alone | 0 | 0 | 0 | 0 | 0 |
| Student’s own scores | 13 | 0 | 2 | 0 | 11 |
| 14B scores | 20 | 0 | 7 | 0 | 13 |
| 14B scores and swaps | 19 | 0 | 6 | 0 | 13 |
| 14B scores and mispaired swaps | 17 | 0 | 4 | 0 | 13 |

**The format check mattered. The additional value of the 14B donor remains uncertain.** The format-only control gave 1,024 valid replies but failed every complete group. Relative to self-training, the ordinary donor fit gained 12 groups and lost five. Its 95% interval ran from −0.78 to +11.72 percentage points. All 19 groups solved after learning from activation swaps were also solved by the ordinary donor fit. The best student missed 33 complete groups solved by the 14B model. A separate [entry rule comparison](reports/cognition.md#what-if-the-access-rule-is-explicit-in-both-directions) makes the cutoff explicit and then reverses it. All these follow-ups use the same development problems.

[Independent research](reports/cognition.md#which-independent-research-decisions-survive-the-decision-training) gave a different ranking. The student trained on scores and swaps solved eight of 24 decisions, including all four the starting student solved. Ordinary and mispaired training solved three each. The option-only control solved eleven and retrieved both records on 17, the most of these students. Yet it solved zero of 128 two-alphabet decision groups and kept only five of the direct teacher’s 16 research successes. The tool result alone does not establish that the 14B model transferred a reasoning skill.

**How much survived in the 1.55 GB files?** The ordinary 14B fit kept 10 of its 20 complete groups and picked up two new ones. The Q4 starting student solved eight groups, self-training seven, matched swaps eleven and mispaired swaps eight. The ordinary fit’s advantage over the starting file was 3.12 percentage points, with an exploratory 95% interval from −0.78 to +7.81. On independent research decisions the same edit improved from four to eight out of 24. On unrelated direct reasoning it fell from nine to eight pairs out of 112 and lost the only game the starting file won. This comparison used direct answers throughout. The 41-pair result above allowed deliberation.

### Does a larger teacher make more reliable decisions?

The answer changed with the [choice of letters](reports/cognition.md#did-the-reference-models-use-the-requested-letters). In direct mode the 120B teacher solved 68 of the 128 groups with A/B and 39 with X/Y. The 14B donor solved 59 and 57 respectively. Requiring both alphabets left 32 groups for the teacher and 51 for the donor. The 120B model replied N on 107 X/Y questions, including 105 of the 236 where Y meant no. We counted all 107 as failures. The 8B model exhausted the eight-token limit on 1,002 of 1,024 questions. These short tests are sensitive to the format and time allowed.

Both larger models used valid letters on all 512 replies in a [fresh panel](reports/cognition.md#do-the-reordered-files-solve-fresh-decisions) with crate corrections, seat reservations and A/B and K/L choices. Across 64 groups the teachers shared nine successes. The 120B solved eight more that the 14B missed and lost four the 14B solved. The net difference was +6.25 percentage points with an exploratory 95% interval of −3.12 to +17.19. New wording and tasks changed alongside the alphabet. We cannot attribute the difference to any one of them.

### What happens when we put related channels together?

We [reordered the same 2.45B model](reports/cognition.md#can-reordering-channels-protect-reasoning-during-compression) four ways before quantization. All four inverse permutations restored the original parameters exactly after reload. On 36 separate groups, exchanging the 256 channels most responsive to the changed premise gave a mean decision-specific effect of −0.021 logits. Exchanging 256 random channels gave −0.014. The intervention offers little evidence that the first set controls the decision. We also [inspect the exported weights](reports/cognition.md#did-the-q4-blocks-themselves-change) and test each file independently.

On the same GGUF engine all five BF16 orders solved 19 of 128 development groups. The initial native run used a different engine and solved 20. With Q4 the original order solved 12 and the two activation rankings solved 16 and 18. The random ordering solved five. All these files occupy 1,552,260,000 bytes. The group scores alone give a misleading picture of transfer.

On the [independent tool check](reports/cognition.md#which-teacher-decisions-survive-under-the-same-instructions), ranking by response to a changed premise kept all eight baseline successes and gained six. It retrieved both sources on 17 attempts, up from ten. Only nine of the 17 decisions solved by the 120B reference under the same instructions were retained. On routes the edit lost 19 and gained 11. The ranking also depended on the instructions. With compact wording and no example, a single random permutation retrieved both records on all 24 attempts and solved 23, compared with 14 for the interaction ranking. These are reused exhibits and one random seed.

Moving whole quantization blocks preserved the contents of all 236 tensors after reversing the order, yet changed six of 1,024 earlier Q4 replies. Regrouping individual channels changed 63 to 85. Across the five BF16 orders and their five Q4 files, no model solved a complete reversal under both alphabets in the 64-group panel.

**Did the tool decisions follow a numerical change?** We [changed the cutoff](reports/cognition.md#does-the-decision-follow-a-changed-cutoff) from 7.0 to 6.5 and 7.5 on the same exhibits. Success requires both directions of the comparison at both thresholds with both citations. With compact instructions the random order passed ten of 12 exhibits. With the original instructions and example it passed zero. The energy ordering obtained both records in all 48 compact attempts but passed zero complete exhibits even with the records supplied. This separates successful lookup from reliably using the result. The test reuses the same sources and wordings, and cannot establish transfer to new research topics.

### Did better supervision teach the missing reversals?

The original Q4 file solved 35 of the 64 stable comparisons under both alphabets and zero reversals. The 120B teacher solved 39 stable comparisons and 22 reversals. We used the [known relationships between training questions](reports/cognition.md#does-knowing-which-answers-should-change-help-transfer) to interpret the 14B model’s scores. This increased correct training assignments from 456 to 542 out of 576 and fully correct training groups from 66 to 127 out of 144. Knowing which questions should have opposite answers supplies extra information.

We gave the same student six trainable attention projections with identical training budgets, once with each set of assignments. [Both reloaded students](reports/cognition.md#can-the-student-reverse-its-answer-on-its-own) solved 22 of 128 earlier groups and just one of 64 follow-up groups. Each missed 16 of the teacher’s 17 successes. The two students solved different follow-up groups. We had inspected this panel before designing the new method, so it now serves as development data.

The self-trained control solved 14 earlier groups and zero follow-up groups. Training on verified answers gave 16 earlier groups and four follow-up groups. It solved eight reversals on the follow-up panel against one for each 14B fit, yet missed 13 of the 120B teacher’s 17 complete groups. The small model can learn some reversals with these six projections. The improvement in reconstructed training labels has yet to translate into more reliable transfer. These results use one seed and the native models before quantization.

After Q4 export, training with the known relationships gave 18 earlier groups against 12 with 14B scores alone. It gained eight and lost two, for a net +4.69 percentage points with an exploratory 95% interval of 0.00 to +9.38. Both files failed all 64 follow-up groups, including all 17 the 120B teacher solved. Training on verified answers gave one complete group in Q4. The file trained with relationships solved six of 112 direct reasoning pairs, zero games and eight of 24 research decisions. The evidence so far supports improving the label generator. We still lack evidence of reliable transfer to the deployed student.

## Can a weight edit recover the missing answers?

The [first intervention](reports/cognition.md#can-the-student-distinguish-closing-its-work-from-ending-the-reply) compared the relative probability of two tokens, one closing the working section and the other ending the reply. Replacing the outputs of feed-forward blocks 0, 1, 8 and 5 on new subtractions reduced the gap to the unedited model from 12.11 to 8.71 nats. Fitting corrections to the same four output matrices left a gap of 12.24. The downloaded model itself favored the closing token even after a close marker. That makes this two-token comparison a questionable guide to useful behavior.

Fitting corrections to the four highest-ranked blocks gave 275 routes, a gain of three and a loss of one. The lowest-ranked control also reached 275, gaining two and losing none. Random blocks and shuffled targets each scored 273. All four reloaded models failed every independent tool decision with the original wording. These observations give no evidence that following this ranking protects general intelligence.

The [position test](reports/cognition.md#which-positions-carry-the-measured-effect) found a mismatch between where we measured the intervention and where we fit the edit. On subtractions, replacing only the last position reduced the gap by 0.08 nats. Replacing only earlier positions reduced it by 3.21. The fitted weights reduced the local discrepancy at the last position by 42.5% but left 99.9% of the earlier discrepancy intact. We saw the same pattern on new multiplications.

The full vocabulary also changed the interpretation. On all 32 subtraction cases the unedited model preferred a different token to either marker in both states. The route fit chose the expected marker every time in this artificial setting, despite failing to deliver final answers on real questions. This probe can measure how well a weight edit reproduces an activation intervention. It cannot identify good reasoning on its own.

We then [fit the same four matrices at every input position](reports/cognition.md#does-fitting-earlier-positions-reproduce-the-full-intervention) using just 24 addition problems. We compared the entire next-token distribution with the temporary intervention, averaging the two states of each problem. The edit brought all 32 subtraction problems and all 32 multiplication problems closer to that target. Mean total variation fell from 0.1871 to 0.0514 on subtraction and from 0.2671 to 0.1010 on multiplication.

**We can reproduce much of the intervention with saved weights. Its value to the student remains unclear.** The new model lost eight routes and gained one, tying the rotated control at 266. It made two correct independent tool decisions out of 24 under the original instructions, against zero for both the control and the starting route fit. The edit saved no bytes. The arithmetic distances measure how closely two models predict the next token after seeing a supplied equation. They do not measure the ability to solve those problems unaided.

## How much of the route skill travels with the weight change?

We [moved just the trained change in 12 matrices](reports/cognition.md#can-the-learned-update-travel-back-to-the-unpruned-model) to the original 3.43B text backbone. A control rotated the same change by one head. In the smaller model, training raised the score from 116 to 273. Only part of the improvement traveled to the original model.

| Original width | Native routes /288 | Q4 routes /288 | Q4 all stops /72 | Q4 direct pairs /112 | Q4 tools /24 |
|---|---:|---:|---:|---:|---:|
| No change | 62 | 56 | 0 | 5 | 0 |
| Trained change | 90 | 80 | 1 | 7 | 0 |
| Rotated change | 68 | 66 | 0 | 4 | 0 |

All three standalone files are 2.147 GB. On Q4 the trained direction gained 27 routes and lost 13 relative to the rotated control. The net advantage was 4.86 percentage points with an exploratory 95% interval of 1.74 to 7.99, resampling whole sets of tables. The trained model still missed 208 of the teacher’s 288 routes and got all four stops right for only one of 72 starts. Neither instruction with the answer example yielded a single correct independent research decision for any of these files. These are single-seed development results.

## Can the student learn when to stop following a chain?

Each question asks the model to follow a sequence of letter substitutions up to a specified step. The starting student solved 116. With the same six layers visited again at quarter strength, the best native fit reached 276. Its ordinary one-pass result was 273. Training query and value projections at layers 4–9 gave 237. Training layers 16–21 on the same labels gave 135. Our activation intervention had identified the later layers as most responsive to a change of step count. That response was a poor guide to where training would help most.

Two more fits kept the same 288 teacher letters and the same 72 updates. For one of three passes over each example, both varied the letter names and shuffled the entries within each table. One also advanced the starting point by one step and asked for one fewer substitution. This exposed it to odd stops, including step five. The other kept the original requests for two, four and six, and did better on five without practicing it.

| Model | Two steps | Four | Five | Six | Total /288 | All four /72 |
|---|---:|---:|---:|---:|---:|---:|
| Deliberating 120B teacher | 72 | 72 | 72 | 72 | 288 | 72 |
| Starting student | 58 | 23 | 5 | 30 | 116 | 0 |
| Layers 16–21 | 54 | 41 | 2 | 38 | 135 | 1 |
| Layers 4–9, direct teacher labels | 56 | 24 | 12 | 22 | 114 | 2 |
| Layers 4–9 | 69 | 68 | 46 | 54 | 237 | 37 |
| Layers 4–9, Q4 | 70 | 66 | 52 | 49 | 237 | 39 |
| Layers 4–9, odd stops added | 72 | 68 | 64 | 55 | 259 | 51 |
| Layers 4–9, relabeled even stops | 71 | 71 | 70 | 61 | 273 | 59 |
| Relabeled even stops, extra visits | 71 | 72 | 71 | 62 | 276 | 61 |
| Relabeled even stops, Q4 | 72 | 71 | 67 | 61 | 271 | 58 |

Each depth has 72 starting points. All four requires four correct stops for the same start. Relabeling with even stops gained 41 answers and lost five against the original early fit. It gained 21 and lost seven against the mixed set of stops. Both variants scored zero independently on the research tasks with the original instructions. With sources supplied, the mixed set scored 18. The starting student scored four independently and 14 with sources supplied.

The relabeled fit’s standalone Q4 file solved 271 of 288. It lost seven native successes and gained five. The file contains 2,447,539,200 parameters in 1,552,260,000 bytes. The three reported GPU buffers totaled 2,761 MiB for 24 slots. Generation averaged 19.0 ms per reply across the batch, including prompt processing. This measures throughput on the GB10. Single-user latency on a Mac remains unmeasured.

On [both variants’ first tool calls](reports/policy.md#how-often-does-the-first-tool-call-fail), all 24 replies per model had the wrong number of fields. Neither reached the first record. The [projection study](reports/cognition.md#can-restoring-a-query-and-a-value-projection-rescue-tool-calls) tests the probability of completing the entire action, including the argument and the end of the command.

The relabeled even-stop fit solved nine of 112 unrelated pairs in direct mode. With the longer deliberation prompt, it solved **zero of 112 pairs and zero of 24 games**. The teacher solved 96 pairs and won all 24 games. Of the student’s 224 replies, 163 finished without an extracted final answer and 39 hit the limit. Only five individual replies were correct. This is a failure of the deployed response protocol. The score alone cannot establish how much reasoning ability remains internally.

The original early edit’s [1.55 GB standalone file](reports/cognition.md#do-the-route-edits-survive-a-smaller-file) matched the early BF16 fit’s total while losing 18 individual successes and gaining 18 others. Both missed 51 teacher answers. Extra visits through the early layers lowered the BF16 total to 227. These are single-seed results.

**The source of the labels matters.** The same early layers trained on the direct teacher’s answers scored 114, close to the unedited 116. The direct teacher gave correct labels on 142 of 288 training questions. With deliberation it got all 288 right. Switching to those labels gained 130 evaluation answers and lost seven. The teacher provided only final letters, identical to the answer key. We have no way to attribute this gain to imitation of its internal reasoning. At layers 16–21 the separate answer-key fit solved exactly the same 135 one-pass cases.

On [24 fresh table sets](reports/cognition.md#does-the-last-table-influence-the-right-decisions), changing the last table should change the sixth answer and leave the fifth intact. With training wording, the early edit got all four decisions right on 52 of 72 starts against seven for the late edit. Under alternate wording, it scored 31 against zero. The paired advantage on the alternate wording was +43.06 percentage points, with a 95% interval of +30.56 to +56.94. We added the early model to this comparison after seeing its original route result. The Q4 file scored 51 and 33, respectively.

On those same last-table checks, relabeling the even stops scored 57 of 72 with training wording and 58 with alternate wording. With alternate wording this gained 28 starts and lost one against the original early fit, a change of +37.50 percentage points (95% interval +25.00 to +50.00). The mixed set scored 64 and 49. These are follow-ups on known development cases. We still need an independent replication.

### Can the same student recover the missing tool call?

We [restored a query matrix at layer 4 and a value matrix at layer 5](reports/cognition.md#can-restoring-a-query-and-a-value-projection-rescue-tool-calls). The two interventions matched the weight changes on separate device records. A CPU audit verified every stored tensor. This recovered zero independent decisions, scoring 265 routes against the original 273. The lowest-ranked control scored 256 and recovered two decisions. The random control scored 268 and recovered one. The selection rule failed to identify a useful repair.

The relabeled fit had already issued every correct lookup for 48 fictional stations. A [replay of the public questions](reports/policy.md#does-a-final-answer-example-change-the-next-lookup) showed that the same weights returned the bare catalog command on all 24 first turns. With the card supplied they generated the correct second command on every turn. Rewriting the tool instructions in the shorter style of the fictional task restored all 24 first arguments. Removing the final-answer example alone recovered none.

We then [let the models call both tools themselves](reports/policy.md#can-shorter-instructions-help-the-model-use-both-tools-on-its-own). With the shorter instructions and the example, the native relabeled fit retrieved both records in all 24 cases and got 18 decisions right. The starting student got 17 right. The edited model kept all 17 successes and gained one. Both solved six complete exhibits out of 12. The matrix restoration scored 17. The large gain came from changing the wording. These are development cases, and the new wording changes multiple phrases.

The direct teacher had its own wording failure. With the shorter instructions it retrieved the catalog card on every case but never obtained the right measurement. In 11 cases with the example, the second lookup repeated the same card. These are the [matched interactive runs](reports/policy.md#can-shorter-instructions-help-the-model-use-both-tools-on-its-own), holding the example and evidence fixed. Each column counts 24 decisions.

| Model | Original instructions | Shorter instructions | Both records found, shorter | Records supplied, shorter |
|---|---:|---:|---:|---:|
| 120B direct | 17 | 0 | 0 | 18 |
| Starting student, native | 4 | 17 | 22 | 18 |
| Relabeled fit, native | 0 | 18 | 24 | 18 |
| Starting student, BF16 GGUF on GPU | 4 | 17 | 22 | 18 |
| Relabeled fit, BF16 GGUF on GPU | 0 | 18 | 24 | 18 |
| Starting student, Q4 on GPU | 4 | 11 | 15 | 18 |
| Relabeled fit, Q4 on GPU | 0 | 3 | 4 | 18 |

The earlier teacher reference scored 16 under the original instructions. In the replay it retained all 16 and gained one. The three native students reproduced their original decisions by success and failure. Even allowing [four attempts with different instructions](reports/policy.md#which-answers-survive-every-wording), the relabeled native student solved only 11 of the 17 decisions the teacher could solve. Its Q4 export solved five of those 17. Neither model’s best prompt is a reliable measure of preserved ability.

With the shorter instructions and example, changing to llama.cpp at BF16 preserved all 18 correct decisions. Lowering precision in that same runtime lost 15 of the 18 and gained none. The relabeled Q4 file retrieved all 24 cards but only four correct measurements. Both BF16 and Q4 scored 18 with the records supplied. The starting model lost six decisions at the same precision change. This points to a particular vulnerability of the trained model during the second lookup. The Q4 execution also uses different kernels. We have yet to identify which weights matter.

We [copied small groups of BF16 tensors into the Q4 file](reports/policy.md#can-a-few-higher-precision-projections-recover-retrieval). Keeping the trained query and value projections at BF16 cost 134 MB and reduced the GPU score to two. Spending the same bytes at layers 16–21 raised the score to six. That later group gained three decisions over the Q4 reference on both the CPU and GPU, without losing any. [None of the three gains was shared across devices](reports/policy.md#do-the-same-files-retrieve-records-on-the-cpu). The CPU runs used one slot and the GPU used 24. This sensitivity needs investigation before deploying the change.

With [one request at a time](reports/policy.md#how-much-does-the-number-of-simultaneous-requests-matter), the unmodified Q4 file still scored three on the GPU against seven on the CPU. Retaining BF16 at layers 16–21 raised these scores to eight and ten. For one GPU slot the median model reply took 96.8 ms with Q4 and 104.5 ms with the change, excluding tool time and startup. Matching the number of slots narrowed the difference on the modified file and left the original gap intact.

The [independent reasoning comparison](reports/cognition.md#does-reasoning-survive-standalone-deployment) also changed. In direct mode the relabeled BF16 file solved nine of 112 pairs and Q4 solved five. Neither won a game. Under deliberation the separate native model trained on odd and even stops solved one pair and won no games. Of 224 replies, 151 ended without an extracted answer and 54 ran out of tokens.

### What did the original early edit lose?

**The broader checks show regressions.** On [unrelated reasoning tasks](reports/cognition.md#does-reasoning-survive-standalone-deployment), the early Q4 edit kept five of the starting Q4 student’s nine direct-mode successes out of 112 pairs. It lost four and gained one. It won one interactive game out of 24. The direct teacher solved 19 pairs and the deliberating teacher solved 96.

In [independent research](reports/policy.md#transfer-to-public-research-tools), the early BF16 edit made one correct decision out of 24, compared with four for the starting student and 16 for the direct teacher. With evidence supplied, those models scored 16, 14 and 18 respectively. Retaining the ability to use evidence did little to preserve independent search on this task.

The portable Q4 file also lost five of the starting Q4 student’s seven independent successes on CPU and gained none. With evidence supplied it kept 13 of 17 and gained none. With the search broken into stages it kept 13 of 17 and gained two. These checks reuse the same archived sources and local fact records.

**Smaller files changed which tasks survived.** The original early edit’s [1.33 GB Q3 file](reports/cognition.md#what-does-reducing-precision-below-q4-cost) solved 209 routes. It lost 46 Q4 successes and gained 18. On the unrelated direct questions it solved eight pairs and won no games. On CPU, independent research rose from two to ten decisions. It lost one of the Q4 successes and gained nine. It reached both sources on 21 cases, yet got both inequalities right for only one of 12 exhibits. Of the direct teacher’s 16 successful decisions, it kept seven and missed nine. This level of variation makes a single total misleading.

The [starting student in Q3](reports/policy.md#transfer-to-public-research-tools) found both sources on 22 of 24 cases. It matched the direct teacher at 16 correct decisions, but kept only nine of the teacher’s successes. Each solved both inequalities for five exhibits. **None of those five exhibits overlapped.** Compared with the starting Q4 file, wrong field counts on the first tool call fell from 16 to one. With evidence supplied, both files scored 17. The Q3 route edit then lost six independent successes and gained none against the starting Q3 file.

Both 1.10 GB Q2_K files failed all 24 independent research tasks on CPU. Neither completed a correct second lookup. On routes the starting Q2 file scored 28 of 288 and the early edit scored 145. Given both records, the starting Q2 file made ten correct decisions and the original early edit made two. The relabeled fit was outside this Q2 comparison.

With the longer deliberation prompt, the early BF16 edit solved five of 112 unaided pairs, all on coordinates. It kept four of the starting student’s ten successes and gained one. It missed 91 of the teacher’s 96 successes and won none of the teacher’s 24 games. Fewer replies hit the token limit (55 of 224, down from 65), so counting timeouts alone would miss the regression.

### Can we protect tool use during a route edit?

We [removed the part of the update](reports/cognition.md#can-the-early-route-edit-spare-tool-decisions) acting on 32 leading directions in the inputs to each edited layer. On separate report prompts this left only 9.63% of the local change in projected features while retaining 99.45% of the weight change. Removing random directions left 98.18% of the local effect. Shrinking the update to match the targeted norm before BF16 rounding left 99.84%.

The targeted edit recovered one independent research decision, reaching two of 24. It still lost two starting successes. It scored 223 on routes, against 237 for the original edit, 236 for random directions and 238 for simple shrinkage. All three alternatives scored one on independent research. The strong effect on fixed inputs did not reliably protect behavior during generation. These temporary edits reused development tasks and did not reduce the model size.

## What did the student know before the route edits?

The 2.45B lookup transplant solved 10 of 112 unaided pairs in direct mode and 10 with deliberation. The two sets of successes had no overlap. With deliberation, the 120B teacher solved 96 pairs and won all 24 interactive games. The student missed 86 of those pairs and won no games. On 224 student replies with deliberation, 65 hit the limit and 102 ended without an extracted final answer.

The [response audit](reports/cognition.md#did-the-model-give-the-wrong-answer-or-miss-the-format) separates missing final answers from timeouts. The 768-token mode also changes the prompt. It helped the student on coordinates but lost all four of its grid-rule pairs. This comparison tests the starting lookup transplant, before the additional first-action training below.

## How much of the teacher’s longer calculation transfers?

The deliberating 120B teacher solved all 288 new route questions. Training the 2.45B student on the teacher’s final letters raised the score from 116 to 135, leaving **153 teacher successes lost**. With the same size and student training schedule, using the teacher’s short answers gave 100. The deliberated labels were all correct, so this comparison cannot separate the benefit of accurate labels from any teacher-specific contribution.

| Model, one pass for students | Two steps | Four | Five, unseen | Six | All four stops on the same route |
|---|---:|---:|---:|---:|---:|
| 120B with deliberation | 72 | 72 | 72 | 72 | 72 |
| Starting student | 58 | 23 | 5 | 30 | 0 |
| Student taught from deliberated answers | 54 | 41 | 2 | 38 | 1 |
| Student taught from direct answers | 58 | 16 | 0 | 26 | 0 |

Each column counts successes out of 72. At four steps, the edit gained 27 answers and lost nine compared with the starting model. The net gain was 25 percentage points with a 95% interval of 8.33 to 40.28 across 24 table sets. Repeating six layers at quarter strength gave 132 correct answers overall, three fewer than one pass.

The [stopping check](reports/cognition.md#does-the-student-skip-step-five) found an important failure. On 69 of 72 requests for step five, the student trained from deliberated answers returned a sixth-step letter. In 46 cases it was even the correct sixth letter for that start. Those 46 still count as errors. This check was prompted by the results. The next controls vary the layers edited and how earlier answers supervise the student.

### Is the requested stop a shortcut?

We trained another student to revisit the same six layers during fitting. It scored 127 of 288 in one pass and 125 with the extra visits. Each layout gave two correct fifth-step answers. Merely repeating these layers has not recovered the missing capability.

The [matched training comparison](ACTIVATIONS.md#can-we-change-the-requested-stop-and-keep-the-teacher-answer) keeps each teacher label and changes one of three copies of each example. One version moves the start forward one step and requests one fewer step. The other changes the letters and ordering while keeping all requested counts even. Each spends the same 72 updates on 864 examples. The new fit practices fifth-step questions, so it tests transfer to different tables and wording at a familiar depth.

At layers 16–21 the mixed-depth fit scored 134 of 288. The even-depth control scored 149. Practicing odd stops gave three more correct answers at five steps, but ten fewer at four steps and seven fewer at six. On the fresh test with training wording, the mixed-depth fit got all four decisions right for 20 starts against 12 for the even-depth control. The comparison depends on the test and wording.

### Can we correct the stopping failure by reversing one layer of training?

The [activation scan and weight test](reports/cognition.md#can-a-single-weight-change-recover-the-fifth-step) agreed exactly on the logits for 192 new prompts. Restoring the original query and value projections in layer 17 increased the correct fifth letter’s margin over its strongest rival by 1.17 logit units on average. The 95% interval was +0.70 to +1.58.

That shift failed to rescue the answers. On 32 further table sets, the fitted student solved three of 96 fifth-step questions. The layer 17 edit solved two. It improved four-step answers from 49 to 62 while reducing six-step answers from 48 to 42. It scored 195 of 384 overall, ahead of the fitted student’s 186 and behind the random layer 16 control’s 208. Neither edit got all four stops right on even one route. The test used temporary weight swaps and had no teacher reference.

## Does the small file follow a route or pick a letter from the last table?

We ran the [1.55 GB Q4 student](reports/cognition.md#does-an-extra-table-change-the-answer) on the CPU. The tables were identical across the two ways of asking the question. With the original wording, all 288 replies landed on the right route but stopped early. With new wording and six tables, the student picked a sixth-step letter on 62 of 72 attempts. Only 22 answers were correct. Reassigning the starting letters yields 20.7 correct on average.

We then appended a seventh table, keeping the request for step six unchanged. Correct answers dropped from 22 to one with the new wording. The loss was 29.17 percentage points with a 95% interval of 20.83 to 37.50. The student returned letters from the extra table 38 times. These development results suggest sensitivity to the last displayed table. They do not establish a reliable six-step skill.

We next asked the same unmodified file to [list one letter per step](reports/cognition.md#does-writing-one-letter-per-step-help). It produced two exact routes across 288 requests. Allowing commas and extra spaces recovered seven more. Of the remaining replies, 205 made a wrong turn, 68 continued after a correct route, one stopped early and five were unreadable. None hit the token limit. The endpoint with the requested list length was correct six times. Asking for the endpoint alone gave 54 correct answers on the same questions.

The [direct 120B teacher](reports/cognition.md#do-the-answers-still-depend-on-the-starting-letter) also made errors at the correct stage. On the original development sets, all 72 replies belonged to step six. It chose the same letter for all three starts in 22 of 24 sets and got 24 answers correct, equal to the shuffled average.

With deliberation, the [120B teacher](reports/cognition.md#can-the-model-stop-after-the-requested-number-of-steps) got all 216 answers right across two, four and six steps. In direct mode it got 101. The two modes generated 37,068 and 432 tokens respectively. They differ in prompting and answer budget. The direct 2.45B starting student solved 36 questions. At both four and six steps it lost all 24 complete sets that the deliberating teacher solved. This gives us a measurable target for transfer.

## Which weight changes preserve both decisions?

Swapping the feed-forward weights at layers 3, 12, 14 and 16 improved [separation of applicable from irrelevant reports](reports/policy.md#what-changed-when-the-blocks-moved-together-for-seed-1917) by 4.05 logit units on 24 new projects. That exceeds one fixed random selection by 3.76 units, with a 95% project bootstrap interval of 2.71 to 4.89.

There was a cost. The same swap reduced the preference for the correct winner by 1.62 units. [Both measures improved](reports/policy.md#do-the-same-projects-improve-on-both-decisions) on seven projects. On sixteen, only separation improved. The group selected for low sensitivity showed the opposite pattern on average. The comparisons use one seed.

We exported the selected edit, the low-sensitivity control and the random control as separate local models. All three match the original student at 2,447,539,200 parameters and 4,895,105,768 bytes per BF16 weight file. Reading the four files back confirmed that each has a distinct tensor fingerprint. The [standalone comparison](reports/policy.md#do-the-four-exchanged-blocks-survive-4-bit-deployment) measures which of the teacher’s 384 evidence decisions and 96 winner reversals survive in each Q4 file. It also tracks unsupported choices and compares each edit with the unchanged student.

In native BF16 the integrated edit improved exact decisions from 321 to 329. It gained 22 decisions and lost 14. The 95% interval for the change was −2.60 to +6.77 percentage points. Unsupported choices fell from 23 to 17. The unedited 1.55 GB Q4 student scored 318, losing 21 BF16 successes and gaining 18. Similar totals can conceal consequential changes in which problems a model solves.

In Q4 the integrated edit raised the score from 318 to 335 out of 384, gaining 23 decisions and losing six. The paired change was +4.43 percentage points with a 95% interval of +0.52 to +8.85. Unsupported choices fell from 16 to eight. The two files each occupied 1,552,260,000 bytes. The edited file still lost 49 decisions and 41 winner reversals that the deliberating teacher got right. This is one seed on a reused panel. The low-sensitivity BF16 control scored 335 too, ahead of the selected BF16 edit by six decisions. The interval for that difference includes zero.

The random BF16 swap scored 340, 11 more than the integrated swap. The 95% interval for the random advantage was −2.60 to +8.33 percentage points. The selected blocks have yet to show an advantage over these matched controls.

All four Q4 files finished the comparison. The low-sensitivity and random swaps scored 343 and 340, respectively, above the selected swap’s 335. They made 15 and 14 unsupported choices, compared with eight for the selected swap. Choosing by total accuracy alone would hide this trade-off.

The local gain did not fix [lookup under different wording](reports/policy.md#new-conditions-and-wording). Both the starting BF16 student and the integrated edit got both lookup variants right on zero of 48 projects. The direct teacher did so on 36. The [reordered test](reports/policy.md#reordered-measurements-and-new-wording) also gave both students zero, against 48 for the teacher.

## Can the update preserve valid decisions?

The full vocabulary update produced 338 correct decisions out of 384. This was 22 more than the original four-action loss, with the same teacher answers and weight locations. It repaired 23 of 32 previously unrecognized replies and lost one net success on the other 352 prompts. On the 96 pairs where the correct choice changes, it solved 58, down from 60. The deliberating teacher solved 96.

Compared with the starting student, [this update](reports/policy.md#what-does-deliberating-supervision-add-at-fixed-student-size) gained 34 decisions and lost 17. The change was +4.43 percentage points, with a project bootstrap interval of −0.26 to +9.38. [Earlier tests](reports/policy.md#which-earlier-successes-survive-the-training-update) show 21 routing successes lost and three gained. The update still fails the preservation goal.

## Where does the student stop following a route?

The [two-step reasoning study](reports/cognition.md#can-the-student-carry-a-result-into-a-second-step) has a ceiling problem. The starting student and the deliberating teacher both solved every two-step test pair. At three steps the deliberating teacher solved all 64 pairs and the direct teacher solved five. The starting student solved 58. With answer keys, ordinary training solved 63 three-step pairs. Training with exchanged states solved 58, gaining one and losing six against ordinary training.

The [activation test](reports/cognition.md#what-moves-when-the-intermediate-state-changes) went the other way. The layer 16 exchange reversed the preferred letter in ten of 128 comparisons after training with exchanged states and none after ordinary training. The clean preference for the correct letter was much weaker after the exchange training. The stronger sensitivity did not translate into better answers.

On the two-step training prompts, the 120B teacher answered 174 of 384 correctly in direct mode and 384 of 384 with deliberation. [Deliberation corrected all 210 errors](reports/cognition.md#which-training-answers-does-deliberation-change) and increased total generated tokens from 768 to 51,699. The teacher went from 44 to 192 complete pairs and from zero to 48 complete sets.

The student receives only the final letter. We verified that every deliberating target and its assignment to training examples matches the answer-key run for both training methods at seed 1917. These runs check reproducibility. We need a task where the teacher supplies something beyond the answer key to identify a benefit specific to its reasoning process.

On [six tables with different stopping points](reports/cognition.md#can-the-model-stop-after-the-requested-number-of-steps), the starting model answered 33 of 72 two-step questions correctly. On the four-step questions, it gave one correct reply and 71 replies from earlier on the correct route. On six steps it was correct twice. Neither answer-key edit solved a full set of three starts at four or six steps. These are single-seed development results.

[Exchanging the computation of six layers](reports/cognition.md#does-revisiting-six-layers-help-complete-the-route) showed the largest step effect in layers 16–21, including on fresh replication cases. Repeating layers 10–15 at full strength gave the most individual six-step answers, 16 of 72. Another 35 replies landed on the right step of the wrong route. Two-step answers fell from 33 to three. None of the nine changes solved a complete set at four or six steps.

The apparent six-step gain is consistent with guessing once the model finds the requested step. [Reassigning the three starts](reports/cognition.md#do-the-answers-still-depend-on-the-starting-letter) gives 17 correct answers on average against 16 observed for the full repeat at layers 10–15. The difference is −1.39 percentage points, with a 95% interval of −7.87 to +5.09. On all nine sets where the three replies reached step six, at least two starts got the same answer.

On [new tables and wording](reports/cognition.md#does-the-teacher-transfer-to-a-new-stopping-point), a quarter-strength repeat at layers 16–21 matched the original 13 complete two-step sets, gaining one and losing one. Neither setting solved a full set at four, five or six steps. In one pass the student reached the sixth step 70 times in 72 attempts, but chose the correct route only 30 times. The table sets and the wording both changed, so this comparison alone cannot identify which mattered.

On the independent six-table training panel the direct teacher scored 142 of 288. Deliberation corrected all 146 errors, using 49,795 generated tokens against 576. We verified that all 288 final labels are identical to the answer keys. The final-answer training runs therefore check reproducibility.

Two edits test different ways to use the teacher’s answers at earlier steps. One [supervises the student’s internal states](reports/cognition.md#does-an-earlier-answer-influence-the-final-choice) at two layers. The other [teaches it to generate up to two letters](reports/cognition.md#can-two-generated-letters-carry-a-longer-calculation) before giving its final answer. Controls include rotating the starting point within the same table. The student runs independently at evaluation time. The fifth step is absent from training.

With new tables and wording, the deliberating teacher scored 288 of 288, including all 72 fifth-step questions. It generated 43,131 tokens. The direct teacher scored 138 using 576 tokens. Both the prompt and budget change between modes. The starting student scored 116, losing 172 of the deliberating teacher’s correct answers.

On the [fifth-step questions](reports/cognition.md#which-teacher-successes-does-the-one-pass-student-retain), the direct teacher solved 27 of 72 and the starting student solved five. They shared just one success. The student lost 26 and gained four. This baseline measures what must be preserved even before considering the teacher’s longer responses.

## What did the first four-action fits teach us?

The 2.45B student solved 321 of 384 report decisions before training, 316 after training on the teacher’s deliberating answers and 294 after training on its direct answers. The 22-decision difference between fits came entirely from cases where only the first fit produced a recognized action.

On the [329 cases where both fits produced a recognized action](reports/policy.md#do-the-gains-come-from-more-valid-first-actions), each solved 294. They exchanged eleven successes each. This breakdown depends on the models’ outputs. It does not prove equal reasoning. The deliberating teacher solved 383 decisions and all 96 reversal pairs. Training on its deliberating answers improved the student from 56 to 60 reversal pairs, while training on direct answers yielded 67.

The [paired tests](reports/policy.md#which-paired-skills-change-when-both-models-can-act) show a trade-off. Training the same deliberating answers at randomly chosen heads yielded 321 decisions, against 316 at the selected heads. The selected heads solved three more of 96 reversal pairs, tied on 48 lookup pairs and solved four fewer of 48 abstention pairs. We have no evidence of an overall advantage for this head selection from one seed and one random draw.

The [report decisions](reports/policy.md#which-decisions-transfer-from-the-deliberating-teacher) use supplied evidence and simulated actions. We allow 16 tokens for a direct response and 768 with deliberation. The teacher solved 267 decisions directly. Its training labels differ on only 12 of the 254 common prompts. The first update eliminated 23 unsupported A or B actions, but 29 replies in situations requiring abstention lacked a recognized action. Those count as failures.

The [standalone 1.55 GB control](reports/cognition.md#does-reasoning-survive-standalone-deployment) solved four of 112 unaided pairs and won no games in direct mode. It retained two of the direct teacher’s 19 pairs. The 120B teacher solved 96 pairs and won all 24 games with deliberation. This CPU control uses the conditional student before the lookup edit. It cannot separate the effects of narrowing, quantization and the runtime.

In the [matched GPU comparison](reports/cognition.md#where-do-previously-correct-solutions-disappear), we exported the 2.45B lookup transplant before the new teacher update. Q4_K_M reduced its standalone file from 4.903 to 1.552 GB. With a 24-token limit, it kept seven of ten pairs solved in BF16, lost three and gained two. It kept only three of the direct teacher’s 19 pairs, down from six in BF16. Quantization preserved the parameter count. The small net change in pairs hides a larger loss of shared successes.

In the [16-slot deployment test](reports/binding.md#do-tool-decisions-survive-export-and-quantization) on the GB10, median one-token latency fell from 30.6 to 18.5 ms and model, cache and compute buffers fell from 5.40 to 2.29 GiB. Complete lookup groups rose from 33 to 46 of 48. On the earlier routing test the quantized file lost 27 successes and gained 14. These results support testing the smaller file for speed. They leave the intelligence target unmet.

In the [unaided comparison](reports/cognition.md#which-reasoning-successes-depend-on-the-response-mode) the teacher gained 80 pairs and lost three when switching modes. All three losses involved grid transformations, where 24 of 32 longer replies ran out of tokens. The prompt changes with the budget. The result measures the two settings together.

The 2.63B reader solved 366 of 384 report decisions. Narrowing its feed-forward layers reduced that to 321 at 2.45B and 29 at 1.96B. With missing evidence, the 2.45B model chose an unsupported answer on 187 of 192 prompts where the wider model did so four times. Neither export meets the retention target.

The [first block scan](reports/policy.md#which-feed-forward-blocks-recover-correct-actions-for-seed-1917) saturated. Both the mapped and random groups improved a four-choice score by about 0.042, almost entirely on one project. The next tests compare independently loaded weight edits on unrestricted commands and new reasoning problems.

The [120B teacher](reports/policy.md#where-do-interactive-tool-calls-break-down) repeatedly requested a catalog card it already had. With the original tool example, it completed 15 of 24 interactive tasks in direct mode and one in deliberating mode. Supplying both records led to 18 correct decisions in each mode, with four gains and four losses. In prose, the deliberating teacher repeated the card on 23 tasks and completed none. Changing generation mode and budget together prevents assigning the difference solely to the number of tokens.

The [2.45B compressed transfer](reports/policy.md#how-much-of-the-transferred-behavior-survives-a-smaller-file) retrieved both records in all 24 trials with prose instructions. It got all twelve “at least” decisions right but only two of twelve “less than” decisions. That leaves just two complete pairs. The larger 2.63B version solved five pairs. Compression also lost 48 previously correct decisions on a separate set of 384 report prompts and gained three.

The 120B teacher in direct mode was sensitive to the same tool wording. It solved 15 of 24 tasks with the syntax example and two with prose. The compressed transfer missed both of the teacher’s prose successes. A higher total in this setting cannot establish preservation.

With the [tool instructions written in prose](reports/policy.md#does-the-model-copy-a-placeholder), a 2.63B reader with a transplanted lookup edit solved 11 of 24 independent research tasks. The reader alone solved none and the 2.45B donor solved two under identical instructions. Five of twelve pairs passed in full after transfer. This is a retest prompted by earlier failures. No single decision succeeded under all four wordings, and the original three successes were lost with the new phrasing.

Changing 32 attention heads in a 2.63B student raised retention from 4 to 8 of the deliberating 120B teacher’s 14 complete projects on a reused diagnostic. On [24 new projects](reports/policy.md#does-this-report-apply) this weight edit removed all 13 unsupported choices, gained 16 exact responses and lost 10 previously correct ones. The model completed 18 projects, up from 15. This edit used the student’s activations alone. Its parameter count and file size stayed fixed. Matched controls and actual tool calls are separate checks.

A [lookup transfer](reports/policy.md#transfer-to-public-research-tools) from a 2.45B model to that 2.63B reader raised independent research decisions from 0 to 3 of 24. The direct teacher solved 16. The donor also solved three, but none of the same three. The recipient's remaining 21 first calls had the wrong number of fields. With both records supplied, the reader slipped from 23 to 22 of 24. The [skill checks](reports/policy.md#what-did-the-edit-cost-the-reader) count losses separately from gains.

The 120B teacher with up to 768 tokens and a 2.63B student trained on verified answers with 16 direct tokens each solved 94 of 96 comparisons including citations. They shared 93 successes. Across all 12 decisions per project, the teacher solved 14 of 16 projects and the student solved five, retaining just four of the teacher’s 14. These are reused diagnostic cases.

The smaller model chose an option 27 times when the available report did not apply. It requested a replacement in 21 of 32 cases and abstained in 16 of 32 when out of calls. The deliberating teacher got all 64 right. The [decision breakdown](reports/policy.md#which-individual-decisions-survive) separates reading a report from knowing when to use it.

The 3.22B parent solved none of the projects. Its direct responses picked the right option on 78 of the teacher’s 94 successful comparison prompts, but only 22 also gave the right citation. Deliberation reduced these counts to 62 and 13, with 74 cutoffs across the 192 decisions.

In direct mode the teacher solved none of the 16 projects completely. The comparison changes both mode and token limit.

On a [separate lookup test](reports/binding.md#can-the-model-tell-which-evidence-it-lacks), the direct 120B teacher solved 41 of 48 complete groups. Training on verified actions at the selected heads solved 28 and 27 across two seeds. Both kept 25 of the teacher’s 41 successes, with 21 shared by both. The random-head controls solved two and 18. The second student used the first student’s head locations. The direction held across seeds but the size of the advantage varied considerably. Both seeds used the same test cases.

See [reasoning budgets](reports/policy.md#do-more-reasoning-tokens-help), [tool decisions](reports/binding.md#do-the-edits-preserve-research-tool-use) and [argument selection](reports/binding.md#does-the-model-choose-the-right-name-and-stop). The first training run using verified actions kept 3 of the direct teacher’s 16 independent successes. With the evidence supplied, it kept 15 of 18. Adding the teacher’s short-answer scores to training yielded no independent successes on that seed. The mapped and random edits share the same layers and training procedure. These results leave large gaps in capability.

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

## Can the model tell which tool has already run?

The interactive benchmark appends the returned data after each successful lookup. A repeated first lookup consumes the second call. Count identical returns of the correct card, malformed first commands, correct months, complete decisions and opposite threshold pairs. Evaluate the same 24 questions in short and deliberating modes, with the standard example and a prose description. The reading control supplies both records. Deliberation changes both the prompt and the token cap.

To isolate the second decision, replay the first successful card from the frozen direct teacher record on every task. Compare the unlabelled card alone, a statement that the previous action completed, and the same statement with the exact catalog request. Preserve the question, card text, month, system instructions and answer limits. No prompt supplies the next operation or a newly selected source. Score the next command without executing it. Compare gains and losses against both the card alone and the generic acknowledgement. This diagnostic is conditional on retrieval and cannot replace the end-to-end test.

### How much of the gap was already there?

The 120B teacher answered 123 of 144 questions correctly and solved both versions of 55 of 72 logic pairs on the fourth panel. The intact quantized student got 71 individual questions right. Only **six pairs** survived the rule reversal. It ran out of working tokens on 137 of 144 questions. Both models had 768 tokens. The student reserved room for its final answer.

The [stored gate](reports/cognition.md#can-we-store-the-gate-correction-in-the-smaller-model) raised the previously edited 2.69B student from seven complete pairs to nine, including six of the teacher’s successes, up from five. It gained five teacher successes and lost four. The [physical comparisons](reports/cognition.md#how-much-of-the-reasoning-gap-came-before-the-cut) use a common server and answer policy without the timed intervention. They separate the cut from fitting four projections and from reordering the surviving channels.

**Scoring correction.** The first two fifth-panel calculation runs matched the tokenizer’s sorted prompts with answers in puzzle order. We excluded both runs. The replacement checks each prompt and answer against the activation test before inference. All 576 prompts across the earlier four panels matched their keys. The fifth-panel predictions were recorded before generation, used the correct lookup and remain frozen.

The unedited 2.69B cut answered 48 of 144 individual questions correctly. It retained 38 individual successes, gained ten and lost 33. **It solved four complete pairs and lost all six the intact student solved.** Three of its four successes matched the teacher. Of the 52 teacher successes the cut missed, 46 had already failed in the intact student. Both problems matter. Much of the reasoning gap predates removal, and the cut changed which problems the student can solve. The 95% interval for the change on teacher successes spans −8 to +3 pairs. We need replication.

| Fourth panel | Intact | Cut |
|---|---:|---:|
| Active parameters | 3,221,978,112 | 2,692,905,984 |
| File bytes | 1,858,489,248 | 1,572,387,744 |
| Server buffers in MiB | 3,689.8 | 3,407.9 |
| Generated tokens | 107,136 | 104,135 |
| Seconds excluding load | 159.5 | 166.1 |

The cut removed 16.4% of active parameters. It saved 15.4% of the file and 7.6% of server buffers. These single runs used different numbers of tokens and do not establish a latency difference.

### Did the predicted recoveries happen?

**Yes, for immediate replies under the extended instruction.** We recorded ten predicted recoveries on previously unseen name groups before running the edited file. Eight of the ten happened. They accounted for eight of twelve actual gains across five distinct name groups. The gate test also identified both losses. The clue-only and nearby controls identified zero gains. The [frozen forecast](ACTIVATIONS.md#can-gate-swaps-predict-exactly-which-complete-replies-the-edit-will-recover) passed all three conditions. The activation test used the answer key offline to score predictions. The student never saw it.

| 24-token reply | Original /72 | Edited /72 | Gained | Lost | Net change | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Extended instruction | 5 | 15 | 12 | 2 | +10 | +4 to +17 |
| Brief instruction | 14 | 13 | 2 | 3 | −1 | −5 to +3 |

The intervals resample twelve groups of names. The [case comparison](reports/cognition.md#did-the-swaps-identify-the-exact-pairs-that-changed) tests a single student on a familiar kind of puzzle. The [full evaluation](reports/cognition.md#did-the-same-gate-help-on-new-name-sets) scores both answers independently of the probe. The brief condition lost three original successes. The edit therefore fails our conservation requirement even on this small test. It changes 24 gate rows and leaves the file size unchanged.

### Which short-answer gains survived calculation?

On the fifth panel, the signed 2.69B student solved five of 72 pairs when allowed 768 tokens. The fitted gate solved eight. **Only three of the twelve gains with immediate replies appeared among the seven gains after calculation.** Of the ten predictions made for immediate replies, just two identified gains after calculation. This second comparison is exploratory. Giving the model time to think changed which answers the edit helped.

| 768-token run | Correct replies /144 | Complete pairs /72 | Work limit reached /144 | Generated tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| Before gate fit | 52 | 5 | 143 | 107,118 | 90.71 |
| After gate fit | 60 | 8 | 143 | 106,980 | 91.45 |

The fit gained seven pairs and lost four, with a 95% interval of −6 to +14 for the net change. The two rejected runs with misordered prompts are excluded.

With just 24 tokens and the brief instruction, the 120B teacher answered 55 of 144 questions correctly and solved both sides of only three pairs. The fitted 2.69B student solved 13 pairs with the brief instruction and 15 with the extended instruction. Neither set included any of the teacher’s three pairs. The [paired evaluation](reports/cognition.md#did-the-same-gate-help-on-new-name-sets) uses the 768-token teacher comparison as its primary test.

**With time to work, the teacher solved 59 of 72 pairs.** It answered all 129 questions it finished correctly and did not finish 15. To count as solved, a pair needs both answers. The 2.69B student's edit added six of those 59 successes and lost three. Its remaining success outside the teacher's set cannot compensate for those losses. Resampling the twelve groups of names gives a 95% interval of −5 to +11 pairs for the change on teacher successes. The result is inconclusive.

| 768-token fifth panel | Total pairs /72 | Teacher successes kept /59 | Teacher successes missed | Kept from both teacher and original |
|---|---:|---:|---:|---:|
| Original 2.69B | 5 | 4 | 55 | 4 |
| Fitted 2.69B | 8 | 7 | 52 | 1 |

### Do the same channels work at a smaller width?

We moved the gate and clue weights to an independently compressed 2.39B student. Both widths share a parent. On 128 pairs solved by the teacher, we fitted a correction that makes the narrower model produce the responses of the 2.69B gate and clue projections. The correction changes only 24 rows of each input projection. We also copied the 24 output columns and repacked their shared quantization group. The resulting file occupies 1,413,442,464 bytes, 10.1% less than the donor.

| Previously studied panel | Gate error reduction | Clue error reduction | Product error reduction |
|---|---:|---:|---:|
| Third | 44.8% | 1.7% | 22.6% |
| Fourth | 26.6% | 11.1% | 14.3% |
| Fifth | 44.5% | 6.9% | 23.4% |

The [transfer comparison](reports/cognition.md#can-a-fitted-gate-move-into-a-narrower-file) measures each reduction against directly copying and repacking the donor weights. Smaller errors show that part of the internal response transferred. The [test protocol](ACTIVATIONS.md#can-an-identified-gate-survive-a-second-physical-cut) requires independently generated answers and tracks losses on tool decisions and other questions.

### Did transferring the gate recover the same answers?

**Fitting recovered some of the same answers and produced different successes too.** With unmodified inference, the 2.39B recipient solved 20 of 216 pairs, including ten the 2.69B donor had solved. The donor solved 40 with its first-token schedule. This experiment transfers a circuit between two small students derived from the same parent. The 120B teacher was used to select training pairs.

| Deployment at 2.39B | Third /72 | Fourth /72 | Fifth /72 | Total /216 | Donor kept /40 | Donor missed |
|---|---:|---:|---:|---:|---:|---:|
| Copied rows | 1 | 4 | 5 | 10 | 5 | 35 |
| Fitted rows | 4 | 7 | 9 | 20 | 10 | 30 |
| Copied with first-token gain | 1 | 5 | 8 | 14 | 6 | 34 |
| Fitted with first-token gain | 8 | 13 | 9 | 30 | 14 | 26 |

The [three panels](reports/cognition.md#can-a-fitted-gate-move-into-a-narrower-file) use the same puzzle family and extended instruction with 24 tokens for an immediate answer. Fitting instead of copying gained 16 static pairs and lost six. Each panel’s interval for that contrast crosses zero. Pooling the three panels, the fit improved ten of the 36 groups of names and worsened four. Resampling whole groups separately within each panel gives an exploratory 95% interval of +1 to +20 pairs for the net gain. All three panels use one puzzle generator. With first-token gain, fitting gained 23 and lost seven. Both fitted deployments lost the one pair that the raw file had solved. On a separate guard of 48 individual logic questions, the static fit gained five and lost three. The unamplified export requires no switch state or external weights.

In the [complete tool tests](reports/cognition.md#does-transferring-the-gate-change-games-or-complete-searches), all three static files kept the exact same 25 of 48 readings, including 24 of the teacher’s 33. None completed a search. The teacher completed 47 of 192. These two catalogs test local retrieval and the ability to act on evidence. They do not establish open internet performance.

### Can we keep both logic and search?

The [combined model](reports/cognition.md#can-the-same-small-file-retain-both-edits) contains the exact three tensors from the logic change and eight from the evidence change. They occupy different parts of the same 2.39B file. Reloading showed **interference even though no changed weight was overwritten**.

| Static 2.39B file | Complete searches /192 | Teacher searches kept /47 | Readings /48 | Teacher readings kept /33 |
|---|---:|---:|---:|---:|
| Raw | 0 | 0 | 25 | 24 |
| Logic | 0 | 0 | 25 | 24 |
| Search | 26 | 11 | 22 | 16 |
| Combined | 18 | 7 | 17 | 12 |

Against Search, the combined file lost nine searches and added one. Four losses were cases the teacher also solved, all on the first catalog. Combining the files lost five previously correct readings from Search. The [ablation](ACTIVATIONS.md#which-part-of-the-transfer-cost-successful-searches) separates removing older channel contributions, repacking the group and activating the new channels.

On the extended instruction the combination solved 34 pairs, gaining 20 and losing six against the logic edit. The brief instruction went from 18 to 27, gaining 19 and losing ten. In both conditions the model answered immediately with a 24-token limit.

| 216 logic pairs | Raw | Logic | Search | Combined | Net 95% interval against Logic |
|---|---:|---:|---:|---:|---:|
| Extended | 1 | 20 | 0 | 34 | +2 to +27 |
| Brief | 0 | 18 | 2 | 27 | −4 to +24 |

Only 14 of the 40 extended-instruction successes of the 2.69B donor survived in the combined 2.39B file. Its other 20 successes were different pairs. The comparison uses the larger student’s first-token schedule and the smaller file’s static weights. The exploratory intervals resample whole groups of names within each panel. All three panels use a single puzzle family.

### Which change disrupted the tool decisions?

The [four-file ablation](reports/cognition.md#does-the-damage-come-from-removing-or-activating-the-rows) located the losses in **the contribution of the active replacement channels** in this order of edits. Muting them in the repacked file recovered all nine searches and all five readings that the combined file had lost, including all four lost teacher searches.

| Deployment | Complete searches /192 | Readings /48 | Teacher searches kept /47 |
|---|---:|---:|---:|
| Earlier search edit | 26 | 22 | 11 |
| Original 24 rows muted | 26 | 22 | 11 |
| Transferred group, 24 rows still muted | 27 | 22 | 11 |
| Transferred rows active | 18 | 17 | 7 |

Muted means those 24 up rows decode to exact zeros. Removing the original contributions preserved every previous success. Repacking the group with the rows still muted added one success. Reactivation then lost ten and added one relative to the repacked control. This identifies a specific intervention that changes the decisions. A muted file alone cannot establish that the transferred logic survived.


### Can changing individual three-bit values reduce interference?

In [the first changed actions](reports/cognition.md#which-decision-first-went-wrong), the active replacement channels disrupted ten searches and five readings relative to their muted control. Fourteen failed on the first turn. Seven database requests and five direct verdicts became web requests. Both catalogs use fixed evidence and local tool calls.

We used the final normalization and vocabulary weights to estimate how each of the 24 channels contributes to four possible opening tokens. We changed 2,654 values in the last feed-forward output by a single quantization step each, preserving the other columns and all scales exactly. The control reverses each change at the same positions. Each deployment still occupies 1,413,442,464 bytes.

The [weight measurements](reports/cognition.md#can-individual-three-bit-changes-isolate-the-logic-channels) show a 55% reduction in the root mean square contribution to the web minus database score gap per unit activation. The largest change to a name contribution was about 0.0030. The actual effect depends on which channels activate on a given question and what else competes for the next token.

### Did the input gate suppress both tool catalogs?

The [input-gate fit](reports/cognition.md#can-a-gate-recover-search-without-losing-logic) reduced the root mean square of the signed gate response by 75% on its 72 training decisions. The effect was smaller on the first test catalog and reversed on the second. Test catalog measurements cover the first prompt only. Training also includes prompts after a tool call.

| Positions | Original response | Quiet | Quiet change | Opposite |
|---|---:|---:|---:|---:|
| Tool training | 0.477 | 0.118 | −75% | 0.920 |
| Catalog A | 0.719 | 0.573 | −20% | 0.969 |
| Catalog B | 0.537 | 0.564 | +5% | 0.649 |
| Fifth logic panel | 0.776 | 0.788 | +2% | 0.815 |

The fifth logic panel had nearly unchanged response magnitude under Quiet. A similar magnitude can hide different responses on individual puzzles. We count gains and losses on the actual answers separately.

### Did the projected edit recover complete searches?

**The three-bit edit kept all 35 successes of the combined file on the two catalogs.** It added four complete searches and four readings across seven topics. All four added searches required both a database and a web request. Only one of the four was a teacher success. The earlier search-only file still kept more teacher successes.

| Static 2.39B file | Searches /192 | Gained | Lost | Teacher searches kept /47 | Readings /48 | Gained | Lost | Teacher readings kept /33 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined | 18 | 0 | 0 | 7 | 17 | 0 | 0 | 12 |
| Quiet input gate | 21 | 3 | 0 | 8 | 17 | 1 | 1 | 13 |
| Opposite input gate | 12 | 1 | 7 | 6 | 17 | 2 | 2 | 13 |
| Projected outputs | 22 | 4 | 0 | 8 | 21 | 4 | 0 | 15 |
| Opposite outputs | 18 | 2 | 2 | 7 | 16 | 1 | 2 | 13 |

Gains and losses compare with Combined. Of the nine searches and five readings lost during composition, Project recovered three searches and four readings. The other search gain was new. The edit still missed 39 of the teacher's 47 successful searches and 18 of its 33 successful readings.

The [first-action replay](reports/cognition.md#did-the-24-channels-predict-the-first-action) found that the active logic channels contributed more to the web token than the database token on 221 of 240 prompts. Project reduced the mean contribution to this gap from 0.292 to 0.119 on the first catalog and from 0.181 to 0.080 on the second. It predicted 26 opening changes relative to Combined. Eleven matched both the old and new actions during free generation. Four of the eight gained cases had both endpoints predicted correctly. The forecast covered only the opening action.

The [paired test](reports/cognition.md#which-successes-survived-the-gate-and-column-changes) asks each question again with the inequality reversed. Project and Combined each completed both directions on just one of 96 search pairs. The 120B teacher completed fourteen. Project solved both directions on two of 24 reading pairs, up from one. The teacher solved eleven. These results provide evidence that we can target a specific source of interference. They leave a large gap in reliable decisions.


### Did the logic survive the repair?

**All previously correct pairs survived the projected edit.** A closer look found one regression in the brief condition. The other half of that pair was already wrong. The ordinary static deployment passed our narrow check on paired logic and the two catalogs. It failed the stricter requirement of preserving every correct answer.

| File | Extended pairs /216 | Pairs gained or lost | Brief pairs /216 | Pairs gained or lost | Extended answers /432 | Brief answers /432 |
|---|---:|---|---:|---|---:|---:|
| Combined | 34 | Reference | 27 | Reference | 189 | 182 |
| Quiet input gate | 34 | +1, −1 | 26 | +1, −2 | 186 | 177 |
| Projected outputs | 34 | +0, −0 | 27 | +0, −0 | 189 | 181 |

The [individual and paired comparisons](reports/cognition.md#which-successes-survived-the-gate-and-column-changes) include three panels of one puzzle family with 24 tokens per reply. The two instructions pose the same questions. The separate short controls retained the same successes after projection, including 22 of 48 logic decisions. Neither Combined nor Project solved any of 48 riddles.

| Deployment measure | Combined | Projected outputs |
|---|---:|---:|
| Parameters | 2,386,197,504 | 2,386,197,504 |
| File bytes | 1,413,442,464 | 1,413,442,464 |
| Short logic and controls, GPU buffers MiB | 2,232.47 | 2,232.47 |
| Short logic and controls, seconds | 19.64 | 19.63 |
| Catalog trials, GPU buffers MiB | 3,251.25 | 3,251.25 |
| Catalog trials, seconds | 21.70 | 20.80 |

The two runners use different batch and cache settings. Timings exclude loading and include different generated token counts. A single run cannot establish a speedup. This edit reused existing weight positions and left deployment size unchanged. The [long-budget teacher result](INQUIRY.md#which-short-answer-gains-survived-calculation) shows why these short trials alone cannot establish reasoning transfer.

### Did the search repair transfer to another year?

**The apparent gain depended on the wording.** On a separate year of records, projecting the output weights added two complete searches under the familiar wording and lost two under a paraphrase. Neither gain recovered a search the teacher solved. All models received the same local tools, evidence and 24-token reply limit. These records have been used in earlier studies. This tests whether the fixed files generalize within the benchmark.

| File | Familiar searches /120 | Reworded searches /120 | Same search solved both ways /120 | Opposing decisions both ways /60 | Same reading both ways /24 |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 51 | 59 | 45 | 14 | 18 |
| Combined | 11 | 3 | 2 | 0 | 1 |
| Projected outputs | 13 | 1 | 1 | 0 | 1 |
| Quiet input gate | 13 | 2 | 2 | 0 | 1 |

The [per-condition results](reports/cognition.md#do-the-same-files-work-on-other-records-and-games) also show a reading problem. All three students fell from 12 to one correct answer out of 24 when the question was reworded with the evidence already supplied. Improving the opening search request alone would leave this gap.

### What survives the student’s own calculation?

We asked the projected model to solve two questions about the same clues under opposite rules. All 288 attempts reached the 741-token work limit. On every pair the signed gate signal was larger under the first rule. That comparison uses both questions. A model answering a single question does not have access to the difference. Only 117 of 144 pairs had the correct sign on both questions.

| Condition | Development /72 | Replication /72 | Teacher successes retained /128 |
|---|---:|---:|---:|
| 120B teacher with work | 69 | 59 | 128 |
| 2.39B without work | 13 | 15 | 24 |
| 2.39B with work | 8 | 6 | 14 |
| Restore earlier gate | 14 | 9 | 21 |
| Restore opposite gate | 1 | 3 | 4 |
| Restore earlier clues | 9 | 11 | 17 |
| Restore both | 11 | 13 | 22 |
| Restore both from opposite rule | 1 | 0 | 1 |
| Restore neighboring channels | 8 | 6 | 14 |

**We can repeatedly influence which rule the model applies.** The gate alone recovered more teacher successes than the clue intervention on Development, but fewer on Replication. The [first-token and complete-answer checks](reports/cognition.md#can-an-earlier-activation-restore-the-decision-after-calculation) agree. Every intervention used the original work cache. Replacing the activations with themselves and removing the intervention both reproduced the original answer tokens exactly. The student still did better skipping calculation on these panels. A separate test must establish whether changing the weights gives a standalone gain.

On the separate fifth panel, Project solved six of 72 pairs after calculation, including five of the 59 pairs solved by the teacher. Restoring the gate alone raised this to 13, including 11 teacher successes. All six previous pairs survived. The opposite gate solved zero and neighboring channels left all six unchanged. Restoring both gate and clues solved 16, gaining eleven and losing one. Skipping work entirely solved 15. Work records, answer classifications and lengths matched the uninstrumented run on all 144 questions.

### Did the static gate recover the same answers?

**Three of seven gains carried over.** The two-pass test regained seven previously missed pairs without losing any. We fit a single change to the last block on two other panels and wrote it into 41,165 existing four-bit weight positions. The model then ran by itself with the same 768-token budget. It solved three of the seven predicted gains and two other new pairs. It lost three pairs it previously solved, including two the 120B teacher solved.

The [recorded inputs](reports/cognition.md#can-a-static-gate-restore-the-earlier-response) show that the response moved toward its target. The root mean squared error fell by 49% on the fit data and 23% on the separate fifth panel. The [independent answers](reports/cognition.md#does-the-saved-gate-improve-independent-answers) show that a closer match leaves considerable room for errors. Across the 144 individual answers we gained 16 and lost ten. The 1,413,442,464-byte file and the runner’s 4,104 MiB of GPU buffers stayed the same size. This step tested whether an intervention could be made permanent. It saved no space.

Reversing exactly the same changes also produced 49 correct answers out of 144. Reverse solved six complete pairs, gaining three and losing three compared with Project. The [two directions](reports/cognition.md#which-gains-did-the-earlier-gate-predict) both solved just one pair in common. Reverse recovered none of the seven gains from the gate intervention. The 72 pairs represent twelve groups of six related variations. I initially counted the variations separately in the uncertainty calculation. Swapping the two files’ labels for one entire group at a time gives an exact two-sided p-value of 0.75 both overall and on the teacher’s successes. Three groups improved, two declined and seven tied overall. On teacher successes the counts were two, one and nine. These exploratory comparisons do not establish an improvement.

The second control fit the opposite rule on the same clues. That required a larger weight change and solved only two pairs. Each row below uses the same 72 questions with two versions apiece. Teacher gains and losses use Project as the reference. Seven predicted gains came from the two-pass diagnostic.

| Static file | Answers /144 | Pairs /72 | Teacher successes /59 | Teacher gains | Teacher losses | Predicted gains recovered /7 |
|---|---:|---:|---:|---:|---:|---:|
| Project | 43 | 6 | 5 | 0 | 0 | 0 |
| Matched | 49 | 8 | 7 | 4 | 2 | 3 |
| Reverse | 49 | 6 | 4 | 2 | 3 | 0 |
| Opposite rule | 34 | 2 | 2 | 1 | 4 | 1 |

The strongest evidence concerns the direction of the rule signal. Matched retained more teacher successes than either control, while missing 52. Restoring the earlier signal still leaves most of the reasoning gap.

### When do the lost answers disappear?

**Editing the weights only for the first answer token preserved two teacher successes that the full edit lost.** We generated the work once with Project, then exchanged the actual 24 rows for the first answer token only. This recovered three of seven gains predicted by the activation test. All five original teacher successes survived. The remaining loss was on a pair the student originally solved and the teacher missed.

The total of eight pairs hides a trade-off. Editing only that first token produced 42 correct individual answers, down from 43. The static Matched file solved eight pairs with 49 correct individual answers. It retained two additional new pairs but lost two additional old pairs. On the Project work, exchanging rows only after the first token changed no answer classifications. The [timing comparison](reports/cognition.md#did-the-edit-change-the-work-or-the-reply) includes exact rollback and the overlap with each of the five gains and three losses from permanent editing. This is a diagnostic in one puzzle family.

In the reverse test the model worked with Matched and answered with Project. It solved only three pairs. All three losses from the full edit persisted, while two of the original six successes also disappeared. Switching weights only after the first answer token changed zero classifications on either work history.

| Weights during work | Weights for the first answer token | Answers /144 | Pairs /72 | Teacher successes /59 | Original teacher successes lost /5 |
|---|---|---:|---:|---:|---:|
| Project | Project | 43 | 6 | 5 | 0 |
| Project | Matched | 42 | 8 | 8 | 0 |
| Matched | Project | 44 | 3 | 3 | 4 |
| Matched | Matched | 49 | 8 | 7 | 2 |

With either set of answer weights, using Matched while working reduced the number of teacher successes retained. With either work history, using Matched for the first answer token increased that count. This suggests protecting the original computation during work when fitting a decision edit. We still need to replicate this effect on new problems.

### Did search survive the temporal edit?

**No. The static Matched file fails the conservation requirement.** It solved nine searches out of 192 across the same two local catalogs, down from 22. Four of the eight search successes it shared with the 120B teacher were lost. Both files kept the same 21 correct readings out of 48 when supplied with the relevant evidence.

| Test | Project | Matched | Gained | Lost | Teacher | Teacher successes retained by Matched |
|---|---:|---:|---:|---:|---:|---:|
| Search A /72 | 9 | 6 | 0 | 3 | 27 | 2 |
| Search B /120 | 13 | 3 | 0 | 10 | 20 | 2 |
| Reading A /24 | 10 | 10 | 0 | 0 | 18 | 7 |
| Reading B /24 | 11 | 11 | 0 | 0 | 15 | 8 |

The [same-file comparisons](reports/cognition.md#does-the-saved-gate-improve-independent-answers) gave each model the same 24-token turn budget. This is a test of local search and evidence use. The separate timing intervention has only been tested on logic. No result here establishes that a first-token intervention would protect tool use.

### How much did protecting individual positions help?

All 13 earlier search losses began with a broken web request. Eight happened on the first call and five on the second. The earlier edit also reduced the number of complete short logic pairs from 34 to 28 under the extended instruction, and from 27 to 23 under the brief instruction. The same 24 channels could cause errors well beyond the answer position where we found them.

We fit the 24 individual gate responses on the existing four-bit grid. The new edit uses 3,072 one-step changes, down from 41,165. Each proposed step is scored on its effect on the training examples. The protected fit also penalizes changes during work and while writing whole tool requests. The [measurements before testing](reports/cognition.md#does-protecting-work-and-tool-calls-reduce-interference) show that, compared with the same fitting method without these penalties, the protected file reduced drift during work by 66%, at tool openings by 89% and on the remaining tool tokens by 70%. Training error at the answer increased from 0.266 to 0.277.

On [complete tool trials](reports/cognition.md#which-successes-did-the-protected-files-retain), protection preserved two searches lost by the equal-count control. Neither was a teacher success. The protected edit also lost a teacher-solved reading by asking for a database lookup despite having the evidence. Both files kept the same eight of 47 teacher-solved searches. The large improvement over the earlier file includes the effect of changing the fitting method and the number of steps. Only the two-search difference compares the same procedure with and without protection.

### Did the smaller edit also help reasoning?

**The protected edit led both controls on this panel.** With a 768-token allowance it gained six complete logic pairs and lost one. Five gains and the loss were on pairs the 120B teacher solved. The original 1,413,442,464-byte file and each edited file contain 2,386,197,504 parameters. The edit changes the behavior of the same local model without reducing its footprint.

| File | Correct answers /144 | Complete pairs /72 | Teacher successes /59 | Teacher gains | Teacher losses | Searches /192 | Readings /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Project | 43 | 6 | 5 | 0 | 0 | 22 | 21 |
| Previous Matched | 49 | 8 | 7 | 4 | 2 | 9 | 21 |
| Protected | 52 | 11 | 9 | 5 | 1 | 22 | 20 |
| Unprotected | 44 | 4 | 3 | 0 | 2 | 20 | 21 |
| Opposite | 38 | 4 | 3 | 0 | 2 | 20 | 21 |

The [standalone comparisons](reports/cognition.md#which-successes-did-the-protected-files-retain) use Project as the reference. Opposite reverses the exact 3,072 code changes in Protected. Unprotected uses the same number of steps without penalizing changes during work and tool requests. The protected file also kept all three teacher successes of Unprotected. Across the twelve groups, the two-sided permutation test for Protected versus Project gives p = 0.25 both overall and on teacher successes. The result is inconclusive. The fifth panel has been used to compare earlier edits. A [sixth panel](ACTIVATIONS.md#does-the-timing-effect-repeat-across-new-logic-problems) tests the frozen files on fresh groups.

### How many gains were recoveries?

**Five of six gains came on pairs the original student could already solve immediately.** On the same fifth panel, we closed the work section immediately after the extended instruction and gave each file 24 tokens to answer. Project and Protected solved exactly the same 15 pairs. After work, Project retained six of those pairs and added none. Protected retained ten and added one. Both files used all 741 working tokens on every question.

| Fifth panel | Immediate | Still correct after work | Lost after work | Newly correct after work | Total after work |
|---|---:|---:|---:|---:|---:|
| Project | 15 | 6 | 9 | 0 | 6 |
| Protected | 15 | 10 | 5 | 1 | 11 |
| Project on teacher successes | 12 | 5 | 7 | 0 | 5 |
| Protected on teacher successes | 12 | 8 | 4 | 1 | 9 |

The last two rows restrict the comparison to the 59 pairs the 120B teacher solved at 768 tokens. Protected recovered four of those teacher successes, lost one other and gained one that Project missed both immediately and after work. The [individual comparisons](reports/cognition.md#which-fifth-gains-were-already-within-reach) also show results with the brief instruction. This is an exploratory finding. We [recorded a prediction](ACTIVATIONS.md#did-the-edit-recover-answers-the-student-already-gave) for the sixth panel before any file answered those questions.

Across three panels, the immediate result depended on the instruction. With the brief instruction, Protected gained two complete pairs and lost one, moving from 27 to 28 of 216. With the extended instruction it gained one and lost one, staying at 34 of 216. The separate logic check stayed at 22 of 48 with one loss and one gain. Neither file solved any of the 48 riddles. The edit still falls short of the conservation goal.

### Can the model tell who is in the puzzle?

The final block still carries information about the people involved after a long calculation. A linear readout fitted on two separate panels identified all four people in 142 of 144 questions on the fifth. It found 574 of the 576 individual mentions. Fitting a linear predictor directly to the correct name on the same training panels solved zero complete pairs among the four names it was given.

| After work | Development /72 | Replication /72 | Fifth /72 |
|---|---:|---:|---:|
| Two answers selected with the answer key | 47 | 29 | 43 |
| Four people named in the prompt | 14 | 12 | 9 |
| Twelve possible names in the vocabulary used by the puzzles | 5 | 6 | 2 |
| Four people predicted from the activations | 10 | 10 | 9 |
| Actual answers from Project | 8 | 6 | 6 |

The first four rows use exactly the same [internal score for each person](reports/cognition.md#which-people-can-the-model-identify-in-its-final-layer), derived from the gate and clue responses. Only the competitors change. The first row uses information unavailable to the model. The drop from two to four names suggests that distinguishing the two extreme roles is much easier than rejecting both distractors. Correctly identifying who appears is only one part of solving a puzzle.

### Which channels could we silence during a decision?

On all three panels the student solved exactly the same pairs when we silenced the channels associated with names outside the question. One individual reply changed from wrong to correct. Silencing all 24 channels lost 18 of 20 previously solved pairs and gained one different pair. This isolates a useful effect at the first answer token. It does not make those weights removable. Different questions use different names.

| First answer intervention | Development /72 | Replication /72 | Fifth /72 | Pairs /216 | Teacher successes /187 |
|---|---:|---:|---:|---:|---:|
| Original Project | 8 | 6 | 6 | 20 | 19 |
| Keep people in the prompt | 8 | 6 | 6 | 20 | 19 |
| Keep predicted people | 8 | 5 | 6 | 19 | 18 |
| Keep shifted selection | 3 | 2 | 2 | 7 | 5 |
| Double predicted people | 10 | 9 | 8 | 27 | 25 |
| Double shifted selection | 9 | 7 | 7 | 23 | 20 |
| Double all 24 channels | 12 | 8 | 8 | 28 | 26 |
| Silence all 24 channels | 2 | 1 | 0 | 3 | 2 |

The [matched interventions](reports/cognition.md#does-selecting-participants-change-generated-answers) preserved the work history for each question. The predicted selection retained more teacher successes than rotating it by one name on each panel. Doubling the selected channels beat doubling all channels on one panel, tied on another and lost on the third. The extra selector has no demonstrated advantage over a uniform increase. These are diagnostic results on a single puzzle family. The interventions use the Project weights.

### Did protecting the gate help on a fresh panel?

**The gain shrank from five pairs to two.** On the [sixth panel](reports/cognition.md#does-the-effect-repeat-on-twelve-new-groups), all five frozen files saw the same new 72 pairs with a 768-token limit. The protected file gained five and lost three. Two groups improved, two worsened and eight tied. The two-sided label exchange across groups gave p = 0.75. This offers little evidence for a repeatable gain.

| Standalone file | Answers /144 | Complete pairs /72 | Gained | Lost |
|---|---:|---:|---:|---:|
| Project | 57 | 7 | 0 | 0 |
| Matched | 55 | 7 | 3 | 3 |
| Protected | 61 | 9 | 5 | 3 |
| Unprotected | 60 | 8 | 3 | 2 |
| Opposite | 53 | 2 | 1 | 6 |

The 120B teacher solved **54 of 72** with the same 768-token limit. The protected file kept eight of those 54, up from seven. It recovered four teacher successes and lost three. Restricting the change to the first answer token after the original student finished working kept eleven. That timing intervention missed 43. The corresponding group comparisons gave p = 1.00 and p = 0.3125. This is a separate experiment from the learned clue adapter on the seventh panel.

| Sixth panel | Kept /54 | Missed | Teacher gains | Teacher losses |
|---|---:|---:|---:|---:|
| Original Project | 7 | 47 | 0 | 0 |
| Matched | 7 | 47 | 3 | 3 |
| Protected | 8 | 46 | 4 | 3 |
| Unprotected | 7 | 47 | 2 | 2 |
| Opposite | 1 | 53 | 0 | 6 |
| First token, matched | 11 | 43 | 4 | 0 |
| First token, protected | 11 | 43 | 5 | 1 |

### Did the clue signal reach the answer?

**Seventeen teacher successes appeared on pairs the unmodified student missed both immediately and after working.** On the fifth panel we read each token at block 5, learned how strongly it represents each of twelve possible names, and combined two attention averages that give opposite emphasis to the same evidence. We used the teacher's answers on other training pairs and supplied the locations of name mentions during training. All twelve names compete at evaluation. This uses additional supervision, so the comparison with simpler probes cannot isolate the contribution of the two-head design alone.

The [internal test](reports/cognition.md#what-do-the-attention-inputs-reveal-about-each-clue) required both roles to be identified correctly under both instructions. The prespecified final block recovered 14 of 72 pairs against one for the mean and zero for the last position. Block 5 recovered 25 against zero for either simpler readout. Its results depended on the wording. It recovered 15 of 24 pairs with two negations, six of 24 with four negations and four of 24 with none.

We then [supplied these signals](reports/cognition.md#does-the-token-signal-change-full-answers) to the model’s 24 clue channels for one token. The table counts complete replies. Gains and losses compare with the original file after work. The last column counts teacher successes the model missed both immediately and after work.

| Method | Pairs /72 | Gained | Lost | Teacher successes /59 | Previously missed |
|---|---:|---:|---:|---:|---:|
| Original after work | 6 | 0 | 0 | 5 | 0 |
| Original immediate | 15 | 9 | 0 | 12 | 0 |
| Block 5 | 15 | 11 | 2 | 12 | 9 |
| Block 5 with opposite clues | 0 | 0 | 6 | 0 | 0 |
| Block 5 doubled | 21 | 17 | 2 | 18 | 14 |
| Block 5 with earlier gate | 23 | 19 | 2 | 19 | 14 |
| Block 5 doubled with earlier gate | 27 | 23 | 2 | 23 | 17 |

At the original scale, the gain on teacher successes had a grouped p-value of 0.1094. At double strength with the earlier gate, nine groups improved and three tied, giving p = 0.0039 before adjusting for multiple comparisons. We chose block 5 after seeing the internal rankings and tried multiple variants on these puzzles. A [fresh replication](ACTIVATIONS.md#can-a-local-two-head-adapter-reproduce-the-clue-effect) will recompute the signal from the current question. The results above use saved prompt activations and a separate pass before work. They establish no reduction in model size.

### Did the recovery prediction hold?

**No.** Five of six gains on the fifth panel came from pairs Project could solve immediately. We predicted that more than half of the gains would be recoveries again. On the [fresh sixth panel](reports/cognition.md#which-sixth-gains-were-already-within-reach), only one of the five new pairs met that definition. Protected and Project solved exactly the same seven pairs immediately under the extended instruction. The four other gains came on pairs the original model missed both immediately and after work.

The timing result also differed from the permanent edit. Using Matched only on the first answer token after working with Project raised the total from seven to twelve, gaining five and losing none. Matched throughout gained three and lost three. Only three groups improved with timed Matched. The other nine tied and the two-sided grouped p-value was 0.25. Timed Protected also solved twelve, gaining six and losing one. Four groups improved and one worsened, again giving p = 0.25.

### What repeated with the local adapter?

**The live adapter computed its clue signal from each new question.** The [native decoder](reports/cognition.md#can-the-student-use-the-clue-signal-on-a-new-prompt) received no other questions as donors, no saved activations and no teacher replies. On the fifth panel the largest absolute difference from the earlier scores was below 0.000002. The complete answer count remained 27 pairs. This was a replay check.

The seventh panel used twelve fresh groups from the same puzzle family. We froze the weights before generating answers. Each “New” pair below was wrong in both original conditions. The immediate comparison uses the same extended instruction and a 24-token answer limit. The after-work comparison allows 768 tokens, with extra passes to read the clues and restore the earlier gate.

| Matched comparison | Original /72 | Adapter /72 | Gained | Lost | New |
|---|---:|---:|---:|---:|---:|
| Fifth immediate | 15 | 24 | 16 | 7 | 16 |
| Fifth after work | 6 | 27 | 23 | 2 | 18 |
| Seventh immediate | 12 | 25 | 20 | 7 | 17 |
| Seventh after work | 10 | 22 | 18 | 6 | 14 |

For the seventh panel after work, restoring only the earlier gate gave twelve pairs. Supplying only the new clue signal gave 19. Combining the two gave 22. Reversing the signal with the same gate gave zero. Seven groups improved with the combined change, two worsened and three tied. The grouped p-value was 0.1094. The comparison on teacher successes is separate. All 22 pairs solved after work were also among the 25 solved by the immediate adapter. On this panel, extra work lost three complete successes and added none.

The adapter stores 39,936 coefficients, one scale and 24 row indices. Total weight storage rose from 1,413,442,464 to 1,413,602,308 bytes. For the 144 new questions, the unmodified run took 84.5 seconds and the adapted run took 94.8, summing measured phases without loading. Both used the same 4,104 MiB of GPU buffers. The extra projection runs on the CPU. The reported GPU figure excludes host memory. This result improves a skill at a small additional storage cost. It has not reduced the base model.

### How many new pairs did both models solve?

**The 120B teacher solved 58 of 72 complete pairs on the seventh panel.** The 2.39B student retained eight of those successes after working. The frozen clue adapter with the earlier gate retained 19. It recovered 15 teacher successes and lost four. Twelve of those 15 gains were pairs the original student missed with both an immediate reply and a longer attempt.

| Seventh panel | Solved /72 | Kept /58 | Missed | Teacher gains | Teacher losses | New teacher gains |
|---|---:|---:|---:|---:|---:|---:|
| Original immediate | 12 | 9 | 49 | 0 | 0 | 0 |
| Adapter immediate | 25 | 22 | 36 | 18 | 5 | 15 |
| Original after work | 10 | 8 | 50 | 0 | 0 | 0 |
| Earlier gate alone | 12 | 9 | 49 | 3 | 2 | 1 |
| Clues alone | 19 | 15 | 43 | 11 | 4 | 10 |
| Clues with earlier gate | 22 | 19 | 39 | 15 | 4 | 12 |
| Reverse with earlier gate | 0 | 0 | 58 | 0 | 8 | 0 |

Each row uses the original student at the same answer timing as its baseline. New teacher gains count the subset missed at both timings. The [detailed table](reports/cognition.md#can-the-student-use-the-clue-signal-on-a-new-prompt) uses the after-work baseline throughout. Both after-work models had a 768-token limit. The adapted student used extra computation to read the clues and recover the earlier gate.

The primary prediction was directional. More teacher successes survived, and 12 of 15 gains exceeded the halfway threshold for new solutions. On the teacher subset, seven groups improved, two worsened and three tied. The two-sided grouped p-value was 0.1289. Twelve groups leave substantial uncertainty. This is evidence from one kind of puzzle, and 39 teacher successes still went missing.

The immediate adapter kept all 19 of those teacher successes and three more. That student had 24 answer tokens under an extended instruction. A separate 24-token run of the teacher under its brief instruction solved only three pairs. The prompts and budgets matter. We use the longer teacher run to set the target. Both student comparisons here use the 26-block file. The 16-block files have separate tests.

### When should the adapter stay off?

**Two bounds fitted only on training activations recovered every lost tool request in this check.** We measured how much the twelve learned name signals varied as the model read a prompt. The [conditional decoder](reports/cognition.md#does-the-activation-range-protect-other-tasks) used the adapter only inside the range seen on 256 training prompts. Every generated token matched the selected original or adapted reply. The two limits add 16 bytes at double precision. Every prompt still incurs the cost of the projection.

| Immediate task | Cases | Base | Always on | Conditional | Conditional gains | Conditional losses |
|---|---:|---:|---:|---:|---:|---:|
| Extended logic pairs | 216 | 33 | 71 | 58 | 32 | 7 |
| Brief logic pairs | 216 | 28 | 29 | 28 | 3 | 3 |
| Other logic questions | 48 | 22 | 22 | 22 | 1 | 1 |
| Riddles | 48 | 0 | 0 | 0 | 0 | 0 |
| Evidence verdicts | 12 | 8 | 6 | 8 | 0 | 0 |
| Tool requests | 24 | 15 | 6 | 15 | 0 | 0 |
| Other decisions | 24 | 5 | 8 | 5 | 0 | 0 |

The [unfiltered intervention](reports/cognition.md#what-does-the-unfiltered-adapter-cost-on-other-questions) gained 51 extended pairs and lost 13. The conditional version retained 32 of those gains and cut the losses to seven. It acted on 225 of 432 extended questions, 59 of 432 brief questions, ten of the other logic questions and none of the remaining controls. It gave up the improvements on other decisions too. These are 24-token command tests. Whether the model can complete more searches or make better research decisions remains open.

These are reused test panels. For a matched baseline we separated reading the prompt from processing the answer boundary in every condition. This alone changed correctness on three extended pairs and one brief pair relative to the previous combined prompt run. That changed the earlier baselines of 34 and 27 to 33 and 28.

### Which teacher successes survived the filter?

On two reused panels that did not enter the block choice, the adapter recovered 27 of the teacher’s successes and lost four. The filter recovered 20 and lost two. The 120B teacher could use 768 tokens. The 2.39B student answered immediately with the extended instruction and a 24-token limit. This measures how many teacher successes the shorter replies preserved. For the comparison between student variants, all three used the same limit.

| Method | Solved /144 | Kept /111 teacher successes | Missed | Teacher gains | Teacher losses |
|---|---:|---:|---:|---:|---:|
| Project | 18 | 15 | 96 | 0 | 0 |
| Always on | 47 | 38 | 73 | 27 | 4 |
| Conditional | 39 | 33 | 78 | 20 | 2 |

The [panel breakdown](reports/cognition.md#which-teacher-answers-did-the-immediate-adapter-recover) shows how uneven the gains were. With the filter, the student kept 19 of the teacher’s 56 successes on Confirmation, up from six. It kept 14 of 55 on Fourth, up from nine. Across 24 groups, eleven were unchanged, ten improved and one worsened. The two-sided grouped p-value was 0.0127. This is a retrospective comparison with multiple variants. The [seventh panel](INQUIRY.md#how-many-new-pairs-did-both-models-solve) is the primary comparison.

### What happened when we removed ten blocks?

The original student has 26 transformer blocks. We [measured three possible cuts](reports/cognition.md#can-one-down-projection-replace-ten-blocks) using training prompts. Removing blocks 6 through 15 gave the best fit on a separate selection set. We folded a prediction of the missing blocks’ combined update into the down projection of block 5. This repair needs no additional weights at inference. The teacher identified training logic pairs that it solved. The smaller model supplied all activations for fitting the repair.

| Deployment | Blocks | Parameters | File bytes |
|---|---:|---:|---:|
| Project | 26 | 2,386,197,504 | 1,413,442,464 |
| Each reduced file | 16 | 1,623,297,024 | 1,001,504,864 |

We compared four ways of writing the smaller model. The table uses 22 prompts held out of fitting and selection. For each category we measured the size of the error in the predicted update relative to omitting the update altogether. A smaller number means the remaining weights reproduce more of the missing signal. The average gives each category equal weight.

| Change to block 5 | General text | Tool actions | Logic | Average error |
|---|---:|---:|---:|---:|
| None | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Requantize only | 1.0000 | 1.0000 | 0.9999 | 1.0000 |
| Add the fitted update | 0.5729 | 0.2691 | 0.1460 | 0.3293 |
| Subtract the fitted update | 1.7703 | 1.9464 | 1.9851 | 1.9006 |

We also loaded all four files into the native decoder on the CPU and checked the last position on one held-out prompt from each category. Each model produced finite logits. After plain removal the block 5 outputs matched the original exactly. With the repair, relative error was 0.5723 for general text, 0.5351 for the tool example and 0.1596 for logic. These three spot checks use a single position per prompt. The table uses all sampled output positions on the 22 prompts.

The fit recovered the logic signal most closely and left the largest error on general text. This test measures just one point in the forward pass. It cannot tell us whether later blocks use the predicted signal correctly. The behavioral comparison covers actual replies, complete searches, reading, other kinds of reasoning and interactive games. File bytes exclude the optional clue adapter and runtime.

### What did the average error miss?

**The model could approximate a typical prompt activation while losing most of what changed the decision.** We compared six pairs of prompts where the clues stay the same, two instruction tokens change and the correct answer switches. For each prompt we measured the update computed by the ten removed blocks at the final position. We then subtracted the two updates in each pair. This isolates how much the missing blocks respond to the changed rule.

The [paired repair](reports/cognition.md#does-a-small-average-error-hide-the-effect-of-a-changed-rule) uses the same 44 fitting prompts as the ordinary repair. We added twelve training differences with a multiplier of eight on both sides of the regression. The control reversed only the target differences. Each file still has 1,623,297,024 parameters and occupies 1,001,504,864 bytes. All measurements use decoded values from the saved files.

| Check on six separate pairs | Whole error | Difference error | Gain along the true difference | Perpendicular error |
|---|---:|---:|---:|---:|
| Ordinary repair | 0.1460 | 0.8746 | 0.1732 | 0.2852 |
| Paired repair | 0.1437 | 0.6300 | 0.5803 | 0.4698 |
| Reversed differences | 0.1592 | 1.6295 | −0.5610 | 0.4672 |

An exact reconstruction would have zero error and a gain of one. The paired repair recovered more of the change along the correct direction. It also introduced more error in perpendicular directions. Training difference error was 0.0742, compared with 0.6300 on these six pairs. This gap limits confidence in transfer. The six pairs were held out of this fit, although we knew their overall reconstruction error for the ordinary repair. The experiment is exploratory.

The next [position test](ACTIVATIONS.md#is-the-error-at-the-answer-boundary-or-in-the-preceding-context) restores what the original student computed at different points in the prompt. We can then see whether the smaller student lacks the earlier context, the change at the final position or both. Complete generated replies and tool execution are separate checks.

### Did the smaller file still work?

**The ordinary repair restored completion on 1,015 prompts out of 1,020. It answered 200 correctly.** The [native trials](reports/cognition.md#which-decisions-survive-the-ten-block-cut) used the same 24-token answer limit for every model. Plain removal hit the limit on 1,019 prompts and gave one wrong answer. Requantizing the surviving projection without repair hit the limit every time. Each row below compares a complete standalone file without the optional clue adapter.

| Task | Cases | Original 2.39B | Repaired 1.62B | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Brief logic pairs | 216 | 28 | 0 | 0 | 28 |
| Extended logic pairs | 216 | 33 | 10 | 6 | 29 |
| Other logic | 48 | 22 | 16 | 6 | 12 |
| Riddles | 48 | 0 | 0 | 0 | 0 |
| Evidence verdicts | 12 | 8 | 0 | 0 | 8 |
| Tool requests | 24 | 15 | 2 | 0 | 13 |
| Other decisions | 24 | 5 | 3 | 1 | 3 |

Each logic pair requires two answers to be correct. The other rows count individual responses. On Confirmation and Fourth, Project solved 15 of the 111 pairs the 120B teacher solved under its longer budget. The repair retained two of those 15 and added two. With the same conditional clue adapter on each file, the count fell from 33 to seven. The short tool requests measure the next action. They cannot establish success on a complete search.

For this batch and context the [GPU buffers](reports/cognition.md#do-the-shorter-files-finish-their-replies) fell from 2,856.47 to 1,983.62 MiB. The entire short trial took 66.38 seconds for Project, 93.05 for plain removal and 45.19 for the ordinary repair. These timings include multiple modes, rollback and loading. Generation length depends on when each model stops, so this comparison cannot establish single-request latency.

### Did matching the rule change help?

**The smaller activation error did not improve the primary result.** On Confirmation and Fourth, both standalone repairs solved five of 144 extended pairs. Switching to the paired repair gained one pair and lost one. Its new success was outside the 111 the 120B teacher solved. It lost one of the four teacher successes kept by the ordinary repair.

| File at 1.62B | Correct replies /1,020 | Tool requests /24 | Extended pairs /144 | Kept /111 teacher successes |
|---|---:|---:|---:|---:|
| Ordinary repair | 200 | 2 | 5 | 4 |
| Paired repair | 209 | 2 | 5 | 3 |
| Reversed differences | 201 | 2 | 1 | 1 |
| Ordinary with conditional adapter | 241 | 2 | 11 | 7 |
| Paired with conditional adapter | 256 | 2 | 12 | 8 |
| Reversed differences with conditional adapter | 231 | 2 | 5 | 4 |

The [same-size comparison](reports/cognition.md#did-the-change-to-the-down-projection-improve-complete-answers) showed that the paired repair gained four pairs over reversing the differences. Only two of 24 groups improved and 22 tied. The grouped p-value was 0.5. The small advantage with the conditional adapter over the ordinary repair came from two gains and one loss. Both results leave substantial uncertainty.

The other reversal control subtracts the entire fitted update, including its shared component. All 1,020 replies then hit the answer limit. Changing just the paired component left 1,015 completed replies. These results separate the ability to finish an answer from the ability to respond correctly when a rule changes.

The [next calibration test](ACTIVATIONS.md#does-calibration-need-both-instructions-and-both-decisions) changes the instruction format and whether both sides of a decision are shown in training. Both factors are tested at a fixed number of fitting positions. This is a follow-up on known weaknesses. Independent replication would be needed before claiming transfer.

### Could the 16-block model still use tools?

**Neither positive repair completed a single search.** We tested the standalone files with the same offline tools, sources and limit of 24 tokens per action. Across two panels, each repaired model made six correct first requests and reached no correct final decision. The reading control supplied all necessary evidence. Both repairs failed there as well. Improving the choice of search query alone cannot recover these losses.

| Model | First request /192 | Grounded decision /192 | Minimal search /192 | Reading /48 |
|---|---:|---:|---:|---:|
| 120B teacher | 83 | 62 | 47 | 33 |
| 2.39B Project | 76 | 27 | 22 | 21 |
| 1.62B ordinary repair | 6 | 0 | 0 | 0 |
| 1.62B paired repair | 6 | 0 | 0 | 0 |

The [stage breakdown](reports/cognition.md#where-does-the-smaller-file-lose-the-search) checks the first tool and argument. A grounded decision requires obtaining the necessary records and returning the correct decision, record and measurement. Minimal search additionally requires exactly the designated calls in order. The reading controls require no searches.

Project already missed 39 of the teacher’s 47 minimal search successes and 18 of its 33 correct readings. The ordinary and paired repairs lost the remaining eight searches and 15 readings. GPU buffers fell from 3,251.25 to 2,138.40 MiB at this context and batch size. Fewer valid calls also shorten a run. Shorter total time on failed searches cannot establish a usable speedup.

### How well did the block rankings repeat?

**The answer depends on what the model is doing.** We temporarily bypassed one or two blocks at a time. We ranked the 37 possible windows by how much they changed the probabilities of the next token. We then repeated the ranking on a separate subset of the calibration prompts. A correlation of 1 means an identical ordering. Zero means no association between the two rankings.

| Decision | Prompts per split | All 37 windows | 19 single blocks | 18 adjacent pairs |
|---|---:|---:|---:|---:|
| General instruction | 4 | −0.09 | −0.31 | −0.20 |
| First tool token | 6 | 0.89 | 0.83 | 0.78 |
| Logic answer | 12 | 0.86 | 0.78 | 0.90 |
| Equal weight per category | 22 | 0.64 | 0.15 | 0.79 |

This is evidence for a repeatable sensitivity map on two narrow tasks in one model. A few general prompts can change the combined ranking substantially. The [wider student comparison](INQUIRY.md#does-the-ranking-carry-over-to-the-intact-student) tests transfer between two related models. Transfer to new problems and unrelated model families remains open.

We used these measurements to [rank 877 ways to remove ten blocks](reports/cognition.md#do-independent-bypass-tests-agree-on-which-blocks-to-remove) at the same file size. Each layout has seven gaps. On the second split, the layout predicted to cause the least disruption ranked 198th. The layout predicted to cause the most ranked 462nd. Their individual bypasses changed the top token 81 and 79 times respectively in 154 comparisons. Small changes in average divergence do not guarantee more correct decisions.

We exported both layouts with and without a learned correction to the projection preceding each gap. All four files have 1,623,297,024 parameters and occupy 1,001,504,864 bytes apiece. The ranking sums seven separate interventions. The [behavioral tests](reports/cognition.md#which-decisions-survive-the-ten-block-cut) measure their combined effect after reloading each file.

### How early did the broader reasoning loss appear?

**Most of the deficit was already there at 2.39B.** The intact 3.22B student retained 30 of the 120B teacher’s 48 successes on this panel. Project retained four. Removing a further ten consecutive blocks lost all four even after the repair. Recovering short replies on the earlier test gave us no solved pairs on this one.

| Model | Pairs /56 | Teacher successes retained /48 | Teacher successes lost | Games /12 |
|---|---:|---:|---:|---:|
| 120B teacher | 48 | 48 | 0 | 12 |
| Intact 3.22B student | 32 | 30 | 18 | 11 |
| 2.39B Project | 4 | 4 | 44 | 0 |
| 1.62B plain removal | 0 | 0 | 48 | 0 |
| 1.62B repacked | 0 | 0 | 48 | 0 |
| 1.62B ordinary repair | 0 | 0 | 48 | 0 |

The [earlier intact reference](reports/cognition.md#did-the-smaller-physical-files-retain-reasoning-and-games) and [new runs](reports/cognition.md#which-decisions-survive-the-ten-block-cut) use the same panel and allowance of 768 tokens per question or game turn. A pair requires both answers correct. Project solved one ordering pair, two grid pairs and one evidence pair. The intact and Project files differ in several ways, so the difference between them cannot isolate an individual edit. This panel has been used in prior research and is now a development check.

### Did the least disruptive layout work without repairs?

**The first distributed cut still gave zero correct answers on 1,020 short prompts.** In the standalone test, 527 replies hit the limit, 449 were wrong and 44 began with the expected answer but continued writing. Removing ten consecutive blocks had also scored zero. Finding single blocks that disturbed the model less did not make it safe to remove ten at once.

The first run failed a token agreement check for the optional adapter and was excluded. We [kept the batch size fixed](ACTIVATIONS.md#keep-short-replies-comparable-within-the-distributed-test) throughout the rerun. Every reply passed the check and exact replay. The [short answer table](reports/cognition.md#do-the-shorter-files-finish-their-replies) separates standalone results from the optional adapter.

### Does the ranking carry over to the intact student?

**Partly.** We repeated all 37 interventions on the 3.22B student that won eleven games. The [prediction](ACTIVATIONS.md#does-a-sensitivity-ranking-transfer-to-a-wider-student) was that blocks important for the first tool token and logic answers in Project would also tend to matter in the wider model. Both associations stayed positive when we compared only single blocks or only adjacent pairs. The general instruction ranking did poorly.

| Selection model → check model | General | Tool | Logic | Combined |
|---|---:|---:|---:|---:|
| 2.39B → 2.39B | −0.09 | 0.89 | 0.86 | 0.64 |
| 3.22B → 3.22B | −0.04 | 0.97 | 0.53 | 0.55 |
| 2.39B → 3.22B | −0.13 | 0.56 | 0.61 | 0.36 |
| 3.22B → 2.39B | 0.01 | 0.50 | 0.56 | 0.63 |

The [full comparison](reports/cognition.md#do-the-same-blocks-matter-in-the-wider-student) uses different prompts on each side of every correlation. The same 22 selection prompts gave both models the same top choice out of 877 layouts. On the separate 22 check prompts, that layout fell to 198th in Project and 253rd in the wider model. The two students share architecture and training history. These data give us a way to identify sensitivity on particular tasks. They do not establish a general rule for removing weights or retaining reasoning.

### Did the distributed repairs preserve reasoning?

**The choice of layout mattered after repair.** Without repairs, neither layout got any of 1,020 short answers right. Both repaired files have the same 1,623,297,024 parameters, the same 1,001,504,864 bytes and seven edited projections. They used the same 44 fitting prompts and 24-token answer limit. The results below use standalone files without the optional adapter.

| Layout | Short answers /1,020 | At limit | Extended pairs /144 | Kept /111 teacher successes |
|---|---:|---:|---:|---:|
| Least disruption | 225 | 4 | 6 | 4 |
| Most disruption | 124 | 0 | 0 | 0 |
| Earlier consecutive gap | 200 | 5 | 5 | 4 |

The selected layout gained one teacher success over the earlier consecutive gap and lost another. Its four additional teacher successes over the opposite layout came from three of 24 groups of puzzles. The [grouped comparison](reports/cognition.md#did-the-change-to-the-down-projection-improve-complete-answers) gives a two-sided p-value of 0.25. Evidence of better reasoning remains weak. The single gap used a different batching policy.

### Did updating the ranking help at the same file size?

We returned to the intact 3.22B student. At each step we bypassed one further block while keeping the previous cuts active. We compared this with choosing from the original ranking, matching storage at each step. The first two choices agreed. [All 418 single-block comparisons](reports/cognition.md#what-changes-when-we-choose-each-removal-with-previous-cuts-active) reproduced the earlier score and change in leading token.

| Blocks removed | Joint check cost | Frozen check cost | Joint token changes /22 | Frozen token changes /22 |
|---|---:|---:|---:|---:|
| 2 | 0.2771 | 0.2771 | 7 | 7 |
| 4 | 0.6125 | 0.7878 | 16 | 13 |
| 6 | 0.8353 | 0.9380 | 15 | 19 |
| 8 | 0.9371 | 0.9871 | 21 | 22 |

Lower cost means the distribution of next tokens stayed closer to the intact model. That prediction transferred to the check split after every step where the two paths differed. At four removals, the joint path still changed the most likely token on more prompts. Neither path completed a single search after four or eight removals.

[All six physical files](reports/cognition.md#did-the-physical-files-reproduce-the-bypass-predictions) reproduced every predicted first token across the 44 diagnostic prompts, and the divergences agreed to the recorded precision. Each eight-block export stored 2,370,419,712 parameters in 1,392,326,112 bytes, down about 25% in bytes. Median time to first logits fell from 30.46 ms to 21.99 ms for the joint file. Both eight-block files exhausted the 24-token allowance on all 240 opening replies in the offline tool and reading tests.

### Which block stopped the wider student from calling tools?

**Block 14 was necessary for successful calls under these conditions.** We returned to the first two choices and removed each separately. All four runs used the same evaluator. The 240 opening replies include 192 searches and 48 reading controls. A valid call can still query the wrong source or month.

| Removed blocks | Opening tool calls | At limit | Invalid | Minimal searches /192 | Readings /48 |
|---|---:|---:|---:|---:|---:|
| None | 146 | 0 | 0 | 29 | 36 |
| 19 | 120 | 0 | 5 | 27 | 30 |
| 14 | 0 | 114 | 105 | 0 | 10 |
| 14 and 19 | 0 | 171 | 37 | 0 | 11 |

The [paired outcomes](reports/cognition.md#can-we-isolate-which-deletion-stopped-the-search) show that removing block 19 lost three of the 29 searches the intact rerun solved and gained one. Removing block 14 lost all 29. The intact rerun changed one search outcome and two reading outcomes compared with the earlier intact run. The 120B teacher completed 47 minimal searches and 33 readings. These panels were reused to diagnose the failure, so the result needs independent replication.

### Can a smaller edit do more damage than a larger one?

**Yes, in block 19.** We silenced the two outputs of this block separately and together. Silencing attention left four successful searches out of 192. Silencing both outputs left 27. Among cases the intact rerun solved, 22 searches lost when attention was silenced came back after silencing the feed-forward output too.

| Block | Output silenced | Valid opening calls /240 | Minimal searches /192 | Teacher searches kept /47 | Readings /48 |
|---|---|---:|---:|---:|---:|
| None | None | 146 | 29 | 10 | 36 |
| 14 | Attention | 79 | 13 | 6 | 12 |
| 14 | Feed-forward | 0 | 0 | 0 | 24 |
| 14 | Both | 0 | 0 | 0 | 10 |
| 19 | Attention | 25 | 4 | 2 | 36 |
| 19 | Feed-forward | 156 | 23 | 8 | 25 |
| 19 | Both | 120 | 27 | 10 | 30 |

The [component comparison](reports/cognition.md#does-keeping-just-one-output-of-a-block-protect-search) confirms that silencing both outputs reproduced the search and reading outcomes of physically removing that block in every case. Silencing projections alone saves no space. In block 14 the feed-forward output was necessary for every valid opening tool call on these panels. In block 19 the effect of the feed-forward output depended on what attention had done. These are local findings from one student.

### Did keeping block 14 improve the smaller files?

**Only one of six replacements restored any searches.** We put block 14 back, held the rest of the cut fixed and removed another block with the same byte cost. We tried both the lowest and highest predicted disruption on the selection prompts. We tested each file without any further repair.

| Removed | Stored parameters | File bytes | First requests /192 | Minimal searches /192 | Teacher searches kept /47 | Readings /48 |
|---|---:|---:|---:|---:|---:|---:|
| 14 and 19 | 3,026,340,864 | 1,741,542,976 | 0 | 0 | 0 | 11 |
| 8 and 19 | 3,026,340,864 | 1,741,542,976 | 8 | 7 | 4 | 30 |
| 19 and 20 | 3,026,340,864 | 1,741,542,976 | 0 | 0 | 0 | 25 |
| Four blocks, either replacement | 2,807,700,480 | 1,624,596,672 | 0 | 0 | 0 | 0 |
| Eight blocks, either replacement | 2,370,419,712 | 1,392,326,112 | 0 | 0 | 0 | 0 |

Removing 8 and 19 kept seven of the intact rerun’s 29 successful searches. It lost 22. In reading it kept 28 of 33 teacher successes, the same count as the intact rerun. Keeping the critical block did not guarantee that the remaining network could use it. See [the replacement choices](reports/cognition.md#what-happens-when-we-protect-block-14-at-the-same-size) and [the complete decisions](reports/cognition.md#does-reconsidering-each-cut-protect-complete-decisions).

### Did the search failure repeat in another year?

We tested the same files on a [second catalog](reports/cognition.md#does-the-result-repeat-with-a-different-evidence-year) with different records, card numbers, topics and months. There are 120 searches and 24 reading controls with the evidence supplied. The same case appears in two wordings. Both requires success under each wording and the teacher comparison counts the exact cases retained.

| Model or edit | Familiar /120 | Reworded /120 | Both /120 | Teacher searches kept /45 | Both readings /24 | Teacher readings kept /18 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 51 | 59 | 45 | 45 | 18 | 18 |
| Intact | 32 | 25 | 24 | 15 | 11 | 11 |
| Remove 14 | 0 | 0 | 0 | 0 | 0 | 0 |
| Remove 19 | 21 | 22 | 15 | 10 | 13 | 13 |
| Silence feed-forward 14 | 0 | 0 | 0 | 0 | 17 | 12 |
| Silence feed-forward 19 | 29 | 24 | 21 | 11 | 9 | 9 |
| Silence attention 14 | 12 | 0 | 0 | 0 | 1 | 1 |
| Silence attention 19 | 1 | 0 | 0 | 0 | 15 | 15 |

**Two effects repeated.** The intact model solved 24 searches under both wordings. Removing block 14 or silencing only its feed-forward output reduced that to zero. With the feed-forward output silenced the model still solved 17 readings under both wordings, including 12 of the teacher’s 18 successes. This separates a loss of search performance from a complete loss of reading ability.

In block 19, silencing attention alone left no successful searches under both wordings. Removing the entire block left 15. The original ordering between the full deletion and the attention intervention held on both catalogs. The feed-forward intervention in block 19 now kept more searches than removing the whole block. The exact ordering of all edits depends on the test. Neither study establishes that a given numbered block will have the same role in other models.

### Does a closer activation match restore search?

**The direction of the effect depended on how many blocks we removed.** We started with the intact 3.22B student, kept block 14 and [repaired the down projection before each gap](reports/cognition.md#what-if-each-correction-sees-the-errors-from-earlier-cuts). Independent fits used the intact student’s activations. Sequential fits used activations from the actual compressed file with earlier edits already in place. Both used the same 44 training prompts. The corrections replaced existing weights and added no bytes to the smaller files. The 120B model supplied the comparison scores. These edits teach the smaller file to approximate its own parent.

Search requires the correct tool calls in order and a decision grounded in the right measurement. Reading supplies the evidence. The first test has 192 searches and 48 readings. The other year has 120 searches and 24 readings and requires success under both wordings of each case. Kept counts cases the teacher solved that the model also solved. The intact row uses the repeat run. Both tests used offline tools.

| File | Search | Kept | Read | Kept | Other year search | Kept | Read | Kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 47 | 47 | 33 | 33 | 45 | 45 | 18 | 18 |
| Intact rerun | 29 | 10 | 36 | 28 | 24 | 15 | 11 | 11 |
| Unrepaired · 2 cuts | 7 | 4 | 30 | 28 | 0 | 0 | 16 | 16 |
| Independent · 2 cuts | 13 | 5 | 32 | 31 | 3 | 0 | 15 | 15 |
| Sequential · 2 cuts | 22 | 8 | 32 | 29 | 10 | 5 | 13 | 13 |
| Unrepaired · 4 cuts | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Independent · 4 cuts | 14 | 8 | 19 | 18 | 7 | 6 | 3 | 3 |
| Sequential · 4 cuts | 4 | 3 | 27 | 24 | 0 | 0 | 13 | 13 |
| Unrepaired · 8 cuts | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Independent · 8 cuts | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sequential · 8 cuts | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Two cuts saved 6.3% of the file.** The sequential repair gained ten first-test searches over the independent repair and lost one. All 22 searches it completed were cases the intact rerun also solved. On the other year it gained seven searches and lost none. Across the teacher’s successes, it kept three more searches on the first test and five more on the second, but lost two reading successes on each. The [topic comparisons](reports/cognition.md#do-more-topics-benefit-when-we-fit-the-actual-residuals) show how few independent topics separate the models.

**Four cuts saved 12.6%.** Sequential repair reduced the final training activation error from 2.42% to 0.65%. It also lost a net ten searches on the first test and seven on the second. Reading improved in both tests. With eight cuts and a 25.1% saving, the error again fell, from 5.93% to 1.31%. Neither repair solved a search or reading case on either test.

The prediction that sequential repair would retain more teacher searches held only at two cuts. These are development tests in one student. The two wordings share evidence, and the other year has appeared in previous experiments. A better match on the training activations alone cannot select a safe edit.

### Which weight changes caused the trade-off?

**Changing the fitted matrix in block 12 lost searches in every comparison.** After removing four blocks, we had two repairs of exactly the same size. They differed only in the down projections of original blocks 12, 16 and 18. We [tested all eight combinations](reports/cognition.md#which-projection-changed-the-four-block-result). Switching all three from the independent fit to the sequential fit exactly reproduced the sequential file. Each file held 2,807,700,480 stored parameters in 1,624,596,672 bytes.

These are mean changes in solved cases when we switched one matrix from independent to sequential while holding the other two fixed. Each average gives equal weight to the four possible settings of the other two. The same cases recur in every comparison. The second year requires success under both wordings.

| Matrix | Search /192 | Teacher searches /47 | Read /48 | Other year search /120 | Teacher searches /45 | Read /24 |
|---|---:|---:|---:|---:|---:|---:|
| Block 12 | −15.75 | −7.00 | +11.75 | −8.75 | −6.50 | +11.50 |
| Block 16 | +6.25 | +2.50 | −4.25 | +1.25 | +0.50 | −2.50 |
| Block 18 | −1.75 | −1.00 | +0.75 | +0.25 | −0.50 | +0.50 |

Block 12 produced the largest average search loss on both tests, as predicted. Across all four settings it lost 12 to 17 searches per setting on the first test and seven to ten on the other year. It gained no new successful searches in any setting. It improved total reading in all eight comparisons. Changing block 16 increased the search total in six comparisons and tied in two. It hurt reading in all eight. The direction of the block 18 effect depended on the surrounding weights.

**What changed in the first action?** Starting from the independent fit and switching only block 12, the number of initial tool calls on 120 questions requiring retrieval fell from 90 to zero in the familiar wording and from 101 to five after rewording. The [opening action records](reports/cognition.md#did-the-swaps-change-when-the-model-called-a-tool) support the prediction that the model would search less in both wordings. Switching only block 16 raised unnecessary calls on the 24 supplied readings from six to ten under familiar wording. After rewording the count stayed at 14, missing the prediction of an increase.

With only block 16 switched, the first search total rose from 14 to 25. This file kept 11 of 47 teacher searches while keeping just 11 of 33 teacher readings. The intact rerun kept ten searches and 28 readings. The entire search gain came from one of the two initial catalogs. On the other year the file kept eight of 45 teacher searches and just one of 18 teacher readings. These edits change how often the student acts on missing information. We still need a way to improve that decision without sacrificing the ability to use evidence already in hand.

### What did two removals cost in reasoning and games?

**The first repair improved reasoning pairs and damaged play.** In the wider student we removed original blocks 8 and 19. This saved 6.3% of the file. The independent repair fitted each gap from the intact student’s activations and added no bytes. All models had 768 tokens per question or game turn on the [same development problems](reports/cognition.md#does-reconsidering-each-cut-protect-complete-decisions). A pair requires two correct answers.

| File | Pairs /56 | Teacher pairs kept /48 | Missed | Game wins /12 |
|---|---:|---:|---:|---:|
| 120B teacher | 48 | 48 | 0 | 12 |
| Intact 3.22B | 32 | 30 | 18 | 11 |
| Two cuts | 21 | 19 | 29 | 6 |
| Independent repair | 24 | 22 | 26 | 1 |
| Sequential repair | 24 | 22 | 26 | 4 |

The independent repair gained seven teacher pairs and lost four relative to the unrepaired file. It lost all six games the unrepaired file won and won a different game. It retained five of the teacher’s eight evidence pairs, up from two. The intact student retained six. The sequential repair adjusted the second gap after applying the first correction. It gained five teacher pairs and lost two relative to the unrepaired file. It won two new games and lost four. Both repairs retained 22 teacher pairs. Sequential repair kept one more ordering pair and one fewer evidence pair than independent repair. All four student files missed all eight logic pairs.

### Can a smaller edit protect search and reading together?

**The edit recovered reading on both tests. The search result depends on which cases we count.** We started with the four-block reduction that used the sequential correction only in block 16. In block 12 we switched eleven of 33 groups of 256 channels to the sequential correction. All six versions below have 2,807,700,480 stored parameters and occupy 1,624,596,672 bytes. This is 12.6% smaller than the intact file.

To choose the groups, we [used verified teacher actions](reports/cognition.md#can-the-down-projection-distinguish-missing-from-supplied-evidence) and changed the evidence shown for the same question. Centered measures how much a group favors the correct action after subtracting any shift shared across the four evidence states. Loss rewards a higher probability of the correct first token. Reverse takes the lowest centered scores. Random uses one fixed sample. Each exported file reproduced the in-memory intervention on all 288 opening prompts. All original logits returned after rollback.

The first evaluation includes 192 searches and 48 readings with 24 tokens per action. The other year requires success under both wordings on 120 searches and 24 readings. Kept counts the teacher’s successes on the same cases in that mode.

| File | Search | Kept | Read | Kept | Other year search | Kept | Read | Kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 47 | 47 | 33 | 33 | 45 | 45 | 18 | 18 |
| Intact rerun | 29 | 10 | 36 | 28 | 24 | 15 | 11 | 11 |
| Starting file | 25 | 11 | 11 | 11 | 10 | 8 | 1 | 1 |
| All 33 groups | 8 | 5 | 27 | 25 | 0 | 0 | 13 | 13 |
| Centered | 27 | 9 | 27 | 26 | 12 | 9 | 13 | 13 |
| Loss | 23 | 9 | 23 | 23 | 9 | 8 | 12 | 12 |
| Reverse | 23 | 12 | 17 | 17 | 9 | 7 | 5 | 5 |
| Random | 24 | 10 | 23 | 23 | 14 | 9 | 10 | 10 |

**The centered selection failed the retention criterion.** On the first test it [gained five searches and lost three](reports/cognition.md#which-decisions-did-the-centered-groups-recover-or-lose) relative to the starting file. None of the five gains was a teacher success. Two losses were. It gained 16 readings without losing any. On the other year it gained four searches and lost two, including two teacher gains and one teacher loss. It recovered 12 readings without losing any. The random selection shared as many teacher searches as the centered selection on that year and one more on the first test. These results give little support for preferring the centered ranking.

**Three checks explain the limits of this result.**

* On six other exhibits, all files missed every [opening database request](reports/cognition.md#did-the-selected-groups-work-together-after-export). No file got all four evidence states right on a single question. Raising the probability of a command could still leave another token ahead.
* Across the ten ways to divide the six fitting exhibits into halves, centered selection [shared an average of 3.5 groups](reports/cognition.md#did-independent-halves-of-the-lessons-select-the-same-groups) out of eleven. Independent random selections would share 3.67 on average. Loss selection shared 9.5. That stability alone did not protect complete decisions.
* Adding all 33 isolated improvements predicted a gain of 0.510 nats in log probability for the teacher’s opening token. The actual change was −0.034. About half the discrepancy came from [converting logits into probabilities](reports/cognition.md#why-can-the-sum-of-the-effects-have-the-wrong-sign). Most of the rest came from interactions that changed the logits themselves.

### What happens with more time to reason?

The 120B teacher completed 47 searches with direct replies and 188 with deliberation on the same 192 questions. It gained 141 cases and lost none. Its reading score rose from 33 to 48. The [longer-budget comparison](reports/cognition.md#which-searches-survive-when-the-teacher-can-deliberate) scores each file against the corresponding teacher mode. The instruction and token allowance both changed. These tools work against local evidence catalogs. Open-ended internet research remains untested by this experiment.

**The intact 3.22B student had the opposite result.** It fell from 29 searches to three and from 36 readings to 14. It missed 185 of the teacher’s 188 successful searches in deliberation mode. On 209 of the 240 prompts, it exhausted the allowance before completing even its first action. This happened zero times with direct answers. Inference time summed across the panel rose from 14.1 to 420.1 seconds. The student needs to finish its reasoning and act within the budget. This failure already occurs before removing any layers.

### Can the model act on the signal?

**The representation survived much more reliably than the behavior.** We showed the same question twice with the same measurement. One display included the relevant card. The other replaced it with a distractor. We fitted a [linear classifier](reports/cognition.md#can-a-linear-readout-detect-when-the-relevant-card-is-missing) using only the last prompt position on six training exhibits. We chose a site separately in each file by leaving out one training exhibit at a time. The sites were all inputs to feed-forward down projections. The table gives original block numbers and correct decisions at the fitted threshold.

| Student | Block | Other exhibits /192 | Catalog B /96 | Other year /96 | Reworded /96 | Pairs ordered /240 |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 21 | 168 | 92 | 94 | 92 | 240 |
| Four cuts, block 16 repaired sequentially | 15 | 181 | 94 | 87 | 66 | 240 |
| Four cuts, centered groups | 12 | 167 | 83 | 83 | 48 | 240 |
| Eight cuts, sequential | 11 | 147 | 68 | 84 | 68 | 240 |

In all four files the classifier gave the missing card a higher score within every pair outside the fit. The control with half the training quartets reversed ordered 104 of 240 correctly. All four controls selected the same early block. Rewordings reuse cases and these files share a parent, so the comparisons are correlated. The test can pick up a match between names in the question and on the cards. It does not establish general reasoning.

Two results show why the distinction matters. On reworded prompts the centered file’s classifier called every card missing, giving 48 correct decisions out of 96 despite ordering all 48 pairs correctly. And on all 240 missing displays per file the unaided model never selected the database opening token.

**The first attempt to use this signal failed.** We added a [rank-one adapter](reports/cognition.md#can-a-rank-one-edit-recover-the-database-command) to the four-cut file at block 15. It uses the raw activations at the selected site to predict a missing card and writes toward the first token of the database command. It acts on every token. Each adapter adds 11,520 parameters and 23,360 bytes. The base file stays at 1,624,596,672 bytes.

The primary edit completed 24 of 192 searches, down from 25. It gained one and lost two, with the same 11 teacher successes retained out of 47. It completed 12 readings instead of 11, while keeping 11 of the teacher’s 33 readings. On the other year it completed 11 searches under both wordings, up from ten, and kept the same eight of the teacher’s 45. A constant target completed 13. No improvement in the teacher overlap emerged from the primary edit.

All six edits, including the half-strength, double-strength, reversed and control writes, made zero valid first database requests on 144 required cases. They also made zero on the 72 required cases in each wording of the other year. The half-strength and double-strength writes each retained one additional teacher search on the other year. Neither gained a teacher search on the first test. Reloading the base file reproduced every action and generation length in both evaluations.

### Where did the edit lose its effect?

**Later layers weakened this particular write.** On each prompt we [recorded the change](reports/cognition.md#what-happened-to-the-database-signal-in-later-blocks) made by the primary adapter at the last prompt position in block 15. We removed the adapter and injected that same change at the original site or just after the final block. In both injections the prefix was unchanged. Removing the intervention restored all original token scores on all 576 prompts.

The 240 pairs below exclude the fitting prompts. Each contains one missing card and one supplied card. Shift measures how much the database token gained over the web token on missing displays, in logits. The paired effect subtracts the change on the supplied display. An opening requires the database token to beat every alternative.

| Application | Shift | Paired effect | Needed openings /240 | Unnecessary openings /240 |
|---|---:|---:|---:|---:|
| Base file | 0.000 | 0.000 | 0 | 0 |
| Adapter on every token | +0.877 | +0.263 | 0 | 0 |
| Last position in block 15 | +0.553 | +0.361 | 0 | 0 |
| Same change at the end | +3.800 | +2.380 | 128 | 19 |

The final injection increased the database preference more for the missing display in every pair. Its success depended on wording. It triggered just four of 48 required openings on Catalog B. All 19 unnecessary openings came from the reworded test. This experiment uses a temporary connection from a middle block to the end and measures only the first token. The [follow-up](ACTIVATIONS.md#can-the-final-block-use-its-own-activations-to-request-a-card) fits an adapter to the final block’s own activations and checks the complete searches.

**Control with scrambled labels.** With the same nominal gain and final injection, the control triggered 14 of 240 required openings and 29 unnecessary ones. Its paired effect was −0.246 logits and favored the missing display in 89 of 240 comparisons. This supports a contribution from the fitted labels. The two updates can have different magnitudes, and the comparisons reuse templates and cases.

**Double strength.** The stronger write in block 15 still produced zero required openings, whether used at every position or only the last. Transferring its last-position change to the end produced 239 of 240 needed openings along with 69 unnecessary ones. Increasing the write can trade missed requests for extra calls. A model that always chose the database token would get all 240 needed openings and all 240 unnecessary ones.

### Which searches did the final block recover?

**The primary adapter recovered six complete database searches on the first test.** We fitted the same type of rank-one edit on the final block’s own activations. It operates on every token without a hook or a separate classifier. No step uses the correct answer at inference. The file with four blocks removed plus its adapter occupies 1,624,620,032 bytes, 12.6% below the intact 3.22B export. This adapter changed behavior and added 23,360 bytes. The earlier block removals account for all the storage savings.

With 24 tokens per action, the edited file sent 24 valid database requests on the 144 cases requiring one. Of these, 20 named the correct exhibit and six finished the entire search with the right evidence and verdict. Five came from the first catalog and one from the second. There were no extra database openings on the other 96 prompts. The [complete action counts](reports/cognition.md#can-a-rank-one-edit-recover-the-database-command) cover the offline catalogs.

| File | Database searches /144 | Web searches /48 | All searches /192 | Teacher searches kept /47 | Reading /48 | Teacher readings kept /33 |
|---|---:|---:|---:|---:|---:|---:|
| Four cuts | 0 | 25 | 25 | 11 | 11 | 11 |
| Final block, matched | 6 | 24 | 30 | 17 | 12 | 12 |
| Final block, shuffled | 0 | 25 | 25 | 11 | 11 | 11 |
| Final block, constant | 0 | 25 | 25 | 11 | 11 | 11 |
| Final block, double gain | 15 | 19 | 34 | 20 | 9 | 9 |

At the primary strength all six gains were searches the teacher solved. The one lost web search was a case the teacher missed in direct mode. The matched edit gained one teacher reading and lost none. Its inference calls took 17.62 seconds in total and the server allocated 3,178.76 MiB in model, context, compute and adapter buffers.

**The higher search score cost earlier successes.** The double gain issued 103 valid database commands and named the right exhibit on 83 of the 144 required cases. It gained 15 searches and lost six. Ten gains and one loss were teacher successes. It issued 18 unnecessary database commands, gained one reading and lost three. The half gain and reversed edit reproduced the base scores.

These are development cases with a constrained command language. Several variants were tested on them. We need [checks on unaided reasoning and play](ACTIVATIONS.md#does-the-final-block-tool-edit-leave-reasoning-and-games-intact). The teacher solved 188 of these searches with deliberation. Success on more direct searches leaves a large gap to that standard.

**The teacher overlap fell on the other year.** Under both wordings the primary edit completed 11 of 120 searches, up from ten. It gained five and lost four. None of the gains were teacher successes and three of the losses were. It kept five of the teacher’s 45 successes, down from eight, and still kept just one of 18 teacher readings. The edited file finished four database searches under both wordings, up from zero, and seven web searches, down from ten.

Of the 72 cases requiring an initial database command in each wording, the edit named the correct exhibit 18 times under familiar wording and 47 times after rewording. On the 72 cases in each wording where the database should stay closed initially, it opened it once with familiar wording and 23 times after rewording. The next improvement must distinguish a missing record from evidence already present across different phrasings.

### Did the tool edit preserve reasoning and play?

**The four-cut student fails before the adapter is added.** This file removes original blocks 8, 13, 17 and 19 and uses a sequential correction in block 16. It saves 12.6% of file bytes. The separate [unaided tests](reports/cognition.md#did-the-final-block-edits-also-preserve-reasoning-and-play) gave every model 768 tokens per question or turn. A pair requires two correct answers.

| File | Pairs /56 | Teacher pairs kept /48 | Missed | Games /12 |
|---|---:|---:|---:|---:|
| 120B teacher | 48 | 48 | 0 | 12 |
| Intact 3.22B | 32 | 30 | 18 | 11 |
| Two cuts without repair | 21 | 19 | 29 | 6 |
| Four cuts with repair | 2 | 2 | 46 | 0 |
| Same four cuts with the earlier final-block edit | 0 | 0 | 48 | 0 |

The four-cut base finished all 112 replies, answered 17 correctly and solved one grid pair and one evidence pair. Every logic, riddle, ordering, rule and balance pair failed. The earlier final-block edit that gained six teacher searches answered 15 questions correctly and lost both remaining pairs. This comparison alone cannot distinguish the effect of removing two additional blocks from the effect of repairing the gaps. The [next depth test](ACTIVATIONS.md#which-of-the-additional-cuts-damaged-reasoning) isolates them.

### Why did rewording trigger extra requests?

Both the original model and the edit contributed. We compared the same 48 supplied displays from the second year under two wordings. The margin of the database token over the strongest other action averaged −3.90 logits on familiar prompts and −2.57 after rewording. The earlier final-block adapter added 1.64 and 2.47 respectively. Both movements favored an unnecessary request.

For each record we [exchanged the two components independently](reports/cognition.md#which-part-of-the-database-preference-moved-with-the-wording). The familiar scores predicted one unnecessary opening. Substituting the reworded base margin alone predicted nine, and substituting the reworded adapter contribution alone predicted five. Combining both changes predicted 23. The two unmodified combinations matched all 96 live choices of whether to issue a database command on these supplied displays. The mixed combinations are calculations. They do not measure complete commands or searches.

### Did crossing the questions and cards help?

We used six training exhibits with teacher-verified search histories. For each pair of exhibits we changed which one the question requested and independently changed which record the model saw. This gave 480 [training prompts](ACTIVATIONS.md#can-crossed-questions-and-cards-isolate-the-evidence-match). A question or card alone no longer predicts whether the model needs a lookup. The edits each add 11,520 parameters in a 23,360-byte adapter. The two tests reuse development catalogs.

Match places extra weight on the interaction between the question and card. Plain uses the same target margins with ordinary ridge regression. Lift asks for a fixed increase in the database score on missing displays. Sign reverses the relation on half the grids. Mid asks for the same margin everywhere. The following [results](reports/cognition.md#can-a-rank-one-edit-recover-the-database-command) use 24 tokens per action. The other year requires success on the same question in both wordings. Kept refers to teacher search successes.

| Four-cut file | Searches /192 | Kept /47 | Read /48 | Other year /120 | Kept /45 | Read /24 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 25 | 11 | 11 | 10 | 8 | 1 |
| Earlier final-block edit | 30 | 17 | 12 | 11 | 5 | 1 |
| Match | 24 | 12 | 12 | 11 | 8 | 1 |
| Plain | 25 | 12 | 11 | 10 | 8 | 1 |
| Lift | 28 | 14 | 11 | 18 | 10 | 1 |
| Sign | 22 | 9 | 10 | 6 | 4 | 0 |
| Mid | 25 | 11 | 11 | 10 | 7 | 0 |

**The primary comparison failed to beat plain fitting on teacher overlap.** Match cut unnecessary database requests on the full reworded panel from 23 to one relative to the earlier edit. It raised them from one to 13 under familiar wording. It completed zero database-first searches under both wordings even though it named the correct exhibit 40 times in both. The eleven successes were all web-first searches.

**The simpler Lift comparison showed a small gain on this file.** It kept all previously shared teacher searches and gained three on the first test and two on the other year. It lost one other search on the first test. Reading stayed at eleven because two teacher successes replaced two others. Lift missed 33 and 35 teacher searches respectively. It kept only 11 of 33 teacher readings on the first test and one of 18 on the other year. Both unedited runs reproduced all original actions after adapter removal. We [repeated the procedure on the intact student](INQUIRY.md#did-the-edit-transfer-across-model-sizes).

**Where did the searches fail?** On the first test Match requested the right exhibit on 65 of 144 cases that needed it. The [remaining decisions](reports/cognition.md#what-happened-after-a-correctly-addressed-database-request) split into 32 wrong or absent second requests, 25 unnecessary follow-ups, five wrong verdicts with correct supporting values and three complete successes. Lift had 16 correct initial commands. Nine added an unnecessary request, three gave a wrong verdict and four finished correctly. The [follow-up experiment](ACTIVATIONS.md#can-an-edit-learn-to-finish-a-search-without-changing-the-opening) targets these later decisions.

### Did the edit transfer across model sizes?

**Lift’s gains did not transfer.** We refitted each edit on the 26-block student’s own final feed-forward activations. This tests the [same fitting rules](ACTIVATIONS.md#does-the-matching-rule-transfer-to-the-intact-student) at two depths of one student family. The 480 training displays and both development tests stayed fixed. The second year again requires success under both wordings. Kept counts searches the teacher also solved.

| Intact file | Searches /192 | Kept /47 | Read /48 | Other year /120 | Kept /45 | Read /24 |
|---|---:|---:|---:|---:|---:|---:|
| Unedited | 29 | 10 | 36 | 24 | 15 | 11 |
| Match | 10 | 2 | 10 | 9 | 6 | 3 |
| Plain | 46 | 15 | 36 | 24 | 15 | 10 |
| Lift | 30 | 10 | 36 | 22 | 14 | 11 |
| Sign | 0 | 0 | 20 | 0 | 0 | 7 |
| Mid | 32 | 14 | 35 | 20 | 14 | 11 |

**Plain recovered 17 searches without losing any on the first test.** Sixteen began with a database command and one with a web request. Five of the gains were teacher successes. Plain still missed 32 teacher searches and five teacher readings. On the second year it exchanged one teacher search for another and lost one teacher reading. Removing the adapters reproduced the original actions on both tests.

The [direct comparison](reports/cognition.md#can-a-rank-one-edit-recover-the-database-command) allows only 24 tokens per action. The teacher completed 188 of 192 searches under the [longer deliberation setting](reports/cognition.md#which-searches-survive-when-the-teacher-can-deliberate). The direct scores say little about that stronger target. The adapter adds 11,520 parameters and 23,360 bytes. For Plain the first panel took 17.24 seconds of inference against 14.08 unedited. Device allocation including context rose from 3,689.79 to 3,689.81 MiB. The number and length of calls changed. These edits save no space.

**Plain fails the preservation test.** With 768 tokens per turn, the student answered 74 of 112 unaided questions correctly, up from 70. It solved 33 of 56 pairs, up from 32. The [individual comparisons](reports/cognition.md#did-the-final-block-edits-also-preserve-reasoning-and-play) show three newly solved pairs and two losses, one evidence pair and one riddle. Both losses were teacher successes. Plain retained 31 of the teacher’s 48 pairs and solved zero of eight logic pairs. Wins fell from 11 to nine on the 12 games the teacher won. Rerunning the unedited file through the same loader reproduced all 112 original answer records and all 12 game records exactly.

### Can the edit leave the rest of a command alone?

Match produced 161 invalid or unfinished opening actions out of 240 on the intact student. Plain produced one. To test whether the database preference was interfering with later tokens, we supplied correct command prefixes and refitted only the input side of each adapter. We constrained it to preserve its response on 480 training openings while suppressing its response later in the command.

On 1,560 [held-out positions](reports/cognition.md#can-the-database-edit-leave-the-remaining-tokens-alone) from the same training exhibits, both protected edits retained about 2% of their original activity. On [480 other openings](reports/cognition.md#how-well-did-the-opening-constraint-transfer), the relative root mean square change ranged from 3% to 14% with protection and 109% to 179% without it.

**The distinction survived live generation.** On the first test, protected Match fixed all 161 malformed or unfinished openings and introduced one new failure. Of those 161 cases, 27 became complete searches. Dropping the protection also fixed the formatting but lost all 22 correct initial database requests. The protected edit retained 18 of those and gained seven. On the [same 18 cases](reports/cognition.md#what-changed-on-the-same-commands-after-suppression) it finished ten searches, up from seven. The unedited file had zero malformed openings and zero correct database requests.

**The gain in correct decisions was smaller.** Protected Match solved 44 searches compared with 29 unedited. It kept all ten previously shared teacher successes and added six. It still missed 31 of the teacher’s 47 successes. The 36 reading successes stayed identical. On the other year, invalid openings fell from 89 to zero with familiar wording and from 77 to 13 after rewording. Requiring success under both wordings, it gained one teacher search, lost one teacher reading and missed 29 of 45 teacher searches.

**The benefit depends on the starting edit.** Plain already produced only one invalid opening on the first test. Protecting Plain kept that count at one. On the other year it raised invalid openings from seven to nine under rewording. Compared with the unedited student, protected Plain gained seven teacher searches on the first test. It traded one teacher search for another on the other year and lost one teacher reading. These are repeated development tests within one model family. The [paired outcomes and inference costs](reports/cognition.md#can-a-rank-one-edit-recover-the-database-command) include both unconstrained comparisons and the unedited replays.

### Did protecting the opening also protect reasoning?

No. Protected Match got 70 of 112 questions and 32 of 56 pairs right, exactly the unedited totals. The [case comparison](reports/cognition.md#did-the-final-block-edits-also-preserve-reasoning-and-play) reveals two gains and two losses. It lost one evidence pair and one riddle that the teacher also solved. Both students kept 30 of the teacher’s 48 pairs and missed every logic pair. The edit lost two previously won games and gained one, leaving ten wins against the teacher’s twelve. Correcting the command failure left a measurable cost elsewhere.

### Which additional removal stopped search?

**Either one was enough.** Starting with blocks 8 and 19 removed, the student completed seven searches. Removing either 13 or 17 lost all seven. Four of those were teacher successes. The paths to failure differed. The [first-action counts](reports/cognition.md#which-successes-changed-with-each-additional-cut-or-repair) cover 192 searches and 48 supplied readings. The 120B teacher solved 47 searches and 33 readings with the same 24-token action limit.

| Removed blocks | Invalid or unfinished | Database calls | Web calls | Correct first requests | Searches | Readings |
|---|---:|---:|---:|---:|---:|---:|
| 8 and 19 | 4 | 0 | 27 | 8 | 7 | 30 |
| Also 13 | 123 | 0 | 0 | 0 | 0 | 2 |
| Also 17 | 171 | 0 | 65 | 11 | 0 | 1 |
| Also 13 and 17 | 240 | 0 | 0 | 0 | 0 | 0 |

The [bypass replay](reports/cognition.md#what-did-each-additional-cut-cost-before-repair) reproduced the top token of each exported file on all 44 prompts. As predicted, dropping 13 changed the next-token distribution more than dropping 17 on the 22 check prompts. Both three-cut files have 2,917,020,672 stored parameters. They differ by 811,008 bytes because the removed attention matrices have different precision. The file missing 17 had lower distribution cost but produced 48 more invalid or unfinished openings.

After all four removals, refitting the down projections restored valid first replies on all 240 cases in three separate repairs. The independent fit completed 14 searches, the sequential fit four and a mix of the two 25. They solved 19, 27 and 11 readings respectively. All three use the same 1,624,596,672 bytes as the unrepaired file. Repairing command syntax alone leaves the student unable to choose and apply evidence reliably.

**The collapse preceded the repair.** With 768 tokens per turn, the uncorrected four-cut file finished 107 of 112 replies, answered nine questions correctly and solved zero pairs. It won zero games. The mixed repair finished all 112, answered 17 correctly, restored two teacher pairs and won zero games. The [two-cut baseline](reports/cognition.md#does-reconsidering-each-cut-protect-complete-decisions) had solved 21 pairs and won six games. The 120B teacher solved 48 pairs and won all twelve.

The four-cut file has 2,807,700,480 stored parameters including padding. During the direct tool panel its server allocated 3,178.74 MiB against 3,689.79 MiB for the unedited model. On the 44 diagnostic prompts median time to first logits fell from 30.50 to 25.84 milliseconds, excluding tokenization and model loading. These savings came with large losses on every capability measured here.

### Did measuring the calculation help us choose layers?

**The primary comparison tied.** We ranked removals using the [change to the student’s next-token distribution](reports/cognition.md#does-measuring-the-calculation-change-which-blocks-survive). Open scores the start of a response. Span also scores the middle of a calculation and its conclusion, or the middle and end of a tool command. Those extra steps came from training examples. We protected the same blocks and held deployment size fixed within each comparison.

Both paths dropped block 6 first. Open next dropped 24, while Span dropped 11. At four and eight removals the paths converged. We verified that each of those two pairs of files was byte identical and produced identical actions. For these ties one copy under the Open name suffices for the longer tests. Each deployment reproduced the corresponding bypass prediction on all 58 check positions with callbacks disabled.

At two removals, Span had a small advantage in combined distribution cost on the selection examples, 0.255 versus 0.266. On the check examples Open was closer at all three positions. Its combined cost was 0.314 versus 0.431 for Span. Lower is closer to the intact student, which itself misses many teacher successes.

| File | Stored parameters | File bytes | Allocated MiB | Initial calls /240 | Searches /192 | Teacher searches kept /47 | Readings /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intact | 3,244,981,248 | 1,858,489,248 | 3,689.79 | 146 | 29 | 10 | 36 |
| Open2 | 3,026,340,864 | 1,741,542,976 | 3,434.26 | 197 | 10 | 5 | 1 |
| Span2 | 3,026,340,864 | 1,741,542,976 | 3,434.26 | 0 | 0 | 0 | 23 |
| Both four-cut files | 2,807,700,480 | 1,624,596,672 | 3,178.74 | 0 | 0 | 0 | 17 |
| Both eight-cut files | 2,370,419,712 | 1,392,326,112 | 2,669.23 | 0 | 0 | 0 | 0 |

**Where the 197 calls went.** Open2 began 115 times with a database request and 82 times with a web request. It made unnecessary calls on 37 of 48 supplied readings. Only 63 searches began with the required tool and argument. Of these, 16 failed to make a necessary second request correctly, 21 made an extra request, one failed to finish a valid reply, four cited incorrect evidence and eleven gave the wrong verdict. Ten completed the [entire search](reports/cognition.md#which-successes-changed-with-each-additional-cut-or-repair). Open2 gained two teacher searches and lost seven relative to the intact student.

The eight-cut file saved 25.1% on disk. Median prefill fell from 32.53 milliseconds to about 23 on these prefixes. It produced 201 invalid and 39 unfinished first replies. The speedup has little practical value at that level of damage. The [next test](ACTIVATIONS.md#why-did-two-equally-small-files-differ-by-197-requests) isolates all combinations of blocks 6, 11 and 24.

### What could the students do with a correct calculation?

We used [50 training pairs from separate families](reports/cognition.md#can-the-smaller-files-use-a-supplied-calculation) and supplied a correct calculation, the same values reassigned to different labels, or no work. We counted a pair only if the correct distinguishing token ranked first in the vocabulary for both answers. This probes a particular answer format. It allows no claim of unaided success.

On 25 riddle pairs, Span2 kept all four intact successes with correct work and added one. Open2 kept one, lost three and gained two. All three scored zero pairs with rotated or missing work. Both four-cut files scored zero pairs even with correct work, although the correct token beat the opposite answer on 33 of 50 individual questions. Neither answer won against the whole vocabulary on any question.

On the 25 logic pairs, even the intact model scored zero. With the correct calculations it favored the correct token over the opposite answer on 26 of 50 questions but on both sides of only one pair. This format has too little baseline performance to measure further losses in logic. The separate unaided tests remain necessary.

### Which reasoning problems did both cuts break?

The 120B teacher solved 48 of 56 pairs and won all twelve games with 768 tokens per turn. The intact 3.22B student solved 32 pairs, of which 30 were teacher successes. We then removed blocks 8 and 19 and tried two different third cuts. The [paired comparison](reports/cognition.md#which-successes-changed-with-each-additional-cut-or-repair) counts an answer only when both versions of a problem were solved.

| Missing blocks | Pairs solved | Teacher pairs kept | Teacher pairs missed | Games won | File bytes | Buffers MiB | Run seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 and 19 | 21 | 19 | 29 | 6 | 1,741,542,976 | 3,434.26 | 178.5 |
| Also 13 | 5 | 5 | 43 | 0 | 1,683,475,328 | 3,306.89 | 207.7 |
| Also 17 | 6 | 6 | 42 | 2 | 1,682,664,320 | 3,306.11 | 181.8 |

**Both third cuts lost the same twelve previously shared pairs and five previously won games.** Each lost two more shared pairs. Removing 17 added one new teacher pair. Neither third cut retained a single balance pair, and just three of the original 19 teacher pairs survived both cuts. The file savings were about 3.4% relative to the two-cut model. Neither run finished faster on this workload. Seconds include generated answers and turns, so they depend on how the model played.

### Could a projection replace one missing block?

We trained [rank 16 adapters](ACTIVATIONS.md#can-a-small-down-projection-replace-one-missing-block) to predict what the missing block would have added. Each adapter needs 368,960 bytes. The donor is a local student with one more block. The reference for task performance remains the 120B teacher.

**The internal effect repeated four times.** On 44 prompts excluded from training, balancing stages gave the smallest error at the opening and later command positions in all four models. Giving each token the same weight worked best on context in all four. At block 13, shifting the targets to unrelated prompts brought the next-token distribution closer to the donor than the correctly matched training did. The [diagnostics and controls](reports/cognition.md#how-much-of-one-missing-update-can-a-small-adapter-reproduce) show why a closer distribution alone cannot identify the right repair.

The table follows the balanced adapter through [complete decisions](reports/cognition.md#did-replacing-the-missing-update-restore-complete-decisions) on the first catalog. Searches and supplied readings are scored separately. Each cell compares the same file before and after attaching its adapter. Teacher columns count successes on the exact cases the 120B teacher solved.

| Block predicted | Searches of 192 | Teacher searches of 47 | Readings of 48 | Teacher readings of 33 |
|---|---:|---:|---:|---:|
| 13 | 0 → 0 | 0 → 0 | 2 → 16 | 2 → 14 |
| 17 | 0 → 0 | 0 → 0 | 1 → 0 | 1 → 0 |
| 24 | 10 → 14 | 5 → 6 | 1 → 0 | 1 → 0 |
| 11 | 0 → 12 | 0 → 1 | 23 → 5 | 11 → 4 |

At block 13 the student gained 14 teacher readings but lost both original ones. At block 24 it gained three teacher searches and lost two. It requested tools on 47 of 48 supplied readings. At block 11 it started 77 searches with the right tool and argument and finished twelve. Only one of those twelve was a teacher success. The next checks compare equal-size controls, another catalog, unaided reasoning and games.

### Why did the repairs miss the rule change?

Two problems supply the same clues. Changing two instruction tokens changes the right answer. We measured how much the missing block changed its output between the two problems, then compared that change with what the adapter wrote. The [initial test](reports/cognition.md#does-the-adapter-follow-the-problem-when-the-rule-changes) used twelve pairs excluded from fitting. Error is relative to the magnitude of the actual change. Predicting no change scores 1.00.

A rank 16 edit can write only along sixteen output directions. Even if it knew the exact change to make, the original directions at block 11 would leave **98.7% error**. We tested a different way to select those directions. Alongside ordinary examples we showed the fit the differences between twelve training pairs the 120B teacher had solved.

| Missing block | Original error floor | New error floor | Original edit | Change input fit only | Change directions only | Change both |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 0.987 | 0.376 | 0.990 | 0.989 | 0.385 | 0.385 |
| 13 | 0.967 | 0.372 | 0.973 | 0.971 | 0.392 | 0.382 |
| 17 | 0.986 | 0.674 | 0.991 | 0.992 | 0.709 | 0.710 |
| 24 | 0.932 | 0.875 | 1.008 | 1.007 | 0.946 | 0.947 |

**Changing the directions helped at every site.** Changing only how the model selects among the old directions moved error by at most 0.002. The [combined intervention](ACTIVATIONS.md#is-the-projection-missing-the-direction-or-the-input-signal) beat the change of directions alone at two of the four sites. Each adapter still used 368,960 bytes. The local donor provided the activations. The 120B teacher determined which examples qualified for training.

The [first catalog](reports/cognition.md#did-replacing-the-missing-update-restore-complete-decisions) showed no corresponding improvement in teacher retention. At block 11 the combined edit held the same one teacher search and four teacher readings as the original adapter. At block 24 it gained one teacher search but lost two, leaving five of 47 and zero of 33 teacher readings. Answer generation and interactive play require separate tests.

### Is the repair reading the clues or repeating the instruction?

All twelve rule pairs used the same two-token change. We [replicated the test](reports/cognition.md#what-changed-after-removing-the-average-instruction-response) on another 170 pairs the teacher solved, keeping the instruction change fixed while varying the clues. The fraction of squared change that differed across problems depended on the block. At block 11 it was 15–16%. At block 24 it was 90–93%.

**A constant nearly matched the improvement at block 11.** A single vector learned from the twelve training pairs had errors of 0.422, 0.427 and 0.425 across the three panels. The new adapter scored 0.423, 0.427 and 0.424. Once we removed the average switch response, its errors were 1.000, 0.999 and 0.999. This explains how a large gain in a local reconstruction test can coexist with a failure to follow individual problems.

### Can we preserve the differences between problems?

We [trained directly on those differences](reports/cognition.md#can-the-fit-track-variation-across-rule-switches). We moved the 56 pairs in Confirmation into training for this follow-up, bringing the training count to 68. We evaluated the remaining panels of 55 and 59 pairs separately. These are exploratory results on panels already used for diagnosis.

Each entry below is the error after removing the average switch response. Lower is better. A fixed response scores 1.00. The control reassigns the new targets to different problems within each training group. The file budget remains one rank 16 adapter.

| Missing block | Previous fit | Centered, 12 pairs | Centered, 68 pairs | Reassigned, 68 pairs |
|---|---:|---:|---:|---:|
| 11 | 0.999 / 0.999 | 0.983 / 0.982 | 0.876 / 0.873 | 0.991 / 1.014 |
| 13 | 0.973 / 0.984 | 0.939 / 0.953 | 0.777 / 0.788 | 1.000 / 0.988 |
| 17 | 0.975 / 0.977 | 0.972 / 0.974 | 0.869 / 0.857 | 1.024 / 1.018 |
| 24 | 0.917 / 0.907 | 0.921 / 0.909 | 0.875 / 0.869 | 1.009 / 0.968 |

Three sites cleared the [predefined screen](ACTIVATIONS.md#can-supervision-target-the-variation-between-problems). The change was smaller at block 24. On separate logic and riddle pairs with different changes, the four centered fits left relative errors between 0.986 and 1.008. The method learned some variation between problems with the same rule switch. General reasoning transfer is still unproven.

### Which block stopped the student from asking for evidence?

We [tested all eight combinations](reports/cognition.md#can-the-effect-of-dropping-one-block-reverse-with-a-different-neighbor) of keeping or removing blocks 6, 11 and 24. Each row uses the same 240 cases in the first catalog. The first two result columns count initial requests, including unnecessary ones. The final two count successful searches and readings with block 11 absent.

| Other removals | Calls with 11 | Calls without 11 | Searches without 11 | Readings without 11 |
|---|---:|---:|---:|---:|
| None | 146 | 0 | 0 | 27 |
| 6 | 240 | 0 | 0 | 23 |
| 24 | 185 | 0 | 0 | 33 |
| 6 and 24 | 197 | 0 | 0 | 21 |

Removing block 11 eliminated every initial request across the four comparisons. The earlier prediction about block 24 held only when both other blocks remained. Removing 24 added 39 requests in that case, removed 43 when block 6 was already gone, and changed none with block 11 absent. This is a causal result for these files and this catalog. It does not identify which weights within block 11 are essential.

### Did the repair change the immediate answer?

The two remaining panels contain 114 pairs that the 120B teacher solved with time to work. To isolate the effect of the edit on [immediate answers](reports/cognition.md#did-a-better-representation-of-the-rule-change-the-answer), we closed the smaller model’s work field empty. Both questions had to be correct. Choosing between two names is easier than ranking the correct name first among every possible token.

| Block | Two choices before | Centered | Reassigned | Full vocabulary before | Centered | Reassigned |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 4 | 2 | 2 | 2 | 1 | 0 |
| 13 | 3 | 6 | 5 | 2 | 3 | 2 |
| 17 | 3 | 2 | 4 | 0 | 1 | 0 |

At block 13 the centered edit led the control by one pair under both scoring rules. At block 17 it trailed the control by two pairs in the two-name test. Even the local donors solved only one or two full-vocabulary pairs. These results are too weak to demonstrate improved reasoning. The [unaided comparison](ACTIVATIONS.md#does-the-centered-fit-preserve-unaided-reasoning-with-a-work-budget) allows 768 tokens per turn for every model.

### Which part of block 11 kept search alive?

The 26-block student used a tool first on 146 of 240 offline cases. Removing block 6 raised that to 240, including 48 cases where the answer was already available. We tested [two separate outputs of block 11](reports/cognition.md#can-retaining-feed-forward-11-recover-complete-searches) on each version. We set one matrix at a time to zero and kept the file size fixed.

| Starting file | Output disabled | Tool openings /240 | Completed searches /192 | Supplied readings /48 |
|---|---|---:|---:|---:|
| Intact | Neither | 146 | 29 | 36 |
| Intact | Attention | 67 | 16 | 33 |
| Intact | Feed-forward | 0 | 0 | 28 |
| Without block 6 | Neither | 240 | 19 | 0 |
| Without block 6 | Attention | 170 | 3 | 5 |
| Without block 6 | Feed-forward | 0 | 0 | 23 |

Disabling both outputs reproduced every recorded action and answer from deleting block 11 in each version. The effect of attention depended on what happened upstream. Disabling attention in the intact file gained two searches the teacher solved and lost one. With block 6 already gone it gained zero and lost eight. Even the 170 surviving requests went exclusively to the database, including cases that required a web measurement first.

We then [changed the positions](reports/cognition.md#where-does-block-11-affect-the-first-decision) at which the feed-forward computation could contribute. The 96 demonstration prompts included 72 needing a lookup. The counts below measure whether the leading token opened either tool. Every full-position suppression matched the entire logit vector of its corresponding independently edited file across all 384 checks covering both branches and backgrounds.

| Positions suppressed at block 11 | Intact /72 | Without block 6 /72 |
|---|---:|---:|
| None | 60 | 72 |
| Only the last token | 60 | 70 |
| All earlier tokens | 0 | 0 |
| Only the instruction segment | 0 | 53 |
| Only the two database cards | 43 | 72 |
| Only the measurement | 46 | 72 |
| Only the five response tokens | 21 | 70 |
| Everywhere except the instructions | 0 | 49 |

On the intact student, keeping only one of [seven segments](reports/cognition.md#which-parts-of-the-prompt-affect-tool-requests) active never produced a tool opening. Several positions appear to work together. The instruction segment is also the longest at 132 tokens. This experiment leaves length, location and content confounded. Removing block 6 changed which segments mattered. Recheck the intervention after each edit before deciding which computation to keep.

### How much did the smaller files preserve?

The [new physical files](reports/cognition.md#can-a-smaller-block-keep-the-original-order-of-computations) remove equal numbers of attention and feed-forward computations. In the first two, attention from block 10 now feeds the original feed-forward computation from block 11. This preserves their execution order. The four- and eight-cut experiments instead chose where to split the blocks using 22 development prompts. The files run independently.

| File | Size in decimal GB | Searches /192 | Shared with teacher /47 | Readings /48 | Shared with teacher /33 |
|---|---:|---:|---:|---:|---:|
| 120B teacher | — | 47 | 47 | 33 | 33 |
| Intact student, rerun | 1.858 | 29 | 10 | 36 | 28 |
| Remove 11 | 1.800 | 0 | 0 | 27 | 25 |
| Split one | 1.800 | 3 | 3 | 32 | 21 |
| Remove 6 and 11 | 1.742 | 0 | 0 | 23 | 11 |
| Split two | 1.742 | 5 | 3 | 13 | 6 |
| Earlier sequential repair (chain2) | 1.742 | 22 | 8 | 32 | 29 |
| Split four | 1.625 | 0 | 0 | 0 | 0 |
| Split eight | 1.392 | 0 | 0 | 0 | 0 |

The first split looks better on total readings. Among the teacher’s reading successes it gained seven and lost eleven relative to removing 11. The second gained none and lost five relative to removing both blocks. The first split made nine web requests and the second made 127 database requests. Each completed just three searches shared with the teacher. The tests allow 24 tokens per action and require the right sequence of calls and an answer grounded in the evidence. These are reused offline tests.

All four splits were closer to the intact next-token distribution than their equal-size controls on another 22 development prompts. Every exported model reproduced the leading token and measured divergence of the corresponding activation experiment across all 44 prompts. The eight-cut file reduced median prompt processing from 29.82 to 22.18 milliseconds and server buffer allocation from about 3,690 to 2,669 MiB. It ran out of tokens on every opening action. The smaller files failed the capability test.

Two checks put the small recoveries in context. The original intact run finished 28 searches. Its rerun gained one search outside the teacher’s successes and exchanged one teacher-solved reading for another. The earlier sequential repair at exactly the same size as the two-cut file outperformed the new split on both searches and readings. That repair still solved only 24 of 56 unaided reasoning pairs and won four of 12 games. The intact student solved 32 pairs and won 11 games. The teacher solved 48 pairs and won all 12 games.

### Did the search recovery repeat on a different year?

The [alternate catalog](reports/cognition.md#does-the-result-repeat-with-a-different-evidence-year) changes topics, records and dates. Each case is asked twice. Both requires a successful search and grounded decision under each wording. The reading control provides the evidence and also requires both wordings. The teacher solved 45 searches and 18 readings under both wordings.

Disabling attention in block 11 while keeping the rest of the intact student gained two teacher searches and lost one on the first comparison. On the alternate catalog, it gained zero and lost 13 of the 15 searches shared with the teacher. Disabling the feed-forward output eliminated successful searches under both wordings in both backgrounds. Disabling both outputs reproduced the actions and answers from physically deleting the block on every record in each wording.

| Model | Search A /120 | Search B /120 | Both /120 | Shared /45 | Read both /24 | Shared /18 |
|---|---:|---:|---:|---:|---:|---:|
| Intact student | 32 | 25 | 24 | 15 | 11 | 11 |
| Remove 11 | 0 | 0 | 0 | 0 | 13 | 13 |
| Split 1 | 0 | 0 | 0 | 0 | 14 | 9 |
| Remove 6 and 11 | 0 | 0 | 0 | 0 | 7 | 4 |
| Split 2 | 1 | 0 | 0 | 0 | 1 | 1 |
| Earlier sequential repair | 14 | 19 | 10 | 5 | 13 | 13 |
| Split 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| Split 8 | 0 | 0 | 0 | 0 | 0 | 0 |

The three and five search successes on the first panel did not translate into reliable search on the second. Among the four split files, only the two-cut file succeeded even once in either wording. Reproducing the effect of a weight edit on the next token is useful for testing the intervention. Choosing edits for deployment still requires measuring full decisions on other cases.

### Which cuts protected more searches?

We compared [all 88 pairs](reports/cognition.md#can-complete-responses-guide-layer-removal) of eligible blocks that remove the same number of weights and the same number of file bytes. We supplied each correct prefix in a training response and measured how much skipping two blocks changed the student’s predictions. The later block always received the input produced by the earlier intervention. The 36 training examples contained 535 token positions, including the decision to stop.

Matching the student’s original distribution at three positions selected blocks 18 and 24. Scoring all positions selected the same pair. The choice ranked fifteenth under a third rule that protects the weakest skill by penalizing increases in the loss on verified response tokens. That rule preferred removing 15 and 24. The [independent exports](reports/cognition.md#did-full-response-measurements-predict-the-physical-files) exactly reproduced the measured leading token, divergence and target loss at all 1,070 positions across selection and check prompts.

| File | Search /192 | Shared /47 | Read /48 | Shared /33 | Other year search /120 | Shared /45 | Other year read /24 | Shared /18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 120B teacher | 47 | 47 | 33 | 33 | 45 | 45 | 18 | 18 |
| Intact student | 28 | 10 | 36 | 28 | 24 | 15 | 11 | 11 |
| Earlier sequential repair | 22 | 8 | 32 | 29 | 10 | 5 | 13 | 13 |
| Remove 18 and 24 | 23 | 7 | 33 | 22 | 20 | 12 | 8 | 8 |
| Remove 15 and 24 | 4 | 3 | 24 | 18 | 0 | 0 | 5 | 5 |

All three smaller files have 3,026,340,864 stored parameters including padding and use 1,741,542,976 bytes, saving 6.29% of the quantized file. Removing 18 and 24 reduced server allocations from about 3,690 to 3,434 MiB. Median processing time on the forced responses fell from 33.17 to 30.36 milliseconds. These timings exclude free generation.

The [complete decision tests](reports/cognition.md#did-the-selected-cuts-preserve-full-decisions) allow 24 tokens per action. The second year requires success under both wordings. Against the earlier repair, cutting 18 and 24 gained seven teacher searches and lost none there. It lost five teacher readings and gained none. On the first test, it lost two teacher searches and gained one. The small gain in total readings there concealed eight teacher losses and one gain. The intact student and the teacher still outperform these cuts on search. The new file made no initial database requests on either test.

The prediction about protecting the weakest skill failed. Removing 15 and 24 produced 73 cutoffs and 56 invalid openings on the first 240 cases. The rule evaluated the probability of a correct token after a correct prefix, even in cases where the intact student would already have made an error. Neither the original file nor any cut exactly reproduced a complete scripted logic or riddle calculation on the selection prompts. Only free generation can show which alternative calculations work.

### Can the student finish the request?

Four of 88 cuts reproduced at least one complete database request on the selection prompts. Three reproduced at least one web request. No cut did both. We chose a leading pair for each tool and [exchanged one of their cuts](reports/cognition.md#did-changing-one-removal-change-where-the-command-failed). These choices followed the first scan. The new prompts change wording and topics.

| Blocks removed | Changed database /12 | Changed web /6 | Changed verdict /6 | Full searches /192 | Read /48 | Other year search /120 | Other year read /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 and 20 | 3 | 3 | 0 | 10 | 0 | 0 | 0 |
| 6 and 24 | 0 | 2 | 0 | 10 | 1 | 6 | 0 |
| 20 and 21 | 0 | 0 | 3 | 0 | 30 | 0 | 13 |
| 21 and 24 | 0 | 6 | 0 | 9 | 6 | 3 | 1 |

The first three columns require every target token including stop to rank first. The other columns score independent decisions. With block 21 absent, deleting either 20 or 24 preserved the opening of all six changed web requests. Deleting 20 broke the argument all six times. Deleting 24 preserved all six requests. The advantage for web requests and the opposite effect on supplied readings repeated in both decision panels.

The database result was weaker. With block 6 absent, changing the other cut from 24 to 20 recovered all 12 database requests during selection. Only three survived on the changed topics. The model failed all supplied readings. A file that can finish both kinds of command can still fail to decide when it has enough information.

### Can we reuse the map on another student?

The [partner test](reports/cognition.md#which-block-interactions-repeated-on-the-same-two-partners) asks whether the safer of two blocks to remove depends on which other block is already missing. We compared predictions at every position of a verified response. For each pair of alternatives we fixed the two partners that gave the clearest opposite preferences. We required both differences to reach 0.02 on the bounded divergence score. That cutoff was chosen after the initial scan. We kept it fixed for replication.

We then measured the same alternatives with the same two partners. Both directions had to agree to count as a repeat. Strong repeats also had to clear both original gaps. The reassigned column gives the expected count of direction repeats if each comparison gets two randomly assigned, distinct partners from the same precision class. Cases and blocks overlap. The columns count related tests, with no claim of independent replication.

| Map used | Test | Locked | Repeat | Strong | Reassigned | Rank correlation | Winner rank /88 |
|---|---|---:|---:|---:|---:|---:|---:|
| 3.22B | 3.22B, new examples | 53 | 48 | 32 | 10.26 | 0.908 | 1 |
| 3.22B | 2.39B, original examples | 53 | 21 | 12 | 8.15 | 0.523 | 51 |
| 3.22B | 2.39B, new examples | 53 | 21 | 11 | 8.01 | 0.516 | 38 |
| 2.39B | 2.39B, new examples | 38 | 34 | 25 | 8.29 | 0.936 | 1 |

**Measure again after changing the student.** In the 3.22B file, deleting blocks 18 and 24 caused the smallest average change in the complete predicted distributions. On the narrower student, blocks 8 and 9 ranked first. Each choice stayed first on the other set of prompts for that student. The locked comparisons differ across the two maps. The rank correlations use exactly the same 88 alternatives throughout. The wider student’s map carried some information across widths, but using it directly would have missed the narrower student’s best cuts.

The two students share ancestry. The second set changes topics, wording and puzzle families within the same formats. This demonstrates repeatability of an activation measurement on these two files. The narrower parent already scored only four of 56 unaided pairs and zero of 12 games. A low divergence from that parent says little about preservation of the 120B teacher’s capabilities.

The [next size test](ACTIVATIONS.md#can-pair-measurements-guide-larger-reductions) compares two ways of choosing larger cuts in the stronger student. One ignores interactions by averaging over partners. The other uses measurements for the pairs actually being removed. Both face the same physical file limits and separate tests for reasoning, games, tools and reading.

### Did the smaller files lose the game or miss the format?

We replayed the [complete decisions](reports/cognition.md#did-the-selected-cuts-preserve-full-decisions) with a budget of 768 tokens per turn. Each reasoning pair requires two correct answers after a controlled change to the problem. The arithmetic column counts individual answers. The last column asks how many games would have succeeded if the interface accepted ordinary spaces between the three letters. It leaves the two exploratory moves and every letter unchanged.

| File | Reasoning pairs /56 | Teacher pairs kept /48 | Arithmetic /16 | Official wins /12 | Allow spaces /12 |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 48 | 48 | 15 | 12 | 12 |
| Intact 3.22B | 32 | 30 | 16 | 11 | 12 |
| Earlier two-block repair | 24 | 22 | 12 | 4 | 9 |
| Remove 18 and 24 | 21 | 20 | 3 | 2 | 12 |
| Remove 15 and 24 | 16 | 15 | 7 | 0 | 7 |

The 18 and 24 cut kept two teacher successes that the intact file missed and lost twelve the intact file solved. Seven of the eight arithmetic pairs broke. The model returned sixteen finished integers. A more forgiving parser would leave those errors untouched. Both cuts missed all eight logic pairs, as did the intact student.

The [game check](reports/cognition.md#which-missed-game-wins-were-caused-by-spaces) separates following the interface from giving the right order. We retain the official wins for all performance comparisons. A 72-game follow-up changes the labels and requires two different orders for each hidden assignment. These are development panels that we have used before.

The [supplied calculation check](reports/cognition.md#did-a-correct-calculation-suffice-for-the-scripted-answer) also illustrates the limits of exact matching. Even the intact file missed the first scripted answer token on every puzzle in that check. An alternative continuation can still lead to a correct answer. We use free generation to measure that ability.

### How well did the map predict larger cuts?

We scored 1,540 possible four-block cuts and 12,936 eight-block cuts using the original 88 measurements. For each size we [tested twelve proposals per rule](reports/cognition.md#can-pair-rankings-guide-four-and-eight-simultaneous-cuts) with all the chosen blocks removed together. Both rules picked the same winner at each size. The winners moved the predicted distributions less than any of sixteen randomly chosen alternatives per size on the selection examples.

| Blocks removed | Parameters including padding | File bytes | Bytes saved | Complete actions on changed examples /24 |
|---|---:|---:|---:|---:|
| 7, 17, 18, 24 | 2,807,700,480 | 1,624,596,672 | 12.59% | 0 |
| 7, 8, 9, 10, 15, 18, 19, 24 | 2,370,419,712 | 1,392,326,112 | 25.08% | 0 |

The last column requires every token of twelve database calls, six web requests and six reading decisions to rank first given the verified prefix, including termination. Neither winner passed a single case. The pair measurements gave us no advantage over the simpler rule in the final choice of files.

After export both files matched their respective simulated cuts at all 1,070 positions, including the top token, divergence and target loss. The simulation accurately predicted what the files would do on those prefixes.

In the [independent tool test](reports/cognition.md#does-reconsidering-each-cut-protect-complete-decisions), the intact student completed 28 of 192 searches and the teacher completed 47. Both new files scored zero. With evidence supplied, the four-block file kept ten of the teacher’s 33 successful readings. The eight-block file kept none. The earlier files at the same two sizes, Low4 and Low8, scored zero on both tasks. We recovered some reading ability at four cuts and failed the search prediction at both sizes. These tests use an offline catalog and a 24-token limit per action.

### What did the 72 games reveal?

The [larger game panel](reports/cognition.md#which-missed-game-wins-were-caused-by-spaces) asks for two different orders under each of 36 hidden button assignments. Each turn allows 768 tokens. The student gets up to 741 tokens to work, with a three-token boundary and 24 reply tokens reserved if it reaches that limit. Strict is the official score. Spaces allows only ordinary spaces between the three letters. Both requires success on both goals for the same assignment.

| File | Strict /72 | Spaces /72 | Both strict /36 | Both spaces /36 | Tokens used |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 72 | 72 | 36 | 36 | 38,054 |
| Intact rerun | 60 | 72 | 24 | 36 | 157,154 |
| Remove 18 and 24 | 21 | 60 | 3 | 25 | 154,991 |
| Remove 15 and 24 | 2 | 31 | 0 | 8 | 161,835 |

The first cut returned 60 valid permutations when spaces and commas were allowed. All 60 were correct. Six second tests and four final answers ran out of tokens. One second test and one final answer were invalid. We cannot tell what order the student would have chosen in those twelve unfinished or invalid cases.

The second cut completed both tests in every game. It ran out of tokens on 27 final answers, gave six invalid replies and got eight valid permutations wrong. The [shorter work test](ACTIVATIONS.md#does-changing-the-work-allowance-recover-switch-decisions) keeps the same reply reserve and reduces the maximum to 283 tokens per turn.

### Where can a surviving block still help?

In the four-block cut, we [replaced one feed-forward output at a time](reports/cognition.md#can-intact-activations-rescue-a-reduced-models-next-decision) with the intact student’s activation on the same problem. At each step the model saw the verified preceding tokens. We compared the target loss with the unassisted smaller model and with a size-matched change from a different problem of the same kind. For each skill we took the smaller of the two improvements, then averaged the five skills equally.

Only original blocks 20, 22 and 25 scored above zero on both panels. The four sites selected in separate depth bands were 10, 13, 20 and 22. Their score rose from 0.0135 nats on the first panel to 0.0287 on the second. The four controls scored −0.1024 and −0.1142. Riddles contributed most of the gain. Replacing activations at the selected sites gave a negative average score on the second panel’s database requests. The result varied by skill.

All seven blocks before the first deletion retained identical activations. The BF16 reconstruction and the native smaller file agreed on the leading token at 1,051 of 1,070 positions. The independent deployment test trains small adapters and uses the actual files, with no donor activations during generation.

### Did the games benefit from a shorter work allowance?

We [repeated the 72 games](reports/cognition.md#which-missed-game-wins-were-caused-by-spaces) with a maximum of 256 work tokens instead of 741. We retained the three-token forced boundary and 24 tokens for a reply. Both conditions use the same native files, prompts and rules. All results below are out of 72 games.

| File | Strict at 741 | Strict at 256 | Allow spaces at 741 | Allow spaces at 256 | Wrong orders at 741 | Wrong orders at 256 |
|---|---:|---:|---:|---:|---:|---:|
| Intact rerun | 60 | 24 | 72 | 63 | 0 | 3 |
| Remove 18 and 24 | 21 | 5 | 60 | 51 | 0 | 2 |
| Remove 15 and 24 | 2 | 1 | 31 | 15 | 8 | 18 |

The shorter allowance hurt every file. With 18 and 24 removed, the shorter run used 54,528 tokens versus 154,991, including early exits. Three strict wins appeared and nineteen disappeared. Even after accepting spaces, seven wins appeared and sixteen disappeared. The earlier boundary affected the sequence of decisions as well as the final format. The shorter run took 79.7 seconds against 234.8 for the longer one, excluding loading.

### What remains after the four-block cut?

Before fitting an adapter, the [standalone file](reports/cognition.md#does-reconsidering-each-cut-protect-complete-decisions) solved eight of 56 reasoning pairs and won none of twelve games. Seven successes were grid problems. The other was a decision using supplied evidence. All eight were among the teacher’s 48 successes. The intact student kept 30 of those 48.

With the smaller file loaded, the server allocated 3,178.74 MiB on this panel. Inference took 168.84 seconds. The follow-up keeps all three adapter placements in the comparison, including on [unused instances](ACTIVATIONS.md#can-the-repairs-transfer-to-unused-questions).

### Did the student recover the same decisions?

**Most of the searches it learned were different from the ones the intact student could solve.** We fitted three [down-projection adapters](reports/cognition.md#what-can-the-smaller-files-recover-from-teacher-demonstrations) to the same four-block reduction. All three used 737,280 parameters, 44 optimization steps and the same 18,117 target tokens. Training combined verified 120B tool actions under new names, paired logic and riddle lessons derived from teacher successes and short calculations checked by independent rules.

| Placement | Search /192 | Teacher search kept /47 | Read /48 | Teacher read kept /33 | Alternate search /120 | Alternate read /24 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 47 | 47 | 33 | 33 | 45 | 18 |
| Intact student | 28 | 10 | 36 | 28 | 24 | 11 |
| Four cuts alone | 0 | 0 | 10 | 10 | 0 | 5 |
| Four mapped sites | 62 | 16 | 12 | 12 | 31 | 0 |
| Four random sites | 67 | 14 | 22 | 21 | 30 | 0 |
| Sixteen evenly spaced sites | 70 | 18 | 25 | 20 | 31 | 1 |

These offline tasks allow 24 tokens per action. Search requires the minimal calls, correct arguments and a grounded verdict. Read supplies all necessary evidence. The alternate year requires success on the same question under both wordings. This short budget limits what the teacher can demonstrate.

Neither four-site adapter kept any of the intact student’s 28 successful searches. The sixteen-site adapter kept two, one of which the teacher also solved. It missed 29 of the teacher’s 47 successful searches. On the alternate year it solved just one of the 24 supplied readings under both wordings. The extra searches do not establish better overall judgment.

**The activation-guided placement failed its prediction.** It kept two more teacher searches than the control and nine fewer teacher readings. Sixteen sites gave the highest search total and kept the most teacher searches. All three used the same total rank. Removing the adapters and repeating both tool panels restored the original actions exactly.

The training set contained 176 opening database calls, 88 immediate answers and no opening web requests. All 88 web requests came after a database lookup. On the second direct catalog the mapped and random adapters made zero correct initial web requests out of 48 required. The sixteen-site adapter made three. The [next test](ACTIVATIONS.md#does-the-order-of-teacher-actions-teach-the-wrong-first-move) supplies the card up front in 44 of those web lessons while keeping every answer token fixed.

### What did the adapters do to unaided thinking?

The same exported files faced 56 pairs of questions and twelve games with 768 tokens available per turn. The question token column excludes games. The arithmetic column scores individual answers. These development examples have been used before.

| Placement | Reasoning pairs /56 | Teacher pairs kept /48 | Arithmetic /16 | Games /12 | Question tokens |
|---|---:|---:|---:|---:|---:|
| 120B teacher | 48 | 48 | 15 | 12 | 42,804 |
| Intact student | 32 | 30 | 16 | 11 | 72,920 |
| Four cuts alone | 8 | 8 | 0 | 0 | 75,597 |
| Four mapped sites | 5 | 4 | 0 | 0 | 3,646 |
| Four random sites | 5 | 5 | 0 | 0 | 7,633 |
| Sixteen evenly spaced sites | 11 | 11 | 0 | 1 | 5,664 |

At sixteen sites the student gained five teacher pairs and lost two relative to the untrained cut. Its eleven successes comprised seven grid pairs and four evidence pairs. It won one game. All three adapters returned valid integers on all sixteen arithmetic questions and answered all sixteen incorrectly. Faster completion leaves a substantial reasoning gap.

The sixteen-site file plus adapter occupies 1,626,073,632 bytes, 12.51% below the intact student. It has 2,808,437,760 stored parameters including padding. The server allocated 3,180.15 MiB. The whole question and game panel took 35.72 seconds in inference calls. Shorter answers explain part of that reduction. This timing does not measure single-token latency.

### Did learning when to search improve whole decisions?

Changing the history shown before 44 web requests improved the first move at all three placements. Every target token, including every final answer, stayed fixed. Correct opening web requests count the 48 problems where the web source must come first. The two teacher columns count the teacher's successes that the edited student also solves.

| Placement | Web first /48 | Search /192 | Teacher search /47 | Read /48 | Teacher read /33 | Reasoning /56 | Games /12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four mapped sites | 0 → 8 | 62 → 56 | 16 → 12 | 12 → 18 | 12 → 12 | 5 → 4 | 0 → 0 |
| Four random sites | 0 → 14 | 67 → 83 | 14 → 25 | 22 → 23 | 21 → 22 | 5 → 2 | 0 → 0 |
| Sixteen sites | 3 → 7 | 70 → 80 | 18 → 16 | 25 → 22 | 20 → 14 | 11 → 9 | 1 → 6 |

Only the four random sites met the [prediction for tool use](ACTIVATIONS.md#does-the-order-of-teacher-actions-teach-the-wrong-first-move). That file gained fifteen searches the teacher had solved and lost four. Across the 24 topics, nine improved on balance, none worsened and fifteen tied. On a different year under two wordings, teacher search overlap rose from 14 to 20 of 45. Six topics improved, none worsened and six tied. These reused panels and this single placement seed support a follow-up. They do not establish that random sites are generally better.

**The largest search gain came with the weakest reasoning score.** That file still missed 22 teacher searches and eleven teacher readings. It kept only three of the intact student's 28 searches. The distributed file gained five strict game wins and lost none. All six wins were games that both the teacher and intact student won. No placement solved any of the sixteen arithmetic questions. Removing the new adapters restored both tool panels exactly.

### Could the smaller files still do the last subtraction?

The distributed repair returned sixteen wrong totals but [lowered its answer by exactly one](reports/cognition.md#can-a-wrong-total-still-move-in-the-right-direction) on seven of eight pairs after the last withdrawal increased by one. The untrained smaller file did this once.

We tested [how much work the model needed](reports/cognition.md#which-intermediate-balance-restores-the-final-answer) on the same questions. All 64 unaided answers across four files matched their earlier answers at the longer budget. We then supplied different amounts of correct work. The final column counts cases in which the model answered correctly with the true balance and then followed a three-unit error inserted in that balance.

| Placement | True factors and multiplication sign | Product and earlier withdrawals | Balance and final subtraction | Switched with wrong balance |
|---|---:|---:|---:|---:|
| Four mapped sites | 0/16 | 0/16 | 14/16 | 12/16 |
| Four random sites | 0/16 | 0/16 | 16/16 | 15/16 |
| Sixteen sites | 0/16 | 0/16 | 15/16 | 14/16 |
| Sixteen sites with opening change | 0/16 | 0/16 | 15/16 | 14/16 |

The distributed adapter copied the multiplication expression exactly all sixteen times without help. It wrote the correct product twelve times and reproduced the complete earlier withdrawal list after it four times. Even with the expression supplied through the equals sign after the earlier withdrawals, it never produced the correct subtotal in the taught format. The controls show that a wrong intermediate result can govern an otherwise correct final subtraction. This is a way to locate the failure. The supplied balance is unavailable on the unaided test.

### Which internal states helped the next digit?

The intact student [supplied its own work](reports/cognition.md#how-much-work-could-the-intact-student-supply) for 39 of 44 training pairs in arithmetic and eight of 44 in ordering. We accepted a pair only when it voluntarily finished and got both answers right. Sixteen accepted arithmetic pairs provided the inputs for a [controlled activation test](reports/cognition.md#at-which-gap-does-the-next-digit-change).

At the entrance to the final block, restoring the intact student's state while predicting the response reduced digit loss from 0.1459 to 0.0097 nats on the selection split. The same change took loss from 0.1283 to 0.0075 on the check split. Restoring the input segment alone at that block slightly worsened both scores. At block 19, restoring response states also helped on both splits.

This intervention supplies the intact model's correct working prefix and its internal state close to the output. The result cannot identify a single arithmetic circuit or establish that the smaller file can produce the work on its own. The [next weight test](ACTIVATIONS.md#can-a-smaller-file-perform-the-whole-calculation-on-its-own) compares short scripts, single-step subtraction, the intact student's own work and two ways of matching its internal states at fixed deployment size.

### Was a single subtraction enough?

We tested the [next balance after each withdrawal](reports/cognition.md#how-far-can-the-repair-carry-the-running-balance) using the distributed repair, its revised opening version and the random placement. The fourth step gave a particularly clear result.

| Context before predicting the fourth balance | Distributed | Revised opening | Random |
|---|---:|---:|---:|
| Multiplication and four subtractions as one list | 0/16 | 0/16 | 0/16 |
| Multiplication and just the fourth subtraction with its true inputs | 12/16 | 9/16 | 2/16 |
| Multiplication, three completed steps and the fourth subtraction | 16/16 | 16/16 | 16/16 |

All three got the second and third steps right every time with completed earlier steps. The sixteen questions cover just eight distinct early histories. With identical first-step input in different batch slots one score varied by one question. The [next check](ACTIVATIONS.md#does-a-correct-example-have-to-come-from-the-same-problem) fixes the batch slot and varies whether the earlier steps belong to the same problem. This could distinguish the value of carrying the right state from the value of seeing an example of the format.

### What did the eight-block removal cost?

The eight-block file retained 2,370,419,712 stored parameters and occupied 1,392,326,112 bytes, 25.08% less than the intact student. It [solved no reasoning pairs and won no games](reports/cognition.md#does-reconsidering-each-cut-protect-complete-decisions). It also scored zero on 192 searches and 48 readings. It reached the work limit on 111 of 112 reasoning questions and finished just sixteen answers, all wrong. The server allocated 2,669.23 MiB and spent 117.06 seconds in inference on the questions and games.

Before training, restoring feed-forward outputs at the [four selected sites](reports/cognition.md#can-intact-activations-rescue-a-reduced-models-next-decision) improved the mean token loss by 0.1179 nats on the check split, compared with 0.0204 at the random sites. These measurements use supplied responses. Despite this difference, the file alone was unusable across all measured capabilities.

### Did the arithmetic pattern repeat on new problems?

With the same four-block reduction, we tested [48 new histories](reports/cognition.md#does-the-running-balance-result-repeat-on-new-histories). Each history appeared in the same batch slot across all conditions. All four middle-step probes ask for the balance after the fourth withdrawal. The teacher and intact student were not re-scored on this diagnostic.

| Placement | List | Single | Unrelated steps | Correct steps | Both withdrawals | Unaided total |
|---|---:|---:|---:|---:|---:|---:|
| Sixteen sites | 2 | 26 | 19 | 46 | 40 | 1 |
| Four random sites | 1 | 15 | 18 | 46 | 39 | 1 |
| Sixteen sites with opening change | 2 | 22 | 16 | 46 | 39 | 0 |

List combines the subtractions in one expression. Single supplies only the next subtraction and its true operands after the initial product. Unrelated steps precede the same subtraction with three correct calculations of equal width from a different history. Correct steps use the actual three calculations. Both withdrawals requires the right answer under the original and changed fourth withdrawal with that history supplied. Unaided total measures the whole problem including a fifth withdrawal, with up to 128 tokens and no supplied work.

Across the three files, correct steps rescued 27, 28 and 30 balances respectively compared with unrelated steps. None moved in the other direction. All three solved the same 45 of the 48 cases, plus one more each. The effect depends on the relationship between the context and the pending operation. It could reflect local continuity between adjacent numbers. The experiment does not establish that the model understands the whole problem or that it can create that useful history.

We repeated the comparison on the same cases with six additional training variants, including the short and expanded calculation controls. They all use the same four-block cut. With the correct preceding steps, all six got the same 45 subtotals right. With three unrelated steps, they shared only six successes. On 33 cases all six handled both the original and changed fourth withdrawal. Across the six files combined, only three distinct problems were solved unaided by any file within 128 tokens. These are repeated measurements on the same histories.

| Training variant | Fourth with correct steps /48 | Gained over unrelated | Lost to unrelated | Both withdrawals /48 | Whole problem unaided /48 |
|---|---:|---:|---:|---:|---:|
| Short | 46 | 27 | 0 | 39 | 1 |
| Expanded calculation | 46 | 25 | 0 | 40 | 2 |
| Native arithmetic | 46 | 37 | 1 | 38 | 0 |
| Native arithmetic and ordering | 45 | 37 | 1 | 37 | 0 |
| Selected phase | 46 | 32 | 1 | 40 | 1 |
| Other phase | 46 | 35 | 1 | 38 | 0 |

Expanding the calculation gave the best unaided score, two correct totals. Every variant scored zero with an unrelated demonstration. The [full table](reports/cognition.md#does-the-running-balance-result-repeat-on-new-histories) separates invalid answers from wrong integers. The 128-token test does not establish the limit at a longer reasoning budget.

### What survived the eight-block repairs?

We trained three [equal-budget adapters](reports/cognition.md#what-can-the-smaller-files-recover-from-teacher-demonstrations) on the same lessons for 44 steps. Each adds 737,280 parameters. The two four-site files occupy 1,393,801,408 bytes apiece including the adapter. The sixteen-site file occupies 1,393,803,072 bytes. Each deployment stores 2,371,156,992 parameters including padding and allocates 2,670.64 MiB of server buffers.

| Placement | Reasoning pairs /56 | Teacher pairs kept /48 | Games /12 | Searches /192 | Teacher searches kept /47 | Readings /48 | Teacher readings kept /33 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four mapped sites | 0 | 0 | 0 | 34 | 9 | 8 | 4 |
| Four random sites | 0 | 0 | 0 | 30 | 7 | 10 | 10 |
| Sixteen sites | 1 | 0 | 1 | 40 | 9 | 9 | 5 |

The intact student solved 32 reasoning pairs, including 30 the teacher solved, and won eleven games. The teacher won all twelve. The sixteen-site repair solved one rule pair the teacher missed. All three repairs finished all 112 individual answers. Each returned sixteen valid integers on the arithmetic questions. Every integer was wrong. Inference on the questions and games took 38.46, 20.85 and 19.30 seconds respectively. Short wrong answers account for part of the time saving.

The search test uses two offline catalogs with a 24-token limit per action. None of the repairs solved any of the intact student's 28 successful searches. On another evidence year, the repairs solved 11, 17 and 21 of 120 searches under both phrasings. They solved zero of 24 supplied readings under both phrasings.

Restoring activations at mapped sites helped next-token prediction more than restoring them at random sites on supplied examples. Training at those same sites kept two more of the teacher’s searches but six fewer of its readings than the random placement, with no advantage on reasoning. This test gives us no reason to prefer the mapped sites for this repair. Our [next transfer experiment](ACTIVATIONS.md#can-we-protect-native-calculations-while-learning-from-the-120b-teacher) keeps all the student’s blocks and tests whether preserving its calculation pathways during training can prevent losses.

### Did training on calculations help the student research?

The [six variants](ACTIVATIONS.md#can-a-smaller-file-perform-the-whole-calculation-on-its-own) used the same four-block reduction, tool lessons and 44 updates. Each deployment has 2,808,437,760 stored parameters including padding, occupies 1,626,073,632 bytes and uses 3,180.15 MiB of server buffers. Inference on the first offline tool panel took 18.49 to 19.46 seconds. Short repeats the earlier distributed fit in smaller batches. Its four-search drop shows why we need the new control.

| Training | Searches /192 | Teacher searches kept /47 | Readings /48 | Teacher readings kept /33 | Other year, both wordings /120 | Teacher searches kept /45 |
|---|---:|---:|---:|---:|---:|---:|
| Earlier distributed fit | 70 | 18 | 25 | 20 | 31 | 17 |
| Short calculation | 66 | 17 | 25 | 19 | 29 | 16 |
| Step-by-step calculation | 71 | 17 | 22 | 19 | 34 | 15 |
| Intact arithmetic work | 77 | 16 | 19 | 16 | 38 | 15 |
| Intact arithmetic and ordering | 65 | 17 | 14 | 12 | 33 | 13 |
| Both with protection during work | 68 | 17 | 12 | 10 | 35 | 14 |
| Both with protection during input | 67 | 16 | 15 | 15 | 37 | 14 |

Compared with Short, learning the intact student's arithmetic work [gained 17 searches and lost six](reports/cognition.md#did-the-training-changes-recover-the-same-teacher-decisions). All 17 gains were on cases the direct teacher also missed. Those are real successes under the scoring rules. The same change lost six readings and gained none. On the other year, it gained eleven searches and lost two. One gain and both losses were on cases the teacher solved.

Across the six new files, 49 searches were solved by every file and 92 by at least one. Only 17 of the latter were among the teacher's 47. The earlier distributed fit solved all 17 plus one more. On the other year, the union of the six files contained one teacher success the earlier file missed and missed one it had solved. These are retrospective counts across files. There is no deployed selector.

The 24-token direct teacher is a weak search reference. It solved [188 of 192 when allowed to deliberate](INQUIRY.md#what-happens-with-more-time-to-reason). The present overlap numbers apply only to matched direct actions. The tools use offline evidence snapshots.

### Which teacher skills survived self-distillation?

All six files executed independently on the existing panel of 56 reasoning pairs and twelve games. Each had 768 tokens per response. One domain supplies evidence. The other six test unaided reasoning. A pair counts only if both answers are correct. The [paired comparisons](reports/cognition.md#did-the-training-changes-recover-the-same-teacher-decisions) distinguish gains on new questions from losses on previous teacher successes. The fresh draw reserved for replication is separate. Question tokens count generated responses to the 112 questions. Inference seconds include the games.

| Training | Pairs /56 | Teacher pairs kept /48 | Games /12 | Arithmetic /16 | Correct change /8 | Inference seconds | Correct /112 | Question tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier distributed fit | 11 | 11 | 1 | 0 | 7 | 35.72 | 32 | 5,664 |
| Short calculation | 10 | 10 | 2 | 0 | 7 | 42.29 | 31 | 4,954 |
| Step-by-step calculation | 10 | 10 | 2 | 0 | 6 | 64.05 | 30 | 8,326 |
| Intact arithmetic work | 14 | 13 | 5 | 0 | 4 | 52.49 | 36 | 10,331 |
| Intact arithmetic and ordering | 13 | 12 | 5 | 0 | 4 | 76.74 | 36 | 10,795 |
| Both with protection during work | 14 | 13 | 4 | 0 | 3 | 67.88 | 36 | 9,442 |
| Both with protection during input | 12 | 11 | 4 | 0 | 1 | 59.15 | 37 | 9,333 |

The intact arithmetic lessons more than doubled question tokens compared with Short, from 4,954 to 10,331. Correct individual answers rose from 31 to 36. Both files finished every response. The intact student got 70 individual answers right, including all sixteen arithmetic questions. The teacher got 100, including fifteen arithmetic questions.

Every file returned sixteen valid integers. All were wrong. Correct change counts the pairs for which the answer fell by one when the final withdrawal increased by one. The intact arithmetic lessons reduced this count from seven to four. Expanding each subtraction into a separate step cost 21.76 extra seconds across the panel and left the pair and game totals unchanged.

Compared with Short, the arithmetic lessons gained five teacher pairs and lost two. They gained three games without losing any. One more solved rule pair was beyond the teacher's successes. This partial gain coincided with losing three teacher readings and one teacher search on the direct tool panel. The intact student retained 30 of the teacher's 48 pairs and won eleven games. It remains well ahead on both counts.

Matching internal states while writing retained two more teacher pairs than matching them while reading the prompt. Each won four games, with one win unique to each version. Compared with training without the penalty, the writing constraint lost one game without picking up a new win. The proposed safeguard failed its game condition.

Only seven teacher pairs survived in every variant. Five tested grids and two used supplied evidence. The six files together solved 18 distinct teacher pairs and won seven different games. No game survived in all six. We need independent replication before attributing these small gains to a general mechanism.

### Did sorting separate any part of the teacher update?

Yes, for the measured activations on this student. We used 40 examples to identify two directions in each of sixteen rank-four updates to feed-forward weights. We then checked 40 different examples. Each set included 36 examples of tool actions and puzzles, plus four of the intact student's own successful calculations.

We measured how much of the update's output energy each half retained when the student worked on the two groups. A positive difference means the selected half was more active on tool actions and puzzles relative to the other half. An equal contribution on both groups gives zero. Each skill receives equal weight within its group.

| How we chose two directions | Difference on first set | Difference on second set | Positive on second set |
|---|---:|---:|---:|
| Activation contrast | +14.99 points | +15.43 points | 16/16 layers |
| Other half | −14.99 points | −15.43 points | 0/16 |
| Largest singular values | −0.07 points | +0.07 points | 7/16 |
| Same weight change magnitude as the selected half | −0.62 points | −0.49 points | 4/16 |

The [activation-based selection](reports/cognition.md#do-the-same-weight-directions-separate-transfer-from-native-skills) beat both controls in all sixteen layers on the second set. The sixteen layers share a model and examples. They are correlated measurements. We have yet to demonstrate transfer across models.

The behavior on supplied examples was mixed. Relative to the intact student, the sorted update reduced loss on logic by 1.72 nats per token and on riddles by 3.76. The opposite half did better on both, reducing loss by 1.97 and 5.17. The sorted half was less disruptive on arithmetic and ordering by this measure. Activity and usefulness can differ. We still need free generation to evaluate reasoning and tool use.

Each half adds 368,640 parameters and 739,680 bytes. This halves the adapter's parameter count. The full deployment still occupies 1,859,228,928 bytes. The largest error in reconstructing the original update from the two halves was 0.03% of its norm after rounding.

### Did protecting native calculations reduce interference?

We used one successful pair of arithmetic problems and one pair of ordering puzzles to measure which inputs to protect. We then counted how often the edit changed the intact student's most likely next token on a separate pair of each type. The four reserved examples have 1,904 response positions in total. These positions include many tokens from the same response.

| How we modified the update | Arithmetic changes /609 | Ordering changes /1,295 | Total changes /1,904 |
|---|---:|---:|---:|
| Plain teacher update | 31 | 110 | 141 |
| Projected after training, restored to full strength | 1 | 9 | 10 |
| Plain weakened to the projected strength | 29 | 91 | 120 |
| Projected after training | 1 | 6 | 7 |
| Protected throughout training | 2 | 10 | 12 |
| Protected throughout with shuffled coordinates | 35 | 111 | 146 |

The [measured projection](reports/cognition.md#can-we-add-teacher-skills-without-changing-native-calculations) retained 77.61% of the weight change’s original Frobenius norm. We added the [two strength controls](ACTIVATIONS.md#does-the-direction-of-the-protection-matter-at-equal-strength) after seeing the first two runs. The largest difference in matched norms at any layer was below 0.002% after rounding. At either strength the projected update changed far fewer predictions than its matched control. Simply making the update smaller does not account for most of this effect.

The comparison with shuffled coordinates was specified before training. It supports the idea that specific input directions carry the effect on these prefixes. A projection might also suppress useful parts of the teacher's update. The full test must measure unaided decisions and gains on teacher tasks in the deployed files.

### Did the intact student learn to use the tools?

We trained a small update on the intact student's sixteen selected feed-forward outputs. The 44 steps used teacher-derived tool demonstrations with relabeled subjects and modified starting evidence, plus logic and riddle lessons. No arithmetic or ordering answers entered the training loss. The deployed model occupies 1,859,966,208 bytes including the 1,476,960-byte adapter. The reported number of stored parameters includes padding. The native server allocated 3,691.20 MiB of buffers.

Each search requires finding the right records and reaching the grounded decision within the allowed actions. Each reading supplies the evidence. The second catalog year changes the topics, dates and records. We count its decisions only when both phrasings succeed. All rows below use the direct instruction and 24 tokens per action.

| Model | Search /192 | Shared with teacher /47 | Read /48 | Other year search /120 | Shared with teacher /45 | Other year read /24 |
|---|---:|---:|---:|---:|---:|---:|
| 120B teacher | 47 | 47 | 33 | 45 | 45 | 18 |
| Intact, matched rerun | 29 | 10 | 36 | 24 | 15 | 11 |
| Plain transfer | 147 | 37 | 41 | 89 | 36 | 23 |
| Protected after training | 60 | 26 | 38 | 37 | 20 | 18 |
| Protected during training | 105 | 37 | 37 | 58 | 30 | 13 |
| Shuffled protection | 95 | 24 | 42 | 61 | 18 | 22 |

The [matched rerun and full comparisons](reports/cognition.md#did-native-protection-survive-independent-generation) show that the plain update gained 134 searches but lost sixteen the original student solved. It improved the number solved on 23 of 24 topics. On the other year it gained 78, lost thirteen and improved totals on twelve of twelve topics. It preserved all 18 of the teacher’s successful readings on that year. Comparisons within topics are exploratory. We have repeatedly used these panels.

Projecting the fitted update after training preserved 28 of 29 original search successes and picked up 32 new ones. Protecting the same directions throughout training solved 105 searches and shared 37 successes with the teacher, a tie in teacher overlap with the plain update. Each of those two files solved four teacher cases the other missed. The tie disappeared on the alternate year, when protection during training kept six fewer teacher searches than the plain update.

The lessons come from successful teacher actions in deliberation mode. Direct-mode scores cannot establish that the student equals the deliberating teacher. The teacher completed 188 searches and 48 readings on the first panel with a 768-token allowance. These catalogs test a specific research workflow with offline tools. They do not cover arbitrary internet research.

**What repeated across years?** With the same training schedule, protecting the measured directions during training instead of shuffled coordinates gained fourteen teacher searches and lost one on the direct panel. On the other year it gained thirteen and lost one. In both comparisons, ten topics gained teacher successes and one lost them. This pattern is exploratory. We ran many related comparisons and the two years share the same task protocol.

The total search score tells a different story. Compared with shuffled protection, the measured directions gained ten searches overall on the first panel and lost three on the other year. Teacher readings fell from 32 to 27 on the first panel and from 17 to 13 on the other. The effect on teacher overlap could reflect which kinds of cases are solved. We cannot infer an overall increase in intelligence.

The four adapters each add 737,280 parameters, for 3,245,718,528 stored parameters including padding. Direct inference took 19.97 to 22.15 seconds across the first two catalogs. Both wordings on the other year took 25.72 to 28.01 seconds. We report the exact counts, resource costs and exploratory comparisons by topic in the tables.

After removing the adapters, all 240 action sequences on the first panel and all 288 sequences on the other year exactly matched the original rerun.

### What did the tool update displace?

The intact student before training scored 70 of 112 individual answers and 32 of 56 pairs. With the plain adapter the same model answered 26 individual questions and four pairs correctly. Every surviving pair and both surviving games were already solved before training. The edit lost 27 previously shared teacher pairs and kept three. On the questions it generated 10,857 tokens compared with 72,920 before training, with the same 768-token allowance per answer. The model changed how much work it produced. These observations alone cannot determine why it stopped early.

The unedited student solved no search requiring a database request. Its 29 successes all needed only the web tool. Plain solved 81 of the 96 searches needing both tools and 44 of the 48 needing only the database. But it lost sixteen of the original 29 successes, in fifteen cases requesting the very card that was already present. The other loss was a wrong verdict.

Counting both wordings separately on the second year, Plain lost 27 of the original 57 web-only successes. All 27 made that redundant database request. These are 27 individual attempts. The earlier comparison requiring both wordings counts thirteen lost cases. The [next experiment](ACTIVATIONS.md#can-a-protected-update-learn-when-to-ask-for-the-missing-card) changes the card while keeping the question and measurement fixed.

### What changed in unaided reasoning?

We recorded which combinations of inputs the student used during successful calculations and ordering tasks. We restricted teacher training updates at sixteen sites to directions outside that space. After applies the restriction once at the end. During applies it at every training step. All four edits use the same lessons and have the same deployment cost.

| Student | Unaided /48 | Shared with teacher /40 | Evidence /8 | Games /12 | Searches /192 | Readings /48 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 26 | 24 | 6 | 11 | 29 | 36 |
| Plain | 4 | 3 | 0 | 2 | 147 | 41 |
| After | 26 | 24 | 7 | 11 | 60 | 38 |
| During | 28 | 26 | 6 | 12 | 105 | 37 |
| Shuffled | 5 | 4 | 0 | 0 | 95 | 42 |

Shuffled uses the same training procedure as During, with the same number of directions protected at each site. We randomly permuted which input channels those directions refer to. Shuffled solved only five unaided pairs, got one arithmetic answer right and won no games. It did better on readings.

**Did During simply change the weights less?** We measured the size of the exported weight changes using the Frobenius norm. During made a larger change than Shuffled at all sixteen sites, by 1.4% to 48.7% per site and 22.9% overall. The smaller update did worse at preserving the original reasoning. This comparison supports the value of choosing directions by activation. It still leaves open which changes mattered most, and a larger weight change can have a smaller effect on the inputs the model actually sees.

Each pair requires both answers. After gained one riddle and lost one. Its extra pair came from supplied evidence. During gained three logic pairs and one ordering pair, but lost a different ordering pair and a riddle. It also swapped one success for one loss with evidence supplied. Both protected edits got all sixteen arithmetic answers right. Plain got one right.

During won all twelve games. The original student and After both gave the correct underlying order in all twelve, each losing a different game to spacing. During also lost fourteen original searches and four readings. We cannot claim conservation on these results.

All sixteen logic questions reached the reasoning limit before the reserved final answer, both originally and with During. Correct individual logic answers rose from one to seven. On riddles, During generated just 207 tokens across all sixteen questions, down from 10,813. The loss of the original riddle pair warrants a separate check of when the model stops working.

These comparisons reuse development cases. The [detailed table](reports/cognition.md#did-native-protection-survive-independent-generation) tracks each overlap and includes runtime costs. The complete deployment occupies 1,859,966,208 bytes, an increase of 1,476,960 bytes. The next checks use a new draw of questions and the [longer tool test](ACTIVATIONS.md#does-projection-after-training-also-help-when-the-student-deliberates).

### When does the student decide to look up a card?

In 48 diagnostic pairs, we changed whether a requested database card was present. The right first command switched between asking for the card and looking up a measurement. We supplied earlier correct tokens when checking the model's prediction at each position. Each pair requires both complete first commands.

After got 23 pairs right. Substituting Plain only while processing the prompt dropped that to zero. Substituting it only at positions predicting the response raised the count to 26. This helps locate when the redundant lookup arises in this model.

We used the same sixteen sites to fit [four static edits](reports/cognition.md#can-we-restore-teacher-actions-outside-the-protected-directions). Our prediction failed. Selective got 21 pairs right and its reversed control got 24. Response, which targeted changes only at positions predicting the answer, got 33. It also dropped from 42 to 36 exact first responses on 48 reading controls. These results concern the first command with previous tokens supplied. The test of complete independent decisions is still ahead.
