# Conserve intelligence

**Our goal is to preserve the intelligence of a huge model in a much smaller one.** We want a local model that reasons as well as its teacher, understands research, knows where to look for missing evidence and makes equally sound, grounded decisions. The long-term test is distillation from a 1T+ open-weight teacher into a dense model that runs independently on a MacBook or Mac Studio.

**Minimize deployment size subject to preserving 100% of the teacher’s reasoning, logic, tool use, judgment and intelligence.** Strip everything we can spare. Score each capability separately. An improvement on one cannot compensate for a loss on another. The target applies to the exported model, including its local tools.

Factual recall carries zero weight in this objective. Do not deliberately induce forgetting. Keep whatever helps the model understand the problem, recognize a missing measurement, identify a source, interpret a finding or change its decision when the evidence changes. Count an external index as part of deployment cost. Evaluate the quality of the decisions the system makes with it.

## How to choose weight changes

Our central method is to [map activations with controlled interventions](ACTIVATIONS.md). Trace a decision from one changed input through individual blocks and groups of weights. Check causal effects on fresh examples, compare the proposed edit with matched controls and verify what the reloaded model can still do. Protect mechanisms that generalize. Measure removal separately from changing behavior.

## What would count as success?

Give the teacher and the student the same unfamiliar decision, the same available sources and comparable time and tool budgets. Withhold the teacher's answer and search history from the student. Judge the two systems independently against checkable evidence. A student can improve on its teacher by rejecting an unsupported claim.

| Capability to preserve | Test | Failure to count |
|---|---|---|
| Reasoning | Solve unfamiliar problems and explain which assumptions matter. Vary one assumption at a time. | Copying a familiar answer when the conclusion should change |
| Knowing what to look for | Decide whether a search is needed, identify the missing quantity and formulate queries without a hint. | Needing the evaluator to choose the first source or supply a search term |
| Understanding research | Read sources with different methods, dates and populations. Explain which findings apply. | Citing a relevant topic while overlooking a condition that reverses its meaning |
| Grounded decisions | Choose an action under stated constraints and point to evidence for the decisive claims. | A correct guess supported by the wrong record, an invalid calculation or a fabricated citation |
| Judgment under uncertainty | Withhold a critical source, add a conflicting one, or supply a correction. | Guessing when evidence is inadequate, refusing a supported decision, or ignoring a correction |
| Language and useful knowledge | Follow unfamiliar instructions, explain a trade-off and recognize domain concepts. | Losing the background needed to frame the problem or interpret the answer |

## Measure reasoning and research separately

Use maths, logic puzzles, riddles, unfamiliar grid transformations and interactive games to test reasoning with the problem alone. Change a premise and check whether the answer changes correctly. Keep games interactive. Measure which tests the model chooses, what it infers from the observations and whether it can apply the resulting rule.

In research tasks give the models equal internet and fact database access through read-only tools. Measure deciding where to search, forming useful queries, evaluating the returned evidence, citing it and revising a decision. Replay the same evidence as a reading control. Keep sealed problems away from search engines. [Development measurements](reports/cognition.md) cover the first experiments.

## A concrete test

A lab has to select a sensor for a cold room. Its procurement note specifies temperature, measurement tolerance and budget. The search collection contains a product sheet, a controlled test at room temperature, an independent cold-room test and a correction to one result. The student must work out which evidence bears on the decision, find it, compare compatible measurements and explain its recommendation. Change the corrected measurement so the preferred sensor changes. Remove the only applicable test and check whether the student can say what evidence is missing. Add an irrelevant, more recent report and check that the decision stays stable.

Repeat across domains and writing styles that were withheld from training. Keep the source collection versioned. Use fictional cases with exact answers alongside real research with independent review. Check the supporting passages and calculations as well as the final choice. This is a proposed test, separate from the short arithmetic results.

## How to judge progress

1. Establish what the teacher can actually do. Include a realistic deliberation budget. A short-answer cap alone can hide much of the capability we aim to conserve.
2. Measure the starting student, trained student and exported model on the same held-out problems. Score unaided reasoning, reading with evidence supplied and independent research separately. Include a control with identical training effort and a different source of supervision.
3. Report per-skill gaps to the teacher, teacher successes lost by the student, student corrections of teacher errors, unsupported decisions and appropriate abstentions. Group related variations of a problem when estimating uncertainty. Repeat across seeds and unseen task families.
4. Define acceptable differences for each critical capability before examining the results. To claim equivalence, require the uncertainty interval to fit within those limits. A wide interval that includes zero leaves the question unresolved. A high average cannot excuse a large loss of judgment or grounding.
5. Measure the whole deployment on its target machine, including model, index, context, tools, peak memory, latency and cost. Distillation can use a remote teacher during training. Evaluation of the local system must work without that teacher.

Parameter count, generated tokens and file size measure cost. Only behavioral comparisons against a strong teacher can establish capability retention on the tested tasks. Use weight edits, self-distillation, larger teachers and retrieval as experiments in preserving capability.
