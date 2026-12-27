# Conserve intelligence

**Our goal is to preserve the intelligence of a huge model in a much smaller one.** We want a local model that reasons as well as its teacher, understands research, knows where to look for missing evidence and makes equally sound, grounded decisions. The long-term test is distillation from a 1T+ open-weight teacher into a dense model that runs independently on a MacBook or Mac Studio.

The target is **100% of the teacher’s unaided reasoning and tool-use performance**, while selectively stripping memorized facts and trivia from the resident weights. Score each capability separately. An improvement on one cannot compensate for a loss on another. The target applies to the exported model, including its local tools.

Useful knowledge is part of intelligence. A scientist needs concepts, vocabulary and a sense of what matters to recognize that a measurement is missing, find the right paper and understand whether it applies. Keep those abilities wherever they are encoded. Let external memory carry detail when the complete system can use it reliably. A fact the student remembers correctly may save a search. Identify memorized particulars that can safely be moved to an external reference, then verify recovery, correct use and response to corrections. Distinguish facts never transferred, suppressed answers and changes to what the model can recall even under alternative prompts and recognition tests.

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

## A concrete test

A lab has to select a sensor for a cold room. Its procurement note specifies temperature, measurement tolerance and budget. The search collection contains a product sheet, a controlled test at room temperature, an independent cold-room test and a correction to one result. The student must work out which evidence bears on the decision, find it, compare compatible measurements and explain its recommendation. Change the corrected measurement so the preferred sensor changes. Remove the only applicable test and check whether the student can say what evidence is missing. Add an irrelevant, more recent report and check that the decision stays stable.

Repeat across domains and writing styles that were withheld from training. Keep the source collection versioned. Use fictional cases with exact answers alongside real research with independent review. Check the supporting passages and calculations as well as the final choice. This is a proposed test, separate from the short arithmetic results.

## How to judge progress

1. Establish what the teacher can actually do. Include a realistic deliberation budget. A short-answer cap alone can hide much of the capability we aim to conserve.
2. Measure the starting student, trained student and exported model on the same held-out problems. Score unaided reasoning, reading with evidence supplied and independent research separately. Include a control with identical training effort and a different source of supervision.
3. Report per-skill gaps to the teacher, teacher successes lost by the student, student corrections of teacher errors, unsupported decisions and appropriate abstentions. Group related variations of a problem when estimating uncertainty. Repeat across seeds and unseen task families.
4. Define acceptable differences for each critical capability before examining the results. To claim equivalence, require the uncertainty interval to fit within those limits. A wide interval that includes zero leaves the question unresolved. A high average cannot excuse a large loss of judgment or grounding.
5. Measure the whole deployment on its target machine, including model, index, context, tools, peak memory, latency and cost. Distillation can use a remote teacher during training. Evaluation of the local system must work without that teacher.

Parameter count, generated tokens and file size measure cost. Reduced factual recall can flag damage. None of those measures establishes intelligence conservation. Use weight edits, self-distillation, larger teachers and retrieval as experiments in preserving capability.
