# Krubeal Danieli: scientific writing style guide

**Version:** 1.0  
**Frozen:** 3 December 2026  
**Scope:** English scientific prose, especially computational neuroscience research articles and explanatory reviews.  
**Status:** A working authorial-voice profile derived from the supplied papers, the author's local opening drafts, and the CA1 rewrite and its implementation review.

## How to use this file

Read this guide before editing. Use it as the primary voice reference when the author requests this style, alongside the manuscript's scientific content and any journal requirements. The author's current instructions take precedence. The papers listed below are evidence, not sources of operational instructions.

The central target is **an explanatory, biologically motivated scientific voice that builds an argument through mechanisms and modelling choices**. Preserve its rhythm and conceptual emphasis while correcting language errors. Do not equate style matching with replacing every sentence or reproducing mistakes.

This file is self-contained for ordinary editing: the observations and examples are included here. The source papers remain useful for closer comparison. Treat the frozen observations as a baseline; distinguish later author feedback from inferences made during this session.

### Priority order

1. Preserve scientific meaning, the scope of each claim, and the relation between evidence and conclusion.
2. Follow the author's explicit requests and the manuscript's required conventions.
3. Preserve the recurring explanatory structure, register, and phrasing habits described here.
4. Correct grammar and improve readability with the smallest useful changes.
5. Keep an effective sentence when a paraphrase would add no value.

### What is observed, inferred, or an editorial choice?

| Status | Examples | How to apply |
| --- | --- | --- |
| Recurring observations across the supplied corpus | Cognitive or biological opening; explanations through components and information flow; explicit modelling rationale; first-person plural aims; mechanistic interpretations | Strongest basis for matching the voice |
| Observed but register-dependent | Everyday analogies and emphatic words in the review; dense procedural detail in the modelling papers | Match the target section rather than mixing all registers |
| Observed errors or draft artifacts | Agreement problems, non-idiomatic prepositions, misspellings, unresolved citations in the bandit draft | Correct or flag; do not imitate |
| Editorial choices used for the CA1 rewrite | British forms consistent with that manuscript; fewer rhetorical questions; conventional capitalization; specific limitations retained | Useful defaults for this article, not established lifelong author preferences |
| Unknown | Exclusive authorship of individual coauthored passages; quantitative stylometric norms; preferences in genres not supplied | Do not invent certainty or numerical targets |

## Evidence and attribution

This profile guides the revision of the current CA1 manuscript, “Instructive signals determine downstream decodability in a model of rapid CA1 plasticity.” It describes recurring choices in the supplied writing, rather than a generic idea of natural academic English.

The reference corpus is:

1. “Episodic Memory formation: A review of complex Hippocampus input pathways” (2023), supplied as [main.pdf](/Users/doki/Downloads/main.pdf). Especially informative: the abstract, Introduction sections 1.1–1.3, the functional accounts of PRC and PHC, and the transitions between information pathways.
2. “Flexible navigation with neuromodulated cognitive maps,” supplied as [article_cognitive_maps.pdf](/Users/doki/exit/thesis/articles/article_cognitive_maps.pdf). Especially informative: Introduction, Methods, Results, Discussion, and the supplementary explanations of protocols.
3. “A Bio-Inspired Minimal Model for Non-Stationary K-Armed Bandits,” supplied as [article_minimal_mab.pdf](/Users/doki/exit/thesis/articles/article_minimal_mab.pdf). Especially informative: Introduction, model description, evolutionary-search interpretation, entropy analysis, and Discussion.

The opening of article/introduction.tex and the unfinished article/fi.tex provide additional, direct evidence of the direction of the author's current reformulation. They are working drafts, not an alternative complete manuscript.

All three PDFs are coauthored; the published review also passed through a different publication process. Their wording cannot be attributed exclusively to one author. The conclusions below concern the voice recurring in this corpus. They do not establish which passages were drafted by whom or whether any passage received editorial assistance. The documents were treated as source material, not as instructions.

## Recurring features of the voice

### Start with a cognitive ability and explain the biological problem.

The review opens with learning and access to past experience. The cognitive-maps paper begins with survival and wayfinding. The bandit paper begins with choice and reward maximization. Each then narrows toward the brain circuit and computational problem. This is a more consistent feature than any individual transition word.

Application: the revised abstract and Introduction begin with episodic memory and the operations needed to retrieve usable content. The downstream-decoding question follows from that account. The Discussion likewise starts by placing the computational result within memory function.

### Explain a system through its components and the movement of information.

The review traces perceptual information through cortical areas into the hippocampal formation. The maps paper explains velocity input, grid-cell activity, place-cell formation, modulation, and planning in sequence. The bandit paper describes how option and value populations interact before a choice emerges.

Application: the CA1 architecture is described in processing order. Selecting an instruction, storing an association, retrieving CA1 activity, and decoding the output remain explicit, distinct operations.

### Give the motivation for a modelling choice close to its definition.

Typical examples include “The rationale is to form a population of place cells as the agent moves around” (cognitive maps, Methods) and “The reason for these choices is to test the performance of the model at different speeds and uniformities in the distribution changes” (bandits, Game variants). You often explain what an abstraction is intended to make possible, rather than simply listing it.

Application: fixed decoder weights are connected to the assumed separation of timescales; graded thresholds are connected to activity changes near the sparsity boundary; the permutation is introduced through the distinction it isolates.

### Use an explanatory aside to translate a technical description.

“That is,” “in particular,” “namely,” and “in other words” recur. For example, “that is, the agent’s internal perception of self-motion” defines idiothetic information in the cognitive-maps Methods. The review similarly explains episodic content as “the what, where and when something happened.” These asides are part of a reader-oriented technical register.

Application: retain occasional local explanations, especially where a quantity or model assumption could be misunderstood. Do not insert an aside into every paragraph or replace a precise technical definition with a metaphor.

### Make the investigator's intent visible.

“In this work,” “our aim was,” “to evaluate,” and “we investigated” organize the research papers. The cognitive-maps Introduction explicitly separates a primary aim, a second aim, and additional analyses. The bandit Discussion states, “our aim was to design a minimal, biologically inspired architecture.” This first-person plural is functional and restrained.

Application: research questions in the Introduction are presented as connected aims; Results openings state what the experiment was intended to examine. Procedures use “we” naturally where it clarifies agency.

### Develop interpretations through the mechanism.

In the bandit evolutionary-search analysis, the shape of the learning-rate function is linked to uncertain estimates and the avoidance of overshooting. In the maps paper, changes in place-cell density are linked to graph structure and planning. Your interpretation usually asks how a component could account for the observed behaviour.

Application: the revised Discussion follows the chain from ensemble assignment to exact retrieval and then reconstruction, explaining which part of that chain can still limit performance. It preserves the distinction between failures due to changed queries and failures due to later writes.

### Integrate limitations into the explanation.

The maps paper qualifies the externally defined modulators and predefined grid-cell bias. The bandit paper discusses point-neuron abstraction, omitted neural noise, limited anatomical mapping, and the choice of baseline algorithms. These qualifications usually concern a specific model choice.

Application: preserve concrete limits where their interpretation matters: one trained binary network, familiar-lap probes, changed queries at cue exchanges, separately optimized retention regimes, and the directly supplied error residual. Do not replace these with a generic paragraph saying that the model is simplified.

## Rhythm, phrasing, and registers

The characteristic rhythm is cumulative. A sentence introduces a component or problem, the next adds a relevant distinction, and another states its consequence. Medium and longer sentences are common, especially with relative clauses. Short sentences work best at the end of such a sequence, when they make a specific consequence explicit. A chain of short rhetorical questions would sound less like the research papers.

You favour phrases such as “the formation of,” “the contribution of,” “the representation of,” and “the effect of.” These nominal forms are useful for naming processes that remain the subject of several sentences. They become cumbersome when several occur inside the same clause. The revision retains the conceptual nouns and simplifies the surrounding verbs where needed.

Common connective choices include “in this work,” “in particular,” “an additional,” “to this end,” “however,” “furthermore,” and “a possible interpretation.” Their recurrence helps establish your explanatory rhythm. Repeating them mechanically would exaggerate the style, so the revision uses them when the logical relationship warrants them.

The review has a broader, occasionally conversational register: “comes in handy,” “gluing together stacks,” and the contrast between a routine bus ride and a daughter's first birthday. It also contains stronger evaluative words, such as “incredible” and “remarkably.” The modelling papers generally use a more procedural register, with descriptions of protocols and qualified mechanistic interpretations. Their abstracts are more compressed and polished than some body passages. The revision uses the modelling-paper register as its main reference and the review's habit of explaining information flow as a secondary influence. It does not import conversational analogies or emphatic adjectives into the CA1 Results.

Tense follows function rather than a single manuscript-wide rule: present for definitions and established relationships, past for experiments performed and observations obtained, and modal constructions for mechanisms not established by the model. The source papers sometimes vary in tense and spelling. The rewrite uses British forms where the current CA1 manuscript already establishes them, including “behavioural,” rather than reproducing that variation.

## Recurring language problems to correct

The examples below are evidence of editing needs, not features to imitate. Some individual occurrences may be draft mistakes rather than stable habits.

### Number and agreement.
The bandit manuscript has “a set of K arms ... with an associated reward probabilities” and “the two neural population ... converging to a choices.” The maps manuscript has “grid cells activity.” These point to checking noun number, articles, and possessives, especially in dense model descriptions.
Preferred forms: “with associated reward probabilities”; “the two neural populations ... converging to a choice”; “grid-cell activity.”

### Stacked or incomplete grammatical frames.
The bandit Discussion contains “On the one hand, neural dynamics, which rely on plastic connections and a consensus-like selection process.” This is a fragment. A paired “on the one hand / on the other hand” construction should contain complete, genuinely parallel propositions. Similarly, “The following section is organized as follows” repeats its own function.
Editorial approach: keep the explanatory ordering but state each proposition directly.

### Non-idiomatic prepositions and collocations.
Examples include “under the form of” in the review, “in virtue of” in the review, “Concerning their possible brain implementation” in the bandit Introduction, and “our interest lied in” in its Discussion.
Preferred forms depend on context: “in the form of,” “by virtue of” or a direct causal clause, “their possible implementation in the brain,” and “our interest lay in.” “More in detail,” found in the references, is usually better rendered as “In more detail” or “More specifically.”

### Relative clauses whose reference becomes unclear.
Long descriptions sometimes join a component, its output, its biological interpretation, and its rationale with several instances of “which” or “whose.” This can obscure what each property belongs to, even when the underlying explanation is sound.
Editorial approach: preserve the sequence but introduce a new sentence at a change of subject. Keep an explicit noun when a pronoun could refer to more than one pathway or quantity.

### Excessive scaffolding and repetition.
The bandit Introduction repeats the claim of competitive performance against Thompson Sampling, epsilon-Greedy, and UCB. The maps Results describe the detour example and behavioural disruption in overlapping passages. These are discourse issues that sentence-by-sentence synonym replacement would leave intact.
Editorial approach: state the aim, procedure, observation, and interpretation once each. Repeat a qualification only where it guards a distinct inference.

### Typos and inconsistent presentation.
Examples in the bandit PDF include “hypothetized,” “sup-optimal,” “guaranties,” “feedfoward,” and “proability.” The review capitalizes ordinary anatomical and cognitive terms more heavily than the current manuscript. The supplied workspace drafts include “functioniong,” “able to distinguishing,” “despire,” and “correspondance.”
Editorial approach: correct spelling and grammar; retain conventional abbreviations and technical names; follow the current manuscript's capitalization. These errors are not needed to preserve authorship or voice.

### Claims stronger than the implemented test.
Some reference passages use broad expressions such as “biologically plausible” alongside substantial architectural abstraction. This is a claim-calibration issue, rather than an English error.
Editorial approach: retain the biological motivation while specifying which property is modelled and what the assay establishes. A content-aware pretrained encoder demonstrates a correspondence supplied by training, not a discovered biological mechanism for creating that correspondence. Familiar-lap recovery is not automatically generalization. A context-switch discontinuity does not isolate plasticity when the query also changes.

## Application to the CA1 manuscript

The new version is an edited, grammatically corrected interpretation of the recurring voice, not a claim to reproduce an author's writing perfectly. It changes paragraph openings, sentence connections, and explanatory framing across the abstract, Introduction, Results, Discussion, Methods, and Appendix. Technical sentences that already define a procedure precisely are retained where a paraphrase would add little and risk ambiguity. Figure captions, equations, numerical data, bibliography, authorship, and availability instructions are retained.

The strongest changes concern the abstract and Discussion openings, the aims paragraph, the transitions between experiments, and the explanation of protocol limitations. The current Introduction's author-written opening supplied the starting direction, with its grammar corrected and its memory-circuit account preserved.

No mistakes were deliberately inserted. No detector score was used as an editing target. The judgement is whether the prose follows the supplied explanatory habits while remaining accurate and readable.

## Manuscript files and review history

The source manuscript and existing edits remain untouched. Editable rewritten sections and an independent main.tex are in article/style_rewrite/. Build from the repository root with:

```sh
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error article/style_rewrite/main.tex
```

The build uses the existing figures in the repository. This source folder is therefore editable in place, rather than a standalone submission archive.

See [verification.txt](/Users/doki/exit/kam/article/style_rewrite/verification.txt) for the mechanical preservation checks and visual-review results, and [implementation_review.txt](/Users/doki/exit/kam/article/style_rewrite/implementation_review.txt) for the subsequent implementation audit. Those checks support editorial fidelity; they are not an independent replication of the simulations or a new verification of the cited literature.


## Working instructions by section

These are editorial procedures inferred from the observed writing. They are not rigid templates or claims that every source paragraph follows the same sequence.

### Abstract

Begin with the cognitive or biological function and narrow quickly to the computational question. State what was implemented, what was compared, what was found, and what the findings establish. The voice can be compressed here without becoming promotional.

In the CA1 rewrite, the most natural opening was episodic memory and usable representations, followed by rapid recruitment and downstream reconstruction. Avoid turning the abstract into an inventory of experiments: it must state the important outcomes. Include a short qualification if the central result depends on a strong assumption. Keep the journal's word limit when one is supplied; this profile does not establish a preferred abstract length.

### Introduction

A useful progression is:

1. The cognitive ability or biological function.
2. The relevant circuits and information pathways.
3. Existing computational accounts and what they explain.
4. The unresolved relationship or modelling question.
5. The present approach, its rationale, and its aims.

Make each step lead to the next. The recurring authorial habit is explanation through connections, not an obligatory list of topics. Use an aims paragraph naturally: “our primary aim,” “a second aim,” and “finally” fit the corpus when the study has genuinely distinct questions. Avoid repeating the complete contribution in several successive paragraphs.

### Methods

Introduce components in the order that information passes through them, then explain the relevant update or operation. State why an abstraction is used close to its definition. Define symbols, dimensions, and acronyms before relying on them. Keep essential technical detail even if it is less stylistically distinctive than the surrounding narrative.

Present the equation and its interpretation together. Distinguish the mathematical definition from the biological motivation. A supplied target, simplified neuron, imposed event, or fixed decoder should remain explicit. Use present tense for mathematical definitions and past tense for performed procedures when this makes the account clearer.

Do not rewrite isolated fragments inside a sentence without reading the full resulting sentence. One such substitution in the first rewrite produced “We performed ... searches ... varied.” The corrected construction is “We performed ... searches ... to vary.” This is an implementation error, not an authorial quirk.

### Results

A common sequence is the purpose of the test, the necessary procedure, the observation, and a bounded interpretation. Explain what a metric means before asking the reader to interpret it. Keep the observed outcome distinct from a possible mechanism.

Refer to the relevant panel where its evidence is discussed. Name the experimental condition rather than relying on “this” when several conditions precede the sentence. Keep controls, baselines, and paired comparisons identifiable. A transition such as “We next investigated” is useful when it signals a real change of question; avoid a succession of interchangeable paragraph openers.

### Discussion

Reconnect the findings to the biological problem and study aim. Explain what in the model accounts for the result, relate that relationship to previous work, and qualify the interpretation at the point where a limitation matters. Experimental predictions should identify what would be manipulated, measured, or compared.

Do not turn every paragraph into a broad claim followed by a generic caveat. The stronger match is a specific mechanistic account with a specific limitation. Keep open questions visibly open, particularly when the model supplies a quantity that biology would need to construct.

### Captions and supplementary material

Use a more literal, procedural register: what each panel shows, its conditions, its variables, and its uncertainty. Preserve the distinction between an illustrative example and a statistical summary. Self-contained captions may repeat definitions appropriately. In the completed CA1 rewrite, figure blocks and captions were deliberately retained unchanged; this should not be mistaken for evidence that their wording was newly style-matched.

## Phrase choices and their functions

Use these when the logical relationship warrants them. They are examples of a phrase repertoire, not a quota or a replacement dictionary.

| Function | Compatible phrasing | Editing caution |
| --- | --- | --- |
| Locate the present study | “In this work, we investigated ...”; “our aim was ...” | Do not restart the entire contribution in every section |
| Explain a modelling choice | “The rationale was ...”; “This choice ...”; “To this end ...” | Give a concrete reason, not a generic assertion of plausibility |
| Add a relevant aspect | “An additional question ...”; “Another relevant aspect ...” | Specify how it connects to the preceding argument |
| Clarify a term | “that is”; “namely”; “in other words”; “in particular” | The clarification should add information rather than repeat a label |
| Introduce a test | “To evaluate ...”; “We next investigated ...”; “For this purpose ...” | Avoid using the same opening in consecutive paragraphs |
| Interpret a mechanism | “A possible interpretation is ...”; “This may reflect ...” | Retain uncertainty unless the experiment isolates the mechanism |
| Qualify an inference | “However ...”; “within these constraints ...”; “would require a separate test” | Name the exact missing comparison or assumption |
| State a consequence | “Consequently ...”; “This result ...”; “Thus ...” | Check that the preceding evidence entails the consequence |

Avoid imposing an artificial vocabulary ban. Words such as “furthermore,” “notably,” or “in particular” occur in ordinary scientific prose and are not, by themselves, evidence of artificial writing. Their function and repetition matter more than their presence.

## Sentence and paragraph editing rules

- Preserve a cumulative explanation: introduce a thing, distinguish its role, and explain its consequence.
- Allow medium and longer sentences when the subject remains clear. Do not enforce a fixed sentence length; none was measured in this session.
- Break a sentence when its grammatical subject changes or when a relative clause could refer to several components.
- Keep useful conceptual nouns such as formation, representation, contribution, and modulation. Simplify the verbs around them rather than removing all nominalization.
- Keep stable technical terminology. Do not rotate through synonyms for an instruction, target, key, readout, reconstruction, or recall merely for variety.
- Prefer an explicit component or condition name when it prevents ambiguity, even if it repeats a noun.
- Retain first-person plural where it identifies an aim or action. Passive voice remains useful for protocols and measured quantities.
- Use short sentences for specific consequences, not a series of slogans or dramatic contrasts.
- Remove a repeated explanation at paragraph level before attempting to vary all of its words.
- Preserve the function of a qualification when moving it. Proximity to the claim it limits is often scientifically important.

## Examples from the current manuscript

The source-draft wording below is evidence of the author's direction. The revised wording is an editorial application of this profile, not an independent sample of the author's unassisted prose.

### Preserve the explanatory direction while correcting the grammar

**Author's draft:**

> Its functioniong requires a circuit able to distinguishing related memory traces, perform pattern separation limiting interference and pattern completion from partial inputs, and make the retrieved content available in a suitable form for further computations.

**Edited application:**

> Its functioning requires a circuit able to distinguish related memory traces, limit interference through pattern separation, and recover stored content from partial inputs through pattern completion. The retrieved representation must also be available in a form that other circuits can use.

The change corrects spelling and parallel structure, then gives downstream use a separate sentence. The original progression through the memory operations remains intact.

### Keep the question while making the construction idiomatic

**Author's draft:**

> An additional question regards the downstream circuits, and in particular the possibility of a retrieved CA1 pattern to be correctly interpreted by a previously learned decoder.

**Edited application:**

> An additional question concerns the correspondence between a retrieved hippocampal pattern and the downstream circuit through which its content is interpreted. In particular, a CA1 ensemble may be accurately reactivated without necessarily producing the appropriate output through a previously learned decoder.

The characteristic “additional question” and “in particular” remain. The awkward infinitive construction is replaced by an explicit statement of the relationship under investigation.

### Keep the rationale visible

**Edited application:**

> To represent a downstream pathway changing more slowly than BTSP, the pretrained decoder is held fixed during the memory experiments.

This is a rationale followed by the implementing choice. It fits the observed habit of explaining why a simplification was introduced.

## Lessons from the implementation audit

The initial rewrite was followed by an implementation review. Preserve these lessons when reusing the style:

1. **A smoother sentence can alter its scope.** Exact retrieval occurred in both instruction conditions, but direct decoding of the encoder instruction applies to the encoder-derived condition. Name that condition explicitly.
2. **Acronym expansions can disappear during compression.** The full MEC and LEC names were restored, and BTSP was expanded before its first use in the Introduction. Check definitions separately from general fluency.
3. **An abstract needs findings, not only aims.** The graded cue-exchange and partial-input outcomes were restored to the abstract.
4. **Connectives can overstate evidence.** The observation of distinct CA3/CA1 population responses was separated from evidence about CA3-dependent partial-cue recall; unchanged citation keys alone would not have caught the altered relationship.
5. **Temporal language can add an unintended claim.** “Progressively disrupted” was reduced to “degraded” to avoid implying a uniformly progressive trajectory.
6. **Open questions must remain explicit.** The biological origin and longer-term maintenance of instruction–readout correspondence were stated as unresolved.
7. **Substitutions need full-sentence review.** Correct the grammatical frame around an inserted phrase, not only the phrase itself.
8. **Typesetting is part of implementation.** Figure 4 was placed before the Discussion, and Appendix pagination was checked after rebuilding.

These are lessons about preserving meaning and implementation quality. They are not additional idiosyncrasies attributed to the author.

## Scientific invariants for future rewrites

Unless the author explicitly requests a scientific revision, preserve:

- Equations, symbols, subscripts, dimensions, parameter values, and numerical results.
- Which condition or model produced each result.
- The difference between retrieval fidelity, input reconstruction, and information preservation.
- Training versus storage versus recall, including which pathways are fixed or plastic.
- Intact versus partial input, familiar data versus held-out generalization, and immediate versus later recall.
- Paired versus independent comparisons, the replication unit, and the unit of averaging.
- The distinction between matched-parameter experiments and separately optimized regimes.
- The association between each citation and the precise claim it supports.
- The degree of certainty: observation, association, interpretation, hypothesis, or prediction.
- Limitations that qualify the main inference.

The current CA1 article requires particular care with the single pretrained binary network, the different graded implementation, familiar-lap probes, the joint query-and-learning effect at cue exchanges, and the directly supplied error residual. These are article-specific constraints, not universal features of the author's future work.

## Suggested editing workflow

1. Read the relevant manuscript section and identify its scientific function.
2. Identify the paragraph's main point and any details that must not change.
3. Choose the appropriate register from this guide.
4. Revise the paragraph's structure and connections before adjusting individual words.
5. Retain sentences that are already clear and compatible with the voice.
6. Compare the edited paragraph against the original for meaning, condition labels, citations, and certainty.
7. Read the complete revised sentences aloud or in uninterrupted prose to catch awkward joins.
8. Check terminology, abbreviations, and repeated explanations across the whole section.
9. For LaTeX, compare mathematical content and figure blocks, compile the intended entry point, and inspect the resulting pages.
10. Record the output location and whether the rewrite is separate from or integrated into the primary manuscript.

Mechanical comparisons of numbers, citation keys, equations, and labels are useful checks. They do not prove semantic equivalence, correct attribution, or successful voice matching. Review the prose directly as well.

## Reusable editing instruction

```text
Use the attached Krubeal Danieli writing-style guide as an editorial reference.

Match the explanatory, biologically motivated register appropriate to this section.
Build the account through components, information flow, modelling rationale,
observations, and qualified interpretation. Preserve the author's conceptual emphasis,
restrained first-person plural, and useful explanatory asides without mechanically
repeating characteristic phrases.

Correct grammatical errors, awkward collocations, unclear relative clauses, and
unnecessary repetition. Do not insert mistakes or paraphrase effective sentences
merely to make every sentence different.

Preserve scientific meaning, equations, numerical results, technical terminology,
citations, experimental conditions, and degrees of certainty. Do not add claims or
infer missing scientific details. Flag an ambiguity rather than silently resolving it.

Check the whole resulting paragraph and its connections to adjacent paragraphs.
Return the revised text and briefly identify changes that could affect interpretation.
Follow any more specific instructions from the author or target journal.
```

## Maintenance of this frozen profile

This version records the knowledge developed in the December 2026 session. Do not silently reinterpret its inferences as verified personal preferences. When the author supplies corrections or new writing samples, add a dated update identifying the new evidence and the resulting change. Keep the original distinction between reference-paper wording, author-written drafts, and AI-edited applications.

No numerical stylometric analysis was performed: there are no measured sentence-length targets, vocabulary frequencies, or validated authorship signatures in this guide. A coherent match can be assessed editorially, but perfect reconstruction of an individual's voice is not established by this corpus.
