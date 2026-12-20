# Review and revision plan: readout compatibility in CA1

Review of Danieli, Albesa-González, Lepperød and Clopath, prepared by Claude, 17 December 2026. Based on the manuscript only; I have not run or inspected the code.

## Verdict

There is a passable preprint inside this manuscript. It is Sections 2.1 to 2.3: exact CA1 retrieval does not guarantee that a fixed readout can reconstruct the input. The rest dilutes it, and parts of it invite objections that the main result does not.

My recommendation is to **cut to one claim, make the replicated networks the primary evidence, and add two or three small controls**.

## Study plan: can a slow readout learn the code?

The stronger paper removes the built-in correspondence. It asks whether readability needs a co-trained encoder, or only an instruction that depends consistently on the input, plus a downstream learner. The current exact-retrieval result becomes its first figure, and the restructuring below still applies to it.

### Hypotheses

- **H1.** An online decoder can read codes from a fixed random projection of EC nearly as well as codes from the co-trained encoder, including for unseen inputs.
- **H2.** A new random ensemble at every storage event gives no generalisation to unseen inputs.
- **H3.** When the projection drifts, old memories stay readable only within a limited range of drift and decoder learning rates, and replay widens it.

### Fixed design

- **Network:** the replicated binary model, with 260 EC, 260 CA3 and 512 CA1 units, 64 active CA1 units and BTSP rate 0.8.
- **Decoder:** a sigmoid output layer, initially untrained, updated by a delta rule: ΔD = η (x − x̂) hᵀ. Here x is EC-in, x̂ the decoder output and h the instructed CA1 state.
- **Schedule:** N unstored examples to train the decoder, then 1,000 storage steps with one decoder update each. Test N = 0, 1,000 and 8,000.

| Condition | CA1 instruction | Decoder | Role |
| --- | --- | --- | --- |
| A | New random ensemble per event | Learned online | No systematic code |
| B | Fixed random projection of EC, top 64 | Learned online | Main test |
| C | Co-trained encoder, top 64 | Learned online from scratch | Benefit of an optimised code |
| D | Co-trained encoder, top 64 | Pretrained and frozen | Current result, as reference |

### Measurements

Report reconstruction cosine at output threshold 0.5, against the output-count-matched null, for:

1. direct decoding of the instruction, for stored and unseen inputs (readout error);
2. immediate recall (retrieval plus readout);
3. recall after 10, 50 and 100 further storage steps (forgetting).

Also fit an offline linear decoder in B and C. It gives a ceiling that separates a poor code from slow learning.

### Decision rule

These thresholds are proposals; agree them before running the test seeds. Let G = (B − B’s null) / (C − C’s null), using direct decoding of unseen inputs at N = 8,000.

| Outcome | Reading | Next step |
| --- | --- | --- |
| G ≥ 0.8 | Consistency is largely enough | Proceed to drift |
| 0.5 < G < 0.8 | Optimisation matters moderately | Check the offline ceiling and learning rate, then decide |
| G ≤ 0.5 | A random code is not enough for this readout | Study how the instruction pathway could be learned |

### Stages

| Stage | Work | Done when |
| --- | --- | --- |
| 1. Pilot | Conditions A to D on one development seed; choose η from a logarithmic grid | Pipeline checks pass and η is not at a grid edge |
| 2. Confirmation | Freeze η, N values and the decision rule; run ten new seeds | G and its 95% interval are reported |
| 3. Drift | Redraw a fraction δ of projection rows per step; vary δ and η, with and without replay | A map of old-memory reconstruction over δ and η |
| 4. Writing | Build figures from saved results | Every panel reproduces from one command |

For replay, start with stored input and instruction pairs. State that this is an idealisation, since it assumes access to the original input.

### Planned figures

1. Exact retrieval does not ensure a readable memory (existing replication plus mismatched and graded-corruption controls).
2. A slow decoder learning the three kinds of code.
3. Drift, decoder learning rate and replay.

### Risks and novelty

- A delta-rule decoder may learn too slowly for one update per step. The range of N and the offline ceiling will show this.
- Random-projection readouts are well established, and [adaptive readouts tracking drift](https://doi.org/10.1073/pnas.2106692119) have been modelled. The intended contribution is their combination with one-shot BTSP storage and the separation of retrieval from readout error.
- Novelty has only had a brief search. Do a proper literature review before stage 2, including recent work on [entorhinal instructive signals](https://www.sciencedirect.com/science/article/pii/S2665945X26000136).

## Major concerns

### 1. The main result is close to true by construction

The decoder is trained with the encoder, so encoder instructions should decode well and random ones should not. This is acceptable for a modest preprint if the paper presents itself as a controlled decomposition of where reconstruction is lost. It should not read as a discovery that compatibility matters.

### 2. Figures 1 and 2 rest on the weaker network

They use a single historical checkpoint whose training scripts and settings are missing. Its learned gains (about 2300.5 and 2.98) differ greatly from the replication (about 4.45 and 4.9). The ten replicated networks are reproducible and give the statistics, so they should carry the main figures.

### 3. The loss from 1.000 to 0.787 looks like a training mismatch

The autoencoder is trained on graded sparsemoid activity and then used with hard top-64 codes. At a gain near 4.5, the latent amplitudes can carry much of the information, so binarising discards it. A reviewer will ask why the network was not trained on the code it uses. The historical network’s much higher encoder gain may explain its higher score (0.866), but this is untested.

### 4. The selected configuration does not test associative memory well

With one EC input per CA3 unit, CA3 is a scaled permutation of EC. The error-driven rule can then behave like a delta rule learning the encoder’s input-to-CA1 map, which fits the near-equal stored and nonstored scores at CA1 size 50 (0.9971 and 0.9963).

The “shared” selection is also dominated by one rule: of 7,986 development probes above threshold, 7,853 were error-driven and 133 instruction-driven. It is effectively an error-driven optimisation.

Finally, instruction-driven learning reaches 129 to 149 of 200 memories in Figure 4B but only about 2 to 6 under the shared vector. The parameters differ (learning rate 0.043 versus 0.8), but the text should not leave readers to work that out.

### 5. The rule comparison changes several things at once

The two rules differ in presynaptic gating, weight dependence and the residual, as Appendix B says. The results cannot be attributed to error correction without an ablation.

### 6. The track experiments do not support the central claim

Exchanging cues changes the input, so a change in CA1 activity is expected. No analysis there tests readout compatibility. In the dropout test, copying the masked input beats both models whenever spatial input remains. Figure 3E correlates two measures taken from the same maps.

## Experiments to add

In order of value:

1. **Mismatched encoder instructions.** Give each input the encoder code of another input. This separates “the code lies in the decoder’s familiar set” from “the code belongs to this input”.
2. **Graded corruption.** Replace a fraction f of the instructed CA1 units (0, 0.1, 0.25, 0.5, 0.75, 1) with random ones, keeping 64 active and retrieval exact. The resulting curve is far more informative than two end points.
3. **Train on the code you use.** Pretrain with hard top-K and a straight-through gradient, or anneal the gain. If direct binary reconstruction rises, report both; if not, you have ruled out the obvious objection.
4. **Forgetting expectation.** Each update instructs 1/8 of CA1. With independent random instructions, a given cell escapes n later updates with probability (7/8)^n, about 0.26 at n = 10. Plot this next to the measured alignment. Encoder codes may deviate if some units are used more often.

The first two need no retraining. All can use the existing ten-seed protocol.

## Proposed edits

| Current material | Action |
| --- | --- |
| Figure 1 A to E and Figure 2 A | Merge into one model schematic |
| Figure 1 F | Move to supplement |
| Figure 1 G, Figure 2 B to D | Rebuild from the replicated networks |
| Figure 6 | Promote to the main text |
| Section 2.4, Figure 3 | Remove |
| Section 2.5, Figure 4 | Remove |
| Section 2.6, Figure 5 | Remove, or keep as one short supplementary note |
| Section 2.7, Figure 7, Tables 3 to 5 | Remove and keep for a second paper |
| Appendix A | Shorten to one paragraph; it is an algebraic check |

If you or your coauthors want to keep the rule comparison, keep only Figure 5, at fixed parameters, and add the gating-matched ablation.

### New results structure

1. Exact retrieval, poor reconstruction with arbitrary ensembles.
2. Input-matched ensembles, with mismatched and graded-corruption controls.
3. Where the error arises: code choice versus associative recall.
4. Later storage degrades alignment and reconstruction.

### Title

“Exact ensemble retrieval does not guarantee readable memories in a model of rapid CA1 plasticity”

### Draft abstract

This uses only existing results. Add the new controls once you have them.

> A retrieved memory is useful only if downstream circuits can interpret the activity that carries it. We examined this in a feedforward hippocampal model in which plasticity inspired by behavioural timescale synaptic plasticity stores CA3 to CA1 associations, while a pretrained decoder remains fixed. Across ten independently pretrained networks, random and encoder-derived CA1 instructions were both retrieved exactly immediately after storage, yet mean reconstruction cosine was 0.270 and 0.787, respectively. For encoder-derived instructions, the immediate error arose when graded encoder states were converted to binary codes. Further storage reduced reconstruction to 0.327 after 50 subsequent events. Retrieval accuracy and readability by a fixed decoder are therefore separate requirements. The model supplies their correspondence through pretraining and does not explain how a biological circuit would acquire it.

### Introduction and discussion

- Cut the introduction to about four paragraphs: the problem, BTSP, fixed versus drifting readouts, and what you test. The visual cortex, place-cell stimulation and ensemble-linking material can mostly go.
- State early that encoder and decoder are co-trained, so the advantage is built in and the question is how large it is and where it is lost.
- End the discussion with the experimental prediction you already have. It is the most useful sentence for a biologist.

### Wording

- Use “storage step” throughout. “Memory consolidation events” suggests a process the model does not contain.
- Use one term, “encoder-derived”, in place of “content-aware” and “content-rich”.
- Say “reconstruction cosine” rather than “accuracy” when reporting cosine values.

## Before posting

- Check every number and panel against the saved results after the figures are rebuilt.
- Confirm that the repository is public and that one command reproduces each retained figure.
- Add author contributions, funding and competing interests if they are not held elsewhere.
- Agree the cuts with all coauthors, since they remove a large share of the work.

The minimum version is the restructuring, the replicated networks as main evidence, and controls 1 and 2.
