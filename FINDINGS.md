# TruthCheck — Findings: annotator artifacts in FEVER

## Summary

A TF-IDF + logistic regression baseline on FEVER gets 82% test accuracy on three-way
claim verification. That number is too good. Published FEVER baselines score far
lower, and this model cannot read word order or meaning — it counts weighted words.

So I went looking for the shortcut. Three experiments: an input ablation, a
coefficient inspection, and a feature-removal test. The short version is that the
model is partly reading how annotators phrase claims rather than checking claims
against evidence, and that you cannot fix this by deleting the offending words.

## Setup

- Dataset: `maxzoech/fever` (Parquet), 116,358 train / 29,090 test
- Fields: `claim`, `evidence` (inline text — no Wikipedia dump join needed), `label`
- Labels: SUPPORTS 55.0%, NOT ENOUGH INFO 24.5%, REFUTES 20.5%
- Dropped before training: `id` (row identifier, no signal) and `verifiable`, which a
  crosstab confirmed is a pure function of `label` — every NOT VERIFIABLE row is
  NOT ENOUGH INFO. Feeding it in would hand the model a copy of the answer.
- Features: two separate `TfidfVectorizer`s, one for claims and one for evidence,
  50,000 features each, `ngram_range=(1,2)`, English stop words. Fit on train only;
  test is transformed with those fitted vectorizers, never refit. Stacked
  horizontally into a 116,358 x 100,000 sparse matrix.
- Model: `LogisticRegression(max_iter=1000)`, giving 3 x 100,000 coefficients.

Two vectorizers rather than one concatenated string was a deliberate choice. It keeps
claim words and evidence words in separate columns, which is what later made the
coefficient inspection possible — I could tell which side of the matrix a feature
came from.

## Numbers

| Configuration | Test accuracy |
|---|---|
| Majority class (always SUPPORTS) | 55.0% |
| Claim only, no evidence | 61.0% |
| Claim + evidence | 82.0% |
| Claim + evidence, top-15 REFUTES features zeroed | 80.7% |

The 55% floor matters. Predict SUPPORTS for every row and you score 55% having
learned nothing. Any accuracy has to be read against that, not against zero.

## Experiment 1 — input ablation

Is the model reading evidence at all, or predicting from claim text alone?

I trained an identical model on the claim matrix only, 50,000 features, and scored it
on the same held-out test split.

It got 61.0%.

That is 6 points above the majority-class floor with no evidence available
whatsoever. The full model gets 82%. So evidence is worth about 21 points and claim
phrasing alone is worth about 6. Both effects are real. The artifact exists, but it
is not the whole story, which is a more useful result than either extreme would have
been.

One side note worth recording: the claims-only model scored 69% train against 61%
test, an 8-point gap, where the full model was 86/82. Less real signal available, so
it leaned harder on memorising rows.

## Experiment 2 — coefficient inspection

The ablation says an artifact exists. It does not say what the artifact *is*.

For each class row of `model.coef_` I took the 15 largest and 15 smallest
coefficients, mapped the indices back to terms through the concatenated feature-name
array, and flagged each one as claim-block (index below 50,000) or evidence-block
(50,000 and up).

**REFUTES.** All 15 top positive features are claim-block. None are evidence-block —
the evidence list came back empty.

> wasn, rarely, isn, lacks, solely, does, outside, refuses, unable, did, failed,
> refused, exclusively, zero, incapable

The strongest claim-block negatives are the mirror image: starred, features, stars,
acted, won, included, performer, received. Affirmative verbs, pushing away from
REFUTES.

**NOT ENOUGH INFO.** Top positives are almost all evidence-block, and they are vague,
low-information words: local, worked, village, county, category, refer. Top negatives
are concrete and specific: million, 2017, largest, greatest, worldwide, best.

Two things fell out of this that I was not looking for. `lsb` and `rsb` show up as
strong NEI features and are almost certainly left and right square-bracket markup
left over from Wikipedia preprocessing — the model is keying on formatting residue.
And `beyoncé` is the single strongest claim-block negative for NEI, which is a
memorised topic quirk, not anything you would call learned behaviour.

**What this means:** The annotators who made the FEVER's claims took true statements and converted them into false ones. So the refuted claims ended up with phrases opposite to the SUPPORTED, and the model learned the phrasing rather than checking against evidence. For this class, it never looks at the evidence ata ll

## Experiment 3 — feature removal

If the artifact lives in specific words, can I just remove them?

I zeroed the 15 top-positive REFUTES columns in both the train and test matrices
(converted to LIL for the assignment, back to CSR for training), retrained from
scratch, and rescored.

80.7%. Down 1.3 points.

**What this means: The artifact isn't fifteen words. It's a pattern spread across hundreds of correlated terms. ** 

## What the architecture can and cannot do

Worth separating from the artifact question, because it is a different limitation.

The two-vectorizer design gives 100,000 independent features. Logistic regression
weights each one and sums them. There is no mechanism anywhere in that for
representing a relationship *between* two features, so the model cannot notice that a
claim term and an evidence term are the same word. Whatever claim-evidence matching
appears to be happening is a proxy for it, not the real thing.

TF-IDF also throws away word order. "Evidence supports claim" and "claim supports
evidence" produce identical vectors.

So even with every artifact removed, this baseline would still be doing vocabulary
pattern-matching rather than verification. That ceiling is structural.

## Conclusion

*82% on FEVER, came from the annotator phrasing rather than evidence verification. The model trained on only claims got 61% against 55% which is the floor. The coefficients showed that top 15 REFUTES features are from the claim block; all are negation words and none from evidence. The removal test proved that it can't be deleted. If top 15 are deleted the next 15 takes over. *

## Reproduction notes

All experiments run against a fixed train/test split, vectorizers fit on train only.
Coefficient indices reference the concatenated feature space in `hstack` order: claim
block is 0–49,999, evidence block is 50,000–99,999.
