l# TruthCheck

A claim verification baseline built on FEVER, and an investigation into why its
accuracy is higher than it should be.

Given a claim and a piece of evidence, the model predicts whether the evidence
supports the claim, refutes it, or is insufficient to decide. TF-IDF features,
logistic regression, three classes.

It scores 82% on held-out test data. Most of this repo is about why that number is
not as good as it looks.

## The short version

FEVER's claims were written by human annotators who took true statements and mutated
them into false ones. The easiest mutation is negation, so refuted claims are
systematically phrased differently from supported ones — and a model can learn that
phrasing pattern instead of doing any verification.

I tested for this three ways: an ablation that removes evidence entirely, an
inspection of what the model actually weights, and an attempt to delete the offending
features. Full write-up in [FINDINGS.md](FINDINGS.md).

| Configuration | Test accuracy |
|---|---|
| Majority class (always SUPPORTS) | 55.0% |
| Claim only, no evidence | 61.0% |
| Claim + evidence | 82.0% |
| Top-15 REFUTES features removed | 80.7% |

Claim phrasing alone is worth about 6 points over the floor. Evidence is worth about
21. Deleting the fifteen strongest artifact features costs 1.3 points, because the
pattern is spread across hundreds of correlated terms rather than concentrated in a
few.

## Data

`maxzoech/fever` from the Hugging Face Hub — 116,358 train / 29,090 test, with
evidence text inline so no Wikipedia dump join is needed.

Two fields get dropped before training. `id` is a row identifier and carries no
signal. `verifiable` turns out to be a pure function of the label — every NOT
VERIFIABLE row is NOT ENOUGH INFO — so feeding it in would hand the model the answer.

## Running it

```bash
python -m venv env
env\Scripts\activate          # Windows
pip install -r requirements.txt
jupyter notebook notebooks/
```

The notebook downloads FEVER on first run and caches it. Expect a few minutes for
the initial download and roughly a minute to fit the vectorizers.

## How it's built

Two separate `TfidfVectorizer`s, one for claims and one for evidence, 50,000
features each with unigrams and bigrams. Fit on train only; test is transformed with
those same fitted vectorizers and never refit. The two matrices are stacked
horizontally into 100,000 columns.

Keeping claim and evidence in separate vectorizers rather than concatenating the text
was deliberate. It puts claim words and evidence words in different columns, which is
what made the coefficient inspection possible — I could tell which side of the matrix
any given feature came from. That is how the artifact turned up.

## What this model can't do

It counts weighted words. It has no representation of word order, so "evidence
supports claim" and "claim supports evidence" are identical inputs. It also cannot
compare a claim term to an evidence term, because those live in separate columns and
logistic regression has no mechanism for relating two features to each other.

So the ceiling here is structural, not just a matter of cleaning up artifacts.

## Status

Phase 1 of a longer build. Calibration, a FastAPI wrapper, and deployment are next.
