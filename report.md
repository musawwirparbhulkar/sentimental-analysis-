# Sentiment Analysis Report

**Tool:** VADER (Valence Aware Dictionary and sEntiment Reasoner)  
**Dataset:** 20 hand-written product reviews across 5 products  
**Method:** Lexicon + rule-based scoring. Each review gets `pos`/`neu`/`neg` probabilities and a normalized `compound` score in `[-1, 1]`. Compound `>= 0.05` -> Positive, `<= -0.05` -> Negative, else Neutral.

## Overall Findings

- **20** reviews analyzed.
- **13** positive (65%), **6** negative (30%), **1** neutral (5%).
- **Average compound score:** `+0.236` (overall positive).

## Per-Product Snapshot

| Product | n | Positive | Negative | Neutral | Avg Compound |
|---|---|---:|---:|---:|---:|
| Wireless Headphones | 4 | 3 | 1 | 0 | +0.229 |
| Smart Coffee Maker | 4 | 2 | 1 | 1 | +0.079 |
| Running Shoes | 4 | 2 | 2 | 0 | +0.174 |
| Smartphone Case | 4 | 3 | 1 | 0 | +0.496 |
| Blender | 4 | 3 | 1 | 0 | +0.201 |

## Observations

- **Most positively reviewed product:** `Smartphone Case` (avg compound `+0.496`).
- **Most negatively reviewed product:** `Smart Coffee Maker` (avg compound `+0.079`).
- **12 of 20** reviews are strongly polarized (|compound| >= 0.5) — VADER is very confident about them.
- Reviews written with mild or mixed feelings (e.g., *"It works as advertised"*, *"Decent for basic use"*) land in the **Neutral** band, which matches the actual hedged tone.

## Limitations

- VADER is rule-based and English-only. Sarcasm, negation edge-cases, and domain-specific jargon can fool it.
- With only 20 reviews this is a *directional* snapshot, not a statistically significant study.
- For production use, consider a transformer-based model (e.g., `distilbert-base-uncased-finetuned-sst-2`) or a hosted LLM endpoint for higher accuracy on nuanced text.

## Files

- `reviews.csv` — input dataset
- `reviews_scored.csv` — input + VADER scores + label
- `sentiment_analysis.py` — analysis script
- `report.md` — this report
