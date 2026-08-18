# Sentiment Analysis on Product Reviews

A small, self-contained NLP project that classifies product reviews as
**Positive / Negative / Neutral** using [VADER](https://github.com/cjhutto/vaderSentiment)
(Valence Aware Dictionary and sEntiment Reasoner) — a lexicon + rule-based
sentiment analyzer tuned for review- and social-media-style text.

## Project Structure

```
sentiment-analysis/
├── README.md              # This file
├── reviews.csv            # Input dataset (20 reviews, 5 products)
├── reviews_scored.csv     # Output: reviews + VADER scores + labels
├── sentiment_analysis.py  # Analysis script
└── report.md              # Auto-generated short report with findings
```

## Requirements

- Python 3.9+
- [`vaderSentiment`](https://pypi.org/project/vaderSentiment/)

Install the dependency:

```bash
pip install vaderSentiment
```

## How to Run

From the project directory:

```bash
python sentiment_analysis.py
```

The script will:

1. Load `reviews.csv`.
2. Score every review with VADER (`pos`, `neu`, `neg`, and a normalized
   `compound` score in `[-1, 1]`).
3. Label each review using these cutoffs:
   - `compound >=  0.05` → **Positive**
   - `compound <= -0.05` → **Negative**
   - otherwise           → **Neutral**
4. Print a per-review table + overall/per-product summary to the console.
5. Write `reviews_scored.csv` (full scored dataset) and `report.md`
   (findings report) to the project folder.

## Dataset

20 hand-written product reviews covering 5 products:

| Product           | Reviews |
|-------------------|--------:|
| Wireless Headphones| 4 |
| Smart Coffee Maker | 4 |
| Running Shoes      | 4 |
| Smartphone Case    | 4 |
| Blender            | 4 |

Each product has a mix of enthusiastic, lukewarm, and negative reviews so
that the classifier has something to chew on for every label.

## How VADER Works (quick version)

VADER is **not** a machine-learning model. It's a curated lexicon of
~7,500 words rated for valence, combined with grammatical rules that
account for things like:

- **Intensifiers** — *"very good"* > *"good"*
- **Negation** — *"not good"* flips the polarity
- **Punctuation** — *"good!!!"* > *"good"*
- **Capitalization** — *"GOOD"* > *"good"*
- **Conjunctions** — *"good but expensive"* is treated as a mixed signal

It outputs four scores per text: `pos`, `neu`, `neg` (sum to 1.0) and
`compound` (a single normalized score from `-1` to `+1`).

## Headline Results (from this run)

- **20 reviews** → **13 Positive (65%)**, **6 Negative (30%)**, **1 Neutral (5%)**
- **Average compound score:** `+0.236` (overall positive)
- **Best-rated product:** Smartphone Case (`+0.496`)
- **Lowest-rated product:** Smart Coffee Maker (`+0.079`)
- **12 of 20** reviews are strongly polarized (`|compound| ≥ 0.5`)

For the full write-up, see [`report.md`](./report.md).

## Limitations

- VADER is **rule-based and English-only**.
- Sarcasm, irony, and nuanced negation can fool it.
- With only 20 hand-written reviews, this is a **directional snapshot**,
  not a statistically significant study.

## Going Further

Swap in a stronger model for higher accuracy on messy / nuanced text:

- **Transformer-based** (free, local):
  `distilbert-base-uncased-finetuned-sst-2` from
  [Hugging Face](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english).
- **Hosted LLM endpoint** (better at sarcasm and long context):
  OpenAI, Anthropic, or a local Ollama model.
- **Larger dataset**: scrape Amazon / Yelp reviews via their public APIs
  or use a public dataset like the [Amazon Reviews corpus](https://nijianmo.github.io/amazon/index.html).
