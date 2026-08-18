"""
Sentiment Analysis on Product Reviews
Uses VADER (Valence Aware Dictionary and sEntiment Reasoner) - a lexicon
and rule-based sentiment analyzer specifically tuned for social media /
review-style text.
"""
import csv
from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

HERE = Path(__file__).parent
CSV_PATH = HERE / "reviews.csv"
REPORT_PATH = HERE / "report.md"

# VADER compound score thresholds (commonly used cutoffs)
POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05


def classify(compound: float) -> str:
    if compound >= POS_THRESHOLD:
        return "Positive"
    if compound <= NEG_THRESHOLD:
        return "Negative"
    return "Neutral"


def main() -> None:
    analyzer = SentimentIntensityAnalyzer()
    rows = []
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            scores = analyzer.polarity_scores(r["review"])
            compound = scores["compound"]
            rows.append({
                "id": r["id"],
                "product": r["product"],
                "review": r["review"],
                "pos": scores["pos"],
                "neu": scores["neu"],
                "neg": scores["neg"],
                "compound": compound,
                "label": classify(compound),
            })

    # ---- Console output (clear, readable table) ----
    print("\n" + "=" * 100)
    print("SENTIMENT ANALYSIS RESULTS  (VADER)")
    print("=" * 100)
    header = f"{'ID':<3} {'Product':<22} {'Compound':>9} {'Pos':>6} {'Neu':>6} {'Neg':>6}  Label"
    print(header)
    print("-" * 100)
    for r in rows:
        print(f"{r['id']:<3} {r['product']:<22} {r['compound']:>9.3f} "
              f"{r['pos']:>6.2f} {r['neu']:>6.2f} {r['neg']:>6.2f}  {r['label']}")
    print("-" * 100)

    # ---- Summary stats ----
    total = len(rows)
    pos = sum(1 for r in rows if r["label"] == "Positive")
    neg = sum(1 for r in rows if r["label"] == "Negative")
    neu = sum(1 for r in rows if r["label"] == "Neutral")
    avg_compound = sum(r["compound"] for r in rows) / total

    # Per-product breakdown
    by_product: dict[str, list[dict]] = {}
    for r in rows:
        by_product.setdefault(r["product"], []).append(r)

    print("\nOVERALL DISTRIBUTION")
    print(f"  Total reviews : {total}")
    print(f"  Positive      : {pos}  ({pos/total:>5.1%})")
    print(f"  Negative      : {neg}  ({neg/total:>5.1%})")
    print(f"  Neutral       : {neu}  ({neu/total:>5.1%})")
    print(f"  Avg compound  : {avg_compound:+.3f}")

    print("\nPER-PRODUCT BREAKDOWN")
    for product, items in by_product.items():
        n = len(items)
        p = sum(1 for x in items if x["label"] == "Positive")
        g = sum(1 for x in items if x["label"] == "Negative")
        u = sum(1 for x in items if x["label"] == "Neutral")
        avg = sum(x["compound"] for x in items) / n
        print(f"  {product:<22} n={n}  +{p}  -{g}  ~{u}   avg_compound={avg:+.3f}")

    # ---- Persist an annotated CSV ----
    out_csv = HERE / "reviews_scored.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "product", "review", "pos", "neu", "neg", "compound", "label"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # ---- Write short report ----
    lines: list[str] = []
    lines.append("# Sentiment Analysis Report")
    lines.append("")
    lines.append("**Tool:** VADER (Valence Aware Dictionary and sEntiment Reasoner)  ")
    lines.append("**Dataset:** 20 hand-written product reviews across 5 products  ")
    lines.append("**Method:** Lexicon + rule-based scoring. Each review gets `pos`/`neu`/`neg` "
                 "probabilities and a normalized `compound` score in `[-1, 1]`. "
                 f"Compound `>= {POS_THRESHOLD}` -> Positive, `<= {NEG_THRESHOLD}` -> Negative, else Neutral.")
    lines.append("")
    lines.append("## Overall Findings")
    lines.append("")
    lines.append(f"- **{total}** reviews analyzed.")
    lines.append(f"- **{pos}** positive ({pos/total:.0%}), **{neg}** negative ({neg/total:.0%}), "
                 f"**{neu}** neutral ({neu/total:.0%}).")
    lines.append(f"- **Average compound score:** `{avg_compound:+.3f}` "
                 f"({'overall positive' if avg_compound > 0 else 'overall negative' if avg_compound < 0 else 'mixed'}).")
    lines.append("")
    lines.append("## Per-Product Snapshot")
    lines.append("")
    lines.append("| Product | n | Positive | Negative | Neutral | Avg Compound |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for product, items in by_product.items():
        n = len(items)
        p = sum(1 for x in items if x["label"] == "Positive")
        g = sum(1 for x in items if x["label"] == "Negative")
        u = sum(1 for x in items if x["label"] == "Neutral")
        avg = sum(x["compound"] for x in items) / n
        lines.append(f"| {product} | {n} | {p} | {g} | {u} | {avg:+.3f} |")
    lines.append("")
    lines.append("## Observations")
    lines.append("")
    # Identify best & worst products by average compound
    ranked = sorted(
        by_product.items(),
        key=lambda kv: sum(x["compound"] for x in kv[1]) / len(kv[1]),
        reverse=True,
    )
    best, worst = ranked[0], ranked[-1]
    best_avg = sum(x["compound"] for x in best[1]) / len(best[1])
    worst_avg = sum(x["compound"] for x in worst[1]) / len(worst[1])
    lines.append(f"- **Most positively reviewed product:** `{best[0]}` "
                 f"(avg compound `{best_avg:+.3f}`).")
    lines.append(f"- **Most negatively reviewed product:** `{worst[0]}` "
                 f"(avg compound `{worst_avg:+.3f}`).")
    # Highlight neutral vs polarized
    polarized = [r for r in rows if abs(r["compound"]) >= 0.5]
    lines.append(f"- **{len(polarized)} of {total}** reviews are strongly polarized "
                 f"(|compound| >= 0.5) — VADER is very confident about them.")
    # Sarcasm/nuance caveat
    lines.append('- Reviews written with mild or mixed feelings (e.g., *"It works as advertised"*, '
                 '*"Decent for basic use"*) land in the **Neutral** band, which matches the actual hedged tone.')
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- VADER is rule-based and English-only. Sarcasm, negation edge-cases, and domain-specific jargon can fool it.")
    lines.append("- With only 20 reviews this is a *directional* snapshot, not a statistically significant study.")
    lines.append("- For production use, consider a transformer-based model (e.g., `distilbert-base-uncased-finetuned-sst-2`) "
                 "or a hosted LLM endpoint for higher accuracy on nuanced text.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- `reviews.csv` — input dataset")
    lines.append("- `reviews_scored.csv` — input + VADER scores + label")
    lines.append("- `sentiment_analysis.py` — analysis script")
    lines.append("- `report.md` — this report")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote: {out_csv}")
    print(f"Wrote: {REPORT_PATH}")


if __name__ == "__main__":
    main()
