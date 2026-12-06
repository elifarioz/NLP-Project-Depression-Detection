# Length & Topic Matching

**Question:** If DAIC-WOZ looks like EATD (short, same topics), does cross-dataset transfer improve?

**Answer:** No.

## Conditions (DAIC-WOZ only; EATD unchanged)

- **A** Full transcript (1,446 words)
- **B** Random excerpt (462 words)
- **C** EATD-topic answers only (462 words)
- **D** 100-word excerpts
- **E** EATD-topic answers in 100-word excerpts

## Results (test AUROC, TF-IDF / RoBERTa)

| | Within DAIC-WOZ | DAIC-WOZ → EATD | EATD → DAIC-WOZ |
|---|---|---|---|
| A | 0.65 / 0.74 | 0.53 / 0.54 | 0.48 / 0.54 |
| B | 0.56 / 0.70 | 0.49 / 0.51 | 0.47 / 0.57 |
| C | 0.47 / 0.70 | 0.47 / 0.54 | 0.52 / 0.53 |
| D | 0.73 / 0.65 | 0.48 / 0.51 | 0.48 / 0.54 |
| E | 0.46 / 0.52 | 0.61 / 0.48 | 0.49 / 0.49 |

## Story

1. **Corpora still differ.** A classifier tells them apart perfectly (AUROC 1.00) in every condition.
   DAIC-WOZ sounds like speech ("know", "just", "guess"); EATD like translated writing ("because", "then", "should").
2. **Transfer stays at chance.** Cross-dataset AUROC is 0.47–0.57, apart from one unstable 0.61.
3. **EATD's topics carry little signal.** Within DAIC-WOZ, keeping only EATD-topic answers drops AUROC
   0.73 → 0.46 (TF-IDF) and 0.65 → 0.52 (RoBERTa).

**Conclusion:** Length and topic aren't the problem. Style/translation and content (EATD asks the weak questions) are.

## Slides

1. **Is it just length and topic?** Make DAIC-WOZ look like EATD and re-test.
2. **Transfer stays at chance.** Figure: `report/figs/matching_results.png`.
3. **Why:** corpora still 100% separable; EATD's topics carry little signal.
4. **Takeaway:** matching inputs isn't enough.
