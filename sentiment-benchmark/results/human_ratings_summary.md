# Human ratings vs. reference and models

Raters: Andrzej, Filip Z, Adam. Texts rated: 30.

## Inter-rater agreement (sentiment)

| Rater A | Rater B | Agreement | Kappa |
|---|---|---|---|
| Andrzej | Filip Z | 0.967 | 0.945 |
| Andrzej | Adam | 0.933 | 0.886 |
| Filip Z | Adam | 0.900 | 0.830 |

## Inter-rater agreement (emotion)

| Rater A | Rater B | Agreement | Kappa |
|---|---|---|---|
| Andrzej | Filip Z | 1.000 | 1.000 |
| Andrzej | Adam | 0.867 | 0.815 |
| Filip Z | Adam | 0.867 | 0.815 |

## Human majority vote vs. reference

| Task | Agreement | Kappa | Unanimous |
|---|---|---|---|
| sentiment | 0.933 | 0.886 | 90.0% |
| emotion | 0.767 | 0.715 | 86.7% |

## Models vs. human majority (same text subset)

| Model | Task | n | Agreement w/ humans | Kappa w/ humans | Agreement w/ reference |
|---|---|---|---|---|---|
| herbert_sentiment | sentiment | 30 | 0.633 | 0.473 | 0.600 |
| bardsai_sentiment | sentiment | 30 | 0.667 | 0.516 | 0.633 |
| horizon_sentiment | sentiment | 30 | 0.933 | 0.893 | 0.867 |
| emotion_roberta_pl6 | emotion | 30 | 0.633 | 0.507 | 0.567 |
| goemotions_pl_gpt2 | emotion | 30 | 0.433 | 0.296 | 0.400 |
| tabularisai_multilingual | emotion | 30 | 0.600 | 0.467 | 0.533 |