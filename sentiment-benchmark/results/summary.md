# Sentiment/emotion benchmark summary

## Models

| Model | Task | Labels | License | Size | Base model |
|---|---|---|---|---|---|
| herbert_sentiment | sentiment | negative, neutral, positive | CC BY 4.0 | ~130M | allegro/herbert-base-cased |
| bardsai_sentiment | sentiment | negative, neutral, positive | CC BY 4.0 | ~130M | allegro/herbert-base-cased |
| horizon_sentiment | sentiment | negative, neutral, positive | Apache-2.0 | ~141M | jhu-clsp/mmBERT-small |
| emotion_roberta_pl6 | emotion | joy, sadness, anger, fear, none | MIT | ~355M | RoBERTa |
| goemotions_pl_gpt2 | emotion | joy, sadness, anger, fear, none | MIT | ~124M | sdadas/polish-gpt2-small |
| tabularisai_multilingual | emotion | joy, sadness, anger, fear, none | MIT | ~278M | FacebookAI/xlm-roberta-base |

## Quantitative results

| Model | Accuracy | Macro F1 | Weighted F1 | Mean time/text (ms) | Final score |
|---|---|---|---|---|---|
| herbert_sentiment | 0.598 | 0.584 | 0.595 | 25.85 | 0.571 |
| bardsai_sentiment | 0.621 | 0.613 | 0.622 | 23.05 | 0.597 |
| horizon_sentiment | 0.839 | 0.837 | 0.843 | 18.95 | 0.776 |
| emotion_roberta_pl6 | 0.760 | 0.764 | 0.766 | 25.22 | 0.633 |
| goemotions_pl_gpt2 | 0.568 | 0.564 | 0.565 | 26.12 | 0.579 |
| tabularisai_multilingual | 0.795 | 0.786 | 0.798 | 27.41 | 0.719 |

## Inter-model agreement with the reference

| Model | Agreement | Cohen's kappa |
|---|---|---|
| herbert_sentiment | 0.598 | 0.412 |
| bardsai_sentiment | 0.621 | 0.435 |
| horizon_sentiment | 0.839 | 0.747 |
| emotion_roberta_pl6 | 0.760 | 0.695 |
| goemotions_pl_gpt2 | 0.568 | 0.443 |
| tabularisai_multilingual | 0.795 | 0.734 |

## Pairwise model agreement

| Model A | Model B | Task | Agreement | Cohen's kappa |
|---|---|---|---|---|
| herbert_sentiment | bardsai_sentiment | sentiment | 0.690 | 0.518 |
| herbert_sentiment | horizon_sentiment | sentiment | 0.661 | 0.505 |
| bardsai_sentiment | horizon_sentiment | sentiment | 0.621 | 0.438 |
| emotion_roberta_pl6 | goemotions_pl_gpt2 | emotion | 0.548 | 0.433 |
| emotion_roberta_pl6 | tabularisai_multilingual | emotion | 0.671 | 0.583 |
| goemotions_pl_gpt2 | tabularisai_multilingual | emotion | 0.623 | 0.485 |

Error/disputed cases: 132 (see `errors.csv`).

See `plots/` for confusion matrices, per-class F1, subset results, and timing charts.