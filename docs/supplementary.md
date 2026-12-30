# Supplementary experiments

## Handwriting recognition

Two vision adapters trained on either 1,002 or 4,859 handwritten entries plus full pages, with the same Qwen3.5-4B language weights frozen. Evaluation measured exact transcription and character error rate (CER) on 508 held-out entries and field extraction on 3,000 full pages.

| Vision training | Exact transcription ↑ | Entry CER ↓ | Page macro F1 ↑ | Page macro CER ↓ |
|---|---:|---:|---:|---:|
| None | 44.49% | 17.80% | 54.06 | 32.96% |
| 1,002 entries | 46.46% | 18.93% | 54.05 | 31.60% |
| 4,859 entries and wider views | 54.53% | 13.54% | 52.58 | 34.22% |

With the larger training mixture, exact transcription rose by ten percentage points over the starting model while full-page F1 fell.

## Distinguishing similar entries

A ranking loss encouraged Qwen3.5-4B to prefer the correct value over a similar one from another scan of the same form. Training used 388 pairs, and evaluation measured birth date, departure date, hospital and unit on 2,000 validation pages.

| Validation metric | Starting model | After training on pairs |
|---|---:|---:|
| Mean F1 across the four fields | 64.62 | 64.62 |
| Macro F1 across all fields | 49.19 | 55.05 |
| Macro F1 excluding burial country and region | 53.87 | 53.95 |

The four target fields showed no gain on average, and two rare burial fields on a single page accounted for almost all of the overall F1 increase.

## Requiring JSON during decoding

The base and GRPO models transcribed 2,021 Rahvusarhiiv regions from 40 files outside the main evaluation, with and without a JSON grammar. Strict scoring requires the requested text field, while flexible scoring also accepts an unambiguous string in another format.

| Model | Decoding | Usable text field ↑ | Strict CER ↓ | Flexible CER ↓ |
|---|---|---:|---:|---:|
| Base | Free | 16.87% | 95.75% | 48.08% |
| Base | JSON grammar | 99.80% | 45.35% | 45.35% |
| GRPO | Free | 66.95% | 65.86% | 50.08% |
| GRPO | JSON grammar | 99.70% | 48.21% | 48.21% |

The grammar made nearly every reply usable, but the improvement in CER was much smaller when scoring accepted alternative formats.
