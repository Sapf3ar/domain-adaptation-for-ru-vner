# OBD-Memorial VNER

Visual named entity recognition for Russian archival records with **Qwen3.5-4B**.

**42,239 scans** · **371,607 indexed values** · **23 fields**

[![Private dataset on Hugging Face](docs/figures/private-dataset.svg)](https://huggingface.co/datasets/sapfear/obd-memorial-vner)

[Paper (PDF)](report/main.pdf) · [Setup and evaluation](docs/setup.md) · [Supplementary experiments](docs/supplementary.md)

## Field extraction

3,000 test scans · 26,431 requested values · 1 MP

| Qwen3.5-4B | Exact matches ↑ | Macro F1 ↑ | Macro CER ↓ |
|---|---:|---:|---:|
| Base | 9,817 | 22.47 | 71.56% |
| Final SFT | **18,895** | **52.12** | **34.44%** |
| Final GRPO (8 replies) | 18,873 | 51.50 | 35.36% |

## 4B vs. 27B

Separate comparison with both models fine-tuned on the same 11,723 examples.

![Macro F1 before and after tuning. Single-person records: 4B 21.6 to 42.6, 27B 22.9 to 46.6. Lists: 4B 30.7 to 50.2, 27B 34.2 to 50.3.](docs/figures/field-extraction-f1.svg)

## Reviewed labels

| Scan excerpt | Office role | `conscription_info` |
|---|---|---|
| <img src="report/figures/draft.jpg" width="420" alt="Drafted by the Mytishchi district office"> | Drafting office | `16.09.41 г., Мытищинским РВК Московской области` |
| <img src="report/figures/notice.jpg" width="245" alt="Notice addressed to the Mytishchi commissar"> | Notice recipient | `null` |

[Label review](https://huggingface.co/datasets/sapfear/obd-memorial-vner/blob/main/labels/visibility/README.md) · [Handwriting crops](https://huggingface.co/datasets/sapfear/obd-memorial-vner/blob/main/labels/handwriting/README.md) · [Source scans and terms](https://obd-memorial.ru/memorial/legal-info.htm)
