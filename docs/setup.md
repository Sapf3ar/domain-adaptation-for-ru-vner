# Setup and evaluation

Linux · CUDA · `uv` · [Hugging Face read access](https://huggingface.co/datasets/sapfear/obd-memorial-vner)

## Environment

Run from the repository root.

```sh
export TMPDIR="$PWD/build/tmp" HF_HOME="$PWD/.cache/huggingface"
export XDG_CACHE_HOME="$PWD/.cache" UV_CACHE_DIR="$PWD/.cache/uv"
mkdir -p "$TMPDIR"
uv sync --project finetune --frozen --python 3.12
source finetune/.venv/bin/activate
```

## Download and prepare

18.2 GB download · Allow 40 GB for the dataset including extracted scans.

```sh
hf auth login  # Skip if HF_TOKEN is set
hf download sapfear/obd-memorial-vner --repo-type dataset \
  --exclude 'handwriting/*' --local-dir data/hf
python -m dataset prepare --snapshot data/hf --output data/obd
```

## Train Qwen3.5-4B

New LoRA run using [reviewed labels](https://huggingface.co/datasets/sapfear/obd-memorial-vner/blob/main/labels/README.md) added after the paper's experiments.

```sh
train=data/obd/train_reviewed.jsonl
val=data/obd/val_askref.jsonl
python -m finetune sft --train "$train" --eval "$val" --check
python -m finetune sft --train "$train" --eval "$val" --out runs/obd \
  --max-length 12288 --max-pixels 1000000 --seed 0
```

## Evaluate

```sh
test_data=data/obd/test_askref.jsonl
python -m evaluation.predict --data "$test_data" --out outputs/base.jsonl
python -m evaluation.predict --data "$test_data" --adapter runs/obd --out outputs/obd.jsonl
python -m evaluation.score --data "$test_data" \
  --pred base=outputs/base.jsonl obd=outputs/obd.jsonl \
  --baseline base --out outputs/scores.json
```

| `outputs/scores.json` | Metric |
|---|---|
| `obd.point.f1` × 100 | Macro exact-match F1 |
| `obd.point.cer_all` × 100 | Macro character error rate (%) |
| `obd.delta_vs_base` | Paired differences and 95% intervals |

## Other commands

| Task | Command |
|---|---|
| Use existing scans | `python -m dataset prepare --images PATH --output data/obd` |
| GRPO options | `python -m finetune grpo --help` |
| Adapter merging | `python -m finetune merge --help` |
| Tests | `make test` · `make test-training` |
