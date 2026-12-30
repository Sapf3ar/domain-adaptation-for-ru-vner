"""Generate one JSONL prediction per scan with offline vLLM."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset.records import Split
from utils.vision import NO_THINKING, size_image, user_message

from .replies import to_annotation


def merge_adapter(base, adapter, processor, output):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload(safe_merge=True)
    merged.save_pretrained(output)
    processor.save_pretrained(output)


def generate(split, processor, llm, params, batch_size, max_pixels):
    for start in range(0, len(split.rows), batch_size):
        batch = split.rows[start : start + batch_size]
        requests = []
        for row in batch:
            (image,) = row["images"]
            prompt = processor.apply_chat_template(
                user_message(split.prompt_of(row), 1),
                tokenize=False,
                add_generation_prompt=True,
                **NO_THINKING,
            )
            requests.append(dict(prompt=prompt, multi_modal_data={"image": size_image(image, max_pixels)}))
        answers = llm.generate(requests, params, use_tqdm=False)
        for row, answer in zip(batch, answers, strict=True):
            output = answer.outputs[0]
            yield dict(to_annotation(row, output.text), stop=output.finish_reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New .jsonl file")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-pixels", type=int, default=1_000_000)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.76)
    args = parser.parse_args()
    if args.out.suffix != ".jsonl" or args.out.exists():
        parser.error("Choose a new .jsonl output path")
    if min(args.max_pixels, args.max_new_tokens, args.batch_size) <= 0:
        parser.error("Pixel, token and batch limits must be positive")

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    split = Split(args.data)
    processor = AutoProcessor.from_pretrained(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        model = args.model
        if args.adapter:
            model = str(Path(tmp) / "merged")
            merge_adapter(args.model, args.adapter, processor, model)
            gc.collect()
        llm = LLM(
            model=model,
            dtype="bfloat16",
            max_model_len=6144 if args.max_pixels <= 1_000_000 else 12288,
            max_num_seqs=64,
            gpu_memory_utilization=args.gpu_memory_utilization,
            limit_mm_per_prompt={"image": 1, "video": 0},
            enable_prefix_caching=True,
            seed=0,
            mm_processor_cache_gb=0,
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 48, 64]},
        )
        params = SamplingParams(temperature=0, max_tokens=args.max_new_tokens)
        staged = Path(tmp) / "pred.jsonl"
        with staged.open("w", encoding="utf-8") as file:
            for pred in generate(split, processor, llm, params, args.batch_size, args.max_pixels):
                print(json.dumps(pred, ensure_ascii=False), file=file)
        args.out.hardlink_to(staged)


if __name__ == "__main__":
    main()
