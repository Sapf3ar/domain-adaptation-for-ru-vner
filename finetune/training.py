"""Shared configuration for Qwen supervised training and GRPO."""

import json
import os
from pathlib import Path

from .data import training_rows


def add_arguments(parser, grpo):
    parser.add_argument("--train", type=Path, required=True, help="Prepared JSONL")
    parser.add_argument("--images", type=Path, help="Resolve relocated scans by basename")
    parser.add_argument(
        "--verified-only", action="store_true", help="Require a verified subset on every training row"
    )
    parser.add_argument("--train-limit", type=int, default=0, help="First N records, zero for all")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the input and print supervision counts without loading a model",
    )
    parser.add_argument("--out", type=Path, help="New run directory, required for training")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    mode = parser.add_mutually_exclusive_group(required=grpo)
    mode.add_argument("--init-adapter", type=Path, help="Continue an existing LoRA")
    if grpo:
        mode.add_argument("--fresh-lora", action="store_true")
    parser.add_argument(
        "--lora-target",
        choices=("text", "vision"),
        default="text",
        help="Adapt the language model or the last six Qwen3.5-4B vision blocks and merger",
    )
    parser.add_argument("--max-pixels", type=int, default=1_000_000)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4 if grpo else 1,
        help="Per device, measured in completions for GRPO",
    )
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5 if grpo else 1e-4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=50 if grpo else 200)
    parser.add_argument("--seed", type=int, default=0 if grpo else 42)
    if grpo:
        parser.add_argument("--num-generations", type=int, default=8)
        parser.add_argument("--max-completion-length", type=int, default=1024)
        parser.add_argument("--temperature", type=float, default=1.0)
        parser.add_argument("--vllm-mem", type=float, default=0.3)
        parser.add_argument("--log-completions", action="store_true")
        parser.add_argument(
            "--supervise-blanks",
            action="store_true",
            help="Treat every null in an unmasked target as a reviewed blank",
        )
    else:
        parser.add_argument("--eval", type=Path, help="Optional validation JSONL")
        parser.add_argument("--eval-limit", type=int, default=200)
        parser.add_argument("--max-length", type=int, default=4096)
        parser.add_argument("--warmup-steps", type=int, default=100)
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument(
            "--qat-fp8", action="store_true", help="Simulate block FP8 rounding for fresh language LoRA"
        )


def validate(args):
    if not args.check and args.out is None:
        raise ValueError("--out is required for training")
    if min(args.batch_size, args.grad_accum, args.max_pixels) < 1 or args.train_limit < 0:
        raise ValueError("Check batch size, accumulation, image size and row limit")
    if args.init_adapter and args.lora_target != "text":
        raise ValueError("The initial adapter defines its own target modules")
    if args.command == "grpo":
        batch = args.batch_size * args.grad_accum * int(os.environ.get("WORLD_SIZE", 1))
        if args.num_generations < 2 or batch % args.num_generations:
            raise ValueError("GRPO needs at least two generations dividing the global batch")
        if args.verified_only and args.supervise_blanks:
            raise ValueError("Only verified labels count with --verified-only. Omit --supervise-blanks.")
    else:
        if args.qat_fp8 and (args.init_adapter or args.lora_target == "vision"):
            raise ValueError("--qat-fp8 requires a fresh adapter with language layers")
        if args.eval_limit < 0 or args.max_length < 1:
            raise ValueError("Check --eval-limit and --max-length")


def lora_config(args):
    from peft import LoraConfig

    target = "all-linear"
    if args.lora_target == "vision":
        target = r".*\.visual\.(?:merger|blocks\.(?:18|19|20|21|22|23))\.(?:attn\.|mlp\.)?(?:qkv|proj|linear_fc1|linear_fc2)"
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=target,
        exclude_modules=r".*\bvisual\b.*" if args.lora_target == "text" else None,
        task_type="CAUSAL_LM",
    )


def load_adapter(args):
    import torch
    from peft import PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText

    base = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=None
    )
    if args.init_adapter:
        return PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    return get_peft_model(base, lora_config(args))


def run(args):
    validate(args)
    train = training_rows(
        args.train,
        verified_only=args.verified_only,
        images=args.images,
        limit=args.train_limit,
        grpo=args.command == "grpo",
    )
    validation = None
    if args.command == "sft" and args.eval:
        validation = training_rows(args.eval, limit=args.eval_limit, images=args.images)
        seen = {Path(p).resolve() for row in train for p in row["image_paths"]}
        if any(Path(p).resolve() in seen for row in validation for p in row["image_paths"]):
            raise ValueError("Training and validation share an image")
    reviewed = [json.loads(row["verified"]) for row in train if row["verified"]]
    values = [value for record in reviewed for value in record.values()]
    print(
        f"{len(train)} training rows, {len(validation or [])} validation rows, {len(reviewed)} masked rows "
        f"({len(values) - values.count(None)} verified values, {values.count(None)} verified blanks)"
    )
    if args.check:
        return

    from transformers import AutoProcessor, set_seed

    from . import grpo, sft

    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model)
    config = dict(
        output_dir=str(args.out),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if args.command == "grpo" else 10,
        save_steps=args.save_steps,
        save_total_limit=4 if args.command == "grpo" else 3,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )
    if args.command == "grpo":
        trainer = grpo.trainer(args, processor, train, config)
    else:
        trainer = sft.trainer(args, processor, train, validation, config)
    trainer.train()
    trainer.save_model(str(args.out))
    if trainer.is_world_process_zero():
        processor.save_pretrained(str(args.out))
        print(f"Saved model and processor to {args.out}")
