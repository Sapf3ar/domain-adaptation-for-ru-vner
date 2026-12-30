"""Supervised training on complete responses or selected verified values."""

import json

from dataset.records import record_of

from .data import training_dataset
from .training import load_adapter, lora_config


def value_spans(target: str, verified: dict):
    """Character intervals of reviewed JSON literals in a canonical completion."""
    record = record_of(target)
    cursor = 0
    for key, value in record.items():
        prefix = json.dumps(key, ensure_ascii=False) + ": "
        start = target.index(prefix, cursor) + len(prefix)
        cursor = start + len(json.dumps(value, ensure_ascii=False))
        if key in verified:
            yield start, cursor


def mask_values(labels, tokenizer, target, verified):
    active = (labels != -100).nonzero()
    if not len(active):
        raise ValueError("No completion tokens. Increase --max-length.")
    start = int(active[0].item())
    tokens = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    if labels[start : start + len(tokens.input_ids)].tolist() != tokens.input_ids:
        raise ValueError("Completion truncated or tokenization mismatch")
    spans = list(value_spans(target, verified))
    keep = [
        i
        for i, (left, right) in enumerate(tokens.offset_mapping)
        if any(left < end and right > begin for begin, end in spans)
    ]
    if not keep:
        raise ValueError("No verified tokens in the completion")
    positions = [start + i for i in keep]
    selected = labels[positions]
    labels.fill_(-100)
    labels[positions] = selected


class CompletionCollator:
    """Apply field masks after TRL has assembled and padded the entire batch."""

    def __init__(self, processor, max_length):
        from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

        self.tokenizer = processor.tokenizer
        self.collate = DataCollatorForVisionLanguageModeling(
            processor=processor, max_length=max_length, completion_only_loss=True
        )

    def __call__(self, examples):
        inputs = [
            {k: row[k] for k in ("images", "prompt", "completion", "chat_template_kwargs")}
            for row in examples
        ]
        batch = self.collate(inputs)
        for labels, row in zip(batch["labels"], examples, strict=True):
            if row["verified"] is not None:
                mask_values(labels, self.tokenizer, row["target"], json.loads(row["verified"]))
            elif not (labels != -100).any():
                raise ValueError("No completion tokens. Increase --max-length.")
        return batch


def trainer(args, processor, train, validation, config):
    from trl import SFTConfig, SFTTrainer

    model, adapter = args.model, None
    if args.init_adapter:
        model = load_adapter(args)
    else:
        adapter = lora_config(args)
    config = SFTConfig(
        **config,
        optim="adamw_torch",
        max_length=args.max_length,
        completion_only_loss=True,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="steps" if validation else "no",
        eval_steps=args.save_steps,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        dataloader_num_workers=args.workers,
        dataset_kwargs={"skip_prepare_dataset": True},
        model_init_kwargs=None
        if args.init_adapter
        else dict(dtype="bfloat16", attn_implementation="sdpa", device_map=None),
    )
    result = SFTTrainer(
        model=model,
        args=config,
        processing_class=processor,
        peft_config=adapter,
        train_dataset=training_dataset(train, args.max_pixels),
        eval_dataset=training_dataset(validation, args.max_pixels) if validation else None,
        data_collator=CompletionCollator(processor, args.max_length),
    )
    if args.qat_fp8:
        from .qat import enable

        if not enable(result.model, args.model):
            raise ValueError("QAT found no compatible LoRA layers")
    return result
