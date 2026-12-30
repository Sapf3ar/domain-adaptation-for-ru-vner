"""Concatenate LoRA factors so the resulting delta is the weighted sum of both inputs."""

import json

from dataset.records import output_directory


def run(args):
    import torch
    from safetensors.torch import load_file, save_file

    weight = args.src_weight
    if not 0 <= weight <= 1 or args.out.exists():
        raise ValueError("expected a weight in [0, 1] and a new output directory")
    configs = []
    for directory in (args.src, args.merge):
        cfg = json.loads((directory / "adapter_config.json").read_text())
        if isinstance(cfg.get("target_modules"), list):
            cfg["target_modules"].sort()
        configs.append(cfg)
    unsupported = (
        "use_dora",
        "use_rslora",
        "rank_pattern",
        "alpha_pattern",
        "modules_to_save",
        "lora_bias",
        "alora_invocation_tokens",
        "use_qalora",
        "use_bdlora",
    )
    cfg = configs[0]
    if (
        cfg != configs[1]
        or cfg["peft_type"] != "LORA"
        or cfg["bias"] != "none"
        or any(cfg.get(key) for key in unsupported)
    ):
        raise ValueError("expected matching plain LoRA configurations")
    left = load_file(args.src / "adapter_model.safetensors")
    right = load_file(args.merge / "adapter_model.safetensors")
    if not left or left.keys() != right.keys():
        raise ValueError("expected matching LoRA weights")
    merged = {}
    for key, tensor in left.items():
        prefix, _, suffix = key.rpartition(".lora_")
        if suffix not in ("A.weight", "B.weight"):
            raise ValueError(f"unexpected tensor: {key}")
        axis = 0 if suffix == "A.weight" else 1
        other = right[key]
        pair = prefix + (".lora_B.weight" if axis == 0 else ".lora_A.weight")
        if (
            pair not in left
            or tensor.ndim != 2
            or tensor.shape[axis] != cfg["r"]
            or tensor.shape != other.shape
            or not tensor.is_floating_point()
            or tensor.dtype != other.dtype
        ):
            raise ValueError(f"incompatible LoRA tensors: {key}")
        if axis == 1:
            tensor, other = tensor * weight, other * (1 - weight)
        merged[key] = torch.cat((tensor, other), dim=axis)
    cfg["r"] *= 2
    cfg["lora_alpha"] *= 2
    with output_directory(args.out) as output:
        save_file(merged, output / "adapter_model.safetensors", metadata={"format": "pt"})
        (output / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
