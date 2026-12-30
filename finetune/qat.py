"""Simulate FP8 rounding of merged LoRA weights during the model-size comparison."""

import json
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

BLOCK = 128
FP8_MAX = 448.0


@torch.no_grad()
def _fake_quant(w: torch.Tensor) -> torch.Tensor:
    """Round each block to FP8 and restore the original dtype."""
    r, c = w.shape
    pr, pc = -r % BLOCK, -c % BLOCK
    p = F.pad(w.float(), (0, pc, 0, pr))
    b = p.view(p.shape[0] // BLOCK, BLOCK, p.shape[1] // BLOCK, BLOCK)
    scale = (b.abs().amax(dim=(1, 3)) / FP8_MAX).clamp(min=1e-12)[:, None, :, None]
    q = (b / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale
    return q.view(p.shape)[:r, :c].to(w.dtype)


fake_quant = torch.compile(_fake_quant)


def fp8_modules(base: str) -> set[str]:
    """Names of the modules whose weight is stored FP8 in the checkpoint (they carry a weight_scale_inv)."""
    folder = Path(base)
    if not folder.is_dir():
        folder = Path(snapshot_download(base, allow_patterns=["model.safetensors.index.json"]))
    idx_path = folder / "model.safetensors.index.json"
    if not idx_path.exists():
        return set()
    idx = json.loads(idx_path.read_text())
    return {
        k.removesuffix(".weight_scale_inv") for k in idx["weight_map"] if k.endswith(".weight_scale_inv")
    }


def qat_forward(self, x, *args, **kwargs):
    if self.disable_adapters or self.merged or len(self.active_adapters) != 1:
        return self._orig_forward(x, *args, **kwargs)
    name = self.active_adapters[0]
    A, B, s = self.lora_A[name].weight, self.lora_B[name].weight, self.scaling[name]
    base = self.get_base_layer()
    with torch.no_grad():
        wq = fake_quant(base.weight + s * (B @ A).to(base.weight.dtype))
    x = x.to(base.weight.dtype)
    lora = s * F.linear(F.linear(self.lora_dropout[name](x), A.to(x.dtype)), B.to(x.dtype))
    return F.linear(x, wq, base.bias) + (lora - lora.detach())


def enable(model, base: str) -> int:
    """Switch every LoRA layer over an FP8-stored weight to the QAT forward; returns how many."""
    from peft.tuners.lora.layer import Linear

    fp8 = fp8_modules(base)
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, Linear):
            key = name.removeprefix("base_model.model.")
            # A bf16 base (no FP8 checkpoint to read the layout from) is quantized wherever the
            # 27B checkpoint is: every linear but the small bf16 in_proj_a/b gates.
            if (
                key in fp8
                if fp8
                else ("language_model" in key and not key.endswith(("in_proj_a", "in_proj_b")))
            ):
                m._orig_forward = m.forward
                m.forward = MethodType(qat_forward, m)
                n += 1
    return n
