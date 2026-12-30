import os
import unittest

import torch
from peft import get_peft_model
from transformers import AutoConfig, AutoModelForImageTextToText

from finetune.__main__ import parser
from finetune.training import lora_config


class AdapterTargetsTest(unittest.TestCase):
    def test_qwen35_targets_without_loading_weights(self):
        model = os.environ.get("OBD_PROCESSOR", "Qwen/Qwen3.5-4B")
        config = AutoConfig.from_pretrained(model, local_files_only=True)
        for target in ("text", "vision"):
            args = parser().parse_args(
                ["sft", "--train", "unused.jsonl", "--lora-target", target, "--check"]
            )
            with self.subTest(target=target), torch.device("meta"):
                base = AutoModelForImageTextToText.from_config(config)
                adapted = get_peft_model(base, lora_config(args))
                active = [name for name, param in adapted.named_parameters() if param.requires_grad]
                vision = [name for name in active if ".visual." in name]
                self.assertTrue(active)
                self.assertEqual(bool(vision), target != "text")
                self.assertEqual(len(vision) == len(active), target == "vision")
                if target == "vision":
                    blocks = {
                        int(name.split(".blocks.")[1].split(".")[0])
                        for name in vision
                        if ".blocks." in name
                    }
                    self.assertEqual(blocks, set(range(18, 24)))
                    self.assertTrue(any(".merger." in name for name in vision))

    def test_rounding_is_local_to_selected_layers_and_preserves_gradients(self):
        import tempfile
        from unittest.mock import patch

        from peft import LoraConfig

        from finetune import qat

        base = torch.nn.Module()
        base.language_model = torch.nn.Linear(8, 4)
        base.visual = torch.nn.Linear(8, 4)
        model = get_peft_model(base, LoraConfig(target_modules=["language_model", "visual"], r=2))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(qat.enable(model, tmp), 1)
        self.assertFalse(hasattr(base.visual, "_orig_forward"))
        layer = base.language_model
        x = torch.eye(8)
        with patch.object(qat, "fake_quant", qat._fake_quant):
            out = layer(x)
            out.sum().backward()
        expected = torch.nn.functional.linear(x, qat._fake_quant(layer.weight), layer.bias)
        torch.testing.assert_close(out, expected)
        self.assertGreater(layer.lora_B["default"].weight.grad.abs().sum().item(), 0)
        with model.disable_adapter():
            torch.testing.assert_close(layer(x), layer.get_base_layer()(x))
