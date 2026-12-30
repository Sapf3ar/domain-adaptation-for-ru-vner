import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


class MergeTest(unittest.TestCase):
    def test_merge_weights_effective_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dict(peft_type="LORA", r=1, lora_alpha=2, bias="none", target_modules=["q"])
            a, b = "q.lora_A.weight", "q.lora_B.weight"
            for i, name in enumerate(("left", "right")):
                src = root / name
                src.mkdir()
                (src / "adapter_config.json").write_text(json.dumps(config))
                row = torch.eye(2)[i : i + 1]
                save_file({a: row, b: row.T.clone()}, src / "adapter_model.safetensors")
            out = root / "merged"
            cmd = [
                sys.executable,
                "-m",
                "finetune",
                "merge",
                "--src",
                str(root / "left"),
                "--merge",
                str(root / "right"),
                "--src-weight",
                "0.75",
                "--out",
                str(out),
            ]
            subprocess.run(cmd, check=True)
            cfg = json.loads((out / "adapter_config.json").read_text())
            weights = load_file(out / "adapter_model.safetensors")
            delta = (cfg["lora_alpha"] / cfg["r"]) * (weights[b] @ weights[a])
            torch.testing.assert_close(delta, torch.diag(torch.tensor([1.5, 0.5])))
