import json
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor

from finetune.data import training_dataset, training_rows
from finetune.sft import CompletionCollator


class VerifiedSFTTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = os.environ.get("OBD_PROCESSOR", "Qwen/Qwen3.5-4B")
        cls.processor = AutoProcessor.from_pretrained(model, local_files_only=True)

    def test_only_reviewed_values_receive_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "page.png"
            Image.new("RGB", (128, 128)).save(image)
            path = Path(tmp) / "train.jsonl"
            record = {"a": None, "b": None, "c": "Иван", "d": "other"}
            rows = []
            for i, target in enumerate((record, {"entities": [record]})):
                fields = {"b": None, "c": "Иван"} if not i else {"d": "other"}
                metadata = dict(verified_json=json.dumps(fields)) if not i else dict(verified_fields=fields)
                rows.append(
                    dict(
                        filename=str(i),
                        images=[str(image)],
                        prompt="Иван null" * (i + 1),
                        target=json.dumps(target, separators=(",", ":")),
                        **metadata,
                    )
                )
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            ds = training_dataset(training_rows(path, verified_only=True), 1000000)
            batch = CompletionCollator(self.processor, 4096)([ds[0], ds[1]])
            texts = [
                self.processor.tokenizer.decode(row[row != -100]).strip(' ,"]}') for row in batch["labels"]
            ]
            self.assertEqual(texts, ['null "Иван', "other"])
            with self.assertRaisesRegex(ValueError, "completion|truncated"):
                CompletionCollator(self.processor, 2)([ds[0]])
