import json
import tempfile
import unittest
from pathlib import Path

from finetune.__main__ import parser
from finetune.data import training_rows, verified_fields
from finetune.rewards import extraction_reward, field_reward
from finetune.sft import value_spans
from finetune.training import validate


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.target = '{"entities":[{"name":"Иван","unknown":null,"office":null}]}'
        self.verified = {"name": "Иван", "office": None}

    def test_sft_and_grpo_share_supervision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scan.jpg").touch()
            row = dict(filename="card", images=["/prior/scan.jpg"], target=self.target, prompt="read")
            data = root / "train.jsonl"
            rows = [
                dict(row, verified_json=json.dumps(self.verified)),
                dict(row, verified_fields=self.verified),
            ]
            data.write_text("".join(json.dumps(r) + "\n" for r in rows))
            sft = training_rows(data, images=root, verified_only=True)
            self.assertEqual(sft, training_rows(data, images=root, verified_only=True, grpo=True))
            self.assertEqual(sft[0], sft[1])
            target = sft[0]["target"]
            self.assertEqual(
                [target[i:j] for i, j in value_spans(target, self.verified)], ['"Иван"', "null"]
            )
            self.assertEqual(sft[0]["image_paths"], [str(root / "scan.jpg")])
            data.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Missing verified fields"):
                training_rows(data, images=root, verified_only=True)

    def test_reject_inconsistent_labels(self):
        for fields in ({"unrequested": None}, {"name": "Петр"}, {}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                verified_fields(dict(target=self.target, verified_fields=fields))

    def test_exact_blank_and_unchecked_groups(self):
        for reply, score in (
            ('{"entities":[{"name":"Иван","unknown":"x"}]}', 1),
            ('{"entities":[{"name":"Иван","office":"x"}]}', 0),
            ('{"entities":[{}]}', 0.5),
            ('{"entities":[{"office":"x"}]}', -0.5),
            ('{"name":"Иван"}', 0),
            ('{"entities":[{"name":"Иван","name":"Иван"}]}', 0),
            ('{"entities":[{"new":null}]}', 0),
            ('{"entities":[{"office":false}]}', 0),
            ('{"entities":[[]]}', 0),
            ("broken", 0),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(field_reward(reply, self.target, self.verified), score)
        self.assertEqual(
            extraction_reward(
                [[{"content": self.target}], "broken"],
                [self.target] * 2,
                [json.dumps(self.verified)] * 2,
                ["{}"] * 2,
            ),
            [1, 0],
        )

    def test_unverified_nulls_do_not_earn_rewards(self):
        target = '{"rank":"officer","unit":null}'
        self.assertEqual(field_reward("{}", target), 0)
        self.assertEqual(field_reward("{}", target, supervise_blanks=True), 0.5)
        self.assertEqual(field_reward('{"rank":"pilot"}', target, neighbors={"rank": ["pilot"]}), -1)
        self.assertEqual(field_reward('{"rank":"OFFICER"}', target), 1)

    def test_argument_validation(self):
        common = ["--train", "rows.jsonl", "--check"]
        for command in (
            ["grpo", "--fresh-lora", "--num-generations", "3"],
            ["sft", "--init-adapter", "adapter", "--qat-fp8"],
            ["sft", "--batch-size", "0"],
            ["sft", "--train-limit", "-1"],
        ):
            with self.subTest(command=command), self.assertRaises(ValueError):
                validate(parser().parse_args(command + common))

    def test_similarity_threshold_and_group_weights(self):
        target = '{"entities":[{"name":"Anna","rank":"pilot","unit":null}]}'
        for value, expected in (("Anna", 1.0), ("Anne", 0.9375), ("Andy", 0.75)):
            reply = target.replace("Anna", value)
            self.assertEqual(field_reward(reply, target, supervise_blanks=True), expected)
