import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from dataset import cards, lists, mix, prepare
from dataset.records import Split, output_directory, write_split
from dataset.visibility.build import DATA


class PreparationTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("pyarrow"), "Snapshot preparation requires PyArrow")
    def test_snapshot_scans(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"original scan"
            row = dict(scan="1.jpg", image={"bytes": data}, sha256=hashlib.sha256(data).hexdigest())
            shard = root / "train.parquet"
            pq.write_table(pa.Table.from_pylist([row]), shard)
            prepare.extract_scans(root, root / "images")
            self.assertEqual((root / "images/1.jpg").read_bytes(), data)
            for bad in (dict(row, scan="../escape.jpg"), dict(row, sha256="wrong")):
                pq.write_table(pa.Table.from_pylist([bad]), shard)
                with self.assertRaises(ValueError), output_directory(root / "output") as stage:
                    prepare.extract_scans(root, stage / "images")
                self.assertFalse((root / "output").exists())

    def test_card_prompt_matches_published_schema(self):
        keys = json.loads((DATA / "fields.json").read_text())
        self.assertEqual(cards.build_prompt(keys), (DATA / "prompt.txt").read_text())

    def test_no_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data"
            with self.assertRaises(ValueError), output_directory(path) as stage:
                (stage / "file").touch()
                raise ValueError("Invalid input")
            self.assertFalse(path.exists())
            self.assertFalse(list(path.parent.iterdir()))

    def test_lists_hold_out_complete_pages_and_obey_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for name, count in (("train", 8), ("held", 3)):
                image = root / name
                image.touch()
                for i in range(3):
                    person = dict(
                        last_name=str(i),
                        first_name=str(i),
                        rank="x",
                        unit="y",
                        birth_place="z",
                        departure_reason="w",
                        patronymic="q",
                    )
                    rows.append(
                        dict(
                            filename=name + str(i),
                            image_path=str(image),
                            source=dict(page_record_count=count),
                            entities=[person],
                        )
                    )
            ref = root / "ref.json"
            ref.write_text(json.dumps(dict(annotations=rows)))
            out = root / "dataset"
            lists.prepare(ref, out, [], 1, 123, 456)
            train = Split(out / "train.jsonl")
            test = Split(out / "test.jsonl")
            self.assertEqual(len(train.rows), 1)
            self.assertEqual(len(test.rows), 3)
            for split, image in ((train, "train"), (test, "held")):
                for row in split.rows:
                    self.assertEqual(row["images"], [str(root / image)])
                    self.assertTrue(set(json.loads(row["target"])) < set(split.keys))
                    self.assertTrue(row["prompt"])

    def test_mix_keeps_prompts_and_rejects_reused_scans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a.jsonl", root / "b.jsonl"
            row = dict(filename="x", images=["scan.jpg"], target="x")
            write_split(a, [row], ["field"], "shared")
            write_split(b, [dict(row, prompt="local")], ["field"], "other")
            out = root / "mix"
            mix.prepare([(a, 0, 2)], out, 0)
            self.assertEqual([r["prompt"] for r in Split(out / "train.jsonl").rows], ["shared", "shared"])
            with self.assertRaisesRegex(ValueError, "Shared image"):
                mix.prepare([(a, 0, 1), (b, 0, 1)], root / "other", 0)
