import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dataset.anchors import anchors_for, flat
from dataset.records import Split
from evaluation.score import scores


class PipelineTest(unittest.TestCase):
    def test_build_card_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(10):
                image = root / f"{i}.jpg"
                image.write_bytes(bytes([min(i, 8)]))
                rows.append(
                    dict(
                        filename=str(i),
                        image_path=str(image),
                        source=dict(doc_type="card"),
                        entities=[
                            {"rank": "лейтенант"},
                            {"rank": "лейтенант"},
                            {"birth_date": "__.__.1901" if i % 2 else "__.__.____"},
                            {"source_file": "42"},
                            {"last_name": "Иванов"},
                        ],
                    )
                )
            rows.extend([rows[0], dict(rows[1], filename="missing", image_path=None)])
            ref = root / "input.json"
            ref.write_text(json.dumps({"annotations": rows}))

            def build(output):
                return subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "dataset",
                        "cards",
                        "--refs",
                        ref,
                        "--output",
                        output,
                        "--test",
                        "2",
                        "--val",
                        "1",
                        "--cap-surname",
                        "4",
                        "--min-support",
                        "1",
                        "--extra-probability",
                        "1",
                    ],
                    capture_output=True,
                    check=True,
                )

            out = root / "dataset"
            build(out)
            train, val, test = [Split(out / f"{name}_askref.jsonl") for name in ("train", "val", "test")]
            self.assertEqual([len(s.rows) for s in (train, val, test)], [4, 1, 2])
            self.assertEqual(len({r["images"][0] for s in (train, val, test) for r in s.rows}), 7)
            self.assertEqual(set(train.keys), {"last_name", "rank", "birth_date"})
            for split in (val, test):
                self.assertEqual(split.keys, train.keys)
                for row in split.rows:
                    self.assertNotIn(None, json.loads(row["target"])["entities"][0].values())
            for row in train.rows:
                self.assertEqual(train.prompt_of(row), train.prompt)
                date = json.loads(row["target"])["entities"][0]["birth_date"]
                self.assertIn(date, (None, "__.__.1901"))
            with self.assertRaises(subprocess.CalledProcessError):
                build(out)
            other = root / "other"
            build(other)
            for path in out.iterdir():
                self.assertEqual(path.read_bytes(), (other / path.name).read_bytes())

    def test_ambiguous_names_need_a_second_field(self):
        row = {
            "first_name": "Ivan",
            "last_name": "Test",
            "unit": "1",
            "birth_date": "1900",
            "rank": "x",
            "birth_place": "A",
            "departure_reason": "z",
        }
        rows = [flat({"entities": [row, {"birth_date": year}]}) for year in ("1900", "1901")]
        full = anchors_for(rows, 0, full=True)
        self.assertNotIn("name", full)
        self.assertIn("year", full)
        partial = anchors_for(rows, 0, full=False)
        self.assertNotIn("year", partial)
        anchor, ask = partial["last_name+birth_year"]
        self.assertEqual(anchor, {"last_name": "Test", "birth_year": "1900"})
        self.assertNotIn("birth_date", ask)

    def test_scoring_normalizes_and_counts_unsupported_answers(self):
        row = {
            "filename": "a",
            "images": ["image"],
            "target": json.dumps({"entities": [{"birth_date": "__.__.1901"}]}),
        }
        pred = {
            "filename": "a",
            "image_paths": ["image"],
            "entities": [{"birth_date": "1901"}, {"rank": "x"}],
        }
        result, _ = scores(
            [row], [pred], ["birth_date", "rank"], set(), {"a": {"birth_date": True, "rank": False}}
        )
        self.assertEqual(result["point"]["f1"], 1)
        self.assertEqual((result["retained"], result["false_fills"]), (1, 1))
        with self.assertRaises(ValueError):
            scores([row], [dict(pred, filename="b")], ["birth_date"], set(), {})
        with self.assertRaises(ValueError):
            scores([row], [], ["birth_date"], set(), {})

    def test_main_test_averages_fields_with_at_least_30_references(self):
        rows, predictions = [], []
        for i in range(30):
            entities = [{"rank": "officer"}]
            if i < 29:
                entities.append({"unit": "12"})
            rows.append(
                {
                    "filename": str(i),
                    "images": [str(i)],
                    "target": json.dumps(
                        {"entities": [{k: v for item in entities for k, v in item.items()}]}
                    ),
                }
            )
            predictions.append(
                {"filename": str(i), "image_paths": [str(i)], "entities": [{"rank": "officer"}]}
            )
        result, _ = scores(rows, predictions, ["rank", "unit", "camp"], set(), {})
        self.assertEqual({k: v["f1"] for k, v in result["fields"].items()}, {"rank": 1, "unit": 0})
        self.assertEqual(result["point"]["cer_all"], 0.5)
        self.assertEqual(result["point"]["f1"], 0.5)
        self.assertEqual(result["frequent_types"], 1)
        self.assertEqual(result["frequent_macro_f1"], 1)

    def test_scans_are_excluded_and_resampled_together(self):
        rows = [
            dict(filename=i, images=["a" if i < 2 else "b"], target='{"name":"Иван"}') for i in range(3)
        ]
        preds = [
            dict(filename=r["filename"], image_paths=r["images"], entities=[{"name": "Ива"}]) for r in rows
        ]
        result, pages = scores(rows, preds, ["name"], {"b"}, {})
        self.assertEqual(result["records"], 2)
        self.assertEqual(result["point"], {"f1": 0, "cer_all": 0.25})
        self.assertEqual(pages, [[[0, 2, 2, 2, 8]]])
        with self.assertRaises(ValueError):
            scores(rows, preds, ["name"], {"a", "b"}, {})
        preds[0]["image_paths"] = ["b"]
        with self.assertRaises(ValueError):
            scores(rows, preds, ["name"], set(), {})
