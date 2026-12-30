import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.predict import generate
from evaluation.replies import parse_reply, to_annotation


class ReplyTest(unittest.TestCase):
    def test_card_and_list(self):
        row = dict(filename="a", images=["scan"])
        payload = '{"entities":[{"name":"Иван","rank":null}]}'
        reply = f"<think>draft</think>\n```json\n{payload}\n```"
        self.assertEqual(parse_reply(reply), {"name": "Иван", "rank": None})
        self.assertEqual(to_annotation(row, reply)["entities"], [{"name": "Иван"}])
        self.assertEqual(parse_reply('{"name":"Иван"}'), {"name": "Иван"})
        self.assertEqual(parse_reply('{"entities":[]}'), {})

    def test_malformed_replies_count_as_misses(self):
        for text in ('{"entities":[', 'Analysis\n{"name":"A"}', '{"entities":["A"]}', "[]", "null"):
            result = to_annotation(dict(filename="a", images=["scan"]), text)
            self.assertFalse(result["parsed"], text)
            self.assertEqual(result["entities"], [])

    @patch("evaluation.predict.size_image", side_effect=lambda image, limit: image)
    def test_offline_batches_keep_order_and_prompt(self, resize):
        rows = [dict(filename=str(i), images=[str(i)], prompt=f"read {i}") for i in range(3)]
        split = SimpleNamespace(rows=rows, prompt_of=lambda r: r["prompt"])
        llm, processor = Mock(), Mock()
        processor.apply_chat_template.side_effect = lambda chat, **kw: chat[0]["content"][1]["text"]
        output = SimpleNamespace(text='{"name":"Иван"}', finish_reason="stop")
        llm.generate.side_effect = lambda batch, params, **kw: (
            [SimpleNamespace(outputs=[output])] * len(batch)
        )
        answers = list(generate(split, processor, llm, None, 2, 1000000))
        self.assertEqual([a["filename"] for a in answers], ["0", "1", "2"])
        self.assertTrue(all(a["parsed"] and a["stop"] == "stop" for a in answers))
        self.assertEqual(resize.call_count, 3)
        self.assertEqual(llm.generate.call_count, 2)
        self.assertEqual(
            llm.generate.call_args.args[0], [dict(prompt="read 2", multi_modal_data={"image": "2"})]
        )
        self.assertFalse(processor.apply_chat_template.call_args.kwargs["enable_thinking"])
