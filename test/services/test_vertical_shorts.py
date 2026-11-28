import os
import tempfile
import unittest
from unittest import mock

from app.models.schema import VideoParams
from app.services import task as tm
from app.services import vertical_shorts as vs


class FallbackSplitTest(unittest.TestCase):
    def test_groups_paragraphs_into_requested_size(self):
        script = "\n".join("Sentence about the sea. " * 10 for _ in range(9))   # 9 párrafos de 40 palabras
        plans = vs._fallback_split(script, 3, 100)
        self.assertEqual(len(plans), 3)
        self.assertTrue(all(len(p.script.split()) >= 100 for p in plans))

    def test_llm_json_is_used_when_valid(self):
        reply = '[{"title": "Hook", "script": "' + "word " * 80 + '"}]'
        with mock.patch("app.services.llm._groq_key_configs", return_value=[]), \
                mock.patch("app.services.llm.generate_response_with_fallback", return_value=reply):
            plans = vs.split_script("long script " * 200, 2, 30, 59)
        self.assertEqual([p.title for p in plans], ["Hook"])

    def test_llm_failure_falls_back_to_split(self):
        with mock.patch("app.services.llm._groq_key_configs", return_value=[]), \
                mock.patch("app.services.llm.generate_response_with_fallback", return_value="Error: down"):
            plans = vs.split_script("\n".join(["one two three four five. " * 20] * 6), 3, 30, 59)
        self.assertEqual(len(plans), 3)


class CustomSubtitleTest(unittest.TestCase):
    def test_custom_srt_inside_task_dir_is_used(self):
        with tempfile.TemporaryDirectory() as root:
            srt = os.path.join(root, "short-subtitle.srt")
            with open(srt, "w", encoding="utf-8") as fh:
                fh.write("1\n00:00:00,000 --> 00:00:02,000\nHola\n")
            params = VideoParams(video_subject="x", custom_subtitle_file=srt)
            with mock.patch("app.utils.utils.task_dir", return_value=root):
                result = tm.generate_subtitle("t", params, "Hola", None, "audio.mp3")
            self.assertEqual(result, os.path.join(root, "subtitle.srt"))
            self.assertTrue(os.path.isfile(result))

    def test_custom_srt_outside_task_dir_is_ignored(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as other:
            srt = os.path.join(other, "evil.srt")
            with open(srt, "w", encoding="utf-8") as fh:
                fh.write("1\n00:00:00,000 --> 00:00:02,000\nHola\n")
            params = VideoParams(video_subject="x", custom_subtitle_file=srt)
            with mock.patch("app.utils.utils.task_dir", return_value=root), \
                    mock.patch.dict("app.config.config.app", {"subtitle_provider": "edge"}):
                result = tm.generate_subtitle("t", params, "Hola", None, "audio.mp3")
            self.assertEqual(result, "")


if __name__ == "__main__":
    unittest.main()
