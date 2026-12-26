import json
import os
import shutil
import subprocess
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
import llm
import main
from tests.test_llm import RESULT


class Validation(unittest.TestCase):
    @patch("llm.build_chain")
    def test_invalid_scores_and_missing_feedback(self, build):
        for score, tip in [(True, "yes"), (-1, "x"), (11, "x"), (float("nan"), "x"), (5, " ")]:
            report = json.loads(RESULT)
            report[llm.CATEGORIES[0]] = {"score": score, "suggestion": tip}
            build.return_value.invoke.return_value = json.dumps(report)
            with self.assertRaises(ValueError):
                llm.get_completion("hello")

    @patch("llm.build_chain")
    def test_empty_transcript_never_billed(self, build):
        with self.assertRaises(ValueError):
            llm.get_completion("  ")
        build.assert_not_called()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}, clear=True)
    def test_real_langchain_with_intercepted_http(self):
        def send(client, request, **kwargs):
            body = json.loads(request.content)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertIn("My example", body["messages"][0]["content"])
            return httpx.Response(200, request=request, json={
                "id": "offline", "object": "chat.completion", "created": 1,
                "model": body["model"], "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": RESULT}}],
            })
        with patch.object(httpx.Client, "send", send):
            self.assertEqual(llm.get_completion("My example"), RESULT)

    def test_pdf_wraps_and_escapes(self):
        data = json.loads(RESULT)
        data[llm.CATEGORIES[0]]["suggestion"] = "Use <examples> & details. " * 250
        self.assertTrue(main.render_analysis(json.dumps(data)).startswith(b"%PDF"))


class VoiceFlow(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.update = Mock()
        self.message = self.update.message
        self.message.reply_document = AsyncMock()
        self.message.reply_text = AsyncMock()
        self.context = Mock()
        self.audio = AsyncMock()
        self.context.bot.get_file = AsyncMock(return_value=self.audio)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg needed for Ogg fixture")
    async def test_ogg_to_pdf(self):
        self.audio.download_as_bytearray.return_value = subprocess.check_output([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.2",
            "-c:a", "libopus", "-f", "ogg", "pipe:1"])
        with patch.object(main.sr.Recognizer, "recognize_google", return_value="I went home."), \
             patch("llm.build_chain") as build:
            build.return_value.invoke.return_value = RESULT
            await main.handle_audio_message(self.update, self.context)
        build.return_value.invoke.assert_called_once_with({"text": "I went home."})
        self.message.reply_document.assert_awaited_once()
        self.assertTrue(self.message.reply_document.await_args.kwargs["document"].startswith(b"%PDF"))

    async def test_provider_failure(self):
        with patch("main.transcribe", return_value="hello"), \
             patch("main.an.get_completion", side_effect=TimeoutError("private details")):
            await main.handle_audio_message(self.update, self.context)
        self.message.reply_document.assert_not_awaited()
        self.message.reply_text.assert_awaited_once()
        self.assertNotIn("private details", str(self.message.reply_text.await_args))
