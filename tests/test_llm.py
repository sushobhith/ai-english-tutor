import json
import os
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda, RunnableSequence
import analyse
import llm

RESULT = json.dumps({key: {"score": 8, "suggestion": "Use a full stop."}
                     for key in llm.CATEGORIES})


class AnalysisTests(unittest.TestCase):
    def test_chain(self):
        chain = llm.build_chain(RunnableLambda(lambda prompt: prompt.to_string()))
        self.assertIsInstance(chain, RunnableSequence)
        self.assertIn("literal {text}", chain.invoke({"text": "literal {text}"}))

    def test_default_and_unknown_provider(self):
        for env in ({}, {"LLM_PROVIDER": "langchain"}, {"LLM_PROVIDER": "other"}):
            with patch.dict(os.environ, env, clear=True), patch("llm.ChatOpenAI") as chat:
                chat.return_value = RunnableLambda(lambda _: RESULT)
                self.assertEqual(llm.get_completion("example"), RESULT)
                chat.assert_called_once()

    @patch.dict(os.environ, {"LLM_PROVIDER": "huggingface", "HUGGINGFACEHUB_API_TOKEN": "fake"})
    @patch("huggingface_hub.InferenceClient")
    def test_huggingface(self, client):
        reply = client.return_value.chat_completion.return_value
        reply.choices = [unittest.mock.Mock()]
        reply.choices[0].message.content = '```json\n' + RESULT + '\n```'
        self.assertEqual(json.loads(llm.get_completion("example")), json.loads(RESULT))
        client.return_value.chat_completion.assert_called_once()

    @patch("llm.build_chain")
    def test_bad_output(self, build):
        for raw in ("not json", "[]", "{}"):
            build.return_value.invoke.return_value = raw
            with self.assertRaises(ValueError):
                llm.get_completion("example")

    @patch("analyse.llm.get_completion", return_value=RESULT)
    def test_delegation(self, call):
        self.assertEqual(analyse.get_completion("hello"), RESULT)
        call.assert_called_once_with("hello")

    @patch.dict(os.environ, {"LLM_PROVIDER": "huggingface"}, clear=True)
    def test_missing_token(self):
        with self.assertRaisesRegex(ValueError, "HUGGINGFACEHUB_API_TOKEN"):
            llm.build_chain()
