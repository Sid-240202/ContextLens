import unittest

from RAG.eval import CompletionRecorder


class CompletionTests(unittest.TestCase):
    def test_stub_records_and_numbers_messages(self):
        client = CompletionRecorder()
        messages = [{"role": "user", "content": "hello"}]
        for i in (1, 2):
            result = client.chat.completions.create(model="test", messages=messages)
            self.assertEqual(result.choices[0].message.content, f"Local completion {i}")
        self.assertEqual(client.requests, [messages, messages])
        self.assertIsNone(client.close())

    def test_delegate_receives_request(self):
        target = CompletionRecorder()
        client = CompletionRecorder(target.chat.completions)
        request = dict(model="fixture", messages=[{"role": "user", "content": "hi"}], max_tokens=8)
        result = client.chat.completions.create(**request)
        self.assertEqual(result.model, "fixture")
        self.assertEqual(client.requests, target.requests)


class GeminiTests(unittest.TestCase):
    def test_key_names_and_destination(self):
        import os
        from unittest.mock import patch
        from RAG.completion import gemini_client

        for env, expected in [
            ({"GEMENI_API_KEY": "alternate"}, "alternate"),
            ({"GEMINI_API_KEY": "standard", "GEMENI_API_KEY": "alternate"}, "standard"),
        ]:
            with patch.dict(os.environ, env, clear=True), gemini_client() as client:
                self.assertEqual(client.api_key, expected)
                self.assertEqual(str(client.base_url), "https://generativelanguage.googleapis.com/v1beta/openai/")

    def test_missing_gemini_key_fails_locally(self):
        import os
        from unittest.mock import patch
        from RAG.completion import gemini_client

        with patch.dict(os.environ, {"OPENAI_API_KEY": "unrelated"}, clear=True):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                gemini_client()
