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
