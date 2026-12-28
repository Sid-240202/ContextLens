"""Check labels and the source passages independently of model rankings."""

import json
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import Mock

from RAG import eval as evaluation, prompts


class DatasetTests(unittest.TestCase):
    def test_quick_cases_match_saved_questions(self):
        self.assertEqual([c.question for c in evaluation.RETRIEVAL_CASES], [
            prompts.GOVERN_5_1_QUESTION, prompts.MEASURE_2_6_QUESTION,
            prompts.MANAGE_4_1_QUESTION, prompts.EXTERNAL_FEEDBACK_QUESTION,
            prompts.BUSINESS_CONTEXT_QUESTION, prompts.FRAMEWORK_FUNCTIONS_QUESTION,
        ])

    def test_distribution_and_labels(self):
        cases = evaluation.FULL_CASES
        self.assertEqual(len(cases), 150)
        self.assertEqual(Counter(c.group for c in cases), {"exact": 75, "paraphrase": 75})
        self.assertEqual(Counter(c.category for c in cases), {
            "Foundations": 15, "Risk assessment": 15, "AI actors": 10, "Trustworthiness": 20,
            "GOVERN": 20, "MAP": 20, "MEASURE": 20, "MANAGE": 15, "Profiles and appendices": 15,
        })
        labels = {"i", "ii"} | {str(i) for i in range(1, 44)}
        for case in cases:
            self.assertTrue(set(case.pages) <= labels, case.id)
        self.assertGreater(sum(len(c.pages) > 1 for c in cases), 5)

    def test_invalid_entries(self):
        rows = json.loads(Path(evaluation.__file__).with_name("evaluation_questions.json").read_text())
        for change in ({"question": rows[0]["question"].upper()}, {"reference": " "},
                       {"group": "unknown"}, {"pages": []}, {"evidence": [""]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                source = Mock()
                source.read_text.return_value = json.dumps([rows[0], dict(rows[1], **change)])
                evaluation.load_cases(source)
        source.read_text.return_value = "[]"
        with self.assertRaisesRegex(ValueError, "150"):
            evaluation.load_cases(source)

    def test_evidence_on_each_printed_page(self):
        pdf = Path(evaluation.__file__).resolve().parents[1] / evaluation.PDF
        if not pdf.is_file():
            self.skipTest("Download the NIST PDF for page-level evidence checks")
        from pypdf import PdfReader

        reader = PdfReader(pdf)
        pages = defaultdict(list)
        for label, page in zip(reader.page_labels, reader.pages, strict=True):
            text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", page.extract_text())
            pages[label].append(" ".join(text.lower().split()))
        for case in evaluation.FULL_CASES:
            for label, phrase in zip(case.pages, case.evidence, strict=True):
                with self.subTest(case=case.id, page=label):
                    self.assertTrue(any(phrase.lower() in text for text in pages[label]), phrase)
