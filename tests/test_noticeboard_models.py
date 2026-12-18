"""Tests of the simple API. The model tests use the real weights (models/ or a
~1 GB Hugging Face download) and run only with REAL_MODELS=1."""

import os
import unittest

from noticeboard_models import LocationClassifier, LocationNer, analyze, context

TEXT = (
    "Městský úřad Most, odbor stavební, Radniční 1/2, 434 69 Most, oznamuje zahájení "
    "územního řízení o umístění stavby na pozemku parc. č. 4567/1 v k. ú. Most II."
)


class ContextTest(unittest.TestCase):
    def test_context_does_not_cut_words(self):
        start = TEXT.index("Radniční")
        self.assertEqual(
            context(TEXT, start, start + 12, chars=3), "stavební, Radniční 1/2, 434"
        )


@unittest.skipUnless(os.environ.get("REAL_MODELS"), "set REAL_MODELS=1")
class RealModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ner = LocationNer()
        cls.classifier = LocationClassifier()

    def test_offsets_index_python_string_after_emoji(self):
        text = "😀 " + TEXT
        for location in self.ner(text):
            self.assertEqual(text[location["start"] : location["end"]], location["text"])

    def test_long_text_uses_several_windows(self):
        text = (TEXT + "\n") * 40  # far more than 512 tokens
        self.assertGreaterEqual(len(self.ner(text)), 40)

    def test_analyze(self):
        results = analyze(TEXT, self.ner, self.classifier)
        self.assertEqual(results[0]["text"], "Radniční 1/2, 434 69 Most")
        self.assertEqual(results[0]["category"], "PUBLIC_AUTHORITY")
