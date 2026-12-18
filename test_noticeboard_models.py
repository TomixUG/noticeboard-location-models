"""Run with: uv run pytest  (downloads the models on first run)"""

import pytest

from noticeboard_models import LocationClassifier, LocationNer, analyze, context

TEXT = (
    "Městský úřad Most, odbor stavební, Radniční 1/2, 434 69 Most, oznamuje zahájení "
    "územního řízení o umístění stavby na pozemku parc. č. 4567/1 v k. ú. Most II."
)


@pytest.fixture(scope="module")
def ner():
    return LocationNer()


@pytest.fixture(scope="module")
def classifier():
    return LocationClassifier()


def test_context_does_not_cut_words():
    start = TEXT.index("Radniční")
    assert context(TEXT, start, start + 12, chars=3) == "stavební, Radniční 1/2, 434"


def test_long_text_uses_several_windows(ner):
    text = (TEXT + "\n") * 40  # far more than 512 tokens
    locations = ner(text)
    assert len(locations) >= 40
    for location in locations:
        assert text[location["start"] : location["end"]] == location["text"]


def test_analyze(ner, classifier):
    results = analyze(TEXT, ner, classifier)
    assert results[0]["text"] == "Radniční 1/2, 434 69 Most"
    assert results[0]["category"] == "PUBLIC_AUTHORITY"
