from functools import lru_cache
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from noticeboard_models import CLASSIFIER_MODEL, NER_MODEL, model_dir

app = FastAPI(title="Noticeboard location models API")
logger = logging.getLogger(__name__)


class Candidate(BaseModel):
    label: str
    text: str
    start: int
    end: int


class NERResponse(BaseModel):
    candidates: list[Candidate]


class NERRequest(BaseModel):
    text: str


@lru_cache(maxsize=1)
def get_location_ner():
    # Weights load on the first request: from models/robeczech-location-ner if
    # present, otherwise from the Hugging Face Hub.
    from ner.model import LocationNerModel

    return LocationNerModel(model_dir(NER_MODEL))


@app.post("/ner-locations", response_model=NERResponse)
def perform_location_ner(request: NERRequest):
    """Detect locations with UTF-16 offsets into the unchanged request text."""
    try:
        model = get_location_ner()
    except (OSError, ValueError):
        logger.exception("Could not load the trained location NER model")
        raise HTTPException(
            status_code=503,
            detail="Install a trained location model under models/robeczech-location-ner",
        ) from None
    return NERResponse(candidates=model.predict(request.text))


@lru_cache(maxsize=1)
def get_classifier():
    from scripts.classifier_predict import LocationClassifier

    return LocationClassifier(str(model_dir(CLASSIFIER_MODEL)))


class ClassifyRequest(BaseModel):
    candidate: str
    context: str
    notice_name: str | None = None


class ClassifyResponse(BaseModel):
    predicted_label: str
    confidence: float
    all_scores: dict[str, float]


@app.post("/classify", response_model=ClassifyResponse)
def classify_candidate(request: ClassifyRequest):
    try:
        classifier = get_classifier()
    except (OSError, ValueError):
        logger.exception("Could not load the location classifier")
        raise HTTPException(
            status_code=503,
            detail="Install a trained classifier under models/robeczech-location-classifier",
        ) from None
    return classifier.predict(
        candidate=request.candidate,
        context=request.context,
        notice_name=request.notice_name,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000)
