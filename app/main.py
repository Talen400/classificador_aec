import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "baseline.joblib"
METADATA_PATH = Path(__file__).resolve().parent.parent / "models" / "metadata.json"

model: Any = None
metadata: dict[str, Any] = {}


def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        return {
            "version": "unknown",
            "uncertainty_threshold": 0.45,
            "metrics": {},
            "classes": [],
        }
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def get_classes() -> list[str]:
    classes = metadata.get("classes")
    if classes:
        return [str(c) for c in classes]
    clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
    return [str(c) for c in clf.classes_]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, metadata
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Modelo nao encontrado em {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    metadata = load_metadata()
    yield


app = FastAPI(
    title="Classificador de Noticias",
    version=load_metadata().get("version", "unknown"),
    lifespan=lifespan,
)


class ClassifyRequest(BaseModel):
    title: str = Field(default="", max_length=300, description="Titulo da noticia")
    text: str = Field(default="", max_length=20000, description="Texto completo da noticia")

    @model_validator(mode="after")
    def validate_input(self):
        self.title = self.title.strip()
        self.text = self.text.strip()
        payload = f"{self.title} {self.text}".strip()
        if not payload:
            raise ValueError("Informe ao menos 'title' ou 'text'")
        if len(payload) < 3:
            raise ValueError("Entrada muito curta (minimo 3 caracteres)")
        return self

    def payload(self) -> str:
        return f"{self.title} {self.text}".strip()


class TopKItem(BaseModel):
    category: str
    score: float


class ClassifyResponse(BaseModel):
    status: str
    category: str | None
    confidence: float
    top_k: list[TopKItem]
    model_version: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": metadata.get("version", "unknown"),
    }


@app.get("/v1/model")
def model_info():
    if model is None:
        return JSONResponse(status_code=503, content={"error": "model_unavailable"})
    return {
        "version": metadata.get("version", "unknown"),
        "classes": get_classes(),
        "uncertainty_threshold": metadata.get("uncertainty_threshold", 0.45),
        "input_contract": {
            "title": "optional",
            "text": "optional",
            "rule": "at least one, min 3 chars total; model trained on title+text (title-only performance not measured)",
        },
        "metrics": metadata.get("metrics", {}),
    }


def classify_payload(payload: str) -> ClassifyResponse:
    probs = model.predict_proba([payload])[0]
    classes = get_classes()
    ranked = sorted(zip(classes, probs), key=lambda x: -x[1])
    top_k = [TopKItem(category=c, score=round(float(s), 4)) for c, s in ranked[:3]]
    confidence = float(ranked[0][1])
    category = ranked[0][0]
    threshold = float(metadata.get("uncertainty_threshold", 0.45))
    status = "uncertain" if confidence < threshold else "classified"
    return ClassifyResponse(
        status=status,
        category=None if status == "uncertain" else category,
        confidence=round(confidence, 4),
        top_k=top_k,
        model_version=metadata.get("version", "unknown"),
    )


@app.post("/v1/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest):
    if model is None:
        return JSONResponse(status_code=503, content={"error": "model_unavailable"})
    return classify_payload(request.payload())
