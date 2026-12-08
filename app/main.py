from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "baseline.joblib"

app = FastAPI(title="Classificador de Noticias", version="1.0.0")
model = None


class PredictRequest(BaseModel):
    title: str = Field(..., min_length=1, description="Titulo da noticia")


class PredictResponse(BaseModel):
    category: str


@app.on_event("startup")
def load_model() -> None:
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Modelo nao encontrado em {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo nao carregado")

    title = request.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Campo 'title' nao pode ser vazio")

    prediction = model.predict([title])[0]
    return PredictResponse(category=str(prediction))
