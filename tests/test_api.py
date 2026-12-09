from pathlib import Path

from fastapi.testclient import TestClient

from app.main import METADATA_PATH, app


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["model_version"]


def test_model_info():
    with TestClient(app) as client:
        r = client.get("/v1/model")
        assert r.status_code == 200
        body = r.json()
        assert body["version"]
        assert isinstance(body["classes"], list)
        assert len(body["classes"]) > 0
        assert "uncertainty_threshold" in body
        assert "metrics" in body
        assert "accuracy" in body["metrics"]


def test_classify_valid_schema():
    with TestClient(app) as client:
        r = client.post("/v1/classify", json={"title": "Flamengo vence clássico no Maracanã", "text": "O time marcou dois gols."})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] in {"classified", "uncertain"}
        assert "confidence" in body
        assert isinstance(body["top_k"], list)
        assert len(body["top_k"]) >= 1
        assert body["model_version"]
        if body["status"] == "classified":
            assert isinstance(body["category"], str)
        else:
            assert body["category"] is None


def test_classify_empty_or_short_returns_422():
    with TestClient(app) as client:
        for payload in [{"title": "", "text": ""}, {"title": "   ", "text": "   "}, {"title": "ab", "text": ""}]:
            r = client.post("/v1/classify", json=payload)
            assert r.status_code == 422, payload


def test_classify_too_long_returns_422():
    with TestClient(app) as client:
        r = client.post("/v1/classify", json={"title": "x" * 301, "text": "ok"})
        assert r.status_code == 422
        r = client.post("/v1/classify", json={"title": "ok", "text": "x" * 20001})
        assert r.status_code == 422


def test_uncertain_case_returns_null_category(monkeypatch):
    # força limiar alto para garantir uncertain sem depender do modelo
    import app.main as m

    with TestClient(app) as client:
        monkeypatch.setitem(m.metadata, "uncertainty_threshold", 0.9999)
        r = client.post("/v1/classify", json={"title": "Mercado financeiro", "text": "texto curto"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "uncertain"
        assert body["category"] is None


def test_metadata_file_exists():
    assert Path(METADATA_PATH).exists()
