# Classificador de Categorias de Notícias (Case AeC)

MVP para classificar notícias (Folha/UOL) por categoria, com EDA, baseline e API de inferência.

## Estrutura
```text
case_aec/
├── app/            # API FastAPI (main.py)
├── src/            # train.py (reproduz o treino) e utilitários
├── models/         # baseline.joblib + metadata.json
├── notebooks/      # 01_eda.ipynb, 02_baseline.ipynb
├── reports/        # metrics.md (métricas reais)
├── tests/          # test_api.py
├── docs/           # enunciado do case
├── Dockerfile  docker-compose.yml  Makefile
├── requirements.deploy.txt
└── README.md
```

## Setup local
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.deploy.txt
# ou: make install
```

## Treino (reproduzível)
```bash
.venv/bin/python src/train.py
```
Gera `models/baseline.joblib`, `models/metadata.json` e `reports/metrics.md`.

- Entrada: `title + " " + text` (strip; nulos viram string vazia)
- Alvo: `category`
- Split: temporal (quantil 0.8 por `date`; corte 2017-01-09)
- Deduplicação por `title` antes do split
- Categorias com < 500 exemplos no treino agrupadas em `outros`
- Pipeline: `TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True, max_features=200000)` + `LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)`

## API

### Rodar local
```bash
make run
# ou: .venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Rodar com Docker
```bash
make docker-up
# ou: make docker-build && docker run --rm -p 8000:8000 news-classifier
```

### Endpoints

`GET /health`
```bash
curl http://localhost:8000/health
```

`POST /v1/classify` (principal)
```bash
curl -X POST http://localhost:8000/v1/classify \
  -H "Content-Type: application/json" \
  -d '{"title":"Flamengo vence clássico","text":"O time marcou dois gols no Maracanã e assumiu a liderança."}'
```

Resposta (exemplo, classificado):
```json
{
  "status": "classified",
  "category": "esporte",
  "confidence": 0.56,
  "top_k": [
    {"category": "esporte", "score": 0.56},
    {"category": "asmais", "score": 0.27},
    {"category": "tv", "score": 0.08}
  ],
  "model_version": "baseline-title-text-logreg-v1"
}
```

Quando a confiança fica abaixo do limiar (`0.45`), a API retorna `status: "uncertain"` e `category: null` (HTTP 200), mantendo `top_k`. Incerteza não é erro.

`GET /v1/model`: metadados do modelo (versão, classes, limiar, métricas).

### Contrato de entrada
- `title` (opcional, máx. 300 chars)
- `text` (opcional, máx. 20000 chars)
- Pelo menos um campo deve ser informado; entrada total mínima de 3 caracteres.
- Entrada inválida retorna `422`.

## Decisões
- **Split temporal (por que data?)**: o dado tem data e, em produção, o modelo classifica notícias futuras; split aleatório misturaria períodos e inflaria a métrica. Decisão: treino até o quantil 0.8 da data, teste depois (corte 2017-01-09). Não testado: janela deslizante/validação temporal múltipla.
- **Deduplicação por `title`**: títulos repetidos inflariam o resultado; remoção antes do split.
- **Sem `subcategory`**: alta taxa de nulos e não estaria disponível na API (train-serving skew/leakage).
- **Sem `link`/`date` como feature**: `link` contém a editoria no caminho (leakage); `date` não foi usada como sinal.
- **Categorias raras -> `outros`**: categorias com < 500 exemplos no treino foram agrupadas para reduzir cauda longa.
- **Métrica principal: F1 macro**; também reporto F1 weighted e acurácia (acurácia engana no desbalanceamento).
- **Modelo**: TF-IDF + Regressão Logística com `class_weight="balanced"` (simples, rápido, interpretável e fornece `predict_proba` para confiança/top-k/limiar).
- **Incerteza**: limiar `0.45` provisório (MVP), não calibrado; abaixo dele a API sinaliza `uncertain` com `category: null`.

## Resultados (teste temporal, 24 classes = 23 + `outros`)
Fonte: `reports/metrics.md` (gerado por `src/train.py`).

| Métrica | Valor |
|---|---:|
| Acurácia | 0.806 |
| F1 macro | 0.615 |
| F1 ponderado | 0.813 |

## Limitações
- Desbalanceamento e cauda longa; categorias muito raras viram `outros`.
  (Divisão de 80/20 do tempo)
- `colunas` se sobrepõe a temas de `poder`/`mercado`/`opiniao` (ambiguidade de editoria/rótulo).
- Títulos curtos/ambíguos e entradas fora do domínio podem gerar baixa confiança.
- Confiança não calibrada; limiar `0.45` provisório.
- Modelo linear simples; sem classificação em lote.

## Próximos passos
- Calibrar limiar de confiança com validação.
- Avaliar outros algoritmos (ex.: Random Forest / modelos lineares alternativos) e comparar com baseline.
- Lematização/normalização de texto e avaliação texto completo vs. só título.
- Revisão da categoria `colunas`/rótulos ambíguos.
- Endpoint de classificação em lote e CI.
- Stop words

## Makefile
- `make all` / `make docker-build` — build da imagem
- `make docker-up` / `make docker-down`
- `make run` — API local
- `make clean` / `make fclean` / `make re`

## Testando a API

Com a API no ar (`make run` ou `make docker-up`), abra a documentação interativa:
http://localhost:8000/docs

Em `POST /v1/classify`, clique em "Try it out", edite o JSON e em "Execute".
Para ver qual modelo está carregado, use `GET /v1/model`.
