IMAGE = news-classifier
PY = .venv/bin/python
PIP = .venv/bin/pip

.PHONY: all clean fclean re install run docker-build docker-up docker-down train test

all: docker-build ## buildar tudo

docker-build:
	docker build -t $(IMAGE) .

docker-up:
	docker compose up --build

docker-down:
	docker compose down --remove-orphans

install:
	$(PIP) install -r requirements.deploy.txt

install-dev:
	$(PIP) install -r requirements.txt

run:
	.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

train:
	$(PY) src/train.py

test:
	$(PY) -m pytest -q

clean: ## limpar objetos
	find . -type d -name "__pycache__" -not -path "./.venv/*" -prune -exec rm -rf {} +
	find . -type d -name ".ipynb_checkpoints" -not -path "./.venv/*" -prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -not -path "./.venv/*" -delete

fclean: clean ## limpar tudo de vez
	- docker compose down --rmi local --remove-orphans
	- docker image rm -f $(IMAGE)

re: fclean all ## refazer (fclean + all)
