.PHONY: install lint format test run worker up down finetune clean

install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"
	pre-commit install

lint:
	ruff check .
	ruff format --check .
	mypy

format:
	ruff check --fix .
	ruff format .

test:
	pytest --cov

run:
	uvicorn torchrag.api.main:create_app --factory --reload

worker:
	python -m torchrag.worker

up:
	docker compose up --build --scale worker=2

down:
	docker compose down

finetune:
	python -m torchrag.training.finetune --train data/sample/train_pairs.jsonl \
		--eval data/sample/eval_pairs.jsonl --output checkpoints/minilm-domain --batch-size 8

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build
