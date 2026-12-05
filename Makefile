.PHONY: install demo run api dashboard mlflow test docker clean

install:
	pip install -r requirements.txt

demo:            ## generate data, run detection, simulate analyst review, run again
	python -m licenseguard.cli demo

run:
	python -m licenseguard.cli run

api:
	uvicorn licenseguard.api.main:app --reload --port 8000

dashboard:
	streamlit run dashboard/app.py

mlflow:
	mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000

test:
	pytest -q

docker:
	cp -n .env.example .env || true
	docker compose up --build

clean:
	rm -rf data mlruns .pytest_cache
