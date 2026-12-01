.PHONY: dev-backend dev-frontend build-frontend test bench

dev-backend:
	uvicorn quantlab.main:app --reload --port 8003

dev-frontend:
	cd frontend && npm run dev

build-frontend:
	cd frontend && npm run build

test:
	pytest -v

bench:
	python benchmarks/run_benchmarks.py
