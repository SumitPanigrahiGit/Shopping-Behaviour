.PHONY: help install run test clean docker-build docker-run

help:
	@echo "Available commands:"
	@echo "  make install     - Install dependencies"
	@echo "  make run         - Run complete analysis"
	@echo "  make dashboard   - Launch Streamlit dashboard"
	@echo "  make test        - Run tests"
	@echo "  make clean       - Clean cache and temporary files"
	@echo "  make docker-build - Build Docker image"
	@echo "  make docker-run   - Run Docker container"

install:
	pip install -r requirements.txt

run:
	python run_analysis.py

dashboard:
	streamlit run app/dashboard.py

test:
	python tests/test_imports.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.pkl" -not -path "./models/*" -delete
	rm -rf .pytest_cache
	rm -rf .coverage

docker-build:
	docker build -t shopper-analysis .

docker-run:
	docker run -p 8501:8501 -v $(PWD)/data:/app/data -v $(PWD)/models:/app/models -v $(PWD)/outputs:/app/outputs shopper-analysis

init: install
	mkdir -p data/raw data/processed models outputs/reports outputs/visualizations
	@echo "✅ Project initialized successfully!"