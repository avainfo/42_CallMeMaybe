all: init run clean

init:
	python3 -m venv .venv
	python3 -m pip install -r requirements.txt

run: init
	python3 main.py

clean:
	rm -rf .venv
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache dist build *.egg-info

lint:
	flake8 .
	mypy . --strict
