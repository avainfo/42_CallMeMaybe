all: init run clean

init:
	python3 -m venv .venv
	python3 -m pip install -r requirements.txt

run: init
	python3 main.py

debug:
	PYTHONPATH=src python3 -m pdb a_maze_ing.py config.txt

clean:
	rm -rf .venv
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache dist build *.egg-info

lint:
	flake8 .
	mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-def

lint-strict:
	flake8 .
	mypy . --strict
