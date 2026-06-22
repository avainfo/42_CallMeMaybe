from pathlib import Path


def check_file(path: str) -> bool:
    checker = Path(path)
    return checker.exists()


def create_file(path: str) -> None:
    maker = Path(path)
    maker.parent.mkdir(parents=True, exist_ok=True)
    maker.touch(exist_ok=True)
