.PHONY: pipeline test lint clean

pipeline:
	python -m src.pipeline

test:
	python -m unittest discover -s tests -v

lint:
	python -m compileall -q src tests

clean:
	python -c "from pathlib import Path; import shutil; p=Path('data/processed'); shutil.rmtree(p) if p.exists() else None"
