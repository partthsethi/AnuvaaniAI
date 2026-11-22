.PHONY: setup test train eval app clean

PYTHON ?= python

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest tests/ -v

train:
	$(PYTHON) scripts/train.py

eval:
	$(PYTHON) scripts/evaluate.py

app:
	$(PYTHON) app/app.py

clean:
	rm -rf runs/ .pytest_cache/ data/processed/*
