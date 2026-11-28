PYTHON ?= python3.11
VENV := .venv/bin/python
ARGS ?=
.DEFAULT_GOAL := start
.PHONY: start setup build train evaluate test

start: setup
	./sim_env/scripts/build.sh --ensure
	$(VENV) -m learning.portal

setup: .venv/.installed

.venv/.installed: learning/requirements.txt
	$(PYTHON) -m venv .venv
	$(VENV) -m pip install -r learning/requirements.txt
	touch $@

build:
	./sim_env/scripts/build.sh

train: setup
	$(VENV) -m learning.train train $(ARGS)

evaluate: setup
	$(VENV) -m evaluation.evaluate $(ARGS)

test: setup
	$(VENV) -m unittest learning.test_racing
