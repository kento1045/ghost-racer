PYTHON ?= python3.11
VENV := .venv/bin/python
ARGS ?=
.DEFAULT_GOAL := start
.PHONY: start setup build train evaluate test sim

start: setup
	$(VENV) -m uvicorn web.app:app --host 127.0.0.1 --port 8766

setup: .venv/.installed

.venv/.installed: learning/requirements.txt web/requirements.txt
	$(PYTHON) -m venv .venv
	$(VENV) -m pip install -r learning/requirements.txt -r web/requirements.txt
	touch $@

build:
	./sim_env/scripts/build.sh

sim: setup
	sh sim_env/scripts/ensure-docker.sh
	./sim_env/scripts/build.sh --ensure
	$(VENV) -m ghost_racer.main sim $(ARGS)

train: setup
	$(VENV) -m learning train $(ARGS)

evaluate: setup
	$(VENV) -m learning evaluate $(ARGS)

.venv/.pytest-installed: .venv/.installed tests/requirements.txt
	$(VENV) -m pip install -r tests/requirements.txt
	touch $@

test: .venv/.pytest-installed
	$(VENV) -m pytest tests
