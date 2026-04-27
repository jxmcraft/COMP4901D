"""
Quick reference for building, testing, and deploying.

This Makefile is optional—all commands work from the CLI too.
But it's handy for common workflows.

Usage:
  make help           Show all targets
  make install        Install dependencies
  make test          Run pytest suite
  make lint          Check code style (black, flake8)
  make format        Auto-format with black
  make demo-mel      Run mel pipeline demo
  make demo-mfcc     Run MFCC pipeline demo
  make clean         Remove artifacts
"""

.PHONY: help install install-dev test lint format demo-mel demo-mfcc clean

help:
	@echo "COMP4901D Makefile — Common commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install           Install production dependencies"
	@echo "  make install-dev       Install dev dependencies (includes pytest, black)"
	@echo ""
	@echo "Development:"
	@echo "  make test              Run test suite"
	@echo "  make lint              Check code (black, flake8, mypy)"
	@echo "  make format            Auto-format code with black"
	@echo ""
	@echo "Demo & Run:"
	@echo "  make demo-mel          Quick mel pipeline test"
	@echo "  make demo-mfcc         Quick MFCC pipeline test"
	@echo "  make clean             Remove .pyc, __pycache__, .db files"
	@echo ""
	@echo "See docs/GETTING_STARTED.md for full workflow."

install:
	pip install -r requirements.txt
	pip install -r audio-anomaly-detection/requirements.txt

install-dev:
	pip install -e ".[dev]"

test:
	pytest -v

lint:
        black --check src/
        flake8 src/
        mypy src/

format:
        black src/
demo-mel:
        PYTHONPATH=src python src/mel_pipeline/replay_recording_realtime.py --input-folder audio/training_audio --duration 20 --no-realtime && \
        PYTHONPATH=src python src/mel_pipeline/metrics_report.py --db logs_replay.db

demo-mfcc:
	PYTHONPATH=src python scripts/run_sample.py

clean:
	find . -type d -name __pycache__ -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.db" -delete
	rm -rf htmlcov/ .pytest_cache/ .mypy_cache/ build/ dist/ *.egg-info/

