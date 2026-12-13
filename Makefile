.PHONY: all test experiments report demo
all: test experiments report

test:
	python3 -m pytest -q

experiments:
	python3 scripts/run_experiments.py

report:
	python3 scripts/report.py

demo:
	python3 scripts/compile_demo.py --model resnet14
