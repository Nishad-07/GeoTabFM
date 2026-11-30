PROFILE ?= smoke
BASIN ?= target
data:
	python scripts/build_data.py --basin all
	python scripts/eda.py
test:
	python -m pytest -q tests
run:
	python scripts/run_experiment.py --group baselines,tfm,curves,transfer,t3,adapt,interpret --basin $(BASIN) --profile $(PROFILE)
report:
	python scripts/make_report.py
