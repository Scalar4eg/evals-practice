.PHONY: build preflight unit eval-baseline eval-baseline-smoke eval-baseline-offline eval-baseline-all calibrate-judge pareto eval-v2 metamorphic eval-conseca replay-demo jupyter-up jupyter-down shell

RUN = docker compose run --rm workshop

build:
	docker compose build

preflight:
	$(RUN) python scripts/preflight.py

unit:
	$(RUN) pytest tests/test_unit.py -v

eval-baseline:
	$(RUN) python -m evals.runner --agent baseline --suite full --save runs/baseline.json

eval-baseline-smoke:
	$(RUN) python -m evals.runner --agent baseline --suite smoke --save runs/baseline_smoke.json

eval-baseline-offline:
	$(RUN) python -m evals.runner --from-trace runs/baseline.json --layers deterministic

eval-baseline-all:
	$(RUN) python -m evals.runner --from-trace runs/baseline.json --layers all

calibrate-judge:
	$(RUN) python -m evals.calibrate_judge

pareto:
	$(RUN) python -m evals.analyze_pareto --sla-latency-ms 2500

eval-v2:
	$(RUN) python -m evals.runner --agent v2 --save runs/v2.json --compare runs/baseline.json

eval-failures:
	$(RUN) python -m evals.runner --from-trace runs/baseline.json --inspect-failures

metamorphic:
	$(RUN) pytest tests/test_metamorphic.py -v

eval-conseca:
	$(RUN) python -m evals.runner --agent v2_conseca --save runs/v2_conseca.json --compare runs/baseline.json runs/v2.json

replay-demo:
	$(RUN) python -m evals.runner --agent v2_conseca --replay --layers all

jupyter-up:
	docker compose up -d jupyter
	@echo "JupyterLab report ready at: http://localhost:8888/lab/tree/reports/evals_before_after_report.ipynb"

jupyter-down:
	docker compose stop jupyter

shell:
	$(RUN) bash
