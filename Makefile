# One-command reproduction. Install first:  pip install -e ".[notebook]"
PYTHON ?= python
# Changes 3 and 4 of the protocol report 10 seeds; SEEDS=5 gives a faster run with wider intervals.
SEEDS ?= 10

.PHONY: reproduce results figures notebook data check real

reproduce: check results figures notebook
	@echo "done: tasks/*/results.json, tasks/manipulation_cost/burn_results.json, figures/*.png, notebooks/01_explore.ipynb"

check:
	@$(PYTHON) -c "import rep_graphs, nbconvert, ipykernel" 2>/dev/null || { echo 'missing dependencies: run  pip install -e ".[notebook]"'; exit 1; }

results:
	$(PYTHON) tasks/manipulation_cost/baseline.py --seeds $(SEEDS)
	$(PYTHON) tasks/manipulation_cost/burn.py --seeds $(SEEDS)
	$(PYTHON) tasks/predictive_validity/baseline.py --seeds $(SEEDS)
	$(PYTHON) tasks/cold_start/baseline.py --seeds $(SEEDS)

figures:
	$(PYTHON) figures/make_hero.py
	$(PYTHON) figures/make_q3_newcomers.py
	$(PYTHON) figures/make_q1_collapse.py

notebook:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_explore.ipynb

# real-data task outside reproduce: ATT points to snapshot files, REP_WEB_DIR to the graph (default graphs/rep_web/)
real:
	@test -n "$(ATT)" || { echo 'set ATT=<directory with att_asof_<T>.parquet, shipped with the data copy>'; exit 1; }
	$(PYTHON) tasks/real_fanout/baseline.py --seeds $(SEEDS) --att $(ATT)
	$(PYTHON) tasks/real_fanout/effective_dimension.py

# rebuild graphs/synthetic/*.parquet from artifact/graph/graph_export.json (not part of reproduce)
data:
	$(PYTHON) graphs/synthetic/build_synthetic.py
