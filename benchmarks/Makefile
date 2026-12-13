REPS       ?= 500
THREADS    ?= 4
DGPS       := dgp1 dgp2 dgp3 dgp4 dgp5

export OMP_NUM_THREADS       := $(THREADS)
export OPENBLAS_NUM_THREADS  := $(THREADS)
export RAYON_NUM_THREADS     := $(THREADS)

.PHONY: quick opensource all data python r stata report clean

# Fast CI verification target (R = 50, Python + R only)
quick:
\t$(MAKE) REPS=50 opensource

# Full open-source paper benchmark (no Stata license required)
opensource: data python r report

# Complete tri-language journal replication suite
all: data-stata python r stata report

data:
\tpython3 src/01_generate_mc_panels.py --reps $(REPS) --dgps $(DGPS) --out data

data-stata:
\tpython3 src/01_generate_mc_panels.py --reps $(REPS) --dgps $(DGPS) --out data --with-dta

python:
\tpython3 src/02a_run_python.py --reps $(REPS) --threads $(THREADS)

r:
\tRscript -e 'source("src/02b_run_r.R"); for (d in c("dgp1","dgp2","dgp3","dgp4")) run_r_dgp(d, $(REPS))'

stata:
\tfor d in dgp1 dgp2 dgp3 dgp4; do stata-mp -b do src/02c_run_stata.do $$d $(REPS); done

report:
\tRscript src/04_aggregate_report.R
