"""Where the NACC files live (since 2026-11-29).

SAMPLE/NACC holds the sample (scans, tables, pictures, processing files), the split and picture list the runs start from
(by_cut/) and the runs' raw answers (runs/); results/NACC holds only the workbooks. Everything under SAMPLE/NACC and the
NACC workbooks list single people: git-ignored and never shared (NACC data use agreement).
"""
import os

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMPLE = os.path.join(PROJECT, "SAMPLE", "NACC")
PICTURES_BY_STAGE = os.path.join(SAMPLE, "slices")                # z<height>/<stage>/<NACCID>.png, the pictures the runs use
RESULTS = os.path.join(PROJECT, "results", "NACC")                # the workbooks
RESULTS_BY_CUT = os.path.join(SAMPLE, "by_cut")                   # splits/ and dataset/ (the people and pictures every run uses)
RUNS = os.path.join(SAMPLE, "runs")                               # each run's raw answers, per person
SLICES = SLICES_PRIVATE = os.path.join(RUNS, "slices")
EXPERIMENTS = os.path.join(RUNS, "experiments")
THREE_D = os.path.join(RUNS, "aggregates")                        # numbers printed by --findings
THREE_D_PRIVATE = RUNS
TESTS = TESTS_PRIVATE = os.path.join(RUNS, "tests")
AUDITS = os.path.join(RUNS, "audits")
LOGS = os.path.join(RUNS, "logs")
os.makedirs(LOGS, exist_ok=True)
SMOKE = os.path.join(LOGS, "smoke")                               # throwaway output of the --smoke logic tests
