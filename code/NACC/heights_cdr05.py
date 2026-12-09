"""
NACC slice heights: one run per height (seed 42), healthy vs dementia and the 4 stages (added 2026-11-29)
=========================================================================================================
The slice network (the project's ResNet-18, one slice per person) at the 7 heights z 59 to z 119, trained and tested on the
same people, split and recipe as code/NACC/headline_cdr05.py (combo_test.py's own code, imported unchanged; only its
question Q2 is redefined so that CDR 0.5 counts as dementia). Slices z 69 and z 99 of trial 1 were already run by
headline_cdr05.py and are skipped; the small batch adds the other 5 heights for trial 1 (seed 42), about 9 minutes each.
With --question Q4 the 4 stages are run at all 7 heights the same way (the newer recipe with validation people), into
SAMPLE/NACC/runs/heights_q4/; they replace the Nov 18 by-cut runs, which used the fixed 4-epoch recipe.
Calibration ("shift"): the cut-off on P(dementia) with the best balanced accuracy on the validation people, used on the test
people (the same rule as headline_cdr05.py).
Output: the per-person answers go next to headline_cdr05's, SAMPLE/NACC/runs/headline_cdr05/trial_<t>/Q2/2d_z<h>/;
log SAMPLE/NACC/runs/logs/heights_cdr05.log. Prints aggregates only, never a person row or ID.
USAGE: .venv/bin/python code/NACC/heights_cdr05.py [--question Q2|Q4] [--trials 1] [--smoke]   (finished runs are skipped)
"""
import argparse
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--trials", default="1", help="comma-separated trial numbers, e.g. 1 or 1,2,3")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--question", default="Q2", choices=["Q2", "Q4"])
ARGS = ap.parse_args()
sys.argv = [sys.argv[0]]                  # combo_test.py reads its own (empty) arguments when imported
import combo_test as C                    # noqa: E402
import nacc_paths as P                    # noqa: E402

C.ARGS.smoke = ARGS.smoke
if ARGS.smoke:
    C.MAX_EPOCHS = {"2d": 5, "3d": 5}
NAME = "headline_cdr05" if ARGS.question == "Q2" else "heights_q4"
OUT = os.path.join(P.SMOKE, "heights_" + ARGS.question) if ARGS.smoke else os.path.join(P.THREE_D_PRIVATE, NAME)
os.makedirs(OUT, exist_ok=True)
C.OUT = OUT
C.LOG = open(os.path.join(OUT if ARGS.smoke else P.LOGS, "heights_cdr05.log" if ARGS.question == "Q2" else "heights_q4.log"), "a")
C.T0 = time.time()
C.Q["Q2"].update(name="healthy vs dementia (CDR 0 vs CDR >= 0.5)", keep=lambda c: True)   # the only change

HEIGHTS = [59, 69, 79, 89, 99, 109, 119]
TRIALS = [int(t) for t in ARGS.trials.split(",")]


def main():
    import torch
    C.log(f"slice heights, {C.Q[ARGS.question]['name']}: trials {TRIALS}; CPU {torch.get_num_threads()} threads; output {OUT}")
    for t in TRIALS:
        for h in HEIGHTS:
            C.do(f"trial_{t}", ARGS.question, f"2d_z{h}")
            if ARGS.smoke:
                break
    C.log("Done")


if __name__ == "__main__":
    main()
