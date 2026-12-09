# NeuroScan AI

Code for comparing neural networks that classify structural brain MRI scans by Clinical Dementia Rating (CDR).

| Procedure | Scripts |
|---|---|
| Pilot study | [Kaggle scripts](code/KAGGLE/) — start with `step1_make_dataset.py` |
| OASIS-1 scans and experiments | [OASIS-1 scripts](code/OASIS-1/) |
| NACC preparation and experiments | [NACC scripts](code/NACC/) |
| Build the result workbooks | [make_workbooks.py](code/general/make_workbooks.py) |

To download the scripts together, select **Code → Download ZIP**. Keep the folders together and run commands from the extracted project root. Python dependencies are listed in `requirements.txt` and `code/NACC/requirements-nacc.txt`.

This repository contains code, not MRI scans, patient records, trained models, or result workbooks. Obtain data separately from the original providers and follow their access requirements. Some scripts expect earlier run outputs; downloading this repository alone does not reproduce every workbook.
