# Checks behind the choice of signal measures (made-up patients, no real data)

| File | What it does |
|---|---|
| `signal_measures_check.py` | makes the patients (`run`) and prints the table (`eval`) |
| `signal_measures_check_result.txt` | the table from 240 patients, 2026-12-24 |
| `signal_measures_control.py`, `signal_measures_control_result.txt` | is the planted wave shape detectable; what drives `data - surrogates` |
| `signal_vectors_check.py`, `signal_vectors_check_result.txt` | whole Betti curves, landscapes, persistence images and statistics in an SVM (500 patients, `run` 0 to 500, then `eval`) |
| `signal_electrodes_check.py`, `..._result.txt` | one electrode, groups or all 19, with and without delays |
| `ordinary_list_check.py`, `..._result.txt` | does a long list of ordinary measures shrink `unique` by itself |
| `surrogate_check.py`, `..._result.txt` | are the signal measures zero for linear signals, and what drives the rest |
| `svm_false_gain_result.txt` | how often the SVM comparison shows a gain when topology holds nothing new |
| `earlier/` | the scripts behind the settings table of 2026-12-24 (record only: they contain paths of the machine they ran on) |
| `../../docs/literature/` | the literature tables: what was read, how, and the DOIs |

Rerun (about 20 min with 4 cores; needs scipy, scikit-learn, ripser, joblib):

    python scripts/checks/signal_measures_check.py run scripts/checks/made_up_patients 0 240 4
    python scripts/checks/signal_measures_check.py eval scripts/checks/made_up_patients
    python scripts/checks/signal_measures_control.py scripts/checks/made_up_patients

**`minus surrogates` in `signal_measures_check`, `signal_measures_control`, `signal_vectors_check` and `signal_electrodes_check`
used the first kind of surrogates, which had a fault (see `surrogate_check.py`). Their raw values are not affected.**

The saved table used patients 0-159 and 240-319.
