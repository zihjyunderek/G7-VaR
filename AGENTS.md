# AGENTS.md — G7-VaR

Code and results of the master's thesis on one-day FX spot VaR from option-implied volatility (seven currency pairs, 13 models, 19 runs). Public.

## Project facts

| Item | Value |
| --- | --- |
| Run | `pip install -r requirements.txt` · `python scripts/01_forecasts.py` (all 19 runs; `--runs main_1W` for chapter 5) · `02_event_studies.py` · `03_tables.py` · `pytest tests/` |
| Python | 3.11 with the pinned `requirements.txt`: the versions of the run behind the thesis. This repo reproduces published results, so it is the one exception to uv and Python 3.14 |
| Licence | Code BSD 3-Clause (`LICENSE.txt`); the thesis in `thesis/` © 2026 Zih Jyun Huang; Bloomberg data not included |
| Data | Bloomberg workbooks (licensed) stay local; `results/runs/<run>/predictions/` is derived from them and stays local too |
| Entities / batch | the seven pairs and 19 runs in `config.yaml` |
| Read-only | `thesis/`; `results/` (the run behind the thesis, 2026-06-04); `config_2026-05-04.yaml` and `results/backtests_2026-05-04.csv` (Table 5-7) |

## Gotchas

- A run replaces only its own rows in `results/backtests.csv` and `results/qrim_coefficients.csv`.
- Table 5-7 needs the earlier specification: `G7VAR_CONFIG=config_2026-05-04.yaml python scripts/01_forecasts.py --runs main_1W`.
- `tests/test_thesis.py` checks every number printed in the thesis against `results/`; GARCH and QR-IM can move in the fourth decimal across machines, so compare through the test.

## House rules not visible from the code

1. Public repository: licensed material (Bloomberg data, derived predictions) stays out of git, on Derek's machine.
2. Core numeric code fails fast: a bad value raises a clear error, and every default or imputation is declared in config and logged; a wrong number is worse than a crash (skill 05 §5).
3. Derek approves each deletion of data, each force-push, and anything sent (skill 10 §3).
4. Agents commit locally and the owner pushes; an agent pushes, force-pushes or opens a pull request only when Derek asks in the session (skill 03 §5.1).

## Skills

Derek's skills are installed on the agent platform and trigger on demand; this file names skills and their text stays in the skills. Master repo: `D:\Github-2026\Derek-skills` (GitHub `zihjyunderek/Derek-skills`). If a needed skill is not installed in this environment, read it from the master repo when accessible; otherwise say so and ask Derek for the convention.

This file wins over Derek's skills inside this repo; the skills fill what it leaves open.

## Decisions & state

The thesis is final (`thesis/thesis.pdf`); the README records how each table is reproduced.
