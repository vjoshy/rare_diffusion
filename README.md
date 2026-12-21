# Sampling rare events in diffusion models

STAT 940 final project. Axel Han, Vinay Joshy, William Kim, Levi Prost.

This folder contains the code, data and saved results behind our report.

## What the project asks

Diffusion models generate samples in many small steps. Taking fewer steps is faster, but does it make rare outcomes appear too often or too rarely?

We study this on two-dimensional mixtures of three Gaussians, where one component is rare. The exact score and the exact probability of the rare region are both known, so we can measure sampling error without a trained network getting in the way. We then repeat the comparison with trained networks.

What we found:

- **Euler produces too many rare outcomes.** It leaves the common components too wide, and they spill into the rare region.
- **DDIM and DPM-Solver++ make much smaller errors**, set mainly by their last step.
- **Our own step-placement rule helped slightly in development, but not reliably on held-out cases.** Where it did help, overall sample quality got worse.
- **Using a trained network instead of the exact score did not change these conclusions.**

## Setup

You need Python 3.11 or later. No GPU is required. Run every command from this folder.

```
python -m pip install -r requirements.txt
python -m src.check_data
python -m src.starter --quick
```

The last two commands take a few seconds and confirm that the data and installation work.

We used Python 3.13.15 with NumPy 2.5.4, SciPy 1.18.1, pandas 3.1.1, Matplotlib 3.11.2 and PyTorch 2.14.1.

## What the "e" numbers mean

We numbered our experiments E1 to E10 while working. The numbers appear in some file names, such as `e9_decompose.py`, and in the code comments. They are not used in the report.

| Number | Experiment | Script in `src/` |
|---|---|---|
| E1 | First look at how error changes with the number of steps | `sweep.py` |
| E2 | Check that an early reference solution was accurate enough | `anchor_verify.py` |
| E3 | What causes the error | `mechanism.py` |
| E4 | Comparing step schedules and choosing alpha | `prob_alloc_experiment.py`, `freeze_alpha.py` |
| E5 | Overall sample quality | `quality.py` |
| E6 | Predictions for the held-out cases | `e6_predictions.py` |
| E7 | Training the networks | `score_net.py` |
| E8 | Repeating the comparison with the trained networks | `e8_learned.py` |
| E9 | Separating sampling error from learning error | `e9_decompose.py` |
| E10 | Held-out evaluation | `e10_final.py` |

## Looking at the results without rerunning anything

All results are already saved in `results/`. This table shows where each figure and table in the report comes from.

| In the report | Saved in `results/` | Made by |
|---|---|---|
| Figure: error by sampler, mixture and number of steps | `prob_alloc_main.png` | `report_figures` |
| Figure: discretization error and learning error | `e9_decomposition.png` | `e9_decompose` |
| Figure: measured against predicted error | `mech_collapse_main.png` | `mechanism` |
| Figures: rarity, separation and step placement | `mech_rarity.png`, `mech_separation.png`, `mech_bands.png` | `mechanism` |
| Table: development results at equal cost | `prob_alloc_runs.csv`, `quality_runs.csv` | `prob_alloc_experiment`, `quality` |
| Table: choosing alpha | `frozen_settings.json` | `freeze_alpha` |
| Table: agreement between predicted and measured error | `mechanism_runs.csv` | `mechanism` |
| Table: held-out results | `final_runs.csv`, `final_summary.json`, `e6_predictions.csv` | `e10_final`, `e6_predictions` |
| Table: held-out checks | `final_predictions.csv` | `e10_final` |

## Rerunning the experiments

The full sequence takes about 50 minutes on a 10-core Apple M5 laptop. Run the steps in this order, because later steps read earlier output.

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python -m src.mechanism` | Tests what causes the error, by varying rarity, separation and step placement one at a time | 6 min |
| 2 | `python -m src.prob_alloc_experiment` | Compares step schedules at equal cost | 4 min |
| 3 | `python -m src.report_figures` | Draws the main comparison figure | 3 s |
| 4 | `python -m src.quality` | Measures overall sample quality | 15 min |
| 5 | `python -m src.e6_predictions` | Computes the predictions for the held-out cases | 8 s |
| 6 | `python -m src.score_net` | Trains one network for each development case | 7 min |
| 7 | `python -m src.e8_learned` | Repeats the comparison with the trained networks | 6 min |
| 8 | `python -m src.e9_decompose` | Separates sampling error from learning error | 10 s |
| 9 | `python -m src.e10_final` | Evaluates the held-out cases with the exact score | 3 min |
| 10 | `python -m src.score_net --final` | Trains one network for each held-out case | 4 min |
| 11 | `python -m src.e10_final --learned` | Evaluates the held-out cases with the trained networks | 4 min |

Steps 1, 4, 6, 7, 9, 10 and 11 run in parallel. Add `--workers 4`, for example, to use fewer processes. To skip training, leave out steps 6 and 10; the trained networks are in `results/score_nets/`.

Two things to know:

- **Choosing alpha is not in the list.** `python -m src.freeze_alpha` made that choice after step 2. It now stops with a message, because it will not overwrite the saved settings. This is intended.
- **Step 9 checks the frozen files first.** It stops if any of them has been edited, so please do not change them. Git must be installed, but this folder does not need to be a Git repository.

### Random seeds

Every random draw is seeded in the code. The supplied cases use seeds 940, 941 and 942, and each network is trained with the seed of its case.

## How the held-out cases were protected

The data has 12 development cases and 6 held-out cases. The held-out cases have rare weight 0.04 with separation 1.4, and rare weight 0.01 with separation 2.8.

We made every choice on the development cases and wrote down our expected outcomes before evaluating the held-out ones. The record is in `results/`:

- `frozen_settings.json`: the chosen settings, with fingerprints of the code
- `e6_preregistration.md`: the expected outcomes and pass/fail rules
- `final_access.json`: when the held-out evaluation was run
- `final_errata.md`: a bug found after the first evaluation

In the corrected evaluation, 21 of 26 checks passed.

## What is in the folder

| Path | Contents |
|---|---|
| `data/` | The 18 supplied mixtures |
| `results/` | Saved tables, figures, trained networks and the held-out record |
| `src/samplers.py` | Euler, DDIM, DPM-Solver++ and the high-accuracy reference solver |
| `src/prob_alloc.py` | Exact rare-region probability and our step-placement rule |
| `src/score_net.py` | The network and its training |
| `src/starter.py`, `src/check_data.py`, `src/generate_data.py` | Course starter code: exact score, data checks and data generation |
| `src/sweep.py`, `src/anchor_verify.py`, `src/fig_geometry.py` | Early checks and an illustration, not needed for the report |

The other scripts in `src/` are the steps listed above. Each one begins with a description of its method, settings and outputs.

## Credits

The data and starter code were provided by the course; see `LICENSE.txt`.

We used Claude Opus 5.5, an AI model made by Anthropic, to help write and structure the code and the experiments. The report gives the full disclosure of how we used AI tools.