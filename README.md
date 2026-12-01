# NeuralBandit with modern optimization

**COMSW4726 Deep Learning for Data Science · Final project · Track 2 (Modern Deep Learning Optimization)**
Nick Pan Zhao · Ruhan Xia

We reproduce *A Neural Networks Committee for the Contextual Bandit Problem* (Allesiardo, Féraud & Bouneffouf, ICONIP 2014) on Forest Cover Type, find why its neural methods underperform, and fix it by changing only the optimizer.

**Track 2 question: does modern optimization reduce regret or improve adaptation?** Yes, on both counts:

* **Diagnosis.** Non-greedy (exploration) rounds are 0.4% of rounds, but the importance-weighted update makes their gradients about 370× larger. Under plain SGD they account for 57% of all weight movement, and in the last 50k instrumented rounds about 67% of the played networks' gradients on greedy rounds are near zero (below 10⁻¹²), consistent with saturated sigmoids. With clipping or Adam that share is 0%.
* **Fix.** Three unrelated ways of removing these spikes reach the same level: SGD + gradient clipping 80.8%, Adam 78.8%, and, as a diagnostic, a greedy-only update that skips exploration rounds 80.7%, against 64.0% for the SGD baseline and the paper's 76%.
* **Adaptation.** Under label-rotation drift, clipped SGD achieved 74.6% final-window accuracy and Adam achieved 72.0%, compared with 57.4% for our SGD baseline. Both improved final-window accuracy and reduced the fixed-reference cumulative reward gap on all three seeds. Recovery-time results were more mixed and depended on the optimizer, restart schedule, and drift event.

## Repository layout

The folders follow the course's suggested architecture (only the parts this project uses), plus `optimization/` for our Track 2 contribution.

| Folder / file | What it contains |
|---|---|
| `data/covertype.py` | Loads Forest Cover Type and builds the paper's 94 binary features (5 equal-frequency bins per continuous column + 44 binary columns) |
| `nonstationary/environment.py` | The contextual-bandit environment: one row per round, reward 1 for the true class, optional class rotation every 500k rounds (concept drift) |
| `models/mlp_committee.py` | The committee of sigmoid MLPs (15 members × 7 actions) and the importance-weighted loss and gradient |
| `exploration/exp3.py` | EXP3 (Eqs. 2–3) for choosing committee members, and γ-greedy action probabilities |
| `algorithms/neuralbandit.py` | **Baseline:** NeuralBandit1, 2, 3 (Algorithms 1–3). `NeuralBandit2` takes an `optimizer` and `schedule` |
| `algorithms/baselines.py` | Banditron, LinUCB, Contextual Thompson Sampling (the paper's comparison methods) |
| `optimization/optimizers.py` | **Proposed method:** SGD (= the paper), SGD + gradient clipping, Adam / AdamW |
| `optimization/schedules.py` | **Proposed method:** constant, cosine warm restarts, drift-triggered restarts |
| `evaluation/runs.py` | The bandit loop; saving and loading runs |
| `evaluation/metrics.py` | Accuracy, regret, recovery time, paired comparison, LaTeX tables |
| `evaluation/plots.py` | All figures |
| `notebooks/` | The experiments, run in order (below) |
| `results/` | Final tables (CSV + LaTeX) and figures used in the paper |

The baseline and our method differ in one argument:

```python
NeuralBandit2(paper_committee())                                                  # the paper (plain SGD)
NeuralBandit2(paper_committee([1e-4, 1e-3, 1e-2]), optimizer=AdamW(weight_decay=0))  # our extension (Adam)
```

## How to run

Each notebook runs top to bottom and imports its code from the folders above. On Google Colab, the first cell downloads this repository and mounts Google Drive; every run is saved to `MyDrive/NeuralBandit_optimization_results/` and **loaded instead of re-run** if it already exists.

| Notebook | What it does | Runs | Colab time (from scratch) |
|---|---|---|---|
| `01_reproduction.ipynb` | NeuralBandit1/2/3, Banditron, LinUCB, CTS; stationary and drift; correctness checks | 36 × 2.5M rounds | ~13 h |
| `02_optimization.ipynb` | All optimizer and schedule variants of NeuralBandit2 | 45 runs | ~20 h |
| `03_mechanism.ipynb` | Greedy-only update runs; step-size and saturation measurements (Figure 4) | 6 runs + 3 short | ~1.5 h |
| `04_analysis.ipynb` | Every table and figure of the paper, exported to CSV / LaTeX / PNG | none (loads runs) | ~2 min |

Notebooks 01–03 are independent; 04 reads the runs they saved. Each has a `QUICK_TEST` switch for a short test run.

**Fast reproduction (recommended):** download `neuralbandit_runs.zip` from the [v1.0 release](https://github.com/xiaruh/NeuralBanditOptimization/releases/tag/v1.0). On Colab, unzip it into `MyDrive/`, which creates `MyDrive/NeuralBandit_optimization_results/`. Locally, unzip it and rename the folder to `results/runs/`. Then run `04_analysis.ipynb`; it regenerates every table and figure in about 2 minutes. Running 01–03 then loads everything instead of training.

**Locally:**
```bash
git clone https://github.com/xiaruh/NeuralBanditOptimization.git
cd NeuralBanditOptimization
pip install -r requirements.txt
cd notebooks
jupyter notebook          # run 01 → 02 → 03 → 04
```

**Colab:** open a notebook from GitHub (File → Open notebook → GitHub → `xiaruh/NeuralBanditOptimization`) and Run all; the first cell clones https://github.com/xiaruh/NeuralBanditOptimization. If the repository is private, upload its folder to `MyDrive/neuralbandit-optimization/` instead; the first cell uses it automatically.

## Experimental setup

* **Data:** Forest Cover Type (581,012 rows, 7 classes = 7 actions), shuffled per seed and played in a loop from a random start.
* **Settings:** stationary; and drift, where classes rotate 1→2, …, 7→1 every 500,000 rounds. Reproduction: 2.5M rounds in both settings (the paper's Figure 1). Optimization: 2.5M rounds stationary, 1.5M rounds drift (2 drifts).
* **Paper's hyperparameters:** γ = 0.005, EXP3 γ = 0.1, committee of hidden sizes {1, 5, 25, 50, 100} × learning rates {0.01, 0.1, 1}. Adam/AdamW use rates {1e-4, 1e-3, 1e-2}; AdamW weight decay 0.01; clipping norm 1; warm-restart period 100k.
* **Seeds:** 0, 1, 2 for every method (identical data streams, so differences are compared seed by seed). The paper averages 10 runs.
* **Metrics:** accuracy on the last 100k rounds (the paper's measure), cumulative regret against the paper's 93%-accurate offline model, rounds to reach 60% accuracy, recovery time after each drift.

## Interpretations of the paper

The paper leaves some details open; our choices (explained in `01_reproduction.ipynb`):

1. **Eq. (1)** prints the indicator on the greedy action; Theorem 1 needs the played action. We use the played action with importance weight 1/P (the version analysed in Theorem 1). The literal reading (a greedy-only update that skips exploration rounds) is run in `03_mechanism.ipynb` as a diagnostic.
2. **NeuralBandit3:** every EXP3 is updated with the observed reward ("update each EXP3 weight vector").
3. **NeuralBandit1:** not reported in the paper; we run all 15 committee configurations independently.
4. **Baselines:** LinUCB α = 0.5 and CTS v = 0.1, chosen by a short pilot on a separate seed.

## Note on the saved runs

The saved runs were produced with our earlier Colab notebooks, which contained the same code before it was moved into these folders. We checked that the code in this repository gives bit-for-bit identical rewards and weights for every method (data encoding, NeuralBandit1/2/3, all baselines, every optimizer and schedule, with and without drift). Training times in the results come from two machines (Colab CPU and a faster machine); `04_analysis.ipynb` only compares times measured on the same machine.

## Reference

R. Allesiardo, R. Féraud, D. Bouneffouf. *A Neural Networks Committee for the Contextual Bandit Problem.* ICONIP 2014. arXiv:1409.8191.
