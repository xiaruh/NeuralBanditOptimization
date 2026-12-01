# NeuralBandit with modern optimization

**COMSW4726 Deep Learning for Data Science · Final project · Track 2 (Modern Deep Learning Optimization)**
Nick Pan Zhao · Ruhan Xia

We reproduce *A Neural Networks Committee for the Contextual Bandit Problem* (Allesiardo, Féraud & Bouneffouf, ICONIP 2014) on Forest Cover Type, investigate why its neural methods underperform, and test whether changing the weight update closes the gap.

**Track 2 question: does modern optimization reduce regret or improve adaptation?** It reduces regret clearly; for adaptation, accuracy improves but recovery time is mixed:

* **Diagnosis.** Non-greedy (exploration) rounds are 0.4% of rounds, but the importance-weighted update makes their gradients about 370× larger. Under plain SGD they account for 57% of all weight movement, and in the last 50k instrumented rounds about 67% of the played networks' gradients on greedy rounds are near zero (below 10⁻¹²), consistent with saturated sigmoids. With clipping or Adam that share is 0%.
* **Fix.** Three unrelated ways of removing these spikes reach the same level: SGD + gradient clipping 80.8%, Adam 78.8%, and, as a diagnostic, a greedy-only update that skips exploration rounds 80.7%, against 64.0% for the SGD baseline and the paper's 76%.
* **Adaptation.** Under label-rotation drift, clipped SGD achieved 74.6% final-window accuracy and Adam achieved 72.0%, compared with 57.4% for our SGD baseline. Both improved final-window accuracy and reduced the fixed-reference cumulative reward gap on all three seeds. Recovery-time results were more mixed and depended on the optimizer, restart schedule, and drift event.

## Repository layout

The folders follow the structure suggested in the course, with `optimization/` added for our Track 2 extension.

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

**Quickest way to reproduce the results.** Download `neuralbandit_runs.zip` from the [v1.0 release](https://github.com/xiaruh/NeuralBanditOptimization/releases/tag/v1.0) and run `04_analysis.ipynb`.

* On Colab: unzip it into `MyDrive/`. This creates `MyDrive/NeuralBandit_optimization_results/`, which the notebooks use automatically.
* Locally: unzip it and rename the folder to `results/runs/`.

**On Colab:** open a notebook from GitHub (File → Open notebook → GitHub → `xiaruh/NeuralBanditOptimization`) and choose Run all. The first cell downloads the repository and mounts Google Drive, where runs are saved.

**Locally:**
```bash
git clone https://github.com/xiaruh/NeuralBanditOptimization.git
cd NeuralBanditOptimization
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Reference (original paper)
Elys Allesiardo, Raphaël Féraud, and Djallel Bouneffouf. 2014. A Neural Networks Committee for the Contextual Bandit Problem. In *Neural Information Processing (ICONIP 2014)*, LNCS 8834, Springer, 374–381. https://doi.org/10.1007/978-3-319-12637-1_47
