# Don't Skip a Beat: Choosing and Spreading Cardiologist Labels for Label-Efficient Arrhythmia Detection

STAT GU4243 (Fall 2026) final project — Abhishek Shanmuga Vengatasalam (as7750), Sneha Sivakumar (ss7557)

How few cardiologist labels does a heartbeat classifier need to work on patients it has never seen?
Milestone 2 split the question in two: which beats to label (active learning, Abhishek) and how to
learn from the beats nobody labels (graph-based semi-supervised learning, Sneha). Milestone 3 joins
them in one method, ALQ-G, chosen by patient-grouped cross-validation and tested on 22 unseen patients.

## Repository layout

```
src/ecg_data.py              read PhysioNet records, map labels to AAMI classes, cut beat windows
scripts/make_m1_figures.py   every number and figure in the Milestone 1 report
scripts/write_numbers_tex.py turns results/m1_stats.json into LaTeX macros for the paper
notebooks/01_explore_mitdb.ipynb  step-by-step walkthrough of the data, with saved outputs
scripts/build_notebook.py    rebuilds and reruns the notebook
figures/                     generated figures (PDF + PNG)
results/                     generated statistics (JSON, CSV)
paper/milestone1/            LaTeX source of the Milestone 1 report
paper/milestone2/            Milestone 2 report, Abhishek (Active Latent Querying)
paper/milestone2_sneha/      Milestone 2 report, Sneha (Two-Graph Label Spreading)
paper/milestone3/            Milestone 3 team report (ALQ-G, the joint method)
data/                        downloaded data (not committed)
```

## Reproduce Milestone 1

```bash
pip install -r requirements.txt

# Option A: let the script download MIT-BIH from PhysioNet (~100 MB; if it fails, use option B)
python scripts/make_m1_figures.py --download

# Option B: download the ZIP from https://physionet.org/content/mitdb/1.0.0/,
# unzip it into data/mitdb/, then
python scripts/make_m1_figures.py --data data/mitdb

python scripts/write_numbers_tex.py           # refresh the numbers used by the paper
cp figures/*.pdf paper/milestone1/figures/
cd paper/milestone1 && latexmk -pdf main.tex
```

The script checks every decoded record against the checksum in its header and against the beat
counts in the database documentation, and prints the result. Our DS1/DS2 class counts reproduce
those published by de Chazal et al. (2004) exactly.

## Milestone 2: Active Latent Querying prototype (Abhishek)

Pure numpy (no PyTorch needed). The VAE and the MC-dropout classifier have hand-written
backpropagation, checked against finite differences.

```
src/nn_numpy.py              VAE (optimal-sigma Gaussian decoder), MC-dropout MLP, Adam, BALD
src/features.py              patient-centred latent codes + RR features
src/active.py                active-learning loop; random, entropy, BALD, core-set, TypiClust, ALQ
tests/test_gradients.py      finite-difference check of every gradient
scripts/m2_prepare.py        beats, long windows, RR features -> data/m2_beats.npz
scripts/m2_train_vae.py      trains the VAE without labels, writes latent codes
scripts/m2_run.py            experiments (full supervision, large random budgets, active learning)
scripts/m2_analyze_repr.py   representation diagnostics
scripts/m2_per_patient.py    per-patient analysis of the final labelled sets
scripts/m2_aggregate.py      ALC, paired differences, confidence intervals -> results/m2/summary.json
scripts/make_m2_figures.py   figures/m2/
scripts/write_m2_numbers.py  numbers and tables for paper/milestone2/
```

```bash
python tests/test_gradients.py
python scripts/m2_prepare.py --data data/mitdb
python scripts/m2_train_vae.py --window short
python scripts/m2_train_vae.py --window long
python scripts/m2_run.py full
python scripts/m2_run.py large --seeds 0 1 2
python scripts/m2_run.py al --features vae_c                      # 6 strategies x 5 seeds
python scripts/m2_run.py al --features vae_c --strategies alq_nocap alq_lam05 alq_lam1 alq_lam0 alq_noclust
python scripts/m2_run.py al --features pca_c vae long_c vae_c_noRR --strategies random alq
python scripts/m2_analyze_repr.py && python scripts/m2_per_patient.py && python scripts/m2_aggregate.py
python scripts/make_m2_figures.py && python scripts/write_m2_numbers.py
cp figures/m2/*.pdf paper/milestone2/figures/ && cd paper/milestone2 && latexmk -pdf main.tex
```

One active-learning run takes 1--2 minutes on a laptop CPU; the whole grid about two hours.

## Milestone 2: Two-Graph Label Spreading prototype (Sneha)

Graph-based semi-supervised learning on the same features and the same labelled sets as the
active-learning runs above (run those first: the runner reads their saved query orders).

```
src/graph_ssl.py                k-NN graphs, class-balanced label spreading (conjugate gradients),
                                extension to new patients, within-patient spreading, harmonic comparator
tests/test_label_spreading.py   solver vs closed form, symmetry, no cross-patient leakage, clique formula
scripts/m2s_run.py              every learner on the saved labelled sets (main, ablate, full, preview, harmonic)
scripts/m2s_aggregate.py        ALC, paired intervals, label equivalence, ablations -> results/m2s/summary.json
scripts/m2s_analysis.py         graph homophily, isolated vs clustered errors, worked example
scripts/make_m2s_figures.py     figures/m2s/
scripts/write_m2s_numbers.py    numbers and tables for paper/milestone2_sneha/
```

```bash
python tests/test_label_spreading.py
python scripts/m2s_run.py main && python scripts/m2s_run.py ablate && python scripts/m2s_run.py full
python scripts/m2s_run.py preview && python scripts/m2s_run.py harmonic
python scripts/m2s_aggregate.py && python scripts/m2s_analysis.py
python scripts/make_m2s_figures.py && python scripts/write_m2s_numbers.py
cp figures/m2s/*.pdf paper/milestone2_sneha/figures/ && cd paper/milestone2_sneha && latexmk -pdf main.tex
```

The whole set takes about an hour on two CPU cores.

## Milestone 3: the joint method ALQ-G (team)

```
src/joint.py                 ALQ-G loop: MLP + graph learner retrained every round; six acquisition rules
                             (random, entropy, BALD+coverage, entropy+coverage, graph and hybrid entropy);
                             per-patient confusion matrices for every learner at every budget
scripts/m3_run.py            rr_cv (RR weight), cv (4 patient folds inside DS1), test (22 DS2 patients)
scripts/m3_noise.py          noise stress test: baseline wander, muscle artefact, electrode motion, 24-0 dB
scripts/m3_explain.py        explanation by example: the labelled beats behind each graph prediction
scripts/m3_aggregate.py      CV selection, test ALC, seed-paired and patient-bootstrap intervals
scripts/make_m3_figures.py   figures/m3/
scripts/write_m3_numbers.py  numbers and tables for paper/milestone3/
results/m3/protocol.txt      the evaluation protocol, written before the Milestone 3 results
```

Needs the Milestone 2 data and VAE (`data/m2_beats.npz`, `results/m2/latent_short.npz`,
`results/m2/vae_short.npz`, `results/m2/summary.json`); run the Milestone 2 commands above first.

```bash
python tests/test_label_spreading.py
python scripts/m3_run.py rr_cv --seeds 0 1 2              # RR weight of the graph metric (CV picks w = 1)
for a in hybrid graph entropy_cov alq_lam0 entropy random; do
  python scripts/m3_run.py test --acq $a --seeds 0 1 2 3 4    # 22 DS2 test patients
  python scripts/m3_run.py cv   --acq $a --seeds 0 1          # 4 patient folds inside DS1
done
python scripts/m3_noise.py build && python scripts/m3_noise.py eval
python scripts/m3_aggregate.py                              # prints the CV and test tables
python scripts/m3_explain.py --rule alq_lam0 --seed 0 --budget 200
python scripts/make_m3_figures.py && python scripts/write_m3_numbers.py
cp figures/m3/*.pdf paper/milestone3/figures/ && cd paper/milestone3 && latexmk -pdf main.tex
```

**Result.** Cross-validation inside DS1 picks BALD + coverage (Abhishek's acquisition) feeding TGLS (Sneha's
learner). On the 22 unseen DS2 patients it reaches test ALC 0.545 [0.532, 0.558] against 0.429 for random labels
with the MLP, beats each member's best Milestone 2 method with intervals excluding zero (over seeds and over
patients), and reaches 95% of fully supervised macro-F1 with 100 labels. Report: `paper/milestone3/main.pdf`.

One run takes 2-3 minutes on a laptop CPU; the whole Milestone 3 set takes about two hours on two cores
(run the `test` and `cv` loops in two terminals).

## Data

| Database | Use | Link |
|---|---|---|
| MIT-BIH Arrhythmia Database | training pool (DS1) and test (DS2) | https://physionet.org/content/mitdb/1.0.0/ |
| MIT-BIH Supraventricular Arrhythmia Database | external test | https://physionet.org/content/svdb/1.0.0/ |
| St Petersburg INCART 12-lead Arrhythmia Database | external test | https://physionet.org/content/incartdb/1.0.0/ |

All three are open-access (Open Data Commons Attribution License). Cite the database papers listed
in `paper/milestone1/refs.bib` when using them.

## Split

Inter-patient split of de Chazal et al. (2004); paced records 102, 104, 107 and 217 are excluded.

- DS1 (training pool): 101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230
- DS2 (test): 100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234
