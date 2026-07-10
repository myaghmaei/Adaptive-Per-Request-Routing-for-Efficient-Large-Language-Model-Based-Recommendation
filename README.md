# Dynamic Per-Request Routing for Efficient LLM-Based Recommendation

This repository contains the code, trained models, and results for the paper
*"Adaptive Per-Request Routing for Efficient Large Language Model-Based
Recommendation: A Dynamic Hybrid Framework."*

The framework routes **each recommendation request** to either a fast traditional
recommender (**BPR-MF**) or a generative language-model recommender
(**OpenP5 / T5**), using a lightweight learned **router**. This repository contains
all three router architectures — the feature-engineered (**XGBoost**), sequential
(**BiLSTM**), and **Hybrid** (Wide & Deep) routers — together with the analysis that
compares them against the single-stage baselines and the static per-user rule of
Kaur & Shah (2024).

It is built on top of the **OpenP5** platform (Geng et al., 2022) — the original
OpenP5 documentation is preserved in [`misc/README_OpenP5.md`](misc/README_OpenP5.md).

---

## Repository layout

```
.
├── code/                     # runnable pipeline scripts (see "How to run")
│   ├── train_bpr.py          #   train the fast expert (BPR-MF)
│   ├── test_bpr.py
│   ├── build_router.py       #   build router training data + expert performance cache
│   ├── train_router.py       #   train the LSTM and XGBoost routers (CE & AS strategies)
│   ├── test_hybrid.py        #   evaluate the LSTM/XGBoost routing system
│   ├── pipeline.py           #   one-command wrapper for the LSTM/XGBoost pipeline
│   ├── build_router_data_hybrid.py  # build training data for the Hybrid router
│   ├── train_hybrid_router.py       # train the Hybrid (Wide & Deep) router
│   ├── test_hybrid_router.py         # evaluate the Hybrid routing system
│   └── analyze_dataset.py
│
├── analysis/                 # paper-analysis pipeline + per-request intermediate data
│   ├── dump_experts.py       #   per-request NDCG@10 of BOTH experts (BPR & T5)
│   ├── dump_routes.py        #   per-request routing decisions of each router
│   ├── dump_routes_kaurshah.py   #   the Kaur & Shah static per-user baseline
│   ├── run_step2_train.py    #   orchestrator: train routers over datasets x seeds
│   ├── run_step3_routes.py    #   orchestrator: dump routes over datasets x seeds
│   ├── significance_analysis.py  # bootstrap CIs + paired significance tests
│   ├── perrequest_experts_*.csv  # (intermediate) per-request expert scores
│   └── routes_*.csv              # (intermediate) per-request routing decisions
│
├── artifacts/                # everything the code produces / consumes
│   ├── bpr_models/           #   trained BPR-MF models (one folder per dataset)
│   ├── routers/              #   trained routers: router_model_* and router_vocab_*
│   └── router_data/          #   router_training_data_*, performance_cache_*, router_training_metrics.csv
│
├── results/                  # final analysis outputs a reviewer should look at
│   ├── significance_results.csv      # main results (all datasets x configs, 5 seeds)
│   ├── significance_results_NoSeeds.csv
│   └── significance_table.tex        # LaTeX version of the results
│
├── misc/                     # supporting files (OpenP5 README, notebook, prompt, etc.)
│
└── (OpenP5 base framework, unchanged):
    src/  model/  data/  raw_data/  command/  preprocessing/  log/  test_command/
```

**OpenP5 base framework** (`src/`, `model/`, `data/`, `raw_data/`, …) is the
upstream platform used to train and serve the T5 generative recommender. It is
left in place. In particular:
* `model/<Dataset>/*.pt` — the fine-tuned T5 checkpoints (one per dataset).
* `data/<Dataset>/` — the processed interaction sequences.
* `src/src_t5/` — the OpenP5 T5 model code.

---

## Datasets

Five public benchmarks (5-core filtered): **ML-1M**, and four Amazon Reviews
categories — **Digital Music**, **Luxury Beauty**, **Arts, Crafts & Sewing**, and
**Video Games**. Dataset folder names under `model/` and `data/` are
`ML1M`, `Digital_Music`, `Luxury_Beauty`, `Arts_Crafts_and_Sewing`, `Video_Games`.

---

## How to run

> **Run all commands from the project root** (this folder). The scripts resolve
> `src/`, `model/`, `data/`, and `artifacts/` relative to the project root.

Environment: see `src/src_t5/environment_t5.txt` (PyTorch, transformers, xgboost,
implicit, scikit-learn, scipy, pandas).

**1. Train the experts.**
The T5 generative expert is trained with the OpenP5 framework (see
`misc/README_OpenP5.md`); the checkpoints are already in `model/<Dataset>/`.
Train the fast expert:
```
python code/train_bpr.py --dataset ML1M
```

**2. Build router training data and train the routers.**
```
python code/build_router.py --dataset ML1M --t5_model_file <checkpoint_in_model/ML1M/>
python code/train_router.py  --dataset ML1M --router_type LSTM     --seed 1
python code/train_router.py  --dataset ML1M --router_type XGBoost  --seed 1
python code/test_hybrid.py   --dataset ML1M --t5_model_file <checkpoint> --config all
```
Or run the whole LSTM/XGBoost router pipeline for one dataset in a single command:
```
python code/pipeline.py --dataset ML1M --t5_model_file <checkpoint>
```

The **Hybrid (Wide & Deep) router** is trained and evaluated analogously:
```
python code/build_router_data_hybrid.py --dataset ML1M --t5_model_file <checkpoint>
python code/train_hybrid_router.py      --dataset ML1M --seed 1
python code/test_hybrid_router.py       --dataset ML1M --t5_model_file <checkpoint>
```

**3. Reproduce the paper analysis** (from `analysis/`):
```
cd analysis
python dump_experts.py          --dataset Video_Games --t5_model_file <checkpoint>   # once per dataset (uses T5)
python run_step2_train.py       --num_seeds 5                                        # trains LSTM/XGBoost routers x seeds
python run_step3_routes.py      --num_seeds 5                                        # dumps their routing decisions
python dump_routes_kaurshah.py                                                       # Kaur & Shah baseline
python significance_analysis.py                                                      # -> ../results/
```
`run_step2_train.py` / `run_step3_routes.py` default to the **LSTM/XGBoost** routers.
To train/dump the **Hybrid** router across seeds instead, add `--family hybrid`:
```
python run_step2_train.py --family hybrid --num_seeds 5
python run_step3_routes.py --family hybrid --num_seeds 5
```
The final tables are written to `results/significance_results.csv` and
`results/significance_table.tex`.

---

## Notes for reviewers

* The **main results** are in `results/significance_results.csv`: for every
  dataset and configuration it reports NDCG@10, HR@10, routing ratio, accuracy
  retained, efficiency score, 95% bootstrap confidence intervals, and paired
  Wilcoxon significance vs. both single-stage baselines, averaged over 5 seeds.
* `Static per-user` in the results is a **controlled reimplementation of the
  Kaur & Shah (2024) rule** (route a user to the LLM iff the fast expert serves
  them poorly *and* they are inactive), evaluated with the same experts,
  datasets, and metrics.
* The `analysis/*.csv` files are per-request intermediates; the trained models
  are under `artifacts/`.
