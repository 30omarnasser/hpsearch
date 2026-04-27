# 🔬 HPSearch — Hyperparameter Search for LLM Fine-Tuning

A full-stack hyperparameter optimization system for LLM fine-tuning (LoRA/QLoRA + full fine-tuning), built on **Optuna** + **MLflow** + a custom **React dashboard**.

---

## 📁 Project Structure

```
hpsearch/
├── configs/
│   ├── base_config.yaml          # Shared base config
│   ├── lora_search_space.yaml    # LoRA/QLoRA search space
│   └── full_ft_search_space.yaml # Full fine-tuning search space
│
├── search/
│   ├── __init__.py
│   ├── sampler.py                # Optuna study + trial sampler
│   ├── pruner.py                 # Early stopping / pruning logic
│   └── space.py                  # Search space definitions
│
├── trainer/
│   ├── __init__.py
│   ├── base_trainer.py           # Abstract trainer interface
│   ├── lora_trainer.py           # LoRA / QLoRA trainer
│   ├── full_trainer.py           # Full fine-tuning trainer
│   └── utils.py                  # Data loading, tokenization helpers
│
├── tracker/
│   ├── __init__.py
│   └── mlflow_tracker.py         # MLflow experiment logging
│
├── scripts/
│   ├── run_search.py             # Main entrypoint
│   ├── export_results.py         # Export results to JSON for dashboard
│   └── best_trial.py             # Print best trial summary
│
├── dashboard/                    # React results dashboard
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── components/
│       │   ├── TrialTable.jsx
│       │   ├── ParallelCoords.jsx
│       │   ├── MetricChart.jsx
│       │   └── BestTrialCard.jsx
│       ├── hooks/
│       │   └── useResults.js
│       └── lib/
│           └── utils.js
│
├── results/                      # Auto-generated JSON results land here
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure your search

Edit `configs/base_config.yaml` to set:
- Your model name/path
- Dataset path
- Fine-tuning method (`lora` or `full`)
- Number of trials, GPU settings

Edit `configs/lora_search_space.yaml` or `configs/full_ft_search_space.yaml` to define hyperparameter ranges.

### 3. Run the search

```bash
# LoRA / QLoRA search
python scripts/run_search.py --method lora --trials 20

# Full fine-tuning search
python scripts/run_search.py --method full --trials 10

# With pruning enabled
python scripts/run_search.py --method lora --trials 20 --prune

# Resume a previous study
python scripts/run_search.py --method lora --trials 20 --study-name my_study --storage sqlite:///results/optuna.db
```

### 4. View results

```bash
# Print best trial to terminal
python scripts/best_trial.py --study-name my_study

# Export results to JSON for dashboard
python scripts/export_results.py --study-name my_study --out results/results.json

# Start MLflow UI
mlflow ui --port 5001
```

### 5. Launch the dashboard

```bash
cd dashboard
npm install
npm run dev
# Open http://localhost:5173
```

---

## ⚙️ Configuration Reference

### base_config.yaml

| Key | Description |
|-----|-------------|
| `model_name` | HuggingFace model ID or local path |
| `dataset_path` | Path to dataset (HF dataset name or local JSONL) |
| `method` | `lora` or `full` |
| `n_trials` | Number of Optuna trials |
| `metric` | Metric to optimize (`eval_loss`, `perplexity`, custom) |
| `direction` | `minimize` or `maximize` |
| `output_dir` | Where to save trial checkpoints |
| `mlflow_uri` | MLflow tracking URI |

### Search Space YAML format

```yaml
learning_rate:
  type: float
  low: 1e-5
  high: 1e-3
  log: true

batch_size:
  type: categorical
  choices: [4, 8, 16]

lora_r:
  type: int
  low: 4
  high: 64
```

---

## 🧪 Supported Search Space Types

- `float` — continuous float range (supports `log: true`)
- `int` — integer range
- `categorical` — discrete choices

---

## 📊 Dashboard Features

- **Trial table** — sortable, filterable table of all trials
- **Metric chart** — loss/metric over trials with best-trial highlight
- **Parallel coordinates** — visualize hyperparameter correlations
- **Best trial card** — prominent display of best configuration

---

## 🔧 Extending

To add a custom model or training loop, subclass `BaseTrainer` in `trainer/base_trainer.py` and register it in `scripts/run_search.py`.
