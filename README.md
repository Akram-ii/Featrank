# featrank 🏆

**Feature importance ranker for tabular datasets.**  
Loads a CSV, auto-trains a quick Random Forest ensemble, and ranks features by importance with a rich terminal table. Fast EDA before the real modeling begins.

---

## Installation

```bash
git clone https://github.com/Akram-ii/featrank.git
cd featrank
pip install -e .
```

---

## Quick start

```bash
# Rank features in titanic.csv, predicting 'survived'
featrank rank titanic.csv --target survived

# Force regressor mode, show only top 10
featrank rank housing.csv --target price --task reg --top 10

# Drop ID / leakage columns before training
featrank rank data.csv --target churn --drop id,customer_id,signup_date

# Explore column types before picking a target
featrank info mydata.csv

# Try without a CSV — built-in Titanic demo
featrank demo
```

---

## Commands

### `featrank rank`

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `CSV_PATH` | — | *required* | Path to input CSV |
| `--target` | `-t` | *required* | Target column name |
| `--task` | | auto | `clf` or `reg` |
| `--top` | `-n` | all | Show top-N features only |
| `--drop` | | — | Comma-separated columns to drop |
| `--estimators` | `-e` | 200 | Trees in the forest |
| `--cv` | | 5 | Cross-validation folds |
| `--perm-repeats` | | 10 | Permutation importance repeats |
| `--seed` | | 42 | Random seed |

### `featrank info`

Prints a quick column summary (dtype, unique values, null %, task hint). Great for choosing a target column.

### `featrank demo`

Runs a full pipeline on a synthetic Titanic-style dataset — no file needed.

---

## How importance is computed

| Score | What it measures |
|-------|-----------------|
| **MDI** (Mean Decrease in Impurity) | Average reduction in Gini (clf) or MSE (reg) across all trees when splitting on this feature. Fast, but can overestimate high-cardinality features. |
| **Permutation** | Drop in CV score when the feature is randomly shuffled. Slower but model-agnostic and robust to cardinality bias. |

Both scores are computed on the **full training data** after a 5-fold CV score is obtained. The final ranking is by MDI; permutation serves as a corroboration signal.

---

## Auto-detection logic

```
target dtype == object/bool  →  clf
target unique values ≤ 10    →  clf
otherwise                    →  reg
```

Override with `--task clf` or `--task reg`.

---

## Output example

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  featrank  ·  target: survived  ·  task: Classifier 🎯                      │
│  891 samples  ·  7 features                                                 │
└─────────────────────────────────────────────────────────────────────────────┘

 Rank  Feature      Bar                  MDI Score  Perm Score    ± Std Dev  Nulls
 #1    sex          ████████████░░░░░░   0.3124     0.2984        ±0.0118    —
 #2    fare         ██████████░░░░░░░░   0.2413     0.2291        ±0.0089    —
 #3    age          ████████░░░░░░░░░░   0.1987     0.1843        ±0.0153    19.8%
 #4    pclass       ██████░░░░░░░░░░░░   0.1501     0.1388        ±0.0072    —
 #5    sibsp        ████░░░░░░░░░░░░░░   0.0621     0.0512        ±0.0041    —
 #6    parch        ███░░░░░░░░░░░░░░░   0.0498     0.0401        ±0.0038    —
 #7    embarked     ██░░░░░░░░░░░░░░░░   0.0312     0.0287        ±0.0029    —

  CV ACCURACY: 0.8327  (5-fold cross-validation)

  ⚠  Notices
  ⚠  'age': 19.8% missing — imputed with median
```

---

## Programmatic use

```python
from featrank import run_rank
from featrank.display import render

result = run_rank("titanic.csv", target="survived")

print(result.cv_score)          # 0.8327
for f in result.features[:3]:
    print(f.rank, f.name, f.mdi_score)

render(result)                  # prints the rich table
```

---

## 📄 License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.