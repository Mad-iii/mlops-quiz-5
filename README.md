# Weekly model comparison (Airflow)

An Astro project with one TaskFlow DAG, `weekly_model_comparison`, that runs weekly and compares
two models on the scikit-learn breast cancer dataset.

```
preprocess_data -> train_baseline  --\
                -> train_candidate ---> evaluate_models
```

| Task | What it does |
|---|---|
| `preprocess_data` | Stratified 75/25 split (426 train, 143 test rows, seed 42), saved to a temporary folder |
| `train_baseline` | Standard scaling and logistic regression |
| `train_candidate` | Random forest, 200 trees |
| `evaluate_models` | Scores both on the test rows and picks the better ROC AUC. Returns the scores and the winner, so they appear as the task's XCom in the Airflow UI as well as in the log |

## Latest result

143 test rows, seed 42:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Baseline, logistic regression | 0.986 | 0.989 | 0.989 | 0.989 | 0.998 |
| Candidate, random forest | 0.958 | 0.957 | 0.978 | 0.967 | 0.995 |

The baseline wins. With 143 rows the gap is a few patients, so treat it as "no evidence the random
forest is better", not proof that it is worse. The whole comparison runs in well under a second.

## Run

```bash
astro dev start          # UI at http://localhost:8080 (admin / admin)
```

Tests (no Airflow needed; the DAG-wiring test skips itself if Airflow is not installed):

```bash
pip install -r requirements.txt pytest
python -m pytest
```

DAG file: `dags/weekly_model_comparison.py`. Pipeline code: `include/ml_pipeline.py`.
