import json

import numpy as np
import pytest

from include import ml_pipeline as ml


@pytest.fixture(scope="module")
def paths():
    data = ml.preprocess_data()
    return data, ml.train_baseline(data), ml.train_candidate(data)


def test_split_is_stratified_and_reproducible(paths):
    data = paths[0]
    X_train, X_test, y_train, y_test = ml._load_split(data)
    assert len(y_train) + len(y_test) == 569 and len(y_test) == 143
    assert abs(y_train.mean() - y_test.mean()) < 0.01          # class balance kept in both halves
    again = ml._load_split(ml.preprocess_data())
    assert np.array_equal(X_train, again[0]) and np.array_equal(y_test, again[3])


def test_models_are_saved_next_to_the_split(paths):
    data, baseline, candidate = paths
    assert baseline.endswith("baseline.joblib") and candidate.endswith("candidate.joblib")
    assert baseline.rsplit("/", 1)[0] == data.rsplit("/", 1)[0]


def test_evaluate_returns_scores_and_the_best_by_roc_auc(paths):
    _, baseline, candidate = paths
    result = ml.evaluate_models(baseline, candidate)
    scores = result["scores"]
    assert set(scores) == {"baseline", "candidate"} and result["test_rows"] == 143
    assert all(0 <= v <= 1 for m in scores.values() for v in m.values())
    assert result["best"] == max(scores, key=lambda n: scores[n]["roc_auc"])
    json.dumps(result)                                           # must be JSON-serialisable for XCom


def test_both_models_beat_a_trivial_classifier(paths):
    _, baseline, candidate = paths
    scores = ml.evaluate_models(baseline, candidate)["scores"]
    majority = 0.627                                             # share of the larger class
    assert all(m["accuracy"] > majority + 0.2 for m in scores.values())


def test_dag_is_wired_baseline_and_candidate_into_evaluate():
    pytest.importorskip("airflow")
    from airflow.models import DagBag
    dag = DagBag("dags", include_examples=False).get_dag("weekly_model_comparison")
    assert dag is not None
    evaluate = dag.get_task("evaluate_models")
    assert {t.task_id for t in evaluate.upstream_list} == {"train_baseline", "train_candidate"}
