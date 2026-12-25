import numpy as np
import pytest

from axiomml.machine_learning.classification.decision_tree import (
    DecisionTreeClassifier,
)


def test_binary_classification_gini():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    y = np.array([0, 0, 0, 1, 1, 1])

    clf = DecisionTreeClassifier(criterion="gini", max_depth=3)
    clf.fit(X, y)

    preds = clf.predict(X)
    assert np.array_equal(preds, y)
    assert clf.score(X, y) == 1.0


def test_multiclass_classification_entropy():
    X = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.5],
            [5.0, 0.0],
            [5.5, 0.5],
            [10.0, 10.0],
            [10.5, 10.5],
        ]
    )
    y = np.array([0, 0, 1, 1, 2, 2])

    clf = DecisionTreeClassifier(criterion="entropy", max_depth=3)
    clf.fit(X, y)

    assert np.array_equal(clf.predict(X), y)
    assert clf.score(X, y) == 1.0


def test_impurity_values():
    clf_gini = DecisionTreeClassifier(criterion="gini")
    clf_entropy = DecisionTreeClassifier(criterion="entropy")

    y_balanced = np.array([0, 0, 1, 1])
    y_pure = np.array([1, 1, 1])

    assert clf_gini._impurity(y_balanced) == pytest.approx(0.5)
    assert clf_entropy._impurity(y_balanced) == pytest.approx(1.0)
    assert clf_gini._impurity(y_pure) == pytest.approx(0.0)
    assert clf_entropy._impurity(y_pure) == pytest.approx(0.0)


def test_max_depth_zero_predicts_majority_class():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([0, 1, 1, 1, 0])

    clf = DecisionTreeClassifier(max_depth=0)
    clf.fit(X, y)

    preds = clf.predict(X)
    assert np.all(preds == 1)
    assert clf.score(X, y) == pytest.approx(0.6)


def test_min_samples_split_stops_splitting():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
    y = np.array([0, 0, 0, 1, 1])

    clf = DecisionTreeClassifier(min_samples_split=10)
    clf.fit(X, y)

    preds = clf.predict(X)
    assert np.all(preds == 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"criterion": "invalid"},
        {"max_depth": -1},
        {"min_samples_split": 1},
    ],
)
def test_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        DecisionTreeClassifier(**kwargs)


def test_invalid_inputs_and_unfitted_predict():
    clf = DecisionTreeClassifier()

    with pytest.raises(RuntimeError):
        clf.predict(np.array([[1.0, 2.0]]))

    with pytest.raises(ValueError):
        clf.fit(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]))

    with pytest.raises(ValueError):
        clf.fit(np.empty((0, 2)), np.array([]))

    with pytest.raises(ValueError):
        clf.fit(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0]))

    clf.fit(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0, 1]))
    with pytest.raises(ValueError):
        clf.predict(np.array([[1.0]]))
