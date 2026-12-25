import numpy as np

from axiomml.machine_learning.classification.decision_tree import (
    DecisionTreeClassifier,
)


def main() -> None:
    X = np.array(
        [
            [1.0, 2.0],
            [1.5, 1.8],
            [5.0, 8.0],
            [6.0, 9.0],
            [1.2, 0.8],
            [8.0, 8.5],
        ]
    )
    y = np.array([0, 0, 1, 1, 0, 1])

    clf = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_split=2)
    clf.fit(X, y)

    X_test = np.array([[1.1, 1.5], [7.0, 8.2]])
    print("Predictions:", clf.predict(X_test))
    print("Training accuracy:", clf.score(X, y))


if __name__ == "__main__":
    main()
