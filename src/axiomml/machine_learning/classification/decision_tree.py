"""Educational CART-style Decision Tree Classifier for AxiomML.

Algorithm Overview
------------------
The tree recursively partitions the feature space using axis-aligned
threshold splits (``x[:, j] <= t``) that maximize impurity reduction:

    Gain(parent, left, right) = I(parent)
        - (n_left / n_parent) * I(left)
        - (n_right / n_parent) * I(right)

Supported Impurity Measures
---------------------------
- Gini impurity:
      Gini(y) = 1 - sum_k p_k^2
- Entropy (Shannon, base 2):
      H(y) = -sum_k p_k * log2(p_k)

Stopping Conditions
-------------------
A node becomes a leaf predicting its majority class when any of the following
holds:
1. All samples at the node belong to the same class (pure node).
2. The current depth reaches ``max_depth`` (if ``max_depth`` is not ``None``).
3. The number of samples is less than ``min_samples_split``.
4. No valid feature/threshold split yields a positive impurity gain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

Criterion = Literal["gini", "entropy"]


@dataclass
class _Node:
    """Internal binary tree node representing either a split or a leaf."""

    feature_index: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None
    value: Any = None

    @property
    def is_leaf(self) -> bool:
        return self.value is not None


class DecisionTreeClassifier:
    """Decision tree classifier supporting Gini impurity and entropy.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
        Impurity measure used to evaluate candidate splits.
    max_depth : int or None, default=None
        Maximum depth of the tree. ``None`` allows unlimited growth until
        other stopping conditions are met. ``0`` produces a single leaf
        predicting the majority class.
    min_samples_split : int, default=2
        Minimum number of samples required to attempt splitting a node.
    """

    def __init__(
        self,
        criterion: Criterion = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
    ) -> None:
        if criterion not in ("gini", "entropy"):
            raise ValueError(
                f"Unsupported criterion: {criterion!r}. Expected 'gini' or 'entropy'."
            )
        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth < 0
        ):
            raise ValueError("max_depth must be a non-negative integer or None.")
        if (
            isinstance(min_samples_split, bool)
            or not isinstance(min_samples_split, int)
            or min_samples_split < 2
        ):
            raise ValueError("min_samples_split must be an integer >= 2.")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

        self._root: _Node | None = None
        self.classes_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def _impurity(self, y: np.ndarray) -> float:
        """Compute node impurity using the configured criterion."""
        if y.size == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / y.size
        if self.criterion == "gini":
            return float(1.0 - np.sum(probs**2))
        nonzero = probs[probs > 0]
        return float(-np.sum(nonzero * np.log2(nonzero)))

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        """Find the feature and midpoint threshold maximizing impurity gain."""
        n_samples, n_features = X.shape
        parent_impurity = self._impurity(y)

        best_gain = 0.0
        best_feature: int | None = None
        best_threshold: float | None = None

        for feat_idx in range(n_features):
            col = X[:, feat_idx]
            order = np.argsort(col)
            col_sorted = col[order]
            y_sorted = y[order]

            for i in range(1, n_samples):
                if col_sorted[i] == col_sorted[i - 1]:
                    continue

                threshold = float((col_sorted[i - 1] + col_sorted[i]) / 2.0)
                left_y = y_sorted[:i]
                right_y = y_sorted[i:]

                weighted_child = (
                    left_y.size * self._impurity(left_y)
                    + right_y.size * self._impurity(right_y)
                ) / n_samples
                gain = parent_impurity - weighted_child

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feat_idx
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def _majority_class(self, y: np.ndarray) -> Any:
        """Return the most frequent class label in ``y``."""
        classes, counts = np.unique(y, return_counts=True)
        return classes[int(np.argmax(counts))]

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        """Recursively grow the tree from ``(X, y)`` starting at ``depth``."""
        classes = np.unique(y)
        reached_max_depth = self.max_depth is not None and depth >= self.max_depth

        if classes.size == 1 or y.size < self.min_samples_split or reached_max_depth:
            return _Node(value=self._majority_class(y))

        feat_idx, threshold, gain = self._best_split(X, y)
        if feat_idx is None or threshold is None or gain <= 0.0:
            return _Node(value=self._majority_class(y))

        left_mask = X[:, feat_idx] <= threshold
        right_mask = ~left_mask
        if not np.any(left_mask) or not np.any(right_mask):
            return _Node(value=self._majority_class(y))

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return _Node(
            feature_index=feat_idx,
            threshold=threshold,
            left=left_child,
            right=right_child,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifier:
        """Fit the decision tree classifier on numeric features ``X`` and labels ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Numeric training samples.
        y : array-like of shape (n_samples,)
            Target class labels.

        Returns
        -------
        self : DecisionTreeClassifier
            Fitted estimator.
        """
        try:
            X_arr = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must contain only numeric values.") from exc

        y_arr = np.asarray(y)

        if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X must be a non-empty 2D numeric array.")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("y must be a 1D array with the same length as X.")

        self.classes_ = np.unique(y_arr)
        self.n_features_in_ = X_arr.shape[1]
        self._root = self._build_tree(X_arr, y_arr, depth=0)
        return self

    def _predict_one(self, row: np.ndarray, node: _Node) -> Any:
        """Traverse the tree for a single sample."""
        while not node.is_leaf:
            if node.feature_index is None or node.threshold is None:
                raise RuntimeError("Corrupted tree node: missing split parameters.")
            if row[node.feature_index] <= node.threshold:
                if node.left is None:
                    raise RuntimeError("Corrupted tree node: missing left child.")
                node = node.left
            else:
                if node.right is None:
                    raise RuntimeError("Corrupted tree node: missing right child.")
                node = node.right
        return node.value

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Numeric input samples.

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Predicted class labels.
        """
        if self._root is None or self.n_features_in_ is None:
            raise RuntimeError(
                "This DecisionTreeClassifier instance is not fitted yet."
            )

        try:
            X_arr = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must contain only numeric values.") from exc

        if (
            X_arr.ndim != 1
            or X_arr.shape[0] == 0
            or X_arr.shape[1] != self.n_features_in_
        ):
            raise ValueError(
                f"Expected a non-empty 2D array with {self.n_features_in_} features."
            )

        return np.asarray([self._predict_one(row, self._root) for row in X_arr])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the mean classification accuracy on ``(X, y)``."""
        y_arr = np.asarray(y)
        preds = self.predict(X)
        if y_arr.ndim == 1 or y_arr.shape[0] != preds.shape[0]:
            raise ValueError("y must be a 1D array with the same length as X.")
        return float(np.mean(preds == y_arr))
