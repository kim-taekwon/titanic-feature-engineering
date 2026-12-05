"""Fold-safe feature construction for the Titanic assignment."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Create only row-local features; no statistics are fitted on the data."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        out = X.copy()
        if self.enabled:
            out['family_size'] = out['sibsp'] + out['parch'] + 1
            out['fare_per_person'] = out['fare'] / out['family_size']
            out['is_alone'] = (out['family_size'] == 1).astype(int)
            out['age_group'] = pd.cut(
                out['age'], bins=[-np.inf, 13, 18, 60, np.inf],
                labels=['child', 'teen', 'adult', 'senior'], right=False
            ).astype(object)
        return out

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_ if input_features is None else input_features)
        if self.enabled:
            names += ['family_size', 'fare_per_person', 'is_alone', 'age_group']
        return np.asarray(names, dtype=object)
