import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Replace clinically impossible zero values with NaN without learning from data."""
    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns) if hasattr(X, 'columns') else None
        return self

    def transform(self, X):
        if hasattr(X, 'copy') and hasattr(X, 'columns'):
            X_out = X.copy()
            columns = self.columns or list(X_out.columns)
            for col in columns:
                if col in X_out.columns:
                    X_out[col] = X_out[col].replace(0, np.nan)
            return X_out
        X_out = np.asarray(X, dtype=float).copy()
        if self.feature_names_in_ is None:
            return X_out
        columns = self.columns or self.feature_names_in_
        for col in columns:
            if col in self.feature_names_in_:
                idx = self.feature_names_in_.index(col)
                X_out[:, idx] = np.where(X_out[:, idx] == 0, np.nan, X_out[:, idx])
        return X_out

class ToDataFrame(BaseEstimator, TransformerMixin):
    """Restore column names after sklearn transformers that return NumPy arrays."""
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return pd.DataFrame(X, columns=self.columns)

class IQRCapper(BaseEstimator, TransformerMixin):
    """Fit IQR bounds on training data only, then clip any later data using those bounds."""
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.columns_ = list(X_df.columns)
        q1 = X_df.quantile(0.25)
        q3 = X_df.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X, columns=self.columns_).copy()
        for col in self.columns_:
            X_df[col] = X_df[col].clip(self.lower_[col], self.upper_[col])
        return X_df
