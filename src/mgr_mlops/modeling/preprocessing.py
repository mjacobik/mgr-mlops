"""Feature encoding fitted on training data only (AGENTS.md §6.1)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FeatureEncoder:
    """Turns gold columns into a model matrix.

    Categorical levels are learned from the training frame only; levels first seen
    later become missing (NaN) instead of leaking future categories into the encoder.
    Numerical/boolean columns become ``float32`` with NaN for missing values.
    """

    categorical: list[str]
    numerical: list[str]
    categories: dict[str, list[str]] = field(default_factory=dict)

    @property
    def columns(self) -> list[str]:
        """Model input columns in a fixed order."""
        return [*self.categorical, *self.numerical]

    def fit(self, df: pd.DataFrame) -> FeatureEncoder:
        """Learn categorical levels from the training frame."""
        self.categories = {
            c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in self.categorical
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode a frame with the levels learned in :meth:`fit`."""
        if self.categorical and not self.categories:
            raise RuntimeError("FeatureEncoder.transform called before fit")
        out: dict[str, object] = {}
        for c in self.categorical:
            values = df[c].astype("string")
            known = values.where(values.isin(self.categories[c]))  # unseen level -> <NA>
            out[c] = pd.Categorical(known, categories=self.categories[c])
        for c in self.numerical:
            out[c] = df[c].astype("Float64").to_numpy(dtype="float32", na_value=np.nan)
        return pd.DataFrame(out, index=df.index)[self.columns]
