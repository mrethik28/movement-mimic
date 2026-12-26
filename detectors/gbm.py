from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def fit_predict(train_x: pd.DataFrame, train_y: np.ndarray, test_x: pd.DataFrame) -> np.ndarray:
    model = HistGradientBoostingClassifier(random_state=0, max_iter=200, early_stopping=False)
    model.fit(train_x, train_y)
    return model.predict_proba(test_x)[:, 1]
