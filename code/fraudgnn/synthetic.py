"""Deterministic IEEE-CIS-shaped fixture with time ties, new categories and missing data."""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import COURSEWORK_RELATIONS, FILES


def generate(path, rows=300, seed=671, numeric_features=5):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    i = np.arange(rows)
    fraud = ((i % 13 == 0) | (i % 29 == 0)).astype(int)
    amount = rng.lognormal(3 + 0.6 * fraud, 0.7)
    amount[i % 31 == 0] = np.nan
    frame = pd.DataFrame({
        "TransactionID": 3_000_000 + i,
        "TransactionDT": 60 * (i // 2),
        "TransactionAmt": amount,
        "isFraud": fraud,
        "V1": rng.normal(size=rows),
        "V2": np.where(i % 11 == 0, np.nan, fraud + rng.normal(size=rows)),
    })
    for index, name in enumerate(COURSEWORK_RELATIONS):
        category = pd.Series(
            np.where(i > 0.65 * rows, i % (6+index) + 2, i % (6+index)).astype(str),
            dtype="string",
        )
        category[i % (7+index) == 0] = pd.NA
        frame[name] = category
    if numeric_features > 5:
        extra = rng.normal(size=(rows, numeric_features-5)).astype(np.float32)
        frame = pd.concat([frame, pd.DataFrame(extra, columns=[f"V{i+3}" for i in range(extra.shape[1])])], axis=1)
    identity_rows = i[i % 3 == 0]
    identity = pd.DataFrame({
        "TransactionID": 3_000_000 + identity_rows,
        "DeviceType": np.where(identity_rows % 4 == 0, "mobile", "desktop"),
        "DeviceInfo": np.where(identity_rows > rows * 0.8, "new-device", "device"),
        "id_01": rng.normal(size=len(identity_rows)),
    })
    frame.sample(frac=1, random_state=seed).to_csv(path / FILES[0], index=False)
    identity.to_csv(path / FILES[1], index=False)
