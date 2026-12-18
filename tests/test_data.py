import numpy as np
import pandas as pd

from dq4dt.data import (
    COLS,
    OP_COLS,
    SENSOR_COLS,
    apply_scalers,
    fit_op_bounds,
    fit_scalers,
    load_raw,
)


def test_load_raw_casts_model_features_to_float(tmp_path):
    rows = np.zeros((2, len(COLS)), dtype=np.int64)
    rows[:, 0] = [1, 1]
    rows[:, 1] = [1, 2]
    for kind in ("train", "test"):
        np.savetxt(tmp_path / f"{kind}_FD001.txt", rows, fmt="%d")
    np.savetxt(tmp_path / "RUL_FD001.txt", [0], fmt="%d")

    train, test, _ = load_raw("FD001", str(tmp_path))

    for frame in (train, test):
        assert all(
            pd.api.types.is_float_dtype(frame[col])
            for col in OP_COLS + SENSOR_COLS
        )


def test_apply_scalers_uses_training_operating_bounds():
    train = pd.DataFrame({
        **{col: np.array([0.0, 2.0]) for col in OP_COLS},
        **{col: np.array([0.0, 1.0]) for col in SENSOR_COLS},
    })
    test = train.iloc[[0]].copy()
    test.loc[:, OP_COLS] = [3.0, -1.0, 4.0]
    km, scalers = fit_scalers(train, multi_regime=False, n_regimes=1, seed=0)

    scaled = apply_scalers(test, km, scalers, fit_op_bounds(train))

    assert np.allclose(scaled[OP_COLS].iloc[0].to_numpy(), [1.5, -0.5, 2.0])
