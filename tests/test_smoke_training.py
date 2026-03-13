from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_loader import load_base_lers_only
from final_model import ModelConfig, WasteForecastModel
from scripts.generate_demo_data import generate_demo_dataset


def _prepare_demo_data(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_demo_dataset(months=24, seed=7)
        df.to_csv(path, index=False)
    return path


def test_training_and_prediction_smoke() -> None:
    demo_path = _prepare_demo_data(Path("data/demo_daily_metrics.csv"))
    df = load_base_lers_only(str(demo_path))
    df["total_kg"] = df["total_waste_collected"]
    df["month"] = pd.to_datetime(df["month"])

    config = ModelConfig(
        n_estimators=20,
        clf_n_estimators=12,
        max_depth=4,
        clf_max_depth=3,
        min_history_months=12,
        min_feature_months=4,
    )

    model = WasteForecastModel(horizons=[1, 2], config=config)
    model.fit(df)
    preds = model.predict(df)

    assert not preds.empty
    assert "pred_h1" in preds.columns
    assert "pred_h2" in preds.columns
    assert preds["ler_code"].nunique() >= 3
