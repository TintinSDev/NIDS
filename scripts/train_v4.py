import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.models.calibration import PlattCalibrator


DATA_DIR = Path("data/processed/v4")
ART_DIR = Path("artifacts/models/v4")
SCHEMA_PATH = Path("src/features/features_v1.json")

SEED = 42
TARGET_MAX_FPR = 0.01


def load_data(name, features):
    df = pd.read_parquet(DATA_DIR / f"{name}.parquet")
    required = features + [
        "is_malicious", "attack_family", "source_file", "source_row"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")

    X = df[features].astype(np.float32)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(f"{name}: non-finite feature values")

    return df, X, df["is_malicious"].astype(int)


def choose_threshold(y_true, probabilities):
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    valid = np.where(fpr <= TARGET_MAX_FPR)[0]

    if len(valid) == 0:
        return 1.0

    best = valid[np.argmax(tpr[valid])]
    return float(thresholds[best])


def main():
    ART_DIR.mkdir(parents=True, exist_ok=True)

    schema = json.loads(SCHEMA_PATH.read_text())
    features = schema["features"]

    train_df, X_train, y_train = load_data("train", features)
    cal_df, X_cal, y_cal = load_data("calibration", features)
    val_df, X_val, y_val = load_data("val", features)
    test_df, X_test, y_test = load_data("test", features)

    print("Training rows:", f"{len(X_train):,}")
    print("Feature count:", len(features))

    # 1. Random Forest binary detector
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    rf.fit(X_train, y_train)

    # 2. XGBoost binary detector + Platt calibration
    positives = int(y_train.sum())
    negatives = len(y_train) - positives

    xgb_binary = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negatives / max(positives, 1),
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=SEED,
    )
    xgb_binary.fit(X_train, y_train)

    calibrated_xgb = PlattCalibrator(xgb_binary)
    calibrated_xgb.fit(X_cal, y_cal)

    # 3. Isolation Forest, trained on benign traffic only
    benign = train_df["is_malicious"].astype(int).eq(0)
    isolation = IsolationForest(
        n_estimators=150,
        contamination=0.02,
        n_jobs=-1,
        random_state=SEED,
    )
    isolation.fit(X_train.loc[benign])

    # 4. Seven-class attack-family classifier
    encoder = LabelEncoder()
    y_train_mc = encoder.fit_transform(train_df["attack_family"])
    y_val_mc = encoder.transform(val_df["attack_family"])
    y_test_mc = encoder.transform(test_df["attack_family"])

    sample_weights = compute_sample_weight("balanced", y_train_mc)

    multiclass = XGBClassifier(
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=SEED,
    )
    multiclass.fit(
        X_train,
        y_train_mc,
        sample_weight=sample_weights,
    )

    # Select binary thresholds using validation only
    rf_val = rf.predict_proba(X_val)[:, 1]
    xgb_val = calibrated_xgb.predict_proba(X_val)[:, 1]

    thresholds = {
        "random_forest": choose_threshold(y_val, rf_val),
        "xgboost_calibrated": choose_threshold(y_val, xgb_val),
    }

    # Evaluate once on the held-out test partition
    rf_test = rf.predict_proba(X_test)[:, 1]
    xgb_test = calibrated_xgb.predict_proba(X_test)[:, 1]

    binary_metrics = {}
    for name, probabilities in {
        "random_forest": rf_test,
        "xgboost_calibrated": xgb_test,
    }.items():
        predictions = (probabilities >= thresholds[name]).astype(int)

        binary_metrics[name] = {
            "threshold": thresholds[name],
            "classification_report": classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                y_test, predictions
            ).tolist(),
        }

    mc_predictions = multiclass.predict(X_test)

    multiclass_metrics = {
        "classes": encoder.classes_.tolist(),
        "classification_report": classification_report(
            y_test_mc,
            mc_predictions,
            target_names=encoder.classes_,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_test_mc, mc_predictions
        ).tolist(),
    }

    # Save V4 artifacts separately from V3
    joblib.dump(rf, ART_DIR / "rf_calibrated.joblib")
    joblib.dump(calibrated_xgb, ART_DIR / "xgb_binary_calibrated.joblib")
    joblib.dump(isolation, ART_DIR / "isolation_forest.joblib")
    joblib.dump(multiclass, ART_DIR / "xgb_multiclass.joblib")
    joblib.dump(encoder, ART_DIR / "label_encoder.joblib")

    calibration = {
        "model_version": "v4",
        "target_max_fpr": TARGET_MAX_FPR,
        "thresholds": thresholds,
        "classes": encoder.classes_.tolist(),
    }
    (ART_DIR / "calibration_v4.json").write_text(
        json.dumps(calibration, indent=2)
    )

    metrics = {
        "model_version": "v4",
        "dataset_rows": {
            "train": len(train_df),
            "calibration": len(cal_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "class_counts": train_df["attack_family"].value_counts().to_dict(),
        "binary": binary_metrics,
        "multiclass": multiclass_metrics,
        "split_strategy": "stratified_row_level",
        "independent_capture_holdout": False,
        "limitations": [
            "Infiltration has very few retained samples.",
            "Rare attack-family test metrics are statistically unstable.",
            "Rows from the same capture files occur across partitions.",
        ],
    }

    (ART_DIR / "metrics_v4.json").write_text(
        json.dumps(metrics, indent=2)
    )

    print("\nV4 TRAINING COMPLETE")
    print("Classes:", ", ".join(encoder.classes_))
    print("Thresholds:", thresholds)
    print("Artifacts:", ART_DIR)


if __name__ == "__main__":
    main()
