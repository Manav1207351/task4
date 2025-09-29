#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Decision Trees & Random Forests: Classification + Regression
- Train DecisionTree and RandomForest
- Control depth to analyze overfitting
- Cross-validation
- Feature importances
- Tree visualization via Graphviz (with matplotlib fallback)
- Plots & metrics saved to outputs/
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Tuple, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve, validation_curve, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_graphviz
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score,
    r2_score, mean_absolute_error, mean_squared_error
)

try:
    import graphviz
    HAS_GRAPHVIZ = True
except Exception:
    HAS_GRAPHVIZ = False


# ------------------- helpers -------------------

def infer_task(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y):
        return "regression"
    return "classification"

def auto_target_name(df: pd.DataFrame) -> Optional[str]:
    candidates = ["target", "class", "label", "price", "SalePrice", "median_house_value"]
    for c in candidates:
        if c in df.columns:
            return c
    return None

def split_features_target(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Available: {list(df.columns)}")
    return df.drop(columns=[target]), df[target]

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_transformer = Pipeline([("scaler", StandardScaler(with_mean=False))])
    categorical_transformer = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])

    return ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

def ensure_out_dir() -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join("outputs", f"run_{stamp}")
    os.makedirs(out, exist_ok=True)
    return out

def plot_and_save(fig, outpath: str):
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)

def save_json(obj, outpath: str):
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def get_feature_names(preprocessor: ColumnTransformer, X: pd.DataFrame) -> List[str]:
    num_features = preprocessor.transformers_[0][2]
    cat_features = preprocessor.transformers_[1][2]
    feature_names = list(num_features)

    # Only try to get categorical feature names if there are categorical features
    if len(cat_features) > 0:
        try:
            ohe: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
            if hasattr(ohe, "get_feature_names_out"):
                feature_names.extend(ohe.get_feature_names_out(cat_features).tolist())
        except Exception:
            # If OneHotEncoder is not fitted or there's an error, just use original categorical names
            feature_names.extend(cat_features)
    
    return feature_names

def try_export_graphviz(decision_tree, feature_names, class_names, outdir, is_classifier: bool):
    dot_path = os.path.join(outdir, "tree.dot")
    png_path = os.path.join(outdir, "tree.png")
    try:
        export_graphviz(
            decision_tree, out_file=dot_path,
            feature_names=feature_names,
            class_names=(class_names if is_classifier else None),
            filled=True, rounded=True, special_characters=True
        )
        if HAS_GRAPHVIZ:
            with open(dot_path, "r", encoding="utf-8") as f:
                src = graphviz.Source(f.read())
            src.format = "png"
            src.render(filename=os.path.splitext(png_path)[0], cleanup=True)
        else:
            fig, ax = plt.subplots(figsize=(16, 10))
            plot_tree(decision_tree, feature_names=feature_names, class_names=class_names,
                      filled=True, rounded=True, ax=ax)
            plot_and_save(fig, png_path)
        return {"dot": dot_path, "png": png_path}
    except Exception as e:
        return {"dot": None, "png": None, "error": str(e)}


# ------------------- workflows -------------------

def classification_workflow(df, target, args, outdir):
    X, y = split_features_target(df, target)
    preprocessor = build_preprocessor(X)

    dt = DecisionTreeClassifier(random_state=args.random_state)
    rf = RandomForestClassifier(n_estimators=args.n_estimators, random_state=args.random_state)

    dt_pipe = Pipeline([("prep", preprocessor), ("model", dt)])
    rf_pipe = Pipeline([("prep", preprocessor), ("model", rf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state)

    metrics = {}

    # CV
    dt_cv = cross_val_score(dt_pipe, X_train, y_train, cv=args.cv, scoring="accuracy")
    rf_cv = cross_val_score(rf_pipe, X_train, y_train, cv=args.cv, scoring="accuracy")
    metrics["cross_val"] = {
        "DecisionTree": dt_cv.mean(),
        "RandomForest": rf_cv.mean()
    }

    # Fit and eval
    dt_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    for name, pipe in [("DecisionTree", dt_pipe), ("RandomForest", rf_pipe)]:
        y_pred = pipe.predict(X_test)
        metrics[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred, average="weighted"),
            "precision": precision_score(y_test, y_pred, average="weighted"),
        }

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(rf_pipe, X_test, y_test, ax=ax)
    ax.set_title("RandomForest Confusion Matrix")
    plot_and_save(fig, os.path.join(outdir, "confusion_matrix.png"))

    # Validation curve
    param_range = [None, 3, 5, 7, 9]
    vt_train, vt_valid = validation_curve(
        dt_pipe, X_train, y_train, param_name="model__max_depth",
        param_range=param_range, cv=args.cv, scoring="accuracy")
    fig, ax = plt.subplots()
    ax.plot([str(p) for p in param_range], vt_train.mean(axis=1), label="Train")
    ax.plot([str(p) for p in param_range], vt_valid.mean(axis=1), label="CV")
    ax.set_title("Validation Curve (DecisionTree max_depth)")
    ax.legend()
    plot_and_save(fig, os.path.join(outdir, "validation_curve.png"))

    # Export tree
    feature_names = get_feature_names(dt_pipe.named_steps["prep"], X)
    dt_vis = dt_pipe.named_steps["model"]
    try_export_graphviz(dt_vis, feature_names, [str(c) for c in y.unique()], outdir, True)

    return metrics


def regression_workflow(df, target, args, outdir):
    X, y = split_features_target(df, target)
    preprocessor = build_preprocessor(X)

    dt = DecisionTreeRegressor(random_state=args.random_state)
    rf = RandomForestRegressor(n_estimators=args.n_estimators, random_state=args.random_state)

    dt_pipe = Pipeline([("prep", preprocessor), ("model", dt)])
    rf_pipe = Pipeline([("prep", preprocessor), ("model", rf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state)

    metrics = {}

    dt_cv = cross_val_score(dt_pipe, X_train, y_train, cv=args.cv, scoring="r2")
    rf_cv = cross_val_score(rf_pipe, X_train, y_train, cv=args.cv, scoring="r2")
    metrics["cross_val"] = {
        "DecisionTree": dt_cv.mean(),
        "RandomForest": rf_cv.mean()
    }

    dt_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    for name, pipe in [("DecisionTree", dt_pipe), ("RandomForest", rf_pipe)]:
        y_pred = pipe.predict(X_test)
        metrics[name] = {
            "r2": r2_score(y_test, y_pred),
            "mae": mean_absolute_error(y_test, y_pred),
            "rmse": mean_squared_error(y_test, y_pred, squared=False),
        }

    # Residuals plot
    y_pred_rf = rf_pipe.predict(X_test)
    residuals = y_test - y_pred_rf
    fig, ax = plt.subplots()
    ax.scatter(y_pred_rf, residuals)
    ax.axhline(0, linestyle="--")
    ax.set_title("Residuals vs Fitted (RandomForest)")
    plot_and_save(fig, os.path.join(outdir, "residuals.png"))

    # Export tree
    feature_names = get_feature_names(dt_pipe.named_steps["prep"], X)
    dt_vis = dt_pipe.named_steps["model"]
    try_export_graphviz(dt_vis, feature_names, None, outdir, False)

    return metrics


# ------------------- main -------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "regression", "auto"], default="auto")
    parser.add_argument("--csv", default=r"C:\Users\manav\OneDrive\Desktop\Task5\heart.csv")
    parser.add_argument("--target", default="")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--cv", type=int, default=5)

    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    target = args.target or auto_target_name(df)
    if not target:
        print("Please provide --target explicitly")
        sys.exit(1)

    task = args.task if args.task != "auto" else infer_task(df[target])
    outdir = ensure_out_dir()
    print(f"Task: {task}, Target: {target}, Results in: {outdir}")

    if task == "classification":
        metrics = classification_workflow(df, target, args, outdir)
    else:
        metrics = regression_workflow(df, target, args, outdir)

    save_json(metrics, os.path.join(outdir, "metrics.json"))
    print("Done.")


if __name__ == "__main__":
    main()
