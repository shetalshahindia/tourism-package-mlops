"""
Model training with experiment tracking.

Reads the train and test splits produced by the previous job, builds a full
preprocessing plus model pipeline, tunes it with grid search, logs every parameter
combination and metric to MLflow, evaluates the winner on the untouched test set,
and saves the best pipeline so the workflow can commit it to the repository.
"""

import os
import joblib
import numpy as np
import pandas as pd
import mlflow

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (classification_report, confusion_matrix,
                             recall_score, precision_score, f1_score,
                             accuracy_score, roc_auc_score)
from xgboost import XGBClassifier

MODEL_DIR = "tourism_project/model_building"
MODEL_PATH = os.path.join(MODEL_DIR, "best_tourism_model.joblib")
RANDOM_STATE = 42


def main():
    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    # mlflow writes to a local folder, no server needed, so this runs anywhere
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("tourism-package-prediction")

    # the artifact from the previous job
    Xtrain = pd.read_csv("Xtrain.csv")
    Xtest = pd.read_csv("Xtest.csv")
    ytrain = pd.read_csv("ytrain.csv").squeeze()
    ytest = pd.read_csv("ytest.csv").squeeze()

    print(f"train: {Xtrain.shape}   test: {Xtest.shape}")
    print(f"buyer rate, train {ytrain.mean():.3f} | test {ytest.mean():.3f}")

    # split the columns by type so each gets the right treatment
    numeric_cols = Xtrain.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = Xtrain.select_dtypes(exclude=np.number).columns.tolist()
    print(f"numeric features: {len(numeric_cols)}")
    print(f"categorical features: {len(categorical_cols)}")

    # median for numbers because several are skewed, most frequent for categories
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])

    # weight the rare buyer class so misses hurt more than false alarms
    pos_weight = float((ytrain == 0).sum() / (ytrain == 1).sum())
    print(f"scale_pos_weight: {pos_weight:.2f}")

    model = XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        scale_pos_weight=pos_weight,
    )

    # everything in one object so the fitted preprocessing travels with the model
    pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])

    # a small grid, enough to tune the things that matter most on this size of data
    param_grid = {
        "model__n_estimators": [150, 300],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.05, 0.1],
    }

    # scoring on recall because catching buyers is what the business cares about
    search = GridSearchCV(
        pipe,
        param_grid,
        scoring="recall",
        cv=5,
        n_jobs=-1,
        verbose=1,
    )

    with mlflow.start_run(run_name="xgboost-grid-search"):
        print("-" * 60)
        print("tuning...")
        search.fit(Xtrain, ytrain)

        # log every combination the search tried, not just the winner
        results = search.cv_results_
        for i in range(len(results["params"])):
            with mlflow.start_run(nested=True, run_name=f"combo-{i+1}"):
                mlflow.log_params(results["params"][i])
                mlflow.log_metric("cv_recall_mean", results["mean_test_score"][i])
                mlflow.log_metric("cv_recall_std", results["std_test_score"][i])

        print(f"combinations tried: {len(results['params'])}")
        print(f"best cv recall: {search.best_score_:.4f}")
        print("best parameters:")
        for k, v in search.best_params_.items():
            print(f"   {k}: {v}")

        best = search.best_estimator_

        # the test set is touched once, here, to report honest performance
        train_pred = best.predict(Xtrain)
        test_pred = best.predict(Xtest)
        test_proba = best.predict_proba(Xtest)[:, 1]

        metrics = {
            "train_recall": recall_score(ytrain, train_pred),
            "train_f1": f1_score(ytrain, train_pred),
            "test_accuracy": accuracy_score(ytest, test_pred),
            "test_precision": precision_score(ytest, test_pred),
            "test_recall": recall_score(ytest, test_pred),
            "test_f1": f1_score(ytest, test_pred),
            "test_roc_auc": roc_auc_score(ytest, test_proba),
        }

        mlflow.log_params(search.best_params_)
        mlflow.log_param("scale_pos_weight", round(pos_weight, 3))
        mlflow.log_metric("best_cv_recall", search.best_score_)
        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        print("-" * 60)
        print("PERFORMANCE")
        for name, value in metrics.items():
            print(f"   {name}: {value:.4f}")

        print("-" * 60)
        print("classification report on the test set:")
        print(classification_report(ytest, test_pred, target_names=["no buy", "buy"]))
        print("confusion matrix (rows actual, columns predicted):")
        print(confusion_matrix(ytest, test_pred))

        # save the whole pipeline, preprocessing included, for the workflow to commit
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(best, MODEL_PATH)
        mlflow.log_artifact(MODEL_PATH)

        size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print("-" * 60)
        print(f"saved model to {MODEL_PATH} ({size_mb:.2f} MB)")
        print("MODEL TRAINING COMPLETE")


if __name__ == "__main__":
    main()
