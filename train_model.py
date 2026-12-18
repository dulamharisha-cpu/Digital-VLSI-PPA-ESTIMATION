import os
import joblib
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor
)

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# -----------------------------------------
# 1. FILE PATHS
# -----------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "ppa_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "ppa_models.pkl")
COMPARISON_PATH = os.path.join(BASE_DIR, "model_comparison.csv")


# -----------------------------------------
# 2. FEATURES AND TARGETS
# -----------------------------------------

FEATURES = [
    "Category",
    "Gate_Count",
    "Bit_Width"
]

TARGETS = [
    "Power_mW",
    "Delay_ns",
    "Area_um2"
]

REQUIRED_COLUMNS = [
    "Circuit_Name",
    "Category",
    "Gate_Count",
    "Bit_Width",
    "Power_mW",
    "Delay_ns",
    "Area_um2"
]


# -----------------------------------------
# 3. LOAD DATASET
# -----------------------------------------

def load_dataset():

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in dataset: {missing}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    df["Circuit_Name"] = (
        df["Circuit_Name"].astype(str).str.strip()
    )

    df["Category"] = (
        df["Category"].astype(str).str.strip()
    )

    numeric_columns = [
        "Gate_Count",
        "Bit_Width",
        "Power_mW",
        "Delay_ns",
        "Area_um2"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(subset=REQUIRED_COLUMNS)

    if df.empty:
        raise ValueError("Dataset contains no valid rows.")

    if df["Circuit_Name"].duplicated().any():
        duplicates = df.loc[
            df["Circuit_Name"].duplicated(),
            "Circuit_Name"
        ].tolist()

        raise ValueError(
            f"Duplicate circuit names found: {duplicates}"
        )

    if (df[numeric_columns] < 0).any().any():
        raise ValueError(
            "Negative values found in numeric columns."
        )

    if len(df) < 10:
        raise ValueError(
            "At least 10 valid dataset rows are required."
        )

    print("\nDataset loaded successfully!")
    print("Total circuits:", len(df))
    print("\nCategory counts:")
    print(df["Category"].value_counts())

    return df


# -----------------------------------------
# 4. CREATE MODEL PIPELINE
# -----------------------------------------

def create_pipeline(model):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                ["Category"]
            ),
            (
                "numeric",
                "passthrough",
                ["Gate_Count", "Bit_Width"]
            )
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", model)
        ]
    )

    return pipeline


# -----------------------------------------
# 5. MODEL EVALUATION
# -----------------------------------------

def evaluate_model(name, model, X_train, X_test,
                   y_train, y_test):

    pipeline = create_pipeline(model)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    results = []

    for index, target in enumerate(TARGETS):

        actual = y_test.iloc[:, index]

        predicted = predictions[:, index]

        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        r2 = r2_score(
            actual,
            predicted
        )

        results.append({
            "Model": name,
            "Target": target,
            "MAE": mae,
            "RMSE": rmse,
            "R2_Score": r2
        })

    return pipeline, results


# -----------------------------------------
# 6. TRAIN AND COMPARE MODELS
# -----------------------------------------

def train_models(df):

    X = df[FEATURES]
    y = df[TARGETS]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    models = {

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            random_state=42,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            n_jobs=-1
        ),

        "Linear Regression": MultiOutputRegressor(
            LinearRegression()
        )
    }

    all_results = []
    trained_models = {}

    print("\nStarting model training...\n")

    for name, model in models.items():

        print("Training:", name)

        pipeline, results = evaluate_model(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )

        trained_models[name] = pipeline

        all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        COMPARISON_PATH,
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    # Select model using mean normalized RMSE.
    # Normalization helps compare targets with
    # different units and numerical scales.

    target_scales = y_train.std().replace(0, 1)

    scores = {}

    for name in models.keys():

        model_rows = results_df[
            results_df["Model"] == name
        ]

        normalized_rmse = (
            model_rows.set_index("Target")["RMSE"]
            / target_scales
        )

        scores[name] = normalized_rmse.mean()

    best_name = min(
        scores,
        key=scores.get
    )

    print("\nSelected model:", best_name)

    # Retrain selected model using all available data.
    final_model = create_pipeline(models[best_name])

    final_model.fit(X, y)

    return final_model, best_name, results_df


# -----------------------------------------
# 7. SAVE FINAL MODEL
# -----------------------------------------

def save_final_model(df, final_model, best_name):

    model_data = {

        "model": final_model,

        "features": FEATURES,

        "targets": TARGETS,

        "best_model_name": best_name,

        "training_rows": len(df),

        "circuit_names": df[
            "Circuit_Name"
        ].tolist(),

        "categories": sorted(
            df["Category"].unique().tolist()
        ),

        "dataset_type": "sample_or_measured_data"
    }

    joblib.dump(
        model_data,
        MODEL_PATH
    )

    print("\nFinal model saved successfully!")
    print("Model file:", MODEL_PATH)


# -----------------------------------------
# 8. MAIN FUNCTION
# -----------------------------------------

def main():

    print("=" * 55)
    print("DIGITAL VLSI PPA ESTIMATION - MODEL TRAINING")
    print("=" * 55)

    try:

        df = load_dataset()

        final_model, best_name, results_df = train_models(df)

        save_final_model(
            df,
            final_model,
            best_name
        )

        print("\nTraining completed successfully!")

        print("\nGenerated files:")
        print("1. ppa_models.pkl")
        print("2. model_comparison.csv")

        print("\nSelected model:", best_name)

    except Exception as error:

        print("\nTRAINING ERROR:")
        print(error)


if __name__ == "__main__":
    main()