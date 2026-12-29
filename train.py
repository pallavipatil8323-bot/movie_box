
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error


# --------------------------------
# 1. Load Dataset
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FILE = os.path.join(
    BASE_DIR,
    "enhanced_box_office_data(2000-2024)u.csv"
)

print("Loading movie dataset...")

df = pd.read_csv(DATASET_FILE)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Available columns:", df.columns.tolist())


# --------------------------------
# 2. Select Features and Target
# --------------------------------

features = [
    "Year",
    "Genres",
    "Rating",
    "Vote_Count",
    "Original_Language",
    "Production_Countries"
]

# Find matching column names
aliases = {
    "Year": ["Year", "Release_Year", "Release Year"],
    "Genres": ["Genres", "Genre"],
    "Rating": ["Rating", "IMDb_Rating", "Vote_Average"],
    "Vote_Count": ["Vote_Count", "Vote Count", "Votes"],
    "Original_Language": ["Original_Language", "Original Language"],
    "Production_Countries": [
        "Production_Countries",
        "Production Countries",
        "Production_Country"
    ]
}

for required, possible_names in aliases.items():
    if required not in df.columns:
        for name in possible_names:
            if name in df.columns:
                df.rename(columns={name: required}, inplace=True)
                break

# Find revenue column
target_candidates = [
    "$ Worldwide",
    "$Domestic",
    "$Foreign",
    "Worldwide_Revenue",
    "Worldwide Revenue",
    "Worldwide_Gross",
    "Box_Office_Revenue",
    "Box Office Revenue",
    "Revenue",
    "Box_Office",
    "Gross"
]

target = None

for name in target_candidates:
    if name in df.columns:
        target = name
        break

if target is None:
    raise ValueError(
        "Revenue column not found. Available columns: "
        + str(df.columns.tolist())
    )

# Check required features
missing = [col for col in features if col not in df.columns]

if missing:
    raise ValueError(
        "Missing feature columns: " + str(missing)
    )

print("Target column:", target)


# --------------------------------
# 3. Clean Dataset
# --------------------------------

df = df[features + [target]].copy()

# Convert numerical columns
numeric_columns = ["Year", "Rating", "Vote_Count"]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert revenue into numerical values
df[target] = pd.to_numeric(
    df[target].astype(str).str.replace(
        r"[$,]", "", regex=True
    ),
    errors="coerce"
)

# Remove rows without revenue
df = df.dropna(subset=[target])

# Remove invalid revenue values
df = df[df[target] >= 0]

print("Cleaned dataset shape:", df.shape)

if len(df) < 10:
    raise ValueError("Not enough valid movie records to train the model.")


# --------------------------------
# 4. Separate Features and Target
# --------------------------------

X = df[features]
y = df[target]

categorical_columns = [
    "Genres",
    "Original_Language",
    "Production_Countries"
]

numeric_columns = [
    "Year",
    "Rating",
    "Vote_Count"
]


# --------------------------------
# 5. Preprocessing
# --------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_columns),
        ("cat", categorical_transformer, categorical_columns)
    ]
)


# --------------------------------
# 6. Create ML Model
# --------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ]
)


# --------------------------------
# 7. Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------
# 8. Train Model
# --------------------------------

print("\nTraining Movie Revenue Prediction Model...")

model.fit(X_train, y_train)

print("Model trained successfully!")


# --------------------------------
# 9. Evaluate Model
# --------------------------------

predictions = model.predict(X_test)

r2 = r2_score(y_test, predictions)

mae = mean_absolute_error(y_test, predictions)

print("\nModel Evaluation")
print("----------------------------")
print("R2 Score:", round(r2, 4))
print("Mean Absolute Error:", round(mae, 2))


# --------------------------------
# 10. Save Trained Model
# --------------------------------

MODEL_FILE = os.path.join(BASE_DIR, "model.joblib")

joblib.dump(model, MODEL_FILE)

print("\nModel saved successfully!")
print("Saved file:", MODEL_FILE)

print("\nMovie Box Office Revenue Predictor is Ready!")

