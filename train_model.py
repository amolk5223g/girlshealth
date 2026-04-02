import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# --- STEP 1: LOAD DATA ---
path = r"D:\women\menstrual_cycle_dataset_with_factors.csv"
df = pd.read_csv(path)
df.columns = df.columns.str.strip() # Clean column names

# --- STEP 2: DEFINE FEATURES ---
num_cols = ['Age', 'BMI', 'Stress Level', 'Sleep Hours', 'Period Length']
cat_cols = ['Exercise Frequency', 'Diet', 'Symptoms']
target_col = 'Cycle Length'

X = df[num_cols + cat_cols]
y = df[target_col]

# --- STEP 3: PREPROCESSING & PIPELINE ---
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# --- STEP 4: TRAIN & SAVE ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("⏳ Training model...")
model_pipeline.fit(X_train, y_train)

joblib.dump(model_pipeline, "period_predictor.pkl")
print("✅ Step 1 Complete: 'period_predictor.pkl' has been created!")