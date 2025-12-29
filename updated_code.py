# ==============================================================================
# 0. SETUP AND DEFINITION (Guarantees variables are created)
# ==============================================================================
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

COLS_TO_IMPUTE = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# --- 1. LOAD AND PREPROCESS DATA ---
df = pd.read_csv("diabetes.csv")
df_processed = df.copy()
df_processed[COLS_TO_IMPUTE] = df_processed[COLS_TO_IMPUTE].replace(0, np.nan)
X = df_processed.drop('Outcome', axis=1)
y = df_processed['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Instantiate the objects (THIS FIXES THE NAMERROR)
imputer = SimpleImputer(missing_values=np.nan, strategy='median')
scaler = StandardScaler()

# Fit/Transform the data
X_train_processed = scaler.fit_transform(imputer.fit_transform(X_train))


# --- 2. DEFINE AND TRAIN FINAL MODEL ---
estimators = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')),
    ('logreg_base', LogisticRegression(random_state=42, class_weight='balanced')),
    ('xgb_base', XGBClassifier(n_estimators=100, learning_rate=0.05, use_label_encoder=False, eval_metric='logloss', random_state=42))
]
meta_learner = LogisticRegression(random_state=42)
stacking_model = StackingClassifier(estimators=estimators, final_estimator=meta_learner, cv=5)

# Train the model
stacking_model.fit(X_train_processed, y_train)
print("Model trained successfully. Now saving objects...")


# ==============================================================================
# 3. SAVE OBJECTS (THIS SHOULD NOW WORK)
# ==============================================================================

# Attempting to dump the objects directly
try:
    joblib.dump(stacking_model, 'stacking_ensemble_model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    joblib.dump(imputer, 'imputer.joblib')
    print("\n✅ SUCCESS: Model (stacking_ensemble_model.joblib), Scaler (scaler.joblib), and Imputer (imputer.joblib) saved successfully!")
    print("Your web application is now ready to launch.")
except Exception as e:
    print(f"\nCRITICAL ERROR SAVING FILES: {e}")
    print("If you see an error related to StandardScaler, you may need to restart your Jupyter kernel and run the whole script again.")