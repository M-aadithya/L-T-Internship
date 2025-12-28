# Random Forest regression on the shared table only (no CSV files required)
# Compatible with sklearn versions that do NOT accept `squared=`.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# === Paste your data as a multi-line string ===
data = """Sl. No	PO Date	Week Number	Month	Year	Basic Rate /Kg	Diameter	Diesel Rate	Raw Material B Rate	Raw Material C Rate	Raw Material D Rate
10	13-Oct-20	42	10	2020	43.89	300	76.10	145	32500	2700
22	31-Mar-20	14	3	2020	44.06	300	67.65	160	31200	2700
28	21-Mar-20	12	3	2020	43.89	300	67.65	172	31200	2700
41	29-Jan-20	5	1	2020	45.81	300	71.86	166	31900	2700
47	29-Jan-20	5	1	2020	45.81	300	71.86	166	31900	2700
53	24-Jan-20	4	1	2020	45.57	300	71.86	165	31900	2700
58	26-Jul-19	30	7	2019	45.81	300	67.96	195	30900	2400
67	24-Jun-19	26	6	2019	45.81	300	70.19	209	32400	2400
79	13-Mar-19	11	3	2019	44.08	300	70.93	229	32900	2400
94	18-Aug-18	33	8	2018	44.08	300	71.62	196	32800	2800
101	18-Aug-18	33	8	2018	44.08	300	71.62	196	32800	2800
107	30-Jan-18	5	1	2018	42.25	300	62.90	225	30500	1400
114	25-Jan-18	4	1	2018	42.25	300	62.90	249	30500	1400
116	13-Sep-17	37	9	2017	38.96	300	60.14	224	28200	1400
119	13-Sep-17	37	9	2017	38.96	300	60.14	224	28200	1400
125	30-Jun-17	26	6	2017	38.05	300	59.22	152	26000	1200
137	28-Jun-17	26	6	2017	38.96	300	59.22	152	26000	1200
"""

# Read the table directly into a dataframe
from io import StringIO
df = pd.read_csv(StringIO(data), sep="\t")

# Ensure numeric columns are numeric (safe parsing)
for col in ["Basic Rate /Kg", "Diesel Rate", "Raw Material B Rate", "Raw Material C Rate", "Raw Material D Rate"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Select features and target
X = df[["Diesel Rate", "Raw Material B Rate", "Raw Material C Rate", "Raw Material D Rate"]].copy()
y = df["Basic Rate /Kg"].copy()

# Drop any rows with missing values just in case
mask = X.notna().all(axis=1) & y.notna()
X = X[mask]
y = y[mask]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Build Random Forest model
rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# Predictions
preds = rf.predict(X_test)

# Metrics
r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)

# RMSE: try using `squared=False` (newer sklearn); fallback to sqrt(mse) if not available
try:
    # some sklearn versions accept `squared=False` to return RMSE directly
    rmse = mean_squared_error(y_test, preds, squared=False)
except TypeError:
    # older sklearn versions don't accept 'squared' — compute RMSE manually
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)

print("Model Performance:")
print(f"R² Score : {r2:.4f}")
print(f"MAE      : {mae:.4f}")
print(f"RMSE     : {rmse:.4f}")

# Feature importance
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:")
print(importances)

# Example prediction: predict for the last row in dataset
example = X.iloc[[-1]]
print("\nExample input (last row):")
print(example)
print("Predicted Basic Rate /Kg:", float(rf.predict(example)))

