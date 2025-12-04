import os
import joblib
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Paths
DATASET_PATH = "dataset"
GESTURE_CLASSES = ["NextTrack", "PrevTrack"]

# Collect Data
X, y = [], []
for label, gesture in enumerate(GESTURE_CLASSES):
    gesture_path = os.path.join(DATASET_PATH, gesture)
    if not os.path.exists(gesture_path):
        print(f"⚠️ Warning: No data found for {gesture}")
        continue

    for file in os.listdir(gesture_path):
        file_path = os.path.join(gesture_path, file)
        try:
            features = np.load(file_path)  # Load stored feature vectors
            X.append(features)
            y.append(label)
        except:
            print(f"⚠️ Skipping corrupted file: {file_path}")

X, y = np.array(X), np.array(y)

# Ensure data exists
if X.shape[0] == 0:
    raise ValueError("❌ No valid data found for training. Check dataset!")

# Normalize Features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train XGBoost Model
model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model Trained with Accuracy: {accuracy:.2%}")

# Save Model
joblib.dump(model, "gesture_model_xgb.pkl")
print("✅ Model saved as gesture_model_xgb.pkl")