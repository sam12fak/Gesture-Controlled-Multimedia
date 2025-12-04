import cv2
import mediapipe as mp
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler

# Initialize MediaPipe
mp_hands = mp.solutions.hands

# Paths to Dataset
DATASET_PATH = "dataset"
LABELS = ["NextTrack()", "PrevTrack()"]

# Function to extract hand landmarks
def extract_features(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None  # Skip corrupted images

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.7) as hands:
        results = hands.process(image)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                return [lm.x for lm in hand_landmarks.landmark] + [lm.y for lm in hand_landmarks.landmark]
    return None

# Prepare Dataset
X, y = [], []
for label_index, label in enumerate(LABELS):
    folder_path = os.path.join(DATASET_PATH, label)
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        continue

    for image_file in os.listdir(folder_path):
        image_path = os.path.join(folder_path, image_file)
        features = extract_features(image_path)
        if features is not None:
            X.append(features)
            y.append(label_index)

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Normalize Features for Boosting Algorithms
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Save dataset & scaler
joblib.dump((X, y), "gesture_data.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Feature extraction completed. Dataset saved as 'gesture_data.pkl'")
print("✅ Scaler saved as 'scaler.pkl'")
