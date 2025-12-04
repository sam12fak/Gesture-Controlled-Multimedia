import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyautogui
import time
import xgboost as xgb

# Load Trained Gesture Model
MODEL_PATH = "gesture_model_xgb.pkl"
SCALER_PATH = "scaler.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Gesture model loaded successfully!")
except FileNotFoundError:
    raise FileNotFoundError(f"❌ Gesture model not found: {MODEL_PATH}")

try:
    scaler = joblib.load(SCALER_PATH)
    print("✅ Feature scaler loaded successfully!")
except FileNotFoundError:
    raise FileNotFoundError(f"❌ Scaler not found: {SCALER_PATH}")

# Initialize OpenCV with Retry Mechanism
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open camera. Retrying...")
    time.sleep(2)
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FPS, 120)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Enable OpenCV Optimizations
cv2.setUseOptimized(True)
cv2.setNumThreads(4)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# Gesture Labels
LABELS = ["Next Track", "Previous Track"]

# Prevents Repeated Inputs
GESTURE_COOLDOWN = 5.0
last_action_time = 0
gesture_detected = False

# Function to Control Media Players (Spotify/VLC)
def control_media(action):
    time.sleep(0.1)  # Ensures reliable keypress registration
    if action == "next":
        pyautogui.hotkey("ctrl", "right")  # Next Track (Spotify/VLC)
    elif action == "previous":
        pyautogui.hotkey("ctrl", "left")  # Previous Track (Spotify/VLC)

# Process Video Stream
with mp_hands.Hands(min_detection_confidence=0.7,
                     min_tracking_confidence=0.7,
                     model_complexity=1) as hands:

    while cap.isOpened():
        success, image = cap.read()

        # Ensure frame was captured successfully
        if not success or image is None:
            print("⚠️ Warning: Failed to read frame. Skipping...")
            continue

        # Flip Image Horizontally
        image = cv2.flip(image, 1)
        
        # Convert BGR to RGB (Fix potential crash issue)
        try:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except cv2.error as e:
            print(f"❌ OpenCV Error: {e}")
            continue

        results = hands.process(image_rgb)

        current_time = time.time()
        predicted_gesture = None
        confidence_score = 0.0

        # Reset gesture_detected after cooldown expires
        if current_time - last_action_time > GESTURE_COOLDOWN:
            gesture_detected = False

        # If hand landmarks are detected
        if results.multi_hand_landmarks:
            pass

            # Process only if cooldown is over and no gesture has been detected yet
            if not gesture_detected:
                for hand_landmarks in results.multi_hand_landmarks:
                    features = [lm.x for lm in hand_landmarks.landmark] + [lm.y for lm in hand_landmarks.landmark]

                    # Debug: Print extracted features
                    print(f"📊 Extracted {len(features)} features.")

                    # Ensure correct feature extraction
                    if len(features) == 42:
                        features = np.array(features).reshape(1, -1)

                        # Normalize Features
                        features = scaler.transform(features)

                        # Predict Gesture
                        probabilities = model.predict_proba(features)[0]
                        predicted_label = np.argmax(probabilities)
                        confidence = probabilities[predicted_label]

                        # Debug: Print predicted confidence
                        print(f"🤖 Prediction: {LABELS[predicted_label]} ({confidence*100:.2f}%)")

                        # Confidence threshold remains 90% for better accuracy
                        if confidence >= 0.90:
                            predicted_gesture = LABELS[predicted_label]
                            confidence_score = confidence

                            # Execute action and start cooldown
                            if predicted_label == 0:
                                print("✅ Next Track Gesture Detected!")
                                control_media("next")
                            elif predicted_label == 1:
                                print("✅ Previous Track Gesture Detected!")
                                control_media("previous")

                            last_action_time = current_time
                            gesture_detected = True  # Prevent further gestures until cooldown resets
                            break

                    else:
                        print("⚠️ Feature extraction failed. Hand landmarks missing.")

        # Draw Hand Landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_styles.DrawingSpec(color=(255, 0, 0), thickness=2)
                )

        # Display Gesture & Confidence Score
        if predicted_gesture:
            text = f"{predicted_gesture} ({confidence_score*100:.2f}%)"
            cv2.putText(image, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        # Show the Output Window
        cv2.imshow("Gesture Control", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
