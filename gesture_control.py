import cv2
import mediapipe as mp
import numpy as np
import time
import pyautogui

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.9, min_tracking_confidence=0.9, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Open Webcam
cap = cv2.VideoCapture(0)

# State Variables
prev_gesture = None
gesture_cooldown = 5  # 5-second cooldown
last_gesture_time = 0

# Function to log gestures
def log_gesture(gesture):
    log_text = f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {gesture}\n"
    with open("gesture_log.txt", "a") as log_file:
        log_file.write(log_text)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    # Flip the frame horizontally for natural mirroring
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    current_time = time.time()

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw hand landmarks on the frame
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract Landmarks
            thumb_tip = np.array([hand_landmarks.landmark[4].x, hand_landmarks.landmark[4].y])
            index_tip = np.array([hand_landmarks.landmark[8].x, hand_landmarks.landmark[8].y])
            middle_tip = np.array([hand_landmarks.landmark[12].x, hand_landmarks.landmark[12].y])

            # Calculate Distances
            thumb_index_dist = np.linalg.norm(index_tip - thumb_tip)
            index_middle_dist = np.linalg.norm(index_tip - middle_tip)

            detected_gesture = None

            # Gesture: Next Track (Thumb and Index Finger Close Together)
            if thumb_index_dist < 0.07:  # Increased threshold for better sensitivity
                detected_gesture = "NextTrack"

            # Gesture: Previous Track (Index and Middle Finger Close Together)
            elif index_middle_dist < 0.07:  # Increased threshold for better sensitivity
                detected_gesture = "PrevTrack"

            # Execute action if cooldown is over
            if detected_gesture and detected_gesture != prev_gesture and (current_time - last_gesture_time) > gesture_cooldown:
                if detected_gesture == "NextTrack":
                    pyautogui.press('nexttrack')  # Next track
                    log_gesture("Next Track")
                    print("▶ Next Track Triggered")

                elif detected_gesture == "PrevTrack":
                    pyautogui.press('prevtrack')  # Previous track
                    log_gesture("Previous Track")
                    print("⏮ Previous Track Triggered")

                prev_gesture = detected_gesture
                last_gesture_time = current_time

    # Show Video Feed
    cv2.imshow("Spotify Gesture Control", frame)

    # Break loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release Resources
cap.release()
cv2.destroyAllWindows()