# 🎵 Gesture Controlled Multimedia 🖐️

Control your media playback using simple hand gestures! This project uses computer vision to recognize hand gestures and trigger media control actions, specifically designed for **Spotify** 🎧.

## 📖 Overview

This document provides detailed descriptions of the media control functions used in the hand gesture recognition system. Each function corresponds to a specific gesture that triggers media playback actions such as play, pause, track navigation, and volume control.

## 🚀 Use Case: Spotify

Navigate through your favorite playlists on Spotify without touching your keyboard or mouse. Just use your hand!

## ✨ Features

- **Next Track** ⏭️: Pinch your Thumb and Index finger together.
- **Previous Track** ⏮️: Pinch your Index and Middle finger together.
- **Real-time Detection** ⏱️: Uses MediaPipe for fast and accurate hand tracking.

## 🛠️ Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    ```
2.  Install dependencies:
    ```bash
    pip install mediapipe opencv-python numpy pyautogui
    ```

## 🏃 Usage

Run the main script:
```bash
python gesture_control.py
```

Ensure you have a webcam connected. The application will open a window showing the video feed and detected landmarks.

## 🤝 Contributing

Feel free to open issues or submit pull requests to improve the project!
