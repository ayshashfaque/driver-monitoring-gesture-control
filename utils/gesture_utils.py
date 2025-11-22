"""
Hybrid Gesture Recognition Module (Clean Version)
-------------------------------------------------
Pipeline:
1. Mediapipe Hand Landmarks  → extract 21 points
2. Landmark MLP Model (gesture_model.h5)
3. Heuristic fallback (if model fails)
"""

import cv2
import numpy as np
import mediapipe as mp
import os

# Safe Keras import
try:
    from keras.models import load_model
except Exception:
    load_model = None

mp_hands = mp.solutions.hands


class HybridGestureDetector:
    def __init__(
        self,
        landmark_model_path="models/gesture_model.h5",
        cnn_model_path=None,                     # <-- added
        classes_path="models/gesture_classes.txt"
    ):

        # ------------------------
        # Load the landmark model
        # ------------------------
        self.landmark_model = None
        if landmark_model_path and os.path.exists(landmark_model_path):
            try:
                self.landmark_model = load_model(landmark_model_path)
                print("Loaded gesture_model.h5 (landmark model).")
            except Exception as e:
                print("Failed to load gesture_model.h5:", e)
        else:
            print("Landmark model not found at:", landmark_model_path)

        # ------------------------
        # CNN MODEL (disabled)
        # ------------------------
        self.cnn_model_path = cnn_model_path
        self.cnn_model = None

        if cnn_model_path:
            if os.path.exists(cnn_model_path):
                try:
                    self.cnn_model = load_model(cnn_model_path)
                    print("Loaded gesture_image.h5 (CNN model).")
                except Exception as e:
                    print("Failed to load gesture_image.h5:", e)
            else:
                print("CNN model not found at:", cnn_model_path)
        else:
            print("CNN model path not provided — CNN disabled.")

        # ------------------------
        # Load class names
        # ------------------------
        if os.path.exists(classes_path):
            with open(classes_path, "r") as f:
                self.class_names = [c.strip() for c in f.readlines()]
        else:
            print("gesture_classes.txt not found.")
            self.class_names = []

        # ------------------------
        # Mediapipe hands
        # ------------------------
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )


    # ----------------------------------------------------------------------
    # Heuristic fallback
    # ----------------------------------------------------------------------
    def heuristic(self, lm):
        tip_ids = [4, 8, 12, 16, 20]
        wrist = lm[0]

        dists = [
            np.linalg.norm(np.array([lm[i].x - wrist.x, lm[i].y - wrist.y]))
            for i in tip_ids
        ]

        if np.mean(dists) > 0.18:
            return "palm", 0.40
        else:
            return "fist", 0.40

    # ----------------------------------------------------------------------
    # Predict from 21 landmarks using gesture_model.h5
    # ----------------------------------------------------------------------
    def _predict_landmark(self, lm):
        if self.landmark_model is None:
            return None, 0.0

        # Convert to (1, 42)
        arr = np.array([[p.x, p.y] for p in lm], dtype=np.float32)
        arr = arr.flatten().reshape(1, -1)

        try:
            preds = self.landmark_model.predict(arr, verbose=0)
        except Exception:
            return None, 0.0

        idx = int(np.argmax(preds[0]))
        conf = float(preds[0][idx])

        if idx < len(self.class_names):
            return self.class_names[idx], conf
        return f"class_{idx}", conf

    # ----------------------------------------------------------------------
    # Main PIPELINE (used in app.py for real-time)
    # ----------------------------------------------------------------------
    def detect(self, frame):
        """Detect gesture from live webcam frame."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            return None, 0.0

        lm = res.multi_hand_landmarks[0].landmark

        # 1. MLP landmark model
        if self.landmark_model:
            name, conf = self._predict_landmark(lm)
            if conf >= 0.60:
                return name, conf

        # 2. Heuristic fallback
        return self.heuristic(lm)

    # ----------------------------------------------------------------------
    # Batch prediction for offline test_model.py
    # ----------------------------------------------------------------------
    def predict_batch(self, X):
        """
        X shape = (N, 42) landmark features
        Returns array shape (N, num_classes)
        """
        if self.landmark_model is None:
            raise RuntimeError("Landmark model not loaded, cannot batch predict.")

        preds = []
        for arr in X:
            arr = arr.reshape(1, -1).astype("float32")
            out = self.landmark_model.predict(arr, verbose=0)
            preds.append(out[0])

        return np.array(preds)
