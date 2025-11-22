import cv2
import mediapipe as mp
import time
import numpy as np

try:
    from utils.sound_utils import play_alert
except:
    def play_alert(path="alert.wav"):
        print("🔔 ALERT (fallback): Drowsy detected!")

class DrowsinessDetectorMP:
    def __init__(self,
                 consecutive_frames=20,
                 ear_threshold=0.23,
                 smoothing_factor=0.8,
                 alarm_enabled=True):

        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames
        self.closed_frame_count = 0

        self.smoothing_factor = smoothing_factor
        self.smoothed_ear = None

        self.alarm_enabled = alarm_enabled
        self.last_alert_time = 0
        self.alert_cooldown = 5  # seconds

        # MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,     # gives iris & detailed eyes
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Indices for the left & right eye (FaceMesh landmarks)
        self.left_eye_idx = [33, 160, 158, 133, 153, 144]
        self.right_eye_idx = [263, 387, 385, 362, 380, 373]

    # ---------- EAR CALCULATION ----------
    def _eye_aspect_ratio(self, eye_points):
        # points: [[x,y], [x,y], ...]
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        C = np.linalg.norm(eye_points[0] - eye_points[3])
        ear = (A + B) / (2.0 * C)
        return ear

    # ---------- MAIN DETECTION ----------
    def detect_drowsiness(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb)
        annotated = frame.copy()

        if not results.multi_face_landmarks:
            # No face detected
            self.closed_frame_count += 1
            return self._finalize_output(annotated, 0.0)

        face_landmarks = results.multi_face_landmarks[0]

        # Extract eye coordinates
        left_eye = []
        right_eye = []

        for idx in self.left_eye_idx:
            lm = face_landmarks.landmark[idx]
            left_eye.append(np.array([lm.x * w, lm.y * h]))

        for idx in self.right_eye_idx:
            lm = face_landmarks.landmark[idx]
            right_eye.append(np.array([lm.x * w, lm.y * h]))

        left_ear = self._eye_aspect_ratio(np.array(left_eye))
        right_ear = self._eye_aspect_ratio(np.array(right_eye))
        ear = (left_ear + right_ear) / 2.0

        # ----- SMOOTHED EAR -----
        if self.smoothed_ear is None:
            self.smoothed_ear = ear
        self.smoothed_ear = (
            self.smoothing_factor * self.smoothed_ear +
            (1 - self.smoothing_factor) * ear
        )

        # ----- DROWSINESS LOGIC -----
        if self.smoothed_ear < self.ear_threshold:
            self.closed_frame_count += 1
        else:
            self.closed_frame_count = 0

        # Draw EAR on screen
        cv2.putText(annotated, f"EAR: {self.smoothed_ear:.3f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 0), 2)

        return self._finalize_output(annotated, self.smoothed_ear)

    # ---------- FINAL PROCESSING ----------
    def _finalize_output(self, frame, ear_value):
        is_drowsy = self.closed_frame_count >= self.consecutive_frames

        if is_drowsy:
            cv2.putText(frame, "DROWSY!", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                        (0, 0, 255), 4)

            current_time = time.time()
            if self.alarm_enabled and current_time - self.last_alert_time > self.alert_cooldown:
                print("⚠️ ALERT: Drowsiness detected!")
                play_alert("alert.wav")
                self.last_alert_time = current_time

        return is_drowsy, frame
