"""
🚗 Smart Fusion Driver Monitoring & Gesture Control (optimized for FPS)

Revisions made:
 - Frame downscaling for heavy processing (FaceMesh / gesture)
 - FaceMesh runs only every `face_skip_frames`
 - Heavy gesture detection runs only every `cnn_throttle_frames`
 - Reuse last gesture when skipping detection
 - Reduced UI update frequency (info updated every `ui_update_every` frames)
 - Safer exception handling around heavy ops
 - Keeps original behavior otherwise
"""

import os
import time
import datetime
import threading
import sqlite3
from collections import deque, Counter

import streamlit as st
import pandas as pd
import numpy as np
import cv2

# plotting only if needed
import matplotlib.pyplot as plt

# local utility modules (must exist)
from utils.gesture_utils import HybridGestureDetector
from utils.drowsiness_mp import DrowsinessDetectorMP
from utils.camera_thread import CameraThread
from utils.sound_utils import play_alert, init_tts, speak

# ---------------------------
# Configuration
# ---------------------------
print(">>> RUNNING FILE:", __file__)

APP_TITLE = "🚗 Smart Fusion Driver Monitoring & Gesture Control (Optimized)"
DB_PATH = "driver_sessions.db"
MODELS_DIR = "models"
LANDMARK_MODEL = os.path.join(MODELS_DIR, "gesture_landmark.h5")
CNN_MODEL = os.path.join(MODELS_DIR, "gesture_image.h5")
CLASS_FILE = os.path.join(MODELS_DIR, "gesture_classes.txt")
ALERT_SOUND = "alert.wav"

# FaceMesh EAR eye indices
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# ---------------------------
# Helper functions
# ---------------------------
def ear_from_landmarks(landmarks, eye_idxs, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_idxs]
    A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3])) + 1e-8
    return (A + B) / (2.0 * C)

def init_db(path=DB_PATH):
    conn = sqlite3.connect(path, check_same_thread=False)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            event_type TEXT,
            detail TEXT
        )
    """)
    conn.commit()
    return conn

def log_event(conn, event_type, detail=""):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn.execute("INSERT INTO events(ts, event_type, detail) VALUES (?, ?, ?)", (ts, event_type, detail))
        conn.commit()
    except Exception as e:
        print("DB log error:", e)

# ---------------------------
# Fusion Policy class
# ---------------------------
class FusionPolicy:
    def __init__(self, drowsy_thresh=0.55, gesture_window=8.0):
        self.drowsy_thresh = drowsy_thresh
        self.gesture_window = gesture_window
        self.last_gesture_time = 0.0

    def update_gesture(self):
        self.last_gesture_time = time.time()

    def decide(self, fatigue_score):
        now = time.time()
        if fatigue_score >= self.drowsy_thresh:
            if now - self.last_gesture_time > self.gesture_window:
                return "STRONG_ALERT"
            else:
                return "MILD_ALERT"
        else:
            return "SAFE"

# ---------------------------
# App init
# ---------------------------
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)

os.makedirs(MODELS_DIR, exist_ok=True)
conn = init_db(DB_PATH)
init_tts()

# ---------------------------
# Session state defaults
# ---------------------------
if "running" not in st.session_state:
    st.session_state.running = False
if "events" not in st.session_state:
    st.session_state.events = []
if "prob_history" not in st.session_state:
    st.session_state.prob_history = deque(maxlen=600)
if "gesture_history" not in st.session_state:
    st.session_state.gesture_history = deque(maxlen=500)
if "fps_history" not in st.session_state:
    st.session_state.fps_history = deque(maxlen=300)
if "settings" not in st.session_state:
    st.session_state.settings = {
        "FPS_target": 12,
        "EAR_window_seconds": 30,
        "EAR_fatigue_thresh": 0.55,
        "EAR_blink_thresh": 0.20,
        "gesture_idle_seconds": 8,
        "voice_alerts": True,
        # throttle CNN more aggressively by default for FPS
        "cnn_throttle_frames": 15,
        "show_overlays": True,
        "use_haar_fallback": True,
        # processing sizes and skips
        "proc_width": 320,
        "face_skip_frames": 3,
        "ui_update_every": 3
    }

settings = st.session_state.settings

# ---------------------------
# Load detectors (safe tolerant)
# ---------------------------
gesture_detector = HybridGestureDetector(
    landmark_model_path=LANDMARK_MODEL,
    cnn_model_path=CNN_MODEL,
    classes_path=CLASS_FILE
)
drowsiness_detector = DrowsinessDetectorMP()  # provides Haar fallback method

camera = CameraThread(src=0)
camera.start()

fusion = FusionPolicy(drowsy_thresh=settings["EAR_fatigue_thresh"], gesture_window=settings["gesture_idle_seconds"])

# Create a persistent FaceMesh instance to avoid reallocation every frame
try:
    import mediapipe as mp
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                                 min_detection_confidence=0.5, min_tracking_confidence=0.5)
except Exception:
    face_mesh = None

# ---------------------------
# Utility functions (UI + events)
# ---------------------------
def register_event(event_type, detail=""):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.events.append((ts, event_type, detail))
    if len(st.session_state.events) > 2000:
        st.session_state.events = st.session_state.events[-2000:]
    try:
        log_event(conn, event_type, detail)
    except:
        pass

def reload_models_action():
    global gesture_detector
    gesture_detector = HybridGestureDetector(
        landmark_model_path=LANDMARK_MODEL,
        cnn_model_path=CNN_MODEL,
        classes_path=CLASS_FILE
    )
    register_event("model_reload", "Gesture models reloaded")

def clear_in_memory_logs():
    st.session_state.events.clear()
    st.session_state.prob_history.clear()
    st.session_state.gesture_history.clear()
    st.session_state.fps_history.clear()
    register_event("clear_logs", "Cleared in-memory UI logs")

# ---------------------------
# TRAINING helpers (kept simple)
# (unchanged from original; not repeated here)
# ---------------------------

# ---------------------------
# UI helpers
# ---------------------------
def plot_line_chart(data, height=250):
    if len(data) == 0:
        st.info("No data yet")
        return
    st.line_chart(pd.DataFrame({"value": list(data)}), height=height)

# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.header("Controls")
    start_btn = st.button("▶ Start Monitoring", key="sidebar_start")
    stop_btn = st.button("⛔ Stop Monitoring", key="sidebar_stop")
    st.markdown("---")
    st.subheader("Quick actions")
    reload_models = st.button("🔁 Reload Models", key="sidebar_reload_models")
    clear_db_btn = st.button("🧹 Clear In-memory logs", key="sidebar_clear_logs")
    st.markdown("---")
    st.subheader("Models & Data")
    st.write(f"Models dir: `{MODELS_DIR}`")
    st.write("Put datasets in `data/landmarks` and `data/samples`")

# Sidebar actions
if reload_models:
    reload_models_action()
if clear_db_btn:
    clear_in_memory_logs()

# ---------------------------
# Tabs
# ---------------------------
tabs = st.tabs(["Live Monitor", "Drowsiness Analytics", "Gesture Analytics", "Events & DB", "Training", "Settings", "Debug"])

# ---------------------------
# Live Monitor Tab (optimized)
# ---------------------------
with tabs[0]:
    st.header("Live Monitor (Optimized)")
    left_col, right_col = st.columns([3,1])
    video_slot = left_col.empty()
    info_slot = right_col

    with st.expander("Quick controls", expanded=False):
        fps_target = st.slider("Target FPS", min_value=5, max_value=30, value=settings["FPS_target"], key="ui_fps_target")
        ear_window_s = st.slider("EAR window seconds", min_value=5, max_value=60, value=settings["EAR_window_seconds"], key="ui_ear_window")
        drowsy_thresh = st.slider("Drowsy threshold", min_value=0.1, max_value=0.95, value=settings["EAR_fatigue_thresh"], key="ui_drowsy_thresh")
        gesture_idle = st.slider("Gesture idle seconds", min_value=1, max_value=30, value=settings["gesture_idle_seconds"], key="ui_gesture_idle")
        live_voice_chk = st.checkbox("Enable voice alerts", value=settings["voice_alerts"], key="ui_live_voice")
        show_overlays_chk = st.checkbox("Show overlays on video", value=settings["show_overlays"], key="ui_live_overlays")
        use_haar_chk = st.checkbox("Use Haar fallback", value=settings["use_haar_fallback"], key="ui_use_haar")

        # throttle and skips
        proc_w = st.number_input("Processing width (px)", min_value=160, max_value=640, value=settings["proc_width"], key="ui_proc_w")
        face_skip = st.number_input("FaceMesh skip frames", min_value=1, max_value=10, value=settings["face_skip_frames"], key="ui_face_skip")
        cnn_throttle = st.number_input("CNN throttle frames (higher = less CNN)", min_value=1, max_value=60, value=settings["cnn_throttle_frames"], key="ui_cnn_throttle")
        ui_update_every = st.number_input("UI update every N frames", min_value=1, max_value=10, value=settings["ui_update_every"], key="ui_update_every")

        # apply quick-control changes
        settings["FPS_target"] = fps_target
        settings["EAR_window_seconds"] = ear_window_s
        settings["EAR_fatigue_thresh"] = drowsy_thresh
        settings["gesture_idle_seconds"] = gesture_idle
        settings["voice_alerts"] = live_voice_chk
        settings["show_overlays"] = show_overlays_chk
        settings["use_haar_fallback"] = use_haar_chk
        settings["proc_width"] = proc_w
        settings["face_skip_frames"] = face_skip
        settings["cnn_throttle_frames"] = cnn_throttle
        settings["ui_update_every"] = ui_update_every

        fusion.drowsy_thresh = drowsy_thresh
        fusion.gesture_window = gesture_idle

    # live start/stop buttons in tab
    start_local = st.button("Start Live (tab)", key="ui_start_live")
    stop_local = st.button("Stop Live (tab)", key="ui_stop_live")
    if start_local:
        st.session_state.running = True
        register_event("session_start", "Started from Live tab")
    if stop_local:
        st.session_state.running = False

    # live loop
    if st.session_state.running:
        st.info("Live session running. Press STOP to end.")
        ear_window_frames = max(5, int(settings["EAR_window_seconds"] * max(1, settings["FPS_target"])))
        ear_history = deque(maxlen=ear_window_frames)
        frame_idx = 0
        last_cnn_frame = -9999
        last_gesture = (None, 0.0)
        last_info_update = 0

        try:
            while st.session_state.running:
                frame = camera.read()
                if frame is None:
                    time.sleep(0.01)
                    continue

                t0 = time.time()
                h, w = frame.shape[:2]
                fatigue_score = 0.0
                ear_val = None

                # Prepare small frame for processing
                proc_w = settings["proc_width"]
                scale = proc_w / float(w)
                proc_h = int(h * scale)
                small = cv2.resize(frame, (proc_w, proc_h))

                # FaceMesh EAR (run only every N frames)
                if face_mesh is not None and (frame_idx % settings["face_skip_frames"] == 0):
                    try:
                        small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                        res = face_mesh.process(small_rgb)
                        if res and res.multi_face_landmarks:
                            lm_face = res.multi_face_landmarks[0].landmark
                            # map back using small's width/height
                            ear_l = ear_from_landmarks(lm_face, LEFT_EYE_IDX, proc_w, proc_h)
                            ear_r = ear_from_landmarks(lm_face, RIGHT_EYE_IDX, proc_w, proc_h)
                            ear_val = (ear_l + ear_r) / 2.0
                            ear_history.append(ear_val)
                            avg_ear = float(np.mean(ear_history)) if len(ear_history) > 0 else 0.35
                            fatigue_score = np.clip((0.35 - avg_ear) / 0.25, 0.0, 1.0)
                        else:
                            # fallback to Haar if enabled (run on full frame for Haar)
                            if settings["use_haar_fallback"]:
                                try:
                                    is_drowsy_haar, _ = drowsiness_detector.detect_drowsiness(frame)
                                    fatigue_score = 1.0 if is_drowsy_haar else 0.0
                                except Exception:
                                    fatigue_score = 0.0
                    except Exception as ex_fm:
                        # if face mesh throws, fallback to haar optionally
                        print("FaceMesh error:", ex_fm)
                        if settings["use_haar_fallback"]:
                            try:
                                is_drowsy_haar, _ = drowsiness_detector.detect_drowsiness(frame)
                                fatigue_score = 1.0 if is_drowsy_haar else 0.0
                            except Exception:
                                fatigue_score = 0.0
                else:
                    # not running face mesh this frame - reuse history if available or run cheap haar fallback occasionally
                    if len(ear_history) > 0:
                        avg_ear = float(np.mean(ear_history))
                        fatigue_score = np.clip((0.35 - avg_ear) / 0.25, 0.0, 1.0)
                    else:
                        if settings["use_haar_fallback"] and (frame_idx % (settings["face_skip_frames"] * 5) == 0):
                            try:
                                is_drowsy_haar, _ = drowsiness_detector.detect_drowsiness(frame)
                                fatigue_score = 1.0 if is_drowsy_haar else 0.0
                            except Exception:
                                fatigue_score = 0.0

                # gesture detection (throttled heavy detector)
                gesture_name, gesture_conf = None, 0.0
                do_heavy_gesture = (frame_idx % settings["cnn_throttle_frames"] == 0)
                if do_heavy_gesture:
                    try:
                        # pass full-size frame (or you can pass `small`)
                        gesture_name, gesture_conf = gesture_detector.detect(frame)
                        if gesture_name:
                            last_gesture = (gesture_name, float(gesture_conf))
                            fusion.update_gesture()
                            st.session_state.gesture_history.append((datetime.datetime.now().strftime("%H:%M:%S"), gesture_name, float(gesture_conf)))
                            register_event("gesture", f"{gesture_name}|{gesture_conf:.2f}")
                    except Exception as ex_g:
                        # If heavy detector fails, keep last gesture
                        print("Gesture detect error:", ex_g)
                        gesture_name, gesture_conf = last_gesture
                else:
                    # reuse last detected gesture (cheap)
                    gesture_name, gesture_conf = last_gesture

                decision = fusion.decide(fatigue_score)

                status_emoji = "🟢 SAFE"
                if decision == "STRONG_ALERT":
                    status_emoji = "🔴 DROWSY - STRONG ALERT"
                    register_event("strong_alert", f"fatigue={fatigue_score:.2f}")
                    if settings["voice_alerts"]:
                        threading.Thread(target=speak, args=("Warning! You appear drowsy. Please take a break.",), daemon=True).start()
                        play_alert(ALERT_SOUND)
                elif decision == "MILD_ALERT":
                    status_emoji = "🟠 DROWSY - MILD ALERT"
                    register_event("mild_alert", f"fatigue={fatigue_score:.2f}")
                    if settings["voice_alerts"]:
                        threading.Thread(target=speak, args=("Alert: signs of fatigue detected.",), daemon=True).start()

                # overlay (draw on small annotated frame then scale to display)
                annotated = frame.copy()
                if settings["show_overlays"]:
                    cv2.putText(annotated, f"Fatigue: {fatigue_score:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    if gesture_name:
                        cv2.putText(annotated, f"Gesture: {gesture_name} ({gesture_conf:.2f})", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
                    cv2.putText(annotated, status_emoji, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

                # show frame (Streamlit)
                try:
                    video_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB")
                except Exception:
                    # fallback: show small frame to avoid possible large-image memory issues
                    video_slot.image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), channels="RGB")

                # histories and fps
                st.session_state.prob_history.append(fatigue_score)
                t1 = time.time()
                fps = 1.0 / (t1 - t0 + 1e-8)
                st.session_state.fps_history.append(fps)

                # only update info panel every N frames to reduce UI work
                if (frame_idx - last_info_update) >= settings["ui_update_every"]:
                    info_slot.markdown(f"**Status:** {status_emoji}\n\n**Fatigue:** {fatigue_score:.2f}\n\n**Gesture:** {gesture_name or 'None'} ({gesture_conf:.2f})\n\n**FPS:** {fps:.1f}")
                    last_info_update = frame_idx

                frame_idx += 1

                # throttle loop toward target FPS
                target = max(1, settings["FPS_target"])
                elapsed = time.time() - t0
                sleep_for = max(0.0, (1.0 / target) - elapsed)
                time.sleep(sleep_for)

        except Exception as e:
            st.error(f"Live loop error: {e}")
            st.session_state.running = False
    else:
        st.warning("Live monitor inactive. Use Start to run detection.")

# ---------------------------
# Drowsiness Analytics Tab
# ---------------------------
with tabs[1]:
    st.header("Drowsiness Analytics")
    c1, c2 = st.columns([2,1])
    with c1:
        st.subheader("EAR & Fatigue Over Time")
        plot_line_chart(st.session_state.prob_history, height=300)
    with c2:
        st.subheader("Stats")
        latest = st.session_state.prob_history[-1] if len(st.session_state.prob_history) > 0 else 0.0
        st.markdown(f"- Latest fatigue: **{latest:.2f}**")
        avg_fps = float(np.mean(list(st.session_state.fps_history))) if len(st.session_state.fps_history) > 0 else 0.0
        st.markdown(f"- Avg FPS: **{avg_fps:.1f}**")

# ---------------------------
# Gesture Analytics Tab
# ---------------------------
with tabs[2]:
    st.header("Gesture Analytics")
    st.subheader("Recent Gestures")
    if len(st.session_state.gesture_history) > 0:
        df_g = pd.DataFrame(list(st.session_state.gesture_history)[-200:], columns=["time","gesture","conf"])
        st.dataframe(df_g)
        counts = Counter([g for _, g, _ in st.session_state.gesture_history])
        st.subheader("Counts")
        st.write(dict(counts))
        st.subheader("Confidence Trend")
        confs = [c for _, _, c in st.session_state.gesture_history]
        st.line_chart(pd.DataFrame({"conf": confs}))
    else:
        st.info("No gestures yet")

# ---------------------------
# Events & DB Tab
# ---------------------------
with tabs[3]:
    st.header("Events & Database")
    tab_recent, tab_db = st.tabs(["Recent (UI buffer)", "DB Viewer"])
    with tab_recent:
        st.subheader("Recent Events")
        if len(st.session_state.events) > 0:
            df_ev = pd.DataFrame(st.session_state.events[-500:], columns=["timestamp","event","detail"])
            st.dataframe(df_ev)
        else:
            st.info("No events logged yet")
    with tab_db:
        st.subheader("Database Viewer")
        if st.button("Load last 200 events from DB", key="db_load_200"):
            try:
                df_db = pd.read_sql_query("SELECT * FROM events ORDER BY id DESC LIMIT 200", conn)
                st.dataframe(df_db)
            except Exception as e:
                st.error("DB read error: " + str(e))
        if st.button("Export all events to CSV", key="db_export"):
            try:
                df_all = pd.read_sql_query("SELECT * FROM events ORDER BY id DESC", conn)
                csv = df_all.to_csv(index=False)
                st.download_button("Download CSV", data=csv, file_name="driver_events.csv", mime="text/csv", key="db_download")
            except Exception as e:
                st.error("DB export error: " + str(e))

# ---------------------------
# Training Tab
# ---------------------------
with tabs[4]:
    st.header("Model Training")
    st.write("Train landmark MLP and CNN. Training runs in-process (may freeze UI).")

    with st.expander("Train Landmark MLP (data/landmarks)", expanded=False):
        L_epochs = st.number_input("Landmark epochs", min_value=5, max_value=200, value=30, key="train_landmark_epochs")
        L_batch = st.number_input("Landmark batch size", min_value=8, max_value=256, value=32, key="train_landmark_batch")
        if st.button("Start Landmark Training", key="train_landmark_btn"):
            st.info("Training landmark model...")
            # NOTE: train_landmark_model is defined earlier in original file - keep using it
            try:
                hist = train_landmark_model(data_dir="data/landmarks", epochs=int(L_epochs), batch_size=int(L_batch))
                if hist is not None:
                    st.success("Landmark model trained.")
                    reload_models_action()
            except Exception as e:
                st.error("Training error: " + str(e))

    with st.expander("Train CNN (MobileNetV2) (data/samples)", expanded=False):
        C_epochs = st.number_input("CNN epochs", min_value=1, max_value=100, value=8, key="train_cnn_epochs")
        C_batch = st.number_input("CNN batch", min_value=8, max_value=128, value=16, key="train_cnn_batch")
        if st.button("Start CNN Training", key="train_cnn_btn"):
            st.info("Training CNN model...")
            try:
                hist = train_cnn_model(data_dir="data/samples", epochs=int(C_epochs), batch_size=int(C_batch))
                if hist is not None:
                    st.success("CNN trained.")
                    reload_models_action()
            except Exception as e:
                st.error("Training error: " + str(e))

# ---------------------------
# Settings Tab
# ---------------------------
with tabs[5]:
    st.header("Settings & Tuning")
    col1, col2 = st.columns(2)
    with col1:
        settings["EAR_fatigue_thresh"] = st.slider("EAR fatigue threshold", min_value=0.1, max_value=1.0, value=settings["EAR_fatigue_thresh"], key="settings_ear_thresh")
        settings["EAR_blink_thresh"] = st.slider("EAR blink threshold", min_value=0.05, max_value=0.35, value=settings["EAR_blink_thresh"], key="settings_ear_blink")
        settings["EAR_window_seconds"] = st.number_input("EAR window seconds", min_value=5, max_value=120, value=settings["EAR_window_seconds"], key="settings_ear_window")
    with col2:
        settings["gesture_idle_seconds"] = st.number_input("Gesture idle seconds", min_value=1, max_value=60, value=settings["gesture_idle_seconds"], key="settings_gesture_idle")
        settings["FPS_target"] = st.number_input("Target FPS", min_value=5, max_value=60, value=settings["FPS_target"], key="settings_fps_target")
        settings["voice_alerts"] = st.checkbox("Enable voice alerts", value=settings["voice_alerts"], key="settings_voice_alerts")
        settings["show_overlays"] = st.checkbox("Show overlays on video", value=settings["show_overlays"], key="settings_show_overlays")
        settings["use_haar_fallback"] = st.checkbox("Use Haar fallback if FaceMesh fails", value=settings["use_haar_fallback"], key="settings_use_haar")

    st.markdown("---")
    if st.button("Reload gesture models now", key="settings_reload_models_btn"):
        reload_models_action()
        st.success("Gesture models reloaded.")
    if st.button("Clear in-memory logs", key="settings_clear_logs_btn"):
        clear_in_memory_logs()
        st.success("Cleared UI logs.")
    if st.button("Reset DB (DELETE ALL)", key="settings_reset_db_btn"):
        if st.button("Confirm Reset DB", key="settings_confirm_reset_btn"):
            try:
                conn.execute("DELETE FROM events")
                conn.commit()
                st.success("Database cleared.")
                register_event("db_cleared", "User cleared DB")
            except Exception as e:
                st.error("DB clear error: " + str(e))

# ---------------------------
# Debug Tab
# ---------------------------
with tabs[6]:
    st.header("Debug Tools")
    if st.button("Show sample hand crop (one frame)", key="debug_handcrop_btn"):
        frame = camera.read()
        if frame is not None:
            gesture_name, gesture_conf = gesture_detector.detect(frame)
            import mediapipe as mp
            mp_h = mp.solutions.hands
            hands = mp_h.Hands(static_image_mode=False, max_num_hands=1)
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0].landmark
                h, w = frame.shape[:2]
                xs = [int(p.x * w) for p in lm]
                ys = [int(p.y * h) for p in lm]
                x1, x2 = max(0, min(xs)-10), min(w, max(xs)+10)
                y1, y2 = max(0, min(ys)-10), min(h, max(ys)+10)
                crop = frame[y1:y2, x1:x2]
                st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption="Hand crop")
            else:
                st.info("No hand detected.")
        else:
            st.info("No camera frame available.")
    if st.button("Show FaceMesh landmarks (one frame)", key="debug_facemesh_btn"):
        frame = camera.read()
        if frame is not None and face_mesh is not None:
            res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res and res.multi_face_landmarks:
                annotated = frame.copy()
                for lm in res.multi_face_landmarks:
                    for idx, pt in enumerate(lm.landmark):
                        x, y = int(pt.x*frame.shape[1]), int(pt.y*frame.shape[0])
                        cv2.circle(annotated, (x,y), 1, (0,255,0), -1)
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="FaceMesh")
            else:
                st.info("No face detected.")
        else:
            st.info("No camera frame available or FaceMesh unavailable.")

# ---------------------------
# Global sidebar start/stop actions
# ---------------------------
if start_btn:
    st.session_state.running = True
    register_event("session_start", "Started from sidebar")
if stop_btn:
    st.session_state.running = False
    try:
        camera.stop()
    except:
        pass
    try:
        conn.close()
    except:
        pass
    register_event("session_stop", "Stopped from sidebar")
    st.success("Stopped. Resources released.")

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.caption("Built for mini-project: EAR-based drowsiness, hybrid gesture recognition, event logging, and model training.")
