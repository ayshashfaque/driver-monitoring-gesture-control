"""
Small test script to check webcam access outside Streamlit.
Run in a normal terminal (not inside Streamlit) while venv is active:

& C:/Users/DELL/Desktop/MP/venv/Scripts/Activate.ps1
python test_camera.py

Press 'q' to quit the camera window.
"""
import cv2
import time

for idx in range(0, 4):
    print(f"Trying camera index {idx}...")
    cap = None
    try:
        # Try DirectShow on Windows for reliability
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    except Exception:
        cap = cv2.VideoCapture(idx)

    if not cap or not cap.isOpened():
        print(f"Index {idx}: cannot open")
        continue

    ret, frame = cap.read()
    if not ret:
        print(f"Index {idx}: opened but no frames")
        cap.release()
        continue

    print(f"Index {idx}: success — displaying frame for 2s")
    cv2.imshow(f"Camera {idx}", frame)
    cv2.waitKey(2000)
    cv2.destroyAllWindows()
    cap.release()
    break

print("Done. If no camera worked, check that no other app is using the camera and that Windows privacy settings allow the app to use the camera.")