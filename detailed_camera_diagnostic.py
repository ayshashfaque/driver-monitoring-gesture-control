"""
Detailed camera diagnostic script.
Run in a separate terminal (NOT in Streamlit) to diagnose camera access issues.

Usage:
& C:/Users/DELL/Desktop/MP/venv/Scripts/Activate.ps1
python detailed_camera_diagnostic.py
"""
import cv2
import sys
import platform

print(f"Python version: {sys.version}")
print(f"Platform: {platform.system()} {platform.release()}")
print(f"OpenCV version: {cv2.__version__}")
print()

# Test 1: Direct cv2.VideoCapture with default backend
print("=" * 60)
print("Test 1: Direct cv2.VideoCapture (indices 0-3)")
print("=" * 60)
for idx in range(0, 4):
    print(f"\nIndex {idx}:")
    try:
        cap = cv2.VideoCapture(idx)
        print(f"  isOpened(): {cap.isOpened()}")
        if cap.isOpened():
            ret, frame = cap.read()
            print(f"  read() returned: {ret}")
            if ret:
                print(f"  Frame shape: {frame.shape}")
        cap.release()
    except Exception as e:
        print(f"  Exception: {e}")

# Test 2: Try DirectShow backend (Windows)
print("\n" + "=" * 60)
print("Test 2: DirectShow backend (Windows only)")
print("=" * 60)
if platform.system() == 'Windows':
    for idx in range(0, 4):
        print(f"\nIndex {idx} with CAP_DSHOW:")
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            print(f"  isOpened(): {cap.isOpened()}")
            if cap.isOpened():
                ret, frame = cap.read()
                print(f"  read() returned: {ret}")
                if ret:
                    print(f"  Frame shape: {frame.shape}")
            cap.release()
        except Exception as e:
            print(f"  Exception: {e}")
else:
    print("Not on Windows, skipping DirectShow tests.")

# Test 3: Check if any other process is using camera
print("\n" + "=" * 60)
print("Test 3: System resource check")
print("=" * 60)
print("If all indices fail, likely causes:")
print("  - Camera is in use by another application (Zoom, Teams, browser, etc.)")
print("  - Camera driver is not installed or is broken")
print("  - Windows privacy settings block desktop app access to camera")
print("  - USB camera is disconnected or offline")
print()
print("Actions to try:")
print("  1. Close Zoom, Teams, Windows Camera app, and any browsers using camera")
print("  2. Check Windows Settings > Privacy & security > Camera:")
print("     - 'Allow apps to access your camera' should be ON")
print("     - 'Allow desktop apps to access your camera' should be ON")
print("  3. Reboot your computer (releases stuck drivers)")
print("  4. Update or reinstall camera driver via Device Manager")
print()

# Test 4: Try setting resolution/FPS explicitly
print("=" * 60)
print("Test 4: With explicit resolution and FPS")
print("=" * 60)
for idx in range(0, 4):
    print(f"\nIndex {idx} with 640x480@30fps:")
    try:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if platform.system() == 'Windows' else cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        print(f"  isOpened(): {cap.isOpened()}")
        if cap.isOpened():
            ret, frame = cap.read()
            print(f"  read() returned: {ret}")
            w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"  Actual resolution: {w}x{h}, FPS: {fps}")
        cap.release()
    except Exception as e:
        print(f"  Exception: {e}")

print("\n" + "=" * 60)
print("Diagnostic complete. Review results above and take corrective actions.")
print("=" * 60)
