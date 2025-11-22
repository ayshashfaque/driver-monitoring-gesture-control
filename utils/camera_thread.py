import cv2
import threading
import time

class CameraThread:
    def __init__(self, src=0):
        self.src = src
        self.cap = cv2.VideoCapture(src)
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.update, daemon=True)

        # Ensure camera opened
        if not self.cap.isOpened():
            print("❌ CAMERA ERROR: Could not open camera")

    def start(self):
        self.thread.start()

    def update(self):
        retry_count = 0
        while self.running:
            ret, frame = self.cap.read()

            if ret and frame is not None:
                with self.lock:
                    self.frame = frame
                retry_count = 0

            else:
                retry_count += 1
                print(f"⚠️ Camera read returned None (retry {retry_count})")

                # Try reconnecting after multiple failures
                if retry_count >= 20:
                    print("🔄 Reinitializing camera...")
                    self.cap.release()
                    time.sleep(0.3)
                    self.cap = cv2.VideoCapture(self.src)
                    retry_count = 0

                time.sleep(0.05)

    def read(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def stop(self):
        self.running = False
        time.sleep(0.1)
        if self.cap.isOpened():
            self.cap.release()
