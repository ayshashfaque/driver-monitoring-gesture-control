import threading
import time
import copy

class InferenceWorker:
    """Background worker to run gesture inference without blocking the main loop.

    Usage:
        worker = InferenceWorker(gesture_recognizer)
        worker.start()
        worker.submit(frame)
        name, conf, annotated = worker.get_last_result()
        worker.stop()
    """
    def __init__(self, recognizer, poll_interval=0.01):
        self.recognizer = recognizer
        self.poll_interval = poll_interval
        self.thread = None
        self.stopped = True
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0
        self.last_processed_id = 0
        # last_result: (name, conf, annotated_frame)
        self.last_result = ("Unknown", 0.0, None)

    def start(self):
        if not self.stopped:
            return self
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        while not self.stopped:
            frame = None
            fid = None
            with self.lock:
                if self.latest_frame is not None and self.frame_id > self.last_processed_id:
                    # take a snapshot of latest frame
                    frame = self.latest_frame.copy()
                    fid = self.frame_id
            if frame is None:
                time.sleep(self.poll_interval)
                continue

            try:
                name, conf, annotated = self.recognizer.predict_gesture(frame)
            except Exception as e:
                # keep previous result on error
                name, conf, annotated = ("Unknown", 0.0, frame)

            with self.lock:
                self.last_result = (name if name is not None else "Unknown", conf, annotated)
                self.last_processed_id = fid

    def submit(self, frame):
        with self.lock:
            self.frame_id += 1
            # store a copy to avoid external mutation
            self.latest_frame = frame.copy()

    def get_last_result(self):
        with self.lock:
            return self.last_result

    def stop(self, timeout=1.0):
        self.stopped = True
        if self.thread is not None:
            self.thread.join(timeout)
