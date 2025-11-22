import cv2
from utils.drowsiness_mp import DrowsinessDetectorMP

def test_drowsiness_detection():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Initialize drowsiness detector with default settings
    detector = DrowsinessDetectorMP(consecutive_frames=20)
    
    print("Testing drowsiness detection...")
    print("Press 'q' to quit")
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        # Detect drowsiness
        try:
            is_drowsy, annotated_frame = detector.detect_drowsiness(frame)
        except Exception as e:
            print("Detection error:", e)
            is_drowsy = False
            annotated_frame = frame.copy()
        
        # Add status text
        status = "ALERT" if is_drowsy else "Normal"
        cv2.putText(annotated_frame, f"Status: {status}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 255, 0) if not is_drowsy else (0, 0, 255), 2)
        
        # Show the frame
        cv2.imshow('Drowsiness Detection Test', annotated_frame)
        
        # Break loop on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_drowsiness_detection()
