import cv2
import time
import numpy as np
import os

def start_video_stream(lip_reading_queue):
    """
    Captures video, detects lips, and buffers them for the AI.
    """
    # 1. Start Camera
    cap = cv2.VideoCapture(0) # 0 is usually the default laptop camera
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # 2. Load Face Detector (Haar Cascade is built-in to OpenCV)
    # We use this to find the face first, then estimate mouth position
    face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    
    print("Video stream started. Looking for faces...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert to Grayscale (AI prefers black & white for shape detection)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 3. Detect Face
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces:
            # Draw Blue Box around Face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # 4. MATH: Estimate Mouth Location
            # The mouth is usually in the bottom half of the face (0.5 to 0.9)
            # and centered horizontally.
            mouth_y = int(y + 0.5 * h)
            mouth_h = int(h * 0.4) # Mouth is about 40% of face height
            mouth_x = int(x + 0.2 * w)
            mouth_w = int(w * 0.6) # Mouth is about 60% of face width
            
            # 5. Crop the Mouth (Region of Interest)
            mouth_img = gray[mouth_y:mouth_y+mouth_h, mouth_x:mouth_x+mouth_w]
            
            # 6. Pre-process for LipNet (Resize to standard 100x50)
            try:
                mouth_processed = cv2.resize(mouth_img, (100, 50))
                
                # Draw Green Box around Mouth
                cv2.rectangle(frame, (mouth_x, mouth_y), (mouth_x+mouth_w, mouth_y+mouth_h), (0, 255, 0), 2)
                
                # Show the AI's view (The tiny cropped mouth)
                cv2.imshow('AI Input (Mouth)', mouth_processed)
                
                # Add to queue (This is where we will eventually send 75 frames to LipNet)
                # lip_reading_queue.put(mouth_processed) 
                
            except Exception as e:
                # Sometimes the crop fails if face is too close/far
                pass

        # Show the main feed
        cv2.imshow('Echosee Vision (Deaf Assist)', frame)
        
        # Press 'q' to quit manually if needed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
        time.sleep(0.01) # Save CPU

    cap.release()
    cv2.destroyAllWindows()