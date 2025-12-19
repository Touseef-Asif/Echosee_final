import threading
import queue
import time
import csv
import os
import numpy as np

# Custom Modules Import
from model_loader import load_yamnet_model, load_seldnet_model, load_lipnet_model
from audio_processing import start_audio_stream
from video_processing import start_video_stream

# --- 1. Class Map Loading (Audio Labels) ---
class_names = []
csv_path = os.path.join(os.path.dirname(__file__), 'models', 'yamnet_class_map.csv')

# Attempt to load the labels
if os.path.exists(csv_path):
    try:
        with open(csv_path) as csvfile:
            reader = csv.reader(csvfile)
            next(reader) # Skip header
            for row in reader:
                class_names.append(row[2]) # Get the display name
        print(f"INFO: Successfully loaded {len(class_names)} sound classes.")
    except Exception as e:
        print(f"Warning: Error reading CSV file ({e}).")
else:
    print(f"Warning: CSV file not found at {csv_path}. Alerts will show ID numbers only.")

# --- Real AI Logic Functions ---

def process_audio_for_alerts(audio_chunk, interpreter):
    """
    Runs the YAMNet AI to detect what sound is playing.
    """
    # 1. Prepare Data
    # Flatten to 1D array of float32
    waveform = audio_chunk.flatten().astype(np.float32)

    # 2. Get Input/Output Details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Send the 1D array the model expects
    interpreter.set_tensor(input_details[0]['index'], waveform)
    
    # 3. Run Inference
    interpreter.invoke()
    
    # 4. Get Output
    scores = interpreter.get_tensor(output_details[0]['index'])
    
    # 5. Find Top Result
    prediction_index = scores.argmax()
    confidence = scores[0][prediction_index] 

    # Only show result if AI is 30% confident
    if confidence > 0.3:
        if class_names and prediction_index < len(class_names):
            sound_name = class_names[prediction_index]
        else:
            sound_name = f"Sound ID {prediction_index}"
            
        return f"{sound_name} ({int(confidence * 100)}%)"
            
    return None

def audio_thread_worker(yamnet_model, seldnet_model, alert_queue):
    """Handles the Audio Stream."""
    
    def audio_callback_handler(indata, frames, time, status):
        if status:
            print(f"Stream Status: {status}")
            
        # --- Run YAMNet (Sound Classification) ---
        try:
            alert = process_audio_for_alerts(indata, yamnet_model)
            if alert:
                alert_queue.put(f"🎤 HEARD: {alert}")
        except Exception as e:
            print(f"Processing Error: {e}")

    # Start the stream
    stream = start_audio_stream(audio_callback_handler)
    
    # Keep thread alive while system is running
    if stream:
        while running:
            time.sleep(1) 
        stream.close()

def video_thread_worker(lipnet_model, lip_reading_queue, alert_queue):
    """
    Handles the Video Stream (Lip Reading).
    """
    try:
        # This calls the function in video_processing.py
        # It opens the camera, finds the face, and shows the windows
        start_video_stream(lip_reading_queue)
    except Exception as e:
        print(f"Video Thread Error: {e}")

def main():
    global running
    running = True
    
    print("--- EchoSee AI System Starting ---")

    # 1. Load Models
    yamnet = load_yamnet_model()
    
    if not yamnet:
        print("CRITICAL ERROR: YAMNet model failed to load. Exiting.")
        return

    # 2. Queues
    alert_queue = queue.Queue()
    lip_reading_queue = queue.Queue() # Create queue for lip frames

    # 3. Start Threads
    
    # Audio Thread
    audio_thread = threading.Thread(target=audio_thread_worker, args=(yamnet, None, alert_queue))
    audio_thread.start()
    
    # Video Thread (Now ENABLED)
    video_thread = threading.Thread(target=video_thread_worker, args=(None, lip_reading_queue, alert_queue)) 
    video_thread.start()
    
    # 4. Main Loop (Printer)
    print("\nSystem running. Waiting for sounds... (Play a siren or clap!)")
    print("Video Window should open shortly.")
    print("Press Ctrl+C to stop.\n")
    
    try:
        while running:
            if not alert_queue.empty():
                message = alert_queue.get()
                print(f"[{time.strftime('%H:%M:%S')}] {message}")
            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nStopping system...")
        running = False
    
    # Wait for threads to finish
    audio_thread.join()
    video_thread.join()
    print("--- EchoSee AI System Stopped ---")

if __name__ == "__main__":
    main()