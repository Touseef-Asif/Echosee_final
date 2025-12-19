import sounddevice as sd
import numpy as np

# Configuration
SAMPLE_RATE = 16000 
# YAMNet requires exactly 15600 samples (0.975 seconds)
BLOCK_SIZE = 15600  
CHANNELS = 1  # Mono microphone

def start_audio_stream(callback):
    """
    Starts the microphone stream with the specific size YAMNet needs.
    """
    print(f"Starting audio stream at {SAMPLE_RATE} Hz with Block Size {BLOCK_SIZE}...")
    try:
        stream = sd.InputStream(
            device=1,               # <--- Make sure this is YOUR Mic ID (from check_device)
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=CHANNELS,
            dtype='float32',
            callback=callback 
        )
        stream.start()
        return stream
    except Exception as e:
        print(f"Audio stream error: {e}")
        print("Tip: Run 'python -m sounddevice' to check your device ID.")
        return None