import os
import urllib.request

# Define paths
base_dir = os.path.dirname(__file__)
models_dir = os.path.join(base_dir, "models")
model_path = os.path.join(models_dir, "yamnet.tflite")

# Official YAMNet TFLite URL
url = "https://storage.googleapis.com/tfhub-lite-models/google/yamnet/classification/tflite/1.tflite"

def download_yamnet():
    # Create models directory if it doesn't exist
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        print(f"Created directory: {models_dir}")

    print(f"Downloading YAMNet model to {model_path}...")
    
    try:
        # TRICK: Add a header so Google thinks we are a Chrome browser
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')]
        urllib.request.install_opener(opener)
        
        # Now download
        urllib.request.urlretrieve(url, model_path)
        print("Download successful! You can now run main_app.py")
        
    except Exception as e:
        print(f"Failed to download: {e}")

if __name__ == "__main__":
    download_yamnet()