# Echosee: AI Assistant for the Deaf & Hard of Hearing

Echosee is a real-time AI application designed to provide auditory awareness and visual speech recognition for users with hearing impairments.

## 🚀 Features
- **Real-Time Sound Recognition:** Uses **YAMNet (TensorFlow Lite)** to identify environmental sounds (Sirens, Alarms, Speech, Animals) with >90% accuracy.
- **Visual Alerts:** Provides text-based feedback for detected safety hazards.
- **Face & Lip Tracking:** utilizes OpenCV Haar Cascades for localized mouth region of interest (ROI) extraction (Preparing for LipNet integration).
- **Optimized for CPU:** Runs efficiently on standard consumer hardware using TFLite.

## 🛠️ Tech Stack
- **Language:** Python 3.9
- **AI/ML:** TensorFlow Lite, NumPy
- **Computer Vision:** OpenCV
- **Audio Processing:** SoundDevice, Librosa

## 📦 Setup
1. Clone the repo.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the app: `python main_app.py`