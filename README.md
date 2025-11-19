🎧 Real-Time Language Translator with Speaker Verification

A Machine Learning project combining audio processing, speaker recognition, translation, and text-to-speech.

This project demonstrates how traditional machine learning, deep learning, audio processing, and user-interface engineering can be combined to build a real-time speech-to-speech translator with speaker verification.

It performs four major tasks:

Preprocess and clean raw audio

Train multiple ML models to classify speakers

Recognize speech and translate it in real time

Convert translated text to speech, with a simple GUI built in Kivy

🚀 Features
🎤 1. Audio Preprocessing

Converts .mp3 files to .wav

Uses noise reduction (noisereduce)

Extracts MFCC features using Librosa

Normalizes features with StandardScaler

Handles class imbalance using SMOTE

🧠 2. Machine Learning Models

The train.py script trains and evaluates multiple models:

✔ Logistic Regression (baseline)
✔ Random Forest
✔ Multi-Layer Perceptron (Sklearn)
✔ Convolutional Neural Network (Keras)
✔ LSTM Model (Keras)

Each model is trained on MFCC features derived from your dataset and saved for later inference.

Models are exported as:

random_forest_model.pkl
mlp_model.pkl
cnn_model.h5
lstm_model.h5
logistic_regression_model.pkl


A label mapping is also saved:

label_mapping.json

🔍 3. Real-Time Speaker Verification

When the user speaks:

Audio is recorded using speech_recognition

Features are extracted from the live sample

Logistic Regression, Random Forest, MLP, and CNN models all generate predictions

The system shows a comparison of each model’s output

This demonstrates how ML models behave differently on the same input.

🌍 4. Speech Recognition + Language Translation

Speech is recognized using Google Speech Recognition

Text is translated via GoogleTranslator from deep_translator

Translated text is shown in the GUI

The translated text is then converted to audio using Google Text-to-Speech (gTTS)

🖥️ 5. GUI Application (Kivy)

The GUI allows:

Manual text input

Speech-to-text input

Selecting target language (English, Spanish, French, German, Hindi, Chinese, Japanese)

Hearing the translated output

Persisting user language preferences across sessions

🧩 Project Structure
├── train.py                 # Trains ML models for speaker recognition
├── translator.py            # Kivy GUI app for translation + speaker verification
├── random_forest_model.pkl
├── mlp_model.pkl
├── cnn_model.h5
├── lstm_model.h5
├── logistic_regression_model.pkl
├── label_mapping.json
├── output.mp3               # TTS output
├── test_audio.wav           # Saved test audio sample
└── data/                    # Dataset containing speaker folders with audio

📚 How It Works — Step by Step
Training Pipeline (train.py)
Load audio dataset (/data/<speaker_name>/file.wav)
Convert MP3 → WAV
Denoise audio sample
Extract MFCC features
Normalize & oversample with SMOTE

Train:

Logistic Regression
Random Forest
MLP
CNN
LSTM
Save models + label mappings
Real-Time Pipeline (translator.py)
User speaks or enters text
Speech is converted to text
Speaker identification models classify speaker ID
Text is translated into a selected target language
TTS generates spoken audio output
GUI displays everything in real time

🔧 Tech Stack
Machine Learning
Scikit-Learn
TensorFlow / Keras
SMOTE (imbalanced-learn)
Librosa (MFCC extraction)
Audio & Speech
SpeechRecognition
gTTS
Pydub
SoundFile
Noisereduce
GUI
Kivy (Python UI framework)

Other

NumPy
Pandas
Joblib
JSON
