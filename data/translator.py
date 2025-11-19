import os
import json
import librosa
import numpy as np
import noisereduce as nr
import joblib
import threading
import speech_recognition as sr
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score
from gtts import gTTS
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.spinner import Spinner
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.properties import StringProperty
from tensorflow.keras.models import load_model
from deep_translator import GoogleTranslator
 
# Constants
CONFIG_FILE = "config.json"
AUDIO_DURATION = 3
MODEL_PATH_RF = "random_forest_model.pkl"
MODEL_PATH_MLP = "mlp_model.pkl"
MODEL_PATH_CNN = "cnn_model.h5"
 
# Load Models
if os.path.exists(MODEL_PATH_RF):
    rf_model = joblib.load(MODEL_PATH_RF)
else:
    raise FileNotFoundError("Random Forest model not found.")
 
if os.path.exists(MODEL_PATH_MLP):
    mlp_model = joblib.load(MODEL_PATH_MLP)
else:
    raise FileNotFoundError("MLP model not found.")
 
if os.path.exists(MODEL_PATH_CNN):
    cnn_model = load_model(MODEL_PATH_CNN)
else:
    raise FileNotFoundError("CNN model not found.")
 
# Persistent Settings
def save_preferences(language):
    """Save user preferences."""
    config = {"language": language}
    with open(CONFIG_FILE, 'w') as file:
        json.dump(config, file)
 
def load_preferences():
    """Load user preferences."""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r') as file:
            return json.load(file)
    return {"language": "en"}  # Default
 
# Noise Reduction
def reduce_noise(audio_path):
    """Reduce noise in an audio file."""
    y, sr = librosa.load(audio_path, duration=AUDIO_DURATION)
    noise_sample = y[:int(sr * 0.5)]  # First 0.5 seconds as noise
    reduced_noise = nr.reduce_noise(y=y, sr=sr, y_noise=noise_sample)
    return reduced_noise, sr
 
# Feature Extraction
def extract_features(audio_path):
    """Extract MFCC features from an audio file."""
    try:
        y, sr = librosa.load(audio_path, duration=3, offset=0.5)
        y_denoised = reduce_noise(audio_path)[0]
        mfcc = librosa.feature.mfcc(y=y_denoised, sr=sr, n_mfcc=13)
        return np.mean(mfcc.T, axis=0)
    except Exception as e:
        print(f"Error extracting features from {audio_path}: {e}")
        return None
 
# Text-to-Speech
def google_tts(text, language='en'):
    """Convert text to speech using Google TTS."""
    tts = gTTS(text=text, lang=language)
    tts.save("output.mp3")
    os.system("start output.mp3")  # For Windows; use "open" for macOS or "xdg-open" for Linux
 
# Speech Recognition
def recognize_speech():
    """Capture speech input and return recognized text."""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Adjusting for background noise. Please wait...")
        recognizer.adjust_for_ambient_noise(source)
        print("Listening...")
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            recognized_text = recognizer.recognize_google(audio)
            return recognized_text, audio
        except sr.UnknownValueError:
            print("Could not understand the audio.")
            return "", None
        except sr.RequestError as e:
            print(f"Speech recognition error: {e}")
            return "", None
 
# GUI App Class
class TranslatorApp(BoxLayout):
    target_language = StringProperty("en")
 
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.orientation = 'vertical'
 
        # Load Preferences
        preferences = load_preferences()
        self.target_language = preferences.get("language", "en")
 
        # Input Section
        self.add_widget(Label(text="Enter Text or Speak", font_size=20))
        self.input_text = TextInput(hint_text="Enter text here", multiline=False, size_hint=(1, 0.2))
        self.add_widget(self.input_text)
 
        # Language Selector
        self.language_spinner = Spinner(
            text=self.target_language,
            values=("en", "es", "fr", "de", "hi", "zh-cn", "ja"),
            size_hint=(1, 0.2)
        )
        self.language_spinner.bind(text=self.on_language_change)
        self.add_widget(self.language_spinner)
 
        # Buttons
        button_layout = BoxLayout(orientation='horizontal', size_hint=(1, 0.2))
        self.translate_button = Button(text="Translate and Speak")
        self.translate_button.bind(on_press=self.translate_and_speak)
        button_layout.add_widget(self.translate_button)
 
        self.speech_button = Button(text="Speak Input")
        self.speech_button.bind(on_press=self.speech_input)
        button_layout.add_widget(self.speech_button)
 
        self.add_widget(button_layout)
 
        # Output Section
        self.output_label = Label(text="Translated Text will appear here", size_hint=(1, 0.4))
        self.add_widget(self.output_label)
 
    def on_language_change(self, spinner, text):
        """Update target language on spinner change."""
        self.target_language = text
        save_preferences(self.target_language)
 
    def translate_and_speak(self, instance):
        """Translate input text and play TTS."""
        text = self.input_text.text
        if not text:
            self.output_label.text = "Please enter text to translate."
            return
        try:
            translated_text = GoogleTranslator(source='auto', target=self.target_language).translate(text)
            self.output_label.text = translated_text
            threading.Thread(target=google_tts, args=(translated_text, self.target_language)).start()
        except Exception as e:
            self.output_label.text = f"Error: {e}"
 
    def speech_input(self, instance):
        """Capture speech input, verify speaker, and translate."""
        recognized_text, audio = recognize_speech()
        if recognized_text and audio:
            audio_path = "temp_audio.wav"
            with open(audio_path, "wb") as f:
                f.write(audio.get_wav_data())
 
            # Extract features
            features = extract_features(audio_path)
            if features is not None:
                features = np.expand_dims(features, axis=0).reshape(1, -1)
 
                rf_pred = rf_model.predict(features)[0]
                mlp_pred = mlp_model.predict(features)[0]
                cnn_pred = np.argmax(cnn_model.predict(features.reshape(1, features.shape[1], 1)), axis=1)[0]
 
                result = f"RF: Speaker {rf_pred}, MLP: Speaker {mlp_pred}, CNN: Speaker {cnn_pred}"
                self.output_label.text = f"Predictions:\n{result}\nText: {recognized_text}"
            else:
                self.output_label.text = "Error extracting features for speaker verification."
 
            self.input_text.text = recognized_text
            self.translate_and_speak(instance)
        else:
            self.output_label.text = "Speech not recognized. Please try again."
 
# Main App
class MainApp(App):
    def build(self):
        return TranslatorApp()
 
if __name__ == "__main__":
    MainApp().run()