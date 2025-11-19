import os
import librosa
import numpy as np
import noisereduce as nr
from pydub import AudioSegment
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression  # Import Logistic Regression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten, Dropout
import json
import joblib
import soundfile as sf  # Use soundfile for saving audio files instead of librosa

# Paths
DATASET_PATH = "D:/ML/data"
MODEL_PATH_RF = "random_forest_model.pkl"
MODEL_PATH_MLP = "mlp_model.pkl"
MODEL_PATH_CNN = "cnn_model.h5"
MODEL_PATH_LSTM = "lstm_model.h5"
MODEL_PATH_LR = "logistic_regression_model.pkl"  # Path to save the Logistic Regression model
TEST_AUDIO_PATH = "test_audio.wav"  # Path to save the test audio
LABEL_MAPPING_PATH = "label_mapping.json"  # Path to save label mapping

# Function to convert MP3 to WAV
def convert_to_wav(file_path):
    if file_path.endswith(".mp3"):
        audio = AudioSegment.from_mp3(file_path)
        wav_path = file_path.replace(".mp3", ".wav")
        audio.export(wav_path, format="wav")
        return wav_path
    return file_path

# Noise reduction function
def reduce_noise(audio_data, sr):
    noise_sample = audio_data[:int(sr * 0.5)]  # Using first 0.5 seconds as noise
    reduced_noise = nr.reduce_noise(y=audio_data, sr=sr, y_noise=noise_sample)
    return reduced_noise

# Feature extraction function
def extract_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, duration=3, offset=0.5)
        y_denoised = reduce_noise(y, sr)
        mfcc = librosa.feature.mfcc(y=y_denoised, sr=sr, n_mfcc=13)
        return np.mean(mfcc.T, axis=0)  # Mean of MFCC features
    except Exception as e:
        print(f"Error extracting features from {audio_path}: {e}")
        return None

# Prepare the dataset
X, y, labels = [], [], []
test_audio_saved = False  # To ensure we save only one test audio
for label, speaker in enumerate(os.listdir(DATASET_PATH)):
    speaker_path = os.path.join(DATASET_PATH, speaker)
    if os.path.isdir(speaker_path):
        labels.append(speaker)
        for file in os.listdir(speaker_path):
            file_path = os.path.join(speaker_path, file)
            if file_path.endswith((".wav", ".mp3")):
                file_path = convert_to_wav(file_path)
                features = extract_features(file_path)
                if features is not None:
                    X.append(features)
                    y.append(label)  # Append to the list y

                    # Save one sample as test audio for use in translator.py
                    if not test_audio_saved:
                        y_audio, sr = librosa.load(file_path, duration=3, offset=0.5)
                        sf.write(TEST_AUDIO_PATH, y_audio, sr)  # Save using soundfile.write()
                        test_audio_saved = True

# Convert y to a numpy array after the loop
y = np.array(y)

# Ensure valid data
if len(X) == 0 or len(y) == 0:
    raise ValueError("No valid audio files found.")

# Convert data to numpy arrays
X = np.array(X)

# Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Save label mapping
label_mapping = {i: label for i, label in enumerate(labels)}
with open(LABEL_MAPPING_PATH, "w") as file:
    json.dump(label_mapping, file)
print(f"Label mapping saved to {LABEL_MAPPING_PATH}")

# Encode labels
label_encoder = LabelEncoder()
y_resampled = label_encoder.fit_transform(y_resampled)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Function to evaluate and display metrics
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n=== {model_name} ===")
    print(f"Accuracy: {accuracy:.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

# Logistic Regression Model (Baseline)
print("\nTraining Logistic Regression (Baseline)...")
lr_model = LogisticRegression(max_iter=500, random_state=42)
lr_model.fit(X_train, y_train)
joblib.dump(lr_model, MODEL_PATH_LR)  # Save the model
print(f"Logistic Regression model saved to {MODEL_PATH_LR}")
evaluate_model(lr_model, X_test, y_test, "Logistic Regression")

# Random Forest Model
print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
joblib.dump(rf_model, MODEL_PATH_RF)  # Save the model
print(f"Random Forest model saved to {MODEL_PATH_RF}")
evaluate_model(rf_model, X_test, y_test, "Random Forest")

# Multi-Layer Perceptron (MLP) Model
print("\nTraining MLP Neural Network...")
mlp_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
mlp_model.fit(X_train, y_train)
joblib.dump(mlp_model, MODEL_PATH_MLP)  # Save the model
print(f"MLP model saved to {MODEL_PATH_MLP}")
evaluate_model(mlp_model, X_test, y_test, "MLP Neural Network")

# CNN Model
print("\nTraining CNN Model...")
cnn_model = Sequential([
    Conv1D(64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(pool_size=2),
    Conv1D(128, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(label_encoder.classes_), activation='softmax')
])
cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
cnn_model.fit(X_train.reshape(X_train.shape[0], X_train.shape[1], 1), y_train, epochs=20, batch_size=16, verbose=1)
cnn_model.save(MODEL_PATH_CNN)  # Save the CNN model
print(f"CNN model saved to {MODEL_PATH_CNN}")

# LSTM Model (Optional, can be added for comparison)
print("\nTraining LSTM Model...")
lstm_model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    LSTM(32),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(label_encoder.classes_), activation='softmax')
])
lstm_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
lstm_model.fit(X_train.reshape(X_train.shape[0], X_train.shape[1], 1), y_train, epochs=20, batch_size=16, verbose=1)
lstm_model.save(MODEL_PATH_LSTM)  # Save the LSTM model
print(f"LSTM model saved to {MODEL_PATH_LSTM}")

print(f"Test audio saved to {TEST_AUDIO_PATH}")
