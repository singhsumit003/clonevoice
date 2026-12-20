import customtkinter as ctk
from tkinter import filedialog, messagebox
import os

import numpy as np
import librosa
import torch
import torch.nn as nn


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000
AUDIO_SECONDS = 3
N_MELS = 128

# Your trained model file
MODEL_PATH = "voice_model.pth"


# ============================================================
# MODEL
# ============================================================

class VoiceCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(64, 1)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model = VoiceCNN().to(device)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find '{MODEL_PATH}'.\n\n"
        "Put voice_model.pth in the same folder as app.py."
    )

try:
    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

except TypeError:
    # For older versions of PyTorch
    state_dict = torch.load(
        MODEL_PATH,
        map_location=device
    )

model.load_state_dict(state_dict)
model.eval()


# ============================================================
# AUDIO PREPROCESSING
# ============================================================

def preprocess_audio(file_path):

    # Load audio
    audio, original_sr = librosa.load(
        file_path,
        sr=None,
        mono=True
    )

    # Resample if necessary
    if original_sr != SAMPLE_RATE:

        audio = librosa.resample(
            audio,
            orig_sr=original_sr,
            target_sr=SAMPLE_RATE
        )

    # Required audio length
    required_length = int(
        SAMPLE_RATE * AUDIO_SECONDS
    )

    # Pad short audio
    if len(audio) < required_length:

        audio = np.pad(
            audio,
            (0, required_length - len(audio))
        )

    # Cut long audio
    else:

        audio = audio[:required_length]

    # Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=1024,
        hop_length=512
    )

    # Convert to dB
    mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # Normalize
    mel = (
        mel - mel.mean()
    ) / (
        mel.std() + 1e-8
    )

    # Convert to tensor
    X = torch.tensor(
        mel,
        dtype=torch.float32
    )

    # Add batch and channel dimensions
    #
    # [mel, time]
    #       ↓
    # [batch, channel, mel, time]
    #
    X = X.unsqueeze(0).unsqueeze(0)

    return X


# ============================================================
# PREDICTION
# ============================================================

def predict_voice(file_path):

    X = preprocess_audio(file_path)

    X = X.to(device)

    model.eval()

    with torch.no_grad():

        output = model(X)

        ai_probability = torch.sigmoid(
            output
        ).item()

    human_probability = 1.0 - ai_probability

    # Class decision
    if ai_probability >= 0.5:

        result = "AI GENERATED VOICE"

        confidence = ai_probability

    else:

        result = "HUMAN VOICE"

        confidence = human_probability

    return (
        result,
        confidence,
        ai_probability,
        human_probability
    )


# ============================================================
# GUI SETUP
# ============================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()

app.title(
    "AI Voice Cloning Detection"
)

app.geometry(
    "800x600"
)

app.resizable(
    False,
    False
)


# ============================================================
# GLOBAL VARIABLE
# ============================================================

selected_file = None


# ============================================================
# SELECT AUDIO
# ============================================================

def select_audio():

    global selected_file

    selected_file = filedialog.askopenfilename(

        title="Select Audio File",

        filetypes=[
            (
                "Audio Files",
                "*.wav *.mp3 *.flac *.ogg *.m4a"
            ),
            (
                "All Files",
                "*.*"
            )
        ]
    )

    if selected_file:

        file_name = os.path.basename(
            selected_file
        )

        selected_label.configure(

            text=f"Selected Audio:\n{file_name}"

        )

        result_label.configure(

            text="Ready to analyze"

        )

        confidence_label.configure(

            text="Confidence: --"

        )

        probability_label.configure(

            text="AI Probability: --"

        )


# ============================================================
# ANALYZE AUDIO
# ============================================================

def analyze_audio():

    if not selected_file:

        messagebox.showwarning(

            "No Audio Selected",

            "Please select an audio file first."

        )

        return

    try:

        analyze_button.configure(

            text="ANALYZING...",

            state="disabled"

        )

        app.update_idletasks()

        # Run your trained model
        result, confidence, ai_probability, human_probability = predict_voice(

            selected_file

        )

        # Show result
        result_label.configure(

            text=f"Result: {result}"

        )

        # Show confidence
        confidence_label.configure(

            text=f"Confidence: {confidence * 100:.2f}%"

        )

        # Show probabilities
        probability_label.configure(

            text=(
                f"AI Probability: "
                f"{ai_probability * 100:.2f}%\n"
                f"Human Probability: "
                f"{human_probability * 100:.2f}%"
            )

        )

    except Exception as e:

        messagebox.showerror(

            "Analysis Error",

            f"Could not analyze the audio.\n\n{e}"

        )

        result_label.configure(

            text="Analysis failed"

        )

    finally:

        analyze_button.configure(

            text="ANALYZE",

            state="normal"

        )


# ============================================================
# TITLE
# ============================================================

title = ctk.CTkLabel(

    app,

    text="AI Voice Cloning Detection",

    font=("Arial", 28, "bold")

)

title.pack(

    pady=(35, 25)

)


# ============================================================
# DEVICE INFORMATION
# ============================================================

device_label = ctk.CTkLabel(

    app,

    text=f"Model device: {device}",

    font=("Arial", 14)

)

device_label.pack(

    pady=(0, 15)

)


# ============================================================
# SELECT BUTTON
# ============================================================

upload_button = ctk.CTkButton(

    app,

    text="Select Audio File",

    width=250,

    height=50,

    command=select_audio

)

upload_button.pack(

    pady=10

)


# ============================================================
# SELECTED FILE LABEL
# ============================================================

selected_label = ctk.CTkLabel(

    app,

    text="No audio selected",

    font=("Arial", 15),

    wraplength=650

)

selected_label.pack(

    pady=15

)


# ============================================================
# ANALYZE BUTTON
# ============================================================

analyze_button = ctk.CTkButton(

    app,

    text="ANALYZE",

    width=250,

    height=50,

    command=analyze_audio

)

analyze_button.pack(

    pady=10

)


# ============================================================
# RESULT
# ============================================================

result_label = ctk.CTkLabel(

    app,

    text="Result will appear here",

    font=("Arial", 22, "bold")

)

result_label.pack(

    pady=(25, 10)

)


# ============================================================
# CONFIDENCE
# ============================================================

confidence_label = ctk.CTkLabel(

    app,

    text="Confidence: --",

    font=("Arial", 19)

)

confidence_label.pack(

    pady=5

)


# ============================================================
# PROBABILITY
# ============================================================

probability_label = ctk.CTkLabel(

    app,

    text="AI Probability: --",

    font=("Arial", 17)

)

probability_label.pack(

    pady=5

)


# ============================================================
# START GUI
# ============================================================

app.mainloop()

#.\.venv\Scripts\python.exe app.py (for run this code)