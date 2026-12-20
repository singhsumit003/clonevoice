import customtkinter as ctk
import sounddevice as sd
import numpy as np
import librosa
import torch
import torch.nn as nn
import threading
import time


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 16000
AUDIO_SECONDS = 3
UPDATE_SECONDS = 0.5
N_MELS = 128

MODEL_PATH = "voice_model.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MODEL
# ============================================================

class VoiceCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(64, 1)


    def forward(self, x):

        x = self.features(x)

        x = x.view(
            x.size(0),
            -1
        )

        return self.classifier(x)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading model...")

model = VoiceCNN()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()

print("Model loaded.")
print("Device:", DEVICE)


# ============================================================
# AUDIO BUFFER
# ============================================================

audio_buffer = np.array(
    [],
    dtype=np.float32
)

buffer_lock = threading.Lock()

running = False
stream = None


# ============================================================
# AUDIO CALLBACK
# ============================================================

def audio_callback(indata, frames, time_info, status):

    global audio_buffer

    if status:
        print("Audio:", status)

    new_audio = indata[:, 0].copy()

    with buffer_lock:

        audio_buffer = np.concatenate(
            (
                audio_buffer,
                new_audio
            )
        )


# ============================================================
# PREPROCESSING
# ============================================================

def audio_to_tensor(audio):

    target_length = (
        SAMPLE_RATE *
        AUDIO_SECONDS
    )

    # Pad if necessary
    if len(audio) < target_length:

        audio = np.pad(
            audio,
            (
                0,
                target_length - len(audio)
            )
        )

    # Keep exactly 3 seconds
    else:

        audio = audio[:target_length]


    # Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=1024,
        hop_length=512,
        power=2.0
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


    # Tensor
    tensor = torch.tensor(
        mel,
        dtype=torch.float32
    )


    tensor = tensor.unsqueeze(0)
    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)


# ============================================================
# PREDICTION
# ============================================================

def predict_audio(audio):

    tensor = audio_to_tensor(audio)

    with torch.no_grad():

        output = model(tensor)

        probability = torch.sigmoid(
            output
        ).item()


    if probability >= 0.5:

        result = "AI GENERATED VOICE"
        confidence = probability

    else:

        result = "HUMAN VOICE"
        confidence = 1 - probability


    return (
        result,
        confidence,
        probability
    )


# ============================================================
# LIVE ANALYSIS
# ============================================================

def analysis_loop():

    global audio_buffer

    required_samples = (
        SAMPLE_RATE *
        AUDIO_SECONDS
    )

    update_samples = int(
        SAMPLE_RATE *
        UPDATE_SECONDS
    )


    # Wait until we have first 3 seconds
    while running:

        with buffer_lock:

            current_length = len(
                audio_buffer
            )

        if current_length >= required_samples:
            break

        time.sleep(0.05)


    # Continuous analysis
    while running:

        with buffer_lock:

            if len(audio_buffer) >= required_samples:

                # IMPORTANT:
                # Take latest 3 seconds
                chunk = audio_buffer[
                    -required_samples:
                ].copy()

                # Remove only 0.5 second
                # This creates overlapping windows
                audio_buffer = audio_buffer[
                    update_samples:
                ]

            else:

                chunk = None


        if chunk is not None:

            try:

                (
                    result,
                    confidence,
                    ai_probability
                ) = predict_audio(chunk)


                human_probability = (
                    1 - ai_probability
                )


                # Send result to GUI
                app.after(
                    0,
                    update_result,
                    result,
                    confidence,
                    ai_probability,
                    human_probability
                )


            except Exception as e:

                print(
                    "Prediction error:",
                    e
                )


        time.sleep(
            UPDATE_SECONDS
        )


# ============================================================
# UPDATE GUI
# ============================================================

def update_result(
    result,
    confidence,
    ai_probability,
    human_probability
):

    result_label.configure(
        text=result
    )


    confidence_label.configure(
        text=f"Confidence: {confidence * 100:.1f}%"
    )


    ai_label.configure(
        text=f"AI Probability: {ai_probability * 100:.1f}%"
    )


    human_label.configure(
        text=f"Human Probability: {human_probability * 100:.1f}%"
    )


    # Update probability bar
    ai_progress.set(
        ai_probability
    )


    # Update numeric percentage
    ai_percent_label.configure(
        text=f"{ai_probability * 100:.1f}%"
    )


# ============================================================
# START ANALYSIS
# ============================================================

def start_analysis():

    global running
    global stream
    global audio_buffer


    if running:
        return


    # Clear old audio
    with buffer_lock:

        audio_buffer = np.array(
            [],
            dtype=np.float32
        )


    running = True


    status_label.configure(
        text="● LIVE ANALYSIS RUNNING"
    )


    result_label.configure(
        text="Listening..."
    )


    confidence_label.configure(
        text="Confidence: --"
    )


    ai_label.configure(
        text="AI Probability: --"
    )


    human_label.configure(
        text="Human Probability: --"
    )


    ai_progress.set(0.5)

    ai_percent_label.configure(
        text="--"
    )


    try:

        stream = sd.InputStream(

            samplerate=SAMPLE_RATE,

            channels=1,

            dtype="float32",

            blocksize=1600,

            callback=audio_callback
        )

        stream.start()


        thread = threading.Thread(
            target=analysis_loop,
            daemon=True
        )

        thread.start()


    except Exception as e:

        running = False

        print(
            "Microphone error:",
            e
        )

        status_label.configure(
            text="● MICROPHONE ERROR"
        )


# ============================================================
# STOP ANALYSIS
# ============================================================

def stop_analysis():

    global running
    global stream


    running = False


    if stream is not None:

        try:

            stream.stop()
            stream.close()

        except Exception:
            pass

        stream = None


    status_label.configure(
        text="● ANALYSIS STOPPED"
    )


    result_label.configure(
        text="Press START to analyze"
    )


    confidence_label.configure(
        text="Confidence: --"
    )


    ai_label.configure(
        text="AI Probability: --"
    )


    human_label.configure(
        text="Human Probability: --"
    )


    ai_progress.set(0.5)

    ai_percent_label.configure(
        text="--"
    )


# ============================================================
# GUI
# ============================================================

ctk.set_appearance_mode("dark")

ctk.set_default_color_theme("blue")


app = ctk.CTk()

app.title(
    "Live AI Voice Cloning Detection"
)

app.geometry(
    "850x700"
)


# ============================================================
# TITLE
# ============================================================

title_label = ctk.CTkLabel(

    app,

    text="LIVE AI VOICE CLONING DETECTION",

    font=(
        "Arial",
        28,
        "bold"
    )
)

title_label.pack(
    pady=(35, 10)
)


# ============================================================
# STATUS
# ============================================================

status_label = ctk.CTkLabel(

    app,

    text="● ANALYSIS STOPPED",

    font=(
        "Arial",
        18
    )
)

status_label.pack(
    pady=10
)


# ============================================================
# RESULT
# ============================================================

result_label = ctk.CTkLabel(

    app,

    text="Press START to analyze",

    font=(
        "Arial",
        30,
        "bold"
    )
)

result_label.pack(
    pady=35
)


# ============================================================
# CONFIDENCE
# ============================================================

confidence_label = ctk.CTkLabel(

    app,

    text="Confidence: --",

    font=(
        "Arial",
        20
    )
)

confidence_label.pack(
    pady=8
)


# ============================================================
# AI PROBABILITY
# ============================================================

ai_label = ctk.CTkLabel(

    app,

    text="AI Probability: --",

    font=(
        "Arial",
        18
    )
)

ai_label.pack(
    pady=8
)


# ============================================================
# HUMAN PROBABILITY
# ============================================================

human_label = ctk.CTkLabel(

    app,

    text="Human Probability: --",

    font=(
        "Arial",
        18
    )
)

human_label.pack(
    pady=8
)


# ============================================================
# PROBABILITY BAR
# ============================================================

bar_frame = ctk.CTkFrame(
    app
)

bar_frame.pack(
    pady=20,
    padx=60,
    fill="x"
)


bar_title = ctk.CTkLabel(

    bar_frame,

    text="AI Probability",

    font=(
        "Arial",
        16,
        "bold"
    )
)

bar_title.pack(
    pady=(15, 5)
)


ai_progress = ctk.CTkProgressBar(

    bar_frame,

    width=600,

    height=25
)

ai_progress.pack(
    pady=10
)

ai_progress.set(0.5)


ai_percent_label = ctk.CTkLabel(

    bar_frame,

    text="--",

    font=(
        "Arial",
        16
    )
)

ai_percent_label.pack(
    pady=(0, 15)
)


# ============================================================
# BUTTONS
# ============================================================

button_frame = ctk.CTkFrame(
    app
)

button_frame.pack(
    pady=30
)


start_button = ctk.CTkButton(

    button_frame,

    text="START ANALYSIS",

    width=220,

    height=55,

    command=start_analysis
)

start_button.grid(
    row=0,
    column=0,
    padx=15
)


stop_button = ctk.CTkButton(

    button_frame,

    text="STOP ANALYSIS",

    width=220,

    height=55,

    command=stop_analysis
)

stop_button.grid(
    row=0,
    column=1,
    padx=15
)


# ============================================================
# START GUI
# ============================================================

app.mainloop()