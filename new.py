import os, time, threading
from collections import deque
from datetime import datetime
import customtkinter as ctk
from tkinter import filedialog, messagebox
import numpy as np
import librosa
import torch
import torch.nn as nn

try:
    import sounddevice as sd
except ImportError:
    sd = None

MODEL_PATH = "voice_model.pth"
SAMPLE_RATE = 16000
AUDIO_SECONDS = 3
UPDATE_SECONDS = 0.5
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512

# Display bands only. Calibrate these with a held-out validation set before
# presenting them as validated risk thresholds.
HUMAN_MAX = 0.35
AI_MIN = 0.65

class VoiceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.classifier = nn.Linear(64,1)
    def forward(self,x):
        x=self.features(x)
        return self.classifier(x.view(x.size(0),-1))

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=VoiceCNN().to(device)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find {MODEL_PATH}. Put it beside this program."
    )
try:
    state=torch.load(MODEL_PATH,map_location=device,weights_only=True)
except TypeError:
    state=torch.load(MODEL_PATH,map_location=device)
model.load_state_dict(state)
model.eval()

def make_input(audio):
    audio=np.asarray(audio,dtype=np.float32).flatten()
    n=int(SAMPLE_RATE*AUDIO_SECONDS)
    if len(audio)<n:
        audio=np.pad(audio,(0,n-len(audio)))
    else:
        audio=audio[-n:]
    mel=librosa.feature.melspectrogram(
        y=audio,sr=SAMPLE_RATE,n_mels=N_MELS,
        n_fft=N_FFT,hop_length=HOP_LENGTH
    )
    mel=librosa.power_to_db(mel,ref=np.max)
    mel=(mel-mel.mean())/(mel.std()+1e-8)
    return torch.tensor(mel,dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

def predict_tensor(x):
    with torch.no_grad():
        p=float(torch.sigmoid(model(x)).item())
    hp=1-p
    if p>=AI_MIN:
        status="POSSIBLE AI VOICE"; conf=p
    elif p<=HUMAN_MAX:
        status="LIKELY HUMAN VOICE"; conf=hp
    else:
        status="UNCERTAIN"; conf=max(p,hp)
    return status,conf,p,hp

def predict_file(path):
    audio,sr=librosa.load(path,sr=None,mono=True)
    if sr!=SAMPLE_RATE:
        audio=librosa.resample(audio,orig_sr=sr,target_sr=SAMPLE_RATE)
    return predict_tensor(make_input(audio))

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
app=ctk.CTk()
app.title("VOICE DETECTION")
app.geometry("1180x760")
app.minsize(1050,700)

recording=False
stream=None
audio_buffer=np.zeros(0,dtype=np.float32)
history=deque(maxlen=50)
selected_file=None
last_prediction=None
call_start=None

def history_refresh():
    history_box.configure(state="normal")
    history_box.delete("1.0","end")
    if not history:
        history_box.insert("end","No analysis history yet.\n")
    for x in history:
        history_box.insert(
            "end",
            f"{x['time']} | {x['source']:<6} | "
            f"{x['status']:<20} | AI {x['ai']*100:6.2f}%\n"
        )
    history_box.configure(state="disabled")

def add_history(status,p,source):
    history.appendleft({
        "time":datetime.now().strftime("%H:%M:%S"),
        "status":status,"ai":p,"source":source
    })
    history_refresh()

def show_prediction(status,conf,p,hp,source):
    global last_prediction
    last_prediction=(status,conf,p,hp,source)
    status_label.configure(text={
        "POSSIBLE AI VOICE":"⚠ POSSIBLE AI VOICE",
        "LIKELY HUMAN VOICE":"✓ LIKELY HUMAN VOICE",
        "UNCERTAIN":"? UNCERTAIN"
    }[status])
    ai_bar.set(p)
    ai_probability_label.configure(text=f"AI probability     {p*100:.2f}%")
    human_probability_label.configure(text=f"Human probability  {hp*100:.2f}%")
    confidence_label.configure(text=f"Confidence: {conf*100:.2f}%")
    source_label.configure(text=f"Source: {source}")
    if status=="POSSIBLE AI VOICE":
        risk_label.configure(text="RISK INDICATOR: HIGH")
        action_label.configure(text="Caution: voice may be synthetic.")
    elif status=="UNCERTAIN":
        risk_label.configure(text="RISK INDICATOR: UNCERTAIN")
        action_label.configure(text="Collect more audio before making a decision.")
    else:
        risk_label.configure(text="RISK INDICATOR: LOW")
        action_label.configure(text="No strong synthetic-voice signal detected.")

def audio_callback(indata,frames,time_info,status):
    global audio_buffer
    if status: print("Audio:",status)
    audio_buffer=np.concatenate((audio_buffer,indata[:,0].astype(np.float32)))
    audio_buffer=audio_buffer[-SAMPLE_RATE*6:]

def live_worker():
    while recording:
        time.sleep(UPDATE_SECONDS)
        if not recording or len(audio_buffer)<SAMPLE_RATE*AUDIO_SECONDS:
            continue
        try:
            s,c,p,h=predict_tensor(make_input(audio_buffer[-SAMPLE_RATE*AUDIO_SECONDS:]))
            app.after(0,show_prediction,s,c,p,h,"LIVE MIC")
            app.after(0,add_history,s,p,"LIVE")
        except Exception as e:
            print("Prediction error:",e)

def timer_tick():
    if recording and call_start:
        t=int(time.time()-call_start)
        live_timer.configure(text=f"LIVE  {t//60:02d}:{t%60:02d}")
        app.after(500,timer_tick)

def start_live():
    global recording,stream,audio_buffer,call_start
    if sd is None:
        messagebox.showerror("Missing package",
            "Install sounddevice:\n"
            r".\.venv\Scripts\python.exe -m pip install sounddevice")
        return
    if recording:return
    try:
        audio_buffer=np.zeros(0,dtype=np.float32)
        stream=sd.InputStream(
            samplerate=SAMPLE_RATE,channels=1,dtype="float32",
            blocksize=int(SAMPLE_RATE*.25),callback=audio_callback)
        stream.start()
        recording=True; call_start=time.time()
        start_button.configure(state="disabled",text="MONITORING...")
        stop_button.configure(state="normal")
        live_status.configure(text="● MICROPHONE MONITORING ACTIVE")
        action_label.configure(text="Analysing the latest 3 seconds continuously.")
        threading.Thread(target=live_worker,daemon=True).start()
        timer_tick()
    except Exception as e:
        recording=False
        messagebox.showerror("Microphone Error",str(e))

def stop_live():
    global recording,stream,call_start
    recording=False; call_start=None
    if stream:
        try: stream.stop(); stream.close()
        except: pass
    stream=None
    start_button.configure(state="normal",text="START LIVE MONITOR")
    stop_button.configure(state="disabled")
    live_status.configure(text="● MONITORING STOPPED")
    live_timer.configure(text="LIVE  00:00")

def choose_file():
    global selected_file
    selected_file=filedialog.askopenfilename(
        title="Select audio",
        filetypes=[("Audio Files","*.wav *.mp3 *.flac *.ogg *.m4a"),
                   ("All Files","*.*")]
    )
    if selected_file:
        file_label.configure(text="Selected: "+os.path.basename(selected_file))
        file_result.configure(text="Ready to analyze")
        file_bar.set(0)
        file_ai.configure(text="AI probability: --")
        file_human.configure(text="Human probability: --")

def analyze_file():
    if not selected_file:
        messagebox.showwarning("No file","Select an audio file first."); return
    try:
        analyze_button.configure(state="disabled",text="ANALYZING...")
        s,c,p,h=predict_file(selected_file)
        file_result.configure(text=s)
        file_bar.set(p)
        file_ai.configure(text=f"AI probability: {p*100:.2f}%")
        file_human.configure(text=f"Human probability: {h*100:.2f}%")
        add_history(s,p,"FILE")
    except Exception as e:
        messagebox.showerror("Analysis Error",str(e))
    finally:
        analyze_button.configure(state="normal",text="ANALYZE AUDIO FILE")

def export_report():
    if not history:
        messagebox.showwarning("No data","Run an analysis first."); return
    path=filedialog.asksaveasfilename(
        defaultextension=".txt",
        filetypes=[("Text Report","*.txt")])
    if not path:return
    lines=[
        "VOICE DETECTION - VOICE ANALYSIS REPORT",
        "="*60,
        "Generated: "+datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        f"Model: {MODEL_PATH}",
        f"Device: {device}",
        f"Sample rate: {SAMPLE_RATE} Hz",
        f"Analysis window: {AUDIO_SECONDS} sec",
        f"Mel bands: {N_MELS}",
        "",
        "This report records model outputs; it is not proof of fraud or identity.",
        "",
        "ANALYSIS HISTORY","-"*60
    ]
    lines += [
        f"{x['time']} | {x['source']} | {x['status']} | AI={x['ai']*100:.2f}%"
        for x in history
    ]
    if last_prediction:
        s,c,p,h,src=last_prediction
        lines += ["","LAST PREDICTION","-"*60,
                  f"Status: {s}",f"Confidence: {c*100:.2f}%",
                  f"AI probability: {p*100:.2f}%",
                  f"Human probability: {h*100:.2f}%",f"Source: {src}"]
    with open(path,"w",encoding="utf-8") as f:f.write("\n".join(lines))
    messagebox.showinfo("Saved","Report saved:\n"+path)

def clear_history():
    history.clear(); history_refresh()

header=ctk.CTkFrame(app,corner_radius=0,height=82); header.pack(fill="x")
ctk.CTkLabel(header,text="🛡  AI VOICE DETECTOR",
             font=("Arial",30,"bold")).pack(side="left",padx=28,pady=18)
ctk.CTkLabel(header,text="Real-time synthetic voice detection...",
             font=("Arial",15)).pack(side="left",padx=8)
ctk.CTkLabel(header,text=f"Model: {device}",
             font=("Arial",13)).pack(side="right",padx=28)

tabs=ctk.CTkTabview(app); tabs.pack(fill="both",expand=True,padx=18,pady=18)
live_tab=tabs.add("LIVE MONITOR")
file_tab=tabs.add("AUDIO FILE")
history_tab=tabs.add("HISTORY")

live_status=ctk.CTkLabel(live_tab,text="● MONITORING STOPPED",
                         font=("Arial",16,"bold")); live_status.pack(pady=(18,3))
live_timer=ctk.CTkLabel(live_tab,text="LIVE  00:00",
                        font=("Consolas",18,"bold")); live_timer.pack()
status_label=ctk.CTkLabel(live_tab,text="READY FOR ANALYSIS",
                          font=("Arial",32,"bold")); status_label.pack(pady=(25,12))
confidence_label=ctk.CTkLabel(live_tab,text="Confidence: --",
                               font=("Arial",19)); confidence_label.pack()
ai_bar=ctk.CTkProgressBar(live_tab,width=650,height=28); ai_bar.set(0); ai_bar.pack(pady=(24,7))
ai_probability_label=ctk.CTkLabel(live_tab,text="AI probability     --",font=("Arial",18)); ai_probability_label.pack()
human_probability_label=ctk.CTkLabel(live_tab,text="Human probability  --",font=("Arial",18)); human_probability_label.pack(pady=3)
risk_label=ctk.CTkLabel(live_tab,text="RISK INDICATOR: --",font=("Arial",20,"bold")); risk_label.pack(pady=(18,2))
action_label=ctk.CTkLabel(live_tab,text="Press START LIVE MONITOR to begin.",font=("Arial",15),wraplength=850); action_label.pack()
source_label=ctk.CTkLabel(live_tab,text="Source: --",font=("Arial",13)); source_label.pack(pady=2)
bf=ctk.CTkFrame(live_tab,fg_color="transparent"); bf.pack(pady=18)
start_button=ctk.CTkButton(bf,text="START LIVE MONITOR",width=240,height=50,command=start_live); start_button.pack(side="left",padx=10)
stop_button=ctk.CTkButton(bf,text="STOP",width=160,height=50,command=stop_live,state="disabled"); stop_button.pack(side="left",padx=10)
ctk.CTkLabel(live_tab,text=("Live mode uses the computer microphone and continuously analyses the latest 3 seconds. "
                            "Direct WhatsApp/Discord/phone-call capture needs a platform-specific audio source."),
             font=("Arial",12),wraplength=900).pack(pady=5)

ctk.CTkLabel(file_tab,text="Audio File Analysis",font=("Arial",27,"bold")).pack(pady=(25,12))
file_label=ctk.CTkLabel(file_tab,text="No audio selected",font=("Arial",15),wraplength=850); file_label.pack(pady=8)
ctk.CTkButton(file_tab,text="SELECT AUDIO FILE",width=250,height=48,command=choose_file).pack(pady=8)
analyze_button=ctk.CTkButton(file_tab,text="ANALYZE AUDIO FILE",width=250,height=48,command=analyze_file); analyze_button.pack(pady=8)
file_result=ctk.CTkLabel(file_tab,text="Ready to analyze",font=("Arial",28,"bold")); file_result.pack(pady=(24,12))
file_bar=ctk.CTkProgressBar(file_tab,width=650,height=28); file_bar.set(0); file_bar.pack(pady=8)
file_ai=ctk.CTkLabel(file_tab,text="AI probability: --",font=("Arial",18)); file_ai.pack(pady=3)
file_human=ctk.CTkLabel(file_tab,text="Human probability: --",font=("Arial",18)); file_human.pack(pady=3)
ctk.CTkLabel(file_tab,text="WAV / MP3 / FLAC / OGG / M4A • 16 kHz • 3-sec window • 128 Mel bands",
             font=("Arial",13)).pack(pady=22)

ctk.CTkLabel(history_tab,text="Analysis History",font=("Arial",27,"bold")).pack(pady=(20,10))
history_box=ctk.CTkTextbox(history_tab,width=950,height=420,font=("Consolas",14)); history_box.pack(fill="both",expand=True,padx=20,pady=10)
hb=ctk.CTkFrame(history_tab,fg_color="transparent"); hb.pack(pady=10)
ctk.CTkButton(hb,text="EXPORT REPORT",width=200,height=45,command=export_report).pack(side="left",padx=10)
ctk.CTkButton(hb,text="CLEAR HISTORY",width=200,height=45,command=clear_history).pack(side="left",padx=10)
history_refresh()

def close():
    stop_live(); app.destroy()
app.protocol("WM_DELETE_WINDOW",close)
app.mainloop()