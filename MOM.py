import streamlit as st
import numpy as np
import sounddevice as sd
import whisper
import queue
import threading
import time
import datetime
import re

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

# =========================
# SETTINGS
# =========================
MODEL_NAME = "base"
SAMPLE_RATE = 16000
CHANNELS = 1
MIN_CHUNK_SEC = 4
MAX_CHUNK_SEC = 10
PAUSE_TIMEOUT_SEC = 1.2
VAD_ENERGY = 0.01

MOM_KEYWORDS = [
    "mom","action","task","deadline","follow","assign","owner","decision",
    "karna hai","kal tak","follow up karna","zimmedari"
]

ACTION_VERBS = [
    "do","complete","assign","follow","plan","deliver","close","update",
    "review","prepare","submit","send","create"
]

# =========================
# SESSION STATE
# =========================
if "recording" not in st.session_state:
    st.session_state.recording = False
if "transcript" not in st.session_state:
    st.session_state.transcript = []
if "mom" not in st.session_state:
    st.session_state.mom = []
if "audio_queue" not in st.session_state:
    st.session_state.audio_queue = queue.Queue()
if "buffer" not in st.session_state:
    st.session_state.buffer = []

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    return whisper.load_model(MODEL_NAME)

model = load_model()

# =========================
# UTIL
# =========================
def contains_mom_point(text):
    t = text.lower()
    return any(k in t for k in MOM_KEYWORDS) and any(v in t for v in ACTION_VERBS)

def dev_to_hinglish(text):
    try:
        iast = transliterate(text, sanscript.DEVANAGARI, sanscript.IAST)
        hinglish = re.sub(r'[ā]', 'a', iast)
        hinglish = re.sub(r'[ī]', 'i', hinglish)
        hinglish = re.sub(r'[ū]', 'u', hinglish)
        hinglish = re.sub(r'[ṛ]', 'ri', hinglish)
        hinglish = re.sub(r'[ṅñ]', 'n', hinglish)
        hinglish = re.sub(r'[ṭ]', 't', hinglish)
        hinglish = re.sub(r'[ḍ]', 'd', hinglish)
        hinglish = re.sub(r'[śṣ]', 'sh', hinglish)
        return hinglish
    except:
        return text

# =========================
# AUDIO
# =========================
def audio_callback(indata, frames, time_info, status):
    energy = float(np.linalg.norm(indata)) * 10.0
    if energy > VAD_ENERGY:
        st.session_state.audio_queue.put((indata.copy(), time.time()))

def flush_and_transcribe():
    if not st.session_state.buffer:
        return

    samples = np.concatenate(st.session_state.buffer, axis=0).astype(np.float32)
    st.session_state.buffer = []

    if samples.ndim > 1:
        samples = samples[:,0]

    result = model.transcribe(
        samples,
        fp16=False,
        language="hi",
        task="transcribe"
    )

    text = result.get("text","").strip()
    if text:
        clean = dev_to_hinglish(text)
        ts = datetime.datetime.now().strftime("[%H:%M:%S]")
        line = f"{ts} {clean}"
        st.session_state.transcript.append(line)

        if contains_mom_point(clean):
            st.session_state.mom.append(f"➡ {line}")

def process_audio():
    last_voice = time.time()

    while st.session_state.recording:
        try:
            data,t = st.session_state.audio_queue.get(timeout=0.25)
            st.session_state.buffer.append(data)
            last_voice = time.time()
        except:
            pass

        total = sum(len(b) for b in st.session_state.buffer) if st.session_state.buffer else 0
        min_samples = MIN_CHUNK_SEC * SAMPLE_RATE
        max_samples = MAX_CHUNK_SEC * SAMPLE_RATE

        silence = (time.time()-last_voice) >= PAUSE_TIMEOUT_SEC

        if total >= max_samples or (silence and total >= min_samples):
            flush_and_transcribe()

    flush_and_transcribe()

def start_recording():
    st.session_state.recording = True
    st.session_state.stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        callback=audio_callback
    )
    st.session_state.stream.start()
    threading.Thread(target=process_audio,daemon=True).start()

def stop_recording():
    st.session_state.recording = False
    if "stream" in st.session_state:
        st.session_state.stream.stop()
        st.session_state.stream.close()

# =========================
# UI
# =========================
st.title("🎤 Live Transcription & MOM Tool (Streamlit)")

col1,col2,col3,col4 = st.columns(4)

with col1:
    if st.button("▶ Start"):
        start_recording()

with col2:
    if st.button("⏹ Stop"):
        stop_recording()

with col3:
    if st.button("🧹 Reset"):
        st.session_state.transcript=[]
        st.session_state.mom=[]

with col4:
    if st.button("💾 Save"):
        text="\n".join(st.session_state.transcript)
        st.download_button("Download TXT",text,"transcript.txt")

st.subheader("📃 All Meeting Points")
st.text_area("", "\n".join(st.session_state.transcript), height=300)

st.subheader("📝 MOM Points Only")
st.text_area("", "\n".join(st.session_state.mom), height=200)
