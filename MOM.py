import streamlit as st
import whisper
import numpy as np
import av
import datetime
import re

from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

# =========================
# SETTINGS
# =========================
MODEL_NAME = "base"

MOM_KEYWORDS = ["task","deadline","assign","follow","karna hai","kal tak"]
ACTION_VERBS = ["do","complete","assign","prepare","send","submit","finish"]

# =========================
# MODEL LOAD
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
# SESSION STATE
# =========================
if "transcript" not in st.session_state:
    st.session_state.transcript = []
if "mom" not in st.session_state:
    st.session_state.mom = []

# =========================
# AUDIO PROCESSOR
# =========================
class AudioProcessor(AudioProcessorBase):
    def __init__(self):
        self.buffer = []

    def recv(self, frame):
        audio = frame.to_ndarray()
        self.buffer.append(audio)

        if len(self.buffer) > 20:
            samples = np.concatenate(self.buffer, axis=0).astype(np.float32)
            self.buffer = []

            if samples.ndim > 1:
                samples = samples[:,0]

            result = model.transcribe(samples, fp16=False, language="hi")
            text = result.get("text","").strip()

            if text:
                clean = dev_to_hinglish(text)
                ts = datetime.datetime.now().strftime("[%H:%M:%S]")
                line = f"{ts} {clean}"
                st.session_state.transcript.append(line)

                if contains_mom_point(clean):
                    st.session_state.mom.append(f"➡ {line}")

        return frame

# =========================
# UI
# =========================
st.title("🎤 Cloud Ready Live MOM Capturing Tool")

webrtc_streamer(
    key="speech",
    mode=WebRtcMode.SENDRECV,
    audio_processor_factory=AudioProcessor,
    media_stream_constraints={"audio": True, "video": False},
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]},
        ]
    },
)

st.subheader("📃 All Meeting Points")
st.text_area("", "\n".join(st.session_state.transcript), height=300)

st.subheader("📝 MOM Points Only")
st.text_area("", "\n".join(st.session_state.mom), height=200)

if st.button("🧹 Reset"):
    st.session_state.transcript=[]
    st.session_state.mom=[]
