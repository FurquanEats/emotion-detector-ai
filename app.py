# app.py
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import random
from streamlit_lottie import st_lottie
import requests
import cv2
import traceback

# try to import your LLM agent (non-fatal)
try:
    from ai.llm_agent import llm_agent
    AGENT_READY = True
    AGENT_IMPORT_ERROR = None
except Exception as e:
    AGENT_READY = False
    AGENT_IMPORT_ERROR = str(e)

# -----------------
# Emotion Color Map
# -----------------
EMOTION_COLORS = {
    "angry": "#FF4B4B",
    "disgust": "#4BFF87",
    "fear": "#B36BFF",
    "happy": "#FFD93D",
    "sad": "#5DA9FF",
    "surprise": "#FF73DA",
    "neutral": "#E0E0E0"
}

# -----------------
# Page Config
# -----------------
st.set_page_config(
    page_title="Emotion AI",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------
# Haarcascade Face Detector
# -----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -----------------
# CSS
# -----------------
st.markdown("""
    <style>
        body {
            background: radial-gradient(circle at top left, #0f0f17, #141421, #181826, #0f0f17);
        }
        .main-title {
            font-size: 3.2rem;
            text-align: center;
            font-weight: 900;
            color: #ffffff;
            margin-top: 15px;
            letter-spacing: 1px;
            background: linear-gradient(90deg, #ffffff, #66d9ff, #33bbff, #ffffff);
            background-size: 300%;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: glowTitle 6s ease-in-out infinite;
        }
        @keyframes glowTitle {
            0% { background-position: 0%; }
            50% { background-position: 100%; }
            100% { background-position: 0%; }
        }
        .sub-text {
            text-align: center;
            color: #d0d0d0;
            font-size: 1.05rem;
            margin-bottom: 20px;
        }
        .glass-card {
            background: rgba(255,255,255,0.06);
            backdrop-filter: blur(12px);
            padding: 20px;
            border-radius: 18px;
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0px 4px 45px rgba(0,0,0,0.35);
        }
        .camera-box {
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0px 4px 28px rgba(0,0,0,0.35);
            border: 1px solid rgba(255,255,255,0.06);
            padding: 8px;
        }
        .emotion-box {
            text-align: center;
            font-size: 2.2rem;
            font-weight: 800;
            margin-top: 18px;
            color: var(--emotion-color);
            text-shadow: 0px 0px 22px var(--emotion-color-glow);
        }
        .message-box {
            padding: 18px;
            border-radius: 12px;
            margin-top: 14px;
            background: rgba(255,255,255,0.05);
            border-left: 6px solid var(--emotion-color);
            color: #F3F9FF;
            font-size: 1.02rem;
            box-shadow: 0px 0px 12px var(--emotion-color-glow);
        }
        .agent-box {
            padding: 14px;
            border-radius: 12px;
            margin-top: 12px;
            background: rgba(255,255,255,0.03);
            border-left: 6px solid #999;
            color: #F3F9FF;
            font-size: 1rem;
        }
    </style>
""", unsafe_allow_html=True)

# -----------------
# Lottie Loading
# -----------------
def load_lottie(url):
    try:
        r = requests.get(url, timeout=6)
        return r.json() if r.status_code == 200 else None
    except:
        return None

lottie_ai = load_lottie("https://assets2.lottiefiles.com/packages/lf20_zrqthn6o.json")

# -----------------
# Load Model
# -----------------
@st.cache_resource
def load_model(path="models/best_model.h5"):
    return tf.keras.models.load_model(path)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_load_error = str(e)

# messages and labels
try:
    messages = json.load(open("messages.json", encoding="utf-8"))
except Exception:
    messages = {
        "angry": ["Take a breath — let's channel that energy."],
        "disgust": ["Breathe. You can move past this feeling."],
        "fear": ["You're safe. Small steps help."],
        "happy": ["Nice! Keep that glow going :)"],
        "sad": ["It's okay to feel this — be kind to yourself."],
        "surprise": ["That unexpected moment could be an opportunity."],
        "neutral": ["Calm and steady. You're fine."]
    }

EMOTIONS = ["angry","disgust","fear","happy","sad","surprise","neutral"]

# ensure state keys used for agent context exist
if "last_emotion" not in st.session_state:
    st.session_state["last_emotion"] = None
if "last_conf" not in st.session_state:
    st.session_state["last_conf"] = None
if "last_message" not in st.session_state:
    st.session_state["last_message"] = None

# -----------------
# Preprocess with Face Detection
# -----------------
def preprocess(img, size=96):
    img = img.convert("RGB")
    arr = np.array(img)

    # face detection
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    if len(faces) > 0:
        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        arr = arr[y:y+h, x:x+w]

    arr = cv2.resize(arr, (size, size))
    arr = arr.astype("float32") / 255.0
    arr = np.reshape(arr, (1, size, size, 3))
    return arr

# -----------------
# Predict Emotion
# -----------------
def predict_emotion(img):
    if not model_loaded:
        raise RuntimeError("Model not loaded")
    preds = model.predict(preprocess(img))[0]
    idx = int(np.argmax(preds))
    emotion = EMOTIONS[idx]
    conf = float(preds[idx])
    return emotion, conf

# -----------------
# Helper: call agent safely
# -----------------
def call_agent(user_text: str):
    context = {
        "emotion": st.session_state.get("last_emotion"),
        "confidence": st.session_state.get("last_conf"),
        "support_message": st.session_state.get("last_message"),
    }

    # Build the prompt
    prompt = (
        f"User asked: {user_text}\n\n"
        f"Detected Emotion: {context['emotion']}\n"
        f"Confidence: {context['confidence']}\n"
        f"Support Message: {context['support_message']}\n\n"
        "Respond like a kind, helpful AI that understands the user's emotional state."
    )

    try:
        from ai.gen_ai import ask_groq
        return ask_groq(prompt)
    except Exception as e:
        return f"[AI Error: {e}]"


# -----------------
# UI Layout
# -----------------
st.markdown("<div class='main-title'>Emotion Detection AI</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-text'>Smart, modern, real-time emotion analysis.</div>", unsafe_allow_html=True)

if lottie_ai:
    st_lottie(lottie_ai, height=160, key="header_lottie")

left, right = st.columns([1, 1])

# LEFT SIDE
with left:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("📤 Upload Image")
    uploaded = st.file_uploader("Choose an image", type=['jpg','jpeg','png'])

    st.subheader("📷 Camera Input")
    st.markdown("<div class='camera-box'>", unsafe_allow_html=True)
    # non-empty label to silence warnings
    camera_img = st.camera_input("Take a photo")
    st.markdown("</div></div>", unsafe_allow_html=True)

# RIGHT SIDE
with right:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("🔎 Detection Preview")

    display_img = None
    if uploaded:
        try:
            display_img = Image.open(uploaded)
            st.image(display_img, caption="Uploaded", width='stretch')
        except Exception as e:
            st.error("Can't open uploaded file: " + str(e))
    elif camera_img:
        try:
            display_img = Image.open(camera_img)
            st.image(display_img, caption="Captured", width='stretch')
        except Exception as e:
            st.error("Can't open camera capture: " + str(e))
    else:
        st.info("Upload or capture an image.")

    if display_img is not None:
        if not model_loaded:
            st.warning("Model not loaded. Emotion detection unavailable.")
            if "model_load_error" in globals():
                st.caption(model_load_error)
        else:
            if st.button("✨ Detect Emotion"):
                try:
                    emotion, conf = predict_emotion(display_img)
                    # choose support message and store context
                    support_msg = random.choice(messages.get(emotion, ["Take a breath."]))
                    st.session_state["last_emotion"] = emotion
                    st.session_state["last_conf"] = conf
                    st.session_state["last_message"] = support_msg

                    color = EMOTION_COLORS.get(emotion, "#FFFFFF")
                    glow = color + "88"

                    st.markdown(
                        f"""
                        <style>
                            :root {{
                                --emotion-color: {color};
                                --emotion-color-glow: {glow};
                            }}
                        </style>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"<div class='emotion-box'>{emotion.upper()} ({conf*100:.1f}%)</div>",
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"<div class='message-box'>{support_msg}</div>",
                        unsafe_allow_html=True
                    )
                except Exception as e:
                    st.error("Error during prediction: " + str(e))
                    st.exception(traceback.format_exc())

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------
# AI Assistant
# -----------------
st.write("")
st.subheader("🤖 AI Assistant")

# show agent status to user
if not AGENT_READY:
    st.info("Agent not loaded; using fallback responses. To enable the assistant, fix ai.llm_agent import.")
    if AGENT_IMPORT_ERROR:
        st.caption(AGENT_IMPORT_ERROR)

user_q = st.text_input("Ask the AI anything:", "")

if user_q:
    with st.spinner("Thinking..."):
        answer = call_agent(user_q)
    # render response
    st.markdown(f"<div class='agent-box'>{answer}</div>", unsafe_allow_html=True)
