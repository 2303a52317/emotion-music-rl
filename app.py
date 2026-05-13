import streamlit as st
from deepface import DeepFace
from PIL import Image
import numpy as np
import random
import os

# PAGE CONFIG
st.set_page_config(
    page_title="Emotion Music Recommender",
    page_icon="🎵",
    layout="centered"
)

# CUSTOM CSS
st.markdown("""
<style>

body {
    background-color: #0f172a;
}

.main {
    background-color: #0f172a;
    color: white;
}

h1 {
    text-align: center;
    color: #38bdf8;
    font-size: 42px;
}

.upload-text {
    text-align: center;
    font-size: 18px;
    color: white;
    margin-bottom: 20px;
}

.stFileUploader {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 12px;
}

.stCameraInput {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# TITLE
st.title("🎵 Emotion Based Music Recommendation")

st.markdown(
    """
    <p class='upload-text'>
    Capture your emotion using camera or upload an image
    and get music recommendations instantly 🎧
    </p>
    """,
    unsafe_allow_html=True
)

# INPUT METHOD
option = st.radio(
    "Choose Input Method",
    ["📁 Upload Image", "📷 Use Camera"]
)

uploaded_file = None

# FILE UPLOAD
if option == "📁 Upload Image":

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

# CAMERA INPUT
elif option == "📷 Use Camera":

    uploaded_file = st.camera_input("Take a Picture")

# SONG DATABASE
songs = {

    "happy": [
        "songs/happy1.mp3",
        "songs/happy2.mp3"
    ],

    "sad": [
        "songs/sad1.mp3",
        "songs/sad2.mp3"
    ],

    "angry": [
        "songs/angry1.mp3",
        "songs/angry2.mp3"
    ],

    "neutral": [
        "songs/neutral1.mp3",
        "songs/neutral2.mp3"
    ]
}

# MAIN LOGIC
if uploaded_file is not None:

    # OPEN IMAGE
    image = Image.open(uploaded_file)

    # DISPLAY IMAGE
    st.image(
        image,
        caption="Captured Image",
        use_container_width=True
    )

    # CONVERT IMAGE
    img_array = np.array(image)

    # EMOTION ANALYSIS
    with st.spinner("Analyzing Emotion..."):

        result = DeepFace.analyze(
            img_array,
            actions=['emotion'],
            enforce_detection=False
        )

    # GET EMOTION
    emotion = result[0]['dominant_emotion']

    # SHOW EMOTION
    st.success(f"Detected Emotion: {emotion}")

    # CHECK SONGS
    if emotion in songs:

        # RANDOM SONG
        song_path = random.choice(songs[emotion])

        # VERIFY FILE EXISTS
        if os.path.exists(song_path):

            st.subheader("🎧 Recommended Music")

            # PLAY AUDIO
            audio_file = open(song_path, 'rb')
            audio_bytes = audio_file.read()

            st.audio(audio_bytes, format='audio/mp3')

            # SONG NAME
            st.info(
                f"Now Playing: {os.path.basename(song_path)}"
            )

        else:
            st.error(f"Song file not found: {song_path}")

    else:

        st.warning(
            f"No songs mapped for detected emotion: {emotion}"
        )

# FOOTER
st.markdown("---")
st.markdown(
    "<center>Built using DeepFace + Reinforcement Learning 🎵</center>",
    unsafe_allow_html=True
)