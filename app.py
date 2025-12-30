import os
import streamlit as st
import whisper
import imageio_ffmpeg
from transformers import pipeline
import tempfile

# Fix FFmpeg path
os.environ["PATH"] += os.pathsep + os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())

st.set_page_config(page_title="AI Voice Note Summarizer", page_icon="🎤")

st.title("🎤 AI Voice Note Summarizer")
st.write("Upload a voice note and get an AI-generated summary.")

@st.cache_resource
def load_models():
    whisper_model = whisper.load_model("base")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    return whisper_model, summarizer

whisper_model, summarizer = load_models()

uploaded_file = st.file_uploader("Upload audio file", type=["mp3", "wav", "m4a"])

if uploaded_file is not None:
    st.audio(uploaded_file)

    if st.button("Summarize"):
        with st.spinner("Transcribing audio..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                tmp.write(uploaded_file.read())
                temp_audio_path = tmp.name

            result = whisper_model.transcribe(temp_audio_path)
            text = result["text"]

        st.subheader("📝 Transcription")
        st.write(text)

        with st.spinner("Generating summary..."):
            summary = summarizer(
                text,
                max_length=150,
                min_length=40,
                do_sample=False
            )

        st.subheader("✨ Summary")
        st.success(summary[0]["summary_text"])
