import os
import re

import streamlit as st
from groq import Groq
from youtube_transcript_api import YouTubeTranscriptApi

MODEL = "openai/gpt-oss-20b"  # Groq production model with a free tier
CHUNK_SIZE = 5000  # characters; small pieces suit the free limits
MAX_CONTEXT = 8000  # longer transcripts are shortened into notes


def get_video_id(url):
    match = re.search(
        r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})", url
    )
    return match.group(1) if match else None


def get_transcript(video_id):
    """Download captions. English is preferred, otherwise any language."""
    transcripts = list(YouTubeTranscriptApi().list(video_id))
    chosen = next(
        (t for t in transcripts if t.language_code.startswith("en")),
        transcripts[0],
    )
    return " ".join(snippet.text for snippet in chosen.fetch())


def split_text(text, size=CHUNK_SIZE):
    return [text[i:i + size] for i in range(0, len(text), size)]


def ask_groq(client, messages, max_tokens):
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        reasoning_effort="low",
        max_completion_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def shorten(client, text):
    """Turn a long transcript into short notes."""
    for _ in range(3):
        if len(text) <= MAX_CONTEXT:
            break
        notes = []
        for chunk in split_text(text):
            notes.append(ask_groq(client, [
                {"role": "system", "content":
                    "List the key points of this transcript part "
                    "in under 120 words."},
                {"role": "user", "content": chunk},
            ], 1000))
        text = "\n".join(notes)
    return text[:MAX_CONTEXT]


def summarize(client, notes, language):
    return ask_groq(client, [
        {"role": "system", "content":
            f"Summarize this video in {language}. Use four headings: "
            "Summary, Overview, Key Points (bullets), Conclusion. "
            "Use only the text provided."},
        {"role": "user", "content": notes},
    ], 2500)


def find_relevant(transcript, question):
    """Pick the two transcript parts sharing the most words with the question."""
    words = set(re.findall(r"\w{4,}", question.lower()))
    parts = split_text(transcript, 2500)
    parts.sort(key=lambda p: sum(w in p.lower() for w in words), reverse=True)
    return "\n...\n".join(parts[:2])


def answer(client, notes, transcript, history, question):
    system = (
        "Answer questions about this video using only the text below. "
        "If the answer is not there, say so.\n\n"
        f"NOTES:\n{notes}\n\n"
        f"EXCERPTS:\n{find_relevant(transcript, question)}"
    )
    recent = [
        {"role": m["role"], "content": m["content"][:1000]}
        for m in history[-4:]
    ]
    return ask_groq(client, [
        {"role": "system", "content": system},
        *recent,
        {"role": "user", "content": question},
    ], 1200)


st.set_page_config(page_title="YouTube Summarizer", page_icon="🎬")
st.title("🎬 YouTube Video Summarizer")

with st.sidebar:
    st.header("⚙️ Configuration")
    typed_key = st.text_input("Enter your API key", type="password")
    language = st.selectbox("Language", ["English", "Urdu"])
    st.markdown("[Get a free Groq API key](https://console.groq.com/keys)")

# A typed key wins; otherwise use the GROQ_API_KEY environment variable
api_key = (typed_key or os.environ.get("GROQ_API_KEY", "")).strip()

url = st.text_input("YouTube link")
pasted = st.text_area("Or paste the transcript here")

if st.button("Summarize", type="primary"):
    st.session_state.clear()
    video_id = get_video_id(url)
    if not api_key:
        st.warning("Please enter your API key in the sidebar.")
    elif not pasted.strip() and not video_id:
        st.warning("Paste a valid YouTube link or a transcript.")
    else:
        try:
            with st.spinner("Working... long videos can take a few minutes."):
                transcript = pasted.strip() or get_transcript(video_id)
                client = Groq(api_key=api_key, max_retries=6)
                notes = shorten(client, transcript)
                st.session_state.summary = summarize(client, notes, language)
                st.session_state.notes = notes
                st.session_state.transcript = transcript
                st.session_state.chat = []
        except Exception as error:
            st.error(
                "Something went wrong. If the transcript could not be "
                "fetched, paste it into the box instead."
            )
            st.caption(str(error))

if "summary" in st.session_state:
    st.markdown(st.session_state.summary)
    st.download_button(
        "Download summary", st.session_state.summary, "summary.txt"
    )

    st.subheader("Ask about the video")
    for message in st.session_state.chat:
        st.chat_message(message["role"]).write(message["content"])

    question = st.chat_input("Your question")
    if question and not api_key:
        st.warning("Please enter your API key in the sidebar.")
    elif question:
        st.chat_message("user").write(question)
        try:
            reply = answer(
                Groq(api_key=api_key, max_retries=6),
                st.session_state.notes,
                st.session_state.transcript,
                st.session_state.chat,
                question,
            )
            st.chat_message("assistant").write(reply)
            st.session_state.chat += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply},
            ]
        except Exception as error:
            st.error("Groq request failed. Wait a minute and try again.")
            st.caption(str(error))
