
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Text Summarizer",
    page_icon="📝",
    layout="centered"
)

st.title("📝 AI Text Summarizer")
st.write("Enter your text below and generate a short summary using AI.")

# ---------------- MODEL ----------------

MODEL_NAME = "google/flan-t5-small"


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        use_safetensors=True
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


# ---------------- SUMMARIZATION FUNCTION ----------------

def summarize_text(text, max_length, min_length):

    tokenizer, model = load_model()

    prompt = "Summarize the following text: " + text

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=max_length,
            min_length=min_length,
            num_beams=2,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


# ---------------- USER INPUT ----------------

st.subheader("Enter Your Text")

user_text = st.text_area(
    "Paste your paragraph or article here:",
    height=250,
    placeholder="Enter or paste your text here..."
)

max_length = st.slider(
    "Maximum summary length",
    min_value=30,
    max_value=150,
    value=80
)

min_length = st.slider(
    "Minimum summary length",
    min_value=10,
    max_value=50,
    value=20
)

# ---------------- BUTTON ----------------

if st.button("Generate Summary", type="primary"):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    elif len(user_text.split()) < 10:
        st.warning("Please enter at least 10 words.")

    elif min_length >= max_length:
        st.warning("Minimum length must be smaller than maximum length.")

    else:
        try:
            with st.spinner("Loading AI model and generating summary..."):
                summary = summarize_text(
                    user_text,
                    max_length,
                    min_length
                )

            st.success("Summary generated successfully!")

            st.subheader("Generated Summary")
            st.write(summary)

            st.download_button(
                label="Download Summary",
                data=summary,
                file_name="summary.txt",
                mime="text/plain"
            )

        except Exception as e:
            st.error("Something went wrong while generating the summary.")
            st.exception(e)
