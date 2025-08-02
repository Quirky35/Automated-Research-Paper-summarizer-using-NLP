import streamlit as st
from transformers import BartTokenizer, BartForConditionalGeneration
import pdfplumber  # <-- updated from PyPDF2
import torch
import re

# -------------------------------
# Load model & tokenizer with caching
# -------------------------------
@st.cache_resource
def load_model():
    model_name = "facebook/bart-large-cnn"
    tokenizer = BartTokenizer.from_pretrained(model_name)
    model = BartForConditionalGeneration.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return tokenizer, model.to(device)

tokenizer, model = load_model()

# -------------------------------
# PDF Text Extraction (Improved with pdfplumber)
# -------------------------------
def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

# -------------------------------
# Text Cleaning
# -------------------------------
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)  # remove non-ASCII chars
    return text.strip()

# -------------------------------
# Single Block Summary
# -------------------------------
def summarize_text(text, tokenizer, model, max_length=600, min_length=250):
    inputs = tokenizer.encode("summarize: " + text, return_tensors="pt", max_length=1024, truncation=True)
    summary_ids = model.generate(
        inputs.to(model.device),
        max_length=max_length,
        min_length=min_length,
        length_penalty=1.5,
        num_beams=6,
        early_stopping=True
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# -------------------------------
# Chunked Summary
# -------------------------------
def summarize_large_text(text, tokenizer, model, chunk_size=800):
    sentences = text.split('. ')
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk.split()) + len(sentence.split()) < chunk_size:
            current_chunk += sentence + '. '
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + '. '
    if current_chunk:
        chunks.append(current_chunk.strip())

    full_summary = ""
    for i, chunk in enumerate(chunks):
        summary = summarize_text(chunk, tokenizer, model)
        full_summary += f"\n\n🔹 **Part {i+1}**:\n{summary}"

    return full_summary.strip()

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="📘 Research Paper Summarizer", layout="wide", page_icon="📄")

st.markdown("""
    <style>
        .main {
            background-color: #f8f9fa;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .stButton > button {
            background-color: #0d6efd;
            color: white;
            font-weight: 600;
            padding: 0.5rem 1rem;
            border-radius: 8px;
        }
        .stDownloadButton > button {
            background-color: #198754;
            color: white;
            font-weight: 600;
            padding: 0.5rem 1rem;
            border-radius: 8px;
        }
    </style>
""", unsafe_allow_html=True)

st.title("📘 AI-Powered Research Paper Summarizer")
st.markdown("Upload a **PDF** file to generate a summarized version using the **BART** NLP model.")

uploaded_file = st.file_uploader("📤 Upload your research paper (PDF only)", type=["pdf"])

if uploaded_file:
    st.success("✅ PDF uploaded successfully!")
    use_chunked_summary = st.toggle("🧩 Use chunked summarization (for large or detailed PDFs)", value=True)

    with st.spinner("⏳ Generating summary... Please wait."):
        try:
            raw_text = extract_text_from_pdf(uploaded_file)
            cleaned_text = clean_text(raw_text)

            if use_chunked_summary:
                summary = summarize_large_text(cleaned_text, tokenizer, model)
            else:
                summary = summarize_text(cleaned_text, tokenizer, model)

            st.markdown("### 📄 Summary:")
            st.markdown(summary)

            st.download_button(
                label="📥 Download Summary",
                data=summary,
                file_name="research_summary.txt",
                mime="text/plain"
            )

            # Optional Quality Check Info Box
            st.markdown("### 🔍 Summary Quality Check")
            st.info("Review the summary to ensure it covers the **abstract, methods, and findings**. If the PDF has poor formatting or images instead of text, try OCR or a cleaner version.")

        except Exception as e:
            st.error(f"❌ Error while processing the PDF: {e}")
