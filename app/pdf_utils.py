import re
import pdfplumber
import PyPDF2


def extract_text_pdfplumber(pdf_path: str) -> str:
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception:
        return ""
    return text.strip()


def extract_text_pypdf2(pdf_path: str) -> str:
    text = ""
    with open(pdf_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()


def extract_text(pdf_path: str) -> str:
    text = extract_text_pdfplumber(pdf_path)
    if len(text) < 200:
        text = extract_text_pypdf2(pdf_path)
    return text


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"Page\s+\d+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = text.replace("CONSULTANT", "Consultant")
    text = text.replace("COMMISSION", "Commission")
    text = re.sub(r"\b\d+\.\d+[-–]\d+\b", " ", text)
    text = re.sub(r"48\s+CFR.*?Edition\)", " ", text, flags=re.IGNORECASE)
    return text.strip()


def split_text(text: str, max_words: int = 280) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk = []
    current_words = 0

    for sentence in sentences:
        word_count = len(sentence.split())
        if current_words + word_count > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_words = word_count
        else:
            current_chunk.append(sentence)
            current_words += word_count

    if current_chunk:
        chunk = " ".join(current_chunk)
        if len(chunk.strip()) > 120:
            chunks.append(chunk)

    return chunks
