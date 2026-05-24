import os
import re
import tempfile

import torch
from fastapi import UploadFile
from transformers import BartForConditionalGeneration, BartTokenizer

from .classifier import LEGAL_LABELS, classify_summary
from .config import DEDUP_THRESHOLD, DEVICE, MAX_NEW_TOKENS, MAX_POINTS, MAX_WORDS, MIN_LENGTH, SUMMARIZATION_MODEL
from .pdf_utils import clean_text, extract_text, split_text

tokenizer = BartTokenizer.from_pretrained(SUMMARIZATION_MODEL)
model = BartForConditionalGeneration.from_pretrained(SUMMARIZATION_MODEL).to(DEVICE)
model.eval()


def generate_summary(text: str) -> str:
    inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True).to(DEVICE)

    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            min_length=MIN_LENGTH,
            num_beams=4,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def remove_duplicate_summaries(summaries: list[str], threshold: float = DEDUP_THRESHOLD) -> list[str]:
    unique = []

    for summary in summaries:
        words_summary = set(normalize_text(summary).split())
        if not words_summary:
            continue

        is_duplicate = False

        for existing in unique:
            words_existing = set(normalize_text(existing).split())
            if not words_existing:
                continue

            similarity = len(words_summary & words_existing) / len(words_summary | words_existing)

            if similarity >= threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            unique.append(summary)

    return unique


def summarize_legal_text(text: str, max_points: int = MAX_POINTS) -> dict:
    cleaned_text = clean_text(text)
    chunks = split_text(cleaned_text, max_words=MAX_WORDS)

    print("Chunks:", len(chunks), flush=True)

    summaries = []

    for i, chunk in enumerate(chunks):
        print(f"Summarizing chunk {i + 1}/{len(chunks)}", flush=True)
        summary = generate_summary(chunk)
        if len(summary.split()) > 6:
            summaries.append(summary)

    summaries = remove_duplicate_summaries(summaries)

    if len(summaries) > max_points:
        step = len(summaries) / max_points
        summaries = [summaries[int(i * step)] for i in range(max_points)]

    grouped = {label: [] for label in LEGAL_LABELS}

    for i, summary in enumerate(summaries):
        print(f"Classifying summary {i + 1}/{len(summaries)}", flush=True)
        label = classify_summary(summary)
        grouped[label].append(summary)

    grouped = {label: items for label, items in grouped.items() if len(items) > 0}

    return {
        "num_chunks": len(chunks),
        "num_summaries": len(summaries),
        "summary": grouped,
    }


def summarize_legal_contract(text: str, max_points: int = MAX_POINTS) -> dict:
    return summarize_legal_text(text, max_points=max_points)


async def summarize_uploaded_pdf(file: UploadFile) -> dict:
    if not file.filename.lower().endswith(".pdf"):
        return {"error": "Only PDF files are supported."}

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        text = extract_text(tmp_path)

        if len(text.strip()) < 200:
            return {"error": "Could not extract enough text from the PDF."}

        result = summarize_legal_contract(text)
        return {"filename": file.filename, **result}

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
