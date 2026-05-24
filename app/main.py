from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from .summarizer import summarize_legal_text, summarize_uploaded_pdf

app = FastAPI(
    title="Legal Contract Summarizer API",
    description="Upload a legal contract PDF or send raw legal text and get a structured legal summary.",
    version="1.1.0",
)


class TextRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {
        "message": "Legal Contract Summarizer API is running.",
        "docs": "/docs",
        "endpoints": ["/summarize", "/summarize-text"],
    }


@app.post("/summarize")
async def summarize(file: UploadFile = File(...)):
    return await summarize_uploaded_pdf(file)


@app.post("/summarize-text")
def summarize_text(request: TextRequest):
    if len(request.text.strip()) < 100:
        return {"error": "Text is too short to summarize."}

    result = summarize_legal_text(request.text)
    return {"input_type": "text", **result}
