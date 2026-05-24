# Legal Contract Summarizer API

This project summarizes legal contract PDFs and organizes the output into legal sections such as:

- Scope of Services
- Payment and Invoicing
- Termination and Default
- Insurance Requirements
- Indemnification and Liability
- Records and Audit
- Dispute Resolution
- Work Product Ownership

## Features

- PDF contract summarization
- Raw text summarization
- BART-Large-CNN summarization
- Hybrid legal classification
- JSON API output
- Swagger documentation


## Models

- facebook/bart-large-cnn
- facebook/bart-large-mnli


## Classification

The project uses a hybrid classification approach:

1. Keyword-based legal classification
2. Zero-shot classification using `facebook/bart-large-mnli`

The keyword layer handles common legal clauses, while BART-MNLI is used as a fallback for clauses that do not match predefined legal rules.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload
```

Then open:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

### POST /summarize

Upload a PDF file using form-data:

```text
file: contract.pdf
```

Example response:

```json
{
  "filename": "contract.pdf",
  "num_chunks": 18,
  "num_summaries": 14,
  "summary": {
    "Payment and Invoicing": [
      "The buyer shall pay invoices according to the fee schedule..."
    ],
    "Termination and Default": [
      "Either party may terminate the agreement after written notice..."
    ]
  }
}
```
### POST /summarize-text

Submit raw legal text:

```json
{
  "text": "Paste contract text here..."
}


## Requirements

Recommended:

- 16GB+ RAM
- GPU preferred

Minimum:

- 8GB RAM
- CPU supported (slower inference)

## Notes

The models are downloaded automatically from Hugging Face on first run.

Do not upload model files to GitHub.
