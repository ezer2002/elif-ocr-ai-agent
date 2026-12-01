# Elif OCR Service

A FastAPI microservice that extracts structured data from uploaded documents (PDF or image), using a three-level fallback chain: OpenAI GPT-4o, then Google Gemini, then Tesseract OCR.

## Context and status

Elif OCR Service is the document-intelligence component of a pet transit
platform. The platform's Angular frontend (`localhost:4200`) and Spring Boot
backend (`localhost:8087`) call this service to read and validate uploaded
documents. Those two applications are not part of this repository; this repo
contains only the OCR service.

## Features

- REST API that accepts **PDF, JPG, JPEG and PNG** uploads. Multi-page PDFs are converted page by page and the per-page results are merged.
- **Three-level extraction chain.** Each AI level is accepted only when its confidence is above 0.4:
  1. OpenAI `gpt-4o` (vision)
  2. Google Gemini `gemini-2.5-flash`
  3. Tesseract OCR (English + French) with regex parsing
- **Relevance check:** the AI levels can reject a document that does not match the expected `documentType` and return a rejection reason.
- **Normalized output:** document number, holder name, pet name, issue and expiry dates (ISO format), issuing organization, detected document type, confidence, document quality (`GOOD` / `MEDIUM` / `POOR`), missing fields, an `isExpired` flag, raw text and the extraction source.
- CORS restricted to the platform's frontend and backend origins.

## Architecture

| Layer | Technology |
|---|---|
| API | FastAPI, Uvicorn, python-multipart |
| AI extraction | OpenAI SDK (`gpt-4o`), Google GenAI SDK (`gemini-2.5-flash`) |
| OCR fallback | pytesseract / Tesseract (eng + fra), Pillow preprocessing |
| PDF handling | pdf2image + Poppler |
| Configuration | python-dotenv |
| Packaging | Docker, Docker Compose |

```mermaid
flowchart TD
    C[Client<br/>Spring Boot backend / Angular frontend] -->|POST /ocr/analyze| API[FastAPI]
    API --> PDF{PDF?}
    PDF -->|yes| CONV[pdf2image: one image per page]
    PDF -->|no| L1
    CONV --> L1[Level 1: OpenAI gpt-4o]
    L1 -->|confidence ≤ 0.4 or error| L2[Level 2: Gemini 2.5 Flash]
    L2 -->|confidence ≤ 0.4 or error| L3[Level 3: Tesseract + regex]
    L1 --> N[Normalize result]
    L2 --> N
    L3 --> N
    N --> R[JSON response]
```

## Repository layout

```text
.
├── main.py              FastAPI app: CORS, startup checks, /health, /ocr/analyze, multi-page merge
├── ocr_engine.py        Extraction levels (OpenAI, Gemini, Tesseract), parsing and normalization
├── requirements.txt     Python dependencies
├── Dockerfile           Python slim image with Tesseract (eng, fra) and Poppler
├── docker-compose.yml   Service "ocr-agent" on port 8000, with healthcheck
├── .env.example         Environment variable template
└── .dockerignore / .gitignore / .gitattributes
```

Uploaded files are written temporarily to `temp_uploads/`, which is ignored by Git.

## Prerequisites

- **With Docker (recommended):** Docker and Docker Compose.
- **Without Docker:** Python 3.10+, the Tesseract binary with the French language pack, and Poppler.
- At least one API key, OpenAI or Gemini. Without either, the service falls back to Tesseract only.

## Running locally

1. Create the environment file:
   ```bash
   cp .env.example .env
   ```
   Variables in `.env.example`: `GEMINI_API_KEY`, `OPENAI_API_KEY`, `OCR_PORT`.
   `TESSERACT_CMD` can optionally point to the Tesseract executable. The Docker image sets it to `/usr/bin/tesseract`.

2. **With Docker Compose:**
   ```bash
   docker compose up --build
   ```

   **Without Docker:**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn main:app --reload --port 8000
   ```

3. Check that it is running:
   ```bash
   curl http://localhost:8000/health
   # {"status": "ok", "service": "elif-ocr", "gemini_api_configured": true}
   ```

## API

### `GET /health`

Returns the service status and whether a Gemini key is configured.

### `POST /ocr/analyze`

Multipart form fields:

| Field | Required | Description |
|---|---|---|
| `file` | yes | PDF, JPG, JPEG or PNG |
| `documentType` | no (default `UNKNOWN`) | Expected document type, used by the relevance check |

```bash
curl -X POST http://localhost:8000/ocr/analyze \
  -F "file=@document.pdf" \
  -F "documentType=pet passport"
```

On success the response is `{"success": true, "data": {...}}`, with the normalized fields listed under Features. On error it is `{"success": false, "error": "..."}`.

## Deployment

The service ships as a Docker image (see `Dockerfile` and `docker-compose.yml`). This repository contains no Kubernetes manifests.

## CI/CD

This repository contains no CI pipeline definition.

## Security notes

- API keys are never committed. `.env` is listed in `.gitignore`, and only `.env.example` (variable names with placeholder values) is versioned.
- To run the service, recreate `.env` from `.env.example` with your own keys.
- Uploaded documents may contain personal data. They are stored temporarily in `temp_uploads/`, which is excluded from Git.

## Author

**Ezer Abrougui**
