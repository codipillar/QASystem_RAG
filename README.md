# Document Q&A System

A simple RAG-based Q&A system. Upload documents and ask questions — it answers **only** from what's in your documents. If the answer isn't there, it says so.

## Stack

- **Backend** — FastAPI + FAISS
- **LLM** — OpenAI (`gpt-4o-mini` by default)
- **Embeddings** — OpenAI `text-embedding-3-small`
- **Frontend** — Single-page HTML/JS (no framework)
- **Python** — 3.10+

## Setup

```bash
# 0. Install Python 3.10 if not already installed (Ubuntu/Debian)
sudo apt install python3.10 python3.10-venv -y

# 1. Clone & enter project
git clone <your-repo-url>
cd QASystem_RAG

# 2. Create virtual environment (requires Python 3.10+)
python3.10 -m venv venv
source venv/bin/activate

# 3. Install dependencies 
pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt

# 4. Configure API key
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

## Run

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser.

## Usage

1. **Upload** — drag and drop or browse for files (PDF, TXT, DOCX, MD, CSV)
2. **Ask** — type any question in the chat box
3. **Remove** — click ✕ next to a document to delete it from the index

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model to use for answering questions |

## Supported File Types

| Format | Extension |
|---|---|
| PDF | `.pdf` |
| Word Document | `.docx` |
| Plain Text | `.txt` |
| Markdown | `.md` |
| CSV | `.csv` |

> Max file size: **20 MB** per file.

## Project Structure

```
QAsystem/
├── app.py              # FastAPI backend & RAG pipeline
├── static/
│   └── index.html      # Frontend UI
├── requirements.txt
├── .env.example        # API key template
└── .gitignore
```
