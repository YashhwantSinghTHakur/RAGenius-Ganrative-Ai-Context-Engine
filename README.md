# RAGenius · Course Q&A and quizzes

Finding the relevant minute of a long lesson can take longer than reading its explanation. RAGenius retrieves timestamped transcript excerpts and asks a local language model to answer questions, summarize a topic or generate a Hinglish quiz.

## Architecture

```text
Video → audio → Whisper → data/jsons → bge-m3 → embeddings.joblib
Question → bge-m3 → cosine similarity → top excerpts → llama3.2 → answer and sources
```

The Python scripts in `backend/` handle ingestion and indexing. FastAPI serves the API in `main.py`. Configuration lives in `config.py`. The repository also includes a separate `static/index.html` interface.

## Run with existing transcripts

Install Python 3.11 and Ollama. Start the local Ollama service on port 11434. The first model downloads require network access and disk space.

```sh
python -m venv .venv
# Activate with .venv/Scripts/Activate.ps1 in PowerShell or source .venv/bin/activate on Unix
python -m pip install -r backend/requirements.txt
python -m unittest discover -s tests -v
ollama pull bge-m3
ollama pull llama3.2
cd backend
python build_embeddings.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Run from `backend/` because the data paths are relative. Rebuild the index from trusted JSON before startup. This replaces the tracked index. Never load untrusted joblib files. For new recordings, review usage rights, install FFmpeg and inspect `preprocess_video.py` and `create_chunks.py` before rebuilding.

## Try the API

Open http://127.0.0.1:8000/docs and use **Try it out**. Check `GET /health` first. It checks the API process only.

**POST /ask**

```json
{"question":"How do semantic HTML tags help?","mode":"chat","top_k":3}
```

**POST /quiz**

```json
{"topic":"HTML forms","num_questions":3,"top_k":3}
```

Check answers against the returned excerpts. If quiz generation produces invalid JSON the API can return raw text. The offline tests check transcript structure, timestamps and Python syntax without downloading models.

## Next steps

Add finite inference timeouts, model failure tests and retrieval evaluation against labeled questions. Restrict allowed origins before external deployment. Keep this demo on loopback.
