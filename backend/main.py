# backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import requests
import json

from config import EMBEDDINGS_PATH, OLLAMA_URL, EMBED_MODEL, LLM_MODEL

# ==============================
# Load embeddings once at startup
# ==============================
df = joblib.load(EMBEDDINGS_PATH)

# ==============================
# Helper functions
# ==============================
def create_embedding(text_list):
    r = requests.post(f"{OLLAMA_URL}/api/embed", json={
        "model": EMBED_MODEL,
        "input": text_list
    })
    r.raise_for_status()
    return r.json()["embeddings"]

def inference(prompt: str) -> str:
    r = requests.post(f"{OLLAMA_URL}/api/generate", json={
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False
    })
    r.raise_for_status()
    return r.json()["response"]

def get_top_chunks(question: str, top_k: int = 5):
    q_emb = create_embedding([question])[0]
    similarities = cosine_similarity(
        np.vstack(df["embedding"]),
        [q_emb]
    ).flatten()

    max_idx = similarities.argsort()[::-1][:top_k]
    selected = df.loc[max_idx]

    context_json = selected[["title", "number", "start", "end", "text"]].to_json()

    sources = []
    for _, row in selected.iterrows():
        sources.append({
            "title": row["title"],
            "number": str(row["number"]),
            "start": float(row["start"]),
            "end": float(row["end"]),
            "text": row["text"]
        })

    return context_json, sources

# ==============================
# FastAPI App
# ==============================
app = FastAPI(title="Smart Teaching Assistant (RAG)")

from fastapi.responses import JSONResponse, PlainTextResponse

@app.get("/")
def root():
    return JSONResponse({
        "message": "Smart Teaching Assistant backend chal raha hai 😄",
        "tip": "Use /docs to test APIs or open frontend/index.html for UI."
    })

@app.get("/favicon.ico")
def favicon():
    # Just return empty response so browser chup ho jaaye 😆
    return PlainTextResponse("", status_code=204)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # demo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str
    mode: str = "chat"  # "chat" or "summary"
    top_k: int = 5

class QuizRequest(BaseModel):
    topic: str
    num_questions: int = 5
    top_k: int = 5

@app.get("/health")
def health():
    return {"status": "ok", "message": "API chal raha hai ✅"}

@app.post("/ask")
def ask_question(payload: AskRequest):
    question = payload.question
    context_json, sources = get_top_chunks(question, payload.top_k)

    if payload.mode == "summary":
        mode_instruction = (
            "Summarize this concept in simple Hinglish, "
            "jaise tum ek dost ko samjha rahe ho."
        )
    else:
        mode_instruction = (
            "Explain and answer the user's doubt in Hinglish, "
            "step by step, with clear examples."
        )

    prompt = f"""
Tum ek friendly AI Teaching Assistant ho jo Sigma Web Development course ke videos ke basis par
student ko samjhata hai. Tum Hinglish (English + simple Hindi) me baat karoge.

Yeh rahe course ke video subtitle chunks (title, video number, start time, end time, text):

{context_json}
-------------------------------------------------------

User ka sawaal:
"{question}"

Tumhe:
1. User ka doubt clear karna hai. ({mode_instruction})
2. Batana hai kaunsa topic kis video me aata hai
   – video number, title, aur approx timestamp (start & end jo upar diye hain).
3. Agar user ka sawaal course se related nahi hai, toh politely bolo ki 
   tum sirf course-related questions ka jawab de sakte ho.

Answer Hinglish me do, paragraphs aur bullet points ka use karke.
"""

    answer = inference(prompt)

    return {
        "answer": answer,
        "sources": sources
    }

@app.post("/quiz")
def generate_quiz(payload: QuizRequest):
    topic = payload.topic
    num = payload.num_questions
    context_json, sources = get_top_chunks(topic, payload.top_k)

    prompt = f"""
Tum ek web development teacher ho jo Sigma Web Development course padha rahe ho.
Niche diye gaye subtitles ke basis par ek chhota MCQ quiz banao.

Yeh rahe relevant video subtitle chunks JSON format me:
{context_json}
-------------------------------------------------------

Task:
- {num} multiple choice questions banao Hinglish me.
- Har question ke 4 options hona chahiye: A, B, C, D.
- Har question ke liye correct answer bhi batao.

IMPORTANT:
Return the result strictly in valid JSON only, is format me:

{{
  "questions": [
    {{
      "question": "question text",
      "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
      "answer": "A"
    }}
  ]
}}

Koi extra text mat likho, sirf JSON.
"""

    raw = inference(prompt)

    try:
        quiz = json.loads(raw)
        return {
            "quiz": quiz,
            "sources": sources
        }
    except Exception:
        # Fallback in case LLM fails to give proper JSON
        return {
            "raw_text": raw,
            "sources": sources,
            "note": "LLM ne proper JSON nahi diya, isliye plain text bhej diya."
        }
