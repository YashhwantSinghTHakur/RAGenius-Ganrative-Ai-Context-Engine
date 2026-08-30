# backend/build_embeddings.py
import requests
import os
import json
import pandas as pd
import joblib
from config import JSONS_DIR, EMBEDDINGS_PATH, OLLAMA_URL, EMBED_MODEL

def create_embedding(text_list):
    r = requests.post(f"{OLLAMA_URL}/api/embed", json={
        "model": EMBED_MODEL,
        "input": text_list
    })
    r.raise_for_status()
    return r.json()["embeddings"]

def build_embeddings():
    json_files = [f for f in os.listdir(JSONS_DIR) if f.endswith(".json")]
    all_records = []
    chunk_id = 0

    for json_file in json_files:
        print(f"Creating embeddings for {json_file}")
        with open(os.path.join(JSONS_DIR, json_file), encoding="utf-8") as f:
            content = json.load(f)

        texts = [c["text"] for c in content["chunks"]]
        embeddings = create_embedding(texts)

        for i, chunk in enumerate(content["chunks"]):
            record = {
                "chunk_id": chunk_id,
                "number": chunk["number"],
                "title": chunk["title"],
                "start": chunk["start"],
                "end": chunk["end"],
                "text": chunk["text"],
                "embedding": embeddings[i]
            }
            chunk_id += 1
            all_records.append(record)

    df = pd.DataFrame.from_records(all_records)
    joblib.dump(df, EMBEDDINGS_PATH)
    print(f"Saved embeddings to {EMBEDDINGS_PATH}")

if __name__ == "__main__":
    build_embeddings()
