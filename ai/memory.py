import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import json

model = SentenceTransformer("all-MiniLM-L6-v2")

if not os.path.exists("memory"):
    os.makedirs("memory")

index_path = "memory/index.faiss"
store_path = "memory/store.json"

if os.path.exists(index_path):
    index = faiss.read_index(index_path)
else:
    index = faiss.IndexFlatL2(384)

if os.path.exists(store_path):
    store = json.load(open(store_path))
else:
    store = {}

def add(text):
    emb = model.encode([text]).astype("float32")
    idx = len(store)
    index.add(emb)
    store[idx] = text
    faiss.write_index(index, index_path)
    json.dump(store, open(store_path, "w"))

def search(q, k=3):
    emb = model.encode([q]).astype("float32")
    D, I = index.search(emb, k)
    return [store[i] for i in I[0] if i in store]
