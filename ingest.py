# ingest.py - Scrapes URLs and stores them in vector DB

import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# ✅ ADD YOUR URLs HERE
URLS = [
    "https://simple.wikipedia.org/wiki/Mona_Lisa",
    "https://en.wikipedia.org/wiki/History_painting",
]

COLLECTION_NAME = "my_docs"

# Setup
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_or_create_collection(COLLECTION_NAME)
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

def scrape(url):
    print(f"  Scraping: {url}")
    headers = {"User-Agent": "Mozilla/5.0"}
    res = requests.get(url, headers=headers, timeout=10)
    soup = BeautifulSoup(res.text, "html.parser")
    for tag in soup(["nav", "footer", "script", "style", "header"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)

def ingest():
    print("Starting ingestion...\n")
    all_chunks = []
    all_embeddings = []
    all_ids = []

    for url in URLS:
        text = scrape(url)
        chunks = splitter.split_text(text)
        print(f"  → {len(chunks)} chunks created")

        embeddings = embedder.encode(chunks).tolist()
        ids = [f"{url}#{i}" for i in range(len(chunks))]

        all_chunks.extend(chunks)
        all_embeddings.extend(embeddings)
        all_ids.extend(ids)

    collection.add(
        documents=all_chunks,
        embeddings=all_embeddings,
        ids=all_ids
    )
    print(f"\n✅ Done! {len(all_chunks)} total chunks stored in vector DB.")

if __name__ == "__main__":
    ingest()