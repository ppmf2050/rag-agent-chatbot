import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# Load API keys and Qdrant URL from the .env file into environment variables
load_dotenv()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
QDRANT_URL = os.environ["QDRANT_URL"]
QDRANT_API_KEY = os.environ["QDRANT_API_KEY"]

# Basic configuration settings
DATA_FILE = Path("data/company_faq.txt")
COLLECTION_NAME = "company_faq"
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into fixed-size character chunks with overlap."""
    chunks = []
    step = chunk_size - overlap  # Advance by 350 chars so chunks overlap by 50
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


# 1. Read the FAQ document and split it into overlapping chunks
raw_text = DATA_FILE.read_text(encoding="utf-8")
chunks = split_text(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)
print(f"Loaded {len(chunks)} chunks from {DATA_FILE}")

# 2. Initialize Gemini and Qdrant clients
gemini_client = genai.Client(api_key=GEMINI_API_KEY)
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# 3. Embed each chunk and prepare Qdrant points (id, vector, and original text)
points = []
for idx, chunk in enumerate(chunks):
    response = gemini_client.models.embed_content(
        model=EMBED_MODEL,
        contents=chunk,
    )
    vector = response.embeddings[0].values
    points.append(PointStruct(id=idx, vector=vector, payload={"text": chunk}))

# 4. Create the Qdrant collection if it does not already exist
if not qdrant_client.collection_exists(COLLECTION_NAME):
    vector_size = len(points[0].vector)  # Match the model's embedding dimension
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    print(f"Created collection '{COLLECTION_NAME}' (vector size: {vector_size})")

# 5. Upsert (insert or update) all chunk vectors into Qdrant
qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
print(f"Upserted {len(points)} chunks into '{COLLECTION_NAME}'")
