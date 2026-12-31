import io
import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from qdrant_client.models import Distance, PointStruct, VectorParams

# Page setup (must be the first Streamlit command called)
st.set_page_config(page_title="Small Business AI Assistant", page_icon="💬")

# 1. Bridge secrets BEFORE importing agent.py
# On Streamlit Cloud, copy keys from st.secrets into os.environ.
# Locally (when no secrets.toml exists), fall back to loading the .env file.
SECRET_KEYS = ("GEMINI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY")
loaded_from_secrets = False
try:
    for key in SECRET_KEYS:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
            loaded_from_secrets = True
except Exception:
    # No secrets.toml file found (normal during local development)
    pass

if not loaded_from_secrets:
    load_dotenv()

st.title("Small Business AI Assistant")

# Import agent.py safely so missing API keys show a friendly UI error
try:
    from agent import (
        COLLECTION_NAME,
        EMBED_MODEL,
        ask_agent,
        gemini_client,
        qdrant_client,
    )
except Exception as err:
    st.error(f"Configuration error: {err}")
    st.stop()

# Chunking settings matching ingest.py
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    chunks = []
    step = chunk_size - overlap  # Advance by 350 chars so chunks overlap by 50
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def extract_text_in_memory(uploaded_file) -> str:
    """Extract text from an uploaded .txt or .pdf without saving to disk."""
    file_bytes = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return file_bytes.decode("utf-8", errors="replace")


def upload_to_knowledge_base(uploaded_file) -> int:
    """Chunk, embed, and upsert an uploaded file directly into Qdrant Cloud."""
    raw_text = extract_text_in_memory(uploaded_file)
    chunks = split_text(raw_text)
    if not chunks:
        raise ValueError("No readable text was found in the uploaded file.")

    # Use UUIDs so uploaded documents don't overwrite existing FAQ points
    points = []
    for chunk in chunks:
        response = gemini_client.models.embed_content(
            model=EMBED_MODEL,
            contents=chunk,
        )
        vector = response.embeddings[0].values
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"text": chunk, "source_file": uploaded_file.name},
            )
        )

    # Create the collection automatically if it does not exist yet
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=len(points[0].vector), distance=Distance.COSINE),
        )

    qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


# 2. Sidebar Cloud Ingestion (Knowledge Base Upload)
with st.sidebar:
    st.header("Knowledge Base Upload")
    st.write("Upload a `.txt` or `.pdf` file to add it to the chatbot's knowledge base.")
    uploaded_file = st.file_uploader("Choose a file", type=["txt", "pdf"])

    if st.button("Upload to Knowledge Base", disabled=uploaded_file is None):
        with st.spinner(f"Processing {uploaded_file.name}..."):
            try:
                num_chunks = upload_to_knowledge_base(uploaded_file)
                st.success(f"Uploaded {num_chunks} chunks from '{uploaded_file.name}'.")
            except Exception as err:
                st.error(f"Upload failed: {err}")

# 3. Persistent Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Redraw previous messages whenever Streamlit reruns the script
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle new user input
prompt = st.chat_input("Ask a question about our business...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply = ask_agent(prompt)
            except Exception as err:
                reply = None
                st.error(f"Failed to get a response: {err}")
        if reply is not None:
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
