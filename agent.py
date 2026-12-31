import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient

# Load .env locally; safely ignore errors if .env is missing (e.g., on cloud)
try:
    load_dotenv()
except OSError:
    pass

# Fail with a clear message if required API keys or URLs are missing
if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("Missing GEMINI_API_KEY. Set it in .env or Streamlit Secrets.")
if not os.getenv("QDRANT_URL") or not os.getenv("QDRANT_API_KEY"):
    raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in .env or Secrets.")

# Read settings from os.environ (works with .env locally and Secrets in the cloud)
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
QDRANT_URL = os.environ["QDRANT_URL"]
QDRANT_API_KEY = os.environ["QDRANT_API_KEY"]
COLLECTION_NAME = "company_faq"
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
#CHAT_MODEL = "gemini-2.5-flash"  # Or "gemini-3.5-flash-lite"

# Rules telling Gemini when to search and what to say when nothing matches
SYSTEM_INSTRUCTION = (
    "You are a helpful assistant for BrightFix Electronics Repair. "
    "Use search_knowledge_base for business-specific questions "
    "(hours, pricing, refunds, warranty, or contact info). "
    "If nothing relevant is found, reply with: 'I don't have that information.'"
)

# Initialize both clients once so every call reuses them
gemini_client = genai.Client(api_key=GEMINI_API_KEY)
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

def search_knowledge_base(query: str) -> str:
    """Search the company FAQ for business-specific details like hours,
    pricing, refund policy, warranty, and contact information."""
    res = gemini_client.models.embed_content(model=EMBED_MODEL, contents=query)
    hits = qdrant_client.query_points(collection_name=COLLECTION_NAME, query=res.embeddings[0].values, limit=3).points
    matches = []
    for p in hits:
        payload = p.payload or {}
        text = payload.get("text", "")
        src = payload.get("source_file")
        if text:  # Include source filename when present in the payload
            matches.append(f"[Source: {src}]\n{text}" if src else text)
    return "\n\n---\n\n".join(matches) if matches else "No relevant information found."

def ask_agent(user_message: str) -> str:
    """Ask Gemini a question with automatic access to the search tool."""
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, tools=[search_knowledge_base])
    response = gemini_client.models.generate_content(model=CHAT_MODEL, contents=user_message, config=cfg)
    return response.text or "I don't have that information."

if __name__ == "__main__":
    print("BrightFix FAQ Assistant (type 'exit' to quit)")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input:
            print(f"\nAgent: {ask_agent(user_input)}")
