import logging
import os
import re
import uuid
from datetime import datetime
from typing import List

from ddgs import DDGS
from dotenv import load_dotenv
from ollama import Client
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# --------------------------
# Logging Setup
# --------------------------
logging.basicConfig(
    level=logging.INFO,  # Change to DEBUG for more details
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# --------------------------
# Config
# --------------------------

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST")
LLM_MODEL = os.getenv("LLM_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
EMBEDDING_SIZE = os.getenv("EMBEDDING_SIZE")

QDRANT_HOST = os.getenv("QDRANT_HOST")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

ollama = Client(host=OLLAMA_HOST)
qdrant = QdrantClient(url=QDRANT_HOST, prefer_grpc=True)
ddgs = DDGS()

class SummaryResponse(BaseModel):
    text: str
    sources: list[str]
    tags: list[str]
    date: str

# Create collection if not exists
if not qdrant.collection_exists(collection_name=COLLECTION_NAME):
    logger.info(f"Creating Qdrant collection: {COLLECTION_NAME}")
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE),
    )
    
STOP_PREFIXES = [
    r"who\s+is", r"what\s+is", r"what's", r"whats",
    r"tell\s+me\s+about", r"give\s+me\s+info\s+about",
    r"give\s+me\s+information\s+about", r"find\s+about",
    r"where\s+is", r"when\s+is", r"how\s+to", r"how\s+do\s+i",
    r"ข่าว\s+อะไร\s+บ้าง", r"คือ\s+อะไร"
]
STOP_WORDS = {"the","a","an","of","in","on","for","to","and","with","about"}
PRESERVE_WORDS = {"news", "update", "latest"}
ACRONYM_WHITELIST: List[str] = [
    "NASA","AI","GPU","LLM","NLP","OpenAI","SQL","HTTP","NBA","FIFA"
]

# --------------------------
# Functions
# --------------------------

def embed_text(text: str):
    return ollama.embeddings(model=EMBEDDING_MODEL, prompt=text).embedding

def _rule_based_query(question: str) -> str:
    q = question.strip()
    # remove surrounding quotes
    q = q.strip('"\'')
    # drop trailing punctuation commonly from questions
    q = re.sub(r"[?!.。！？]+$", "", q)
    # lower for pattern removals, but keep original for later casing
    q_low = q.lower().strip()

    # remove leading question prefixes
    for pat in STOP_PREFIXES:
        q_low = re.sub(rf"^\s*{pat}\s+", "", q_low).strip()

    # if nothing left, fallback to original without punctuation
    core = q_low if q_low else re.sub(r"[?!.]+$", "", question).strip()

    # split tokens (keep alnum and unicode letters)
    raw_tokens = re.findall(r"[A-Za-z0-9]+|[\u0E00-\u0E7F]+", core)
    tokens = []
    for t in raw_tokens:
        # keep alnum compound like BNK48 intact (uppercase letters side)
        if re.match(r"^[A-Za-z]+[0-9]+$", t) or re.match(r"^[0-9]+[A-Za-z]+$", t):
            # preserve whitelisted exactly if matches ignoring case
            upper_t = t.upper()
            if any(upper_t == w for w in ACRONYM_WHITELIST):
                tokens.append(next(w for w in ACRONYM_WHITELIST if w == upper_t))
            else:
                tokens.append(upper_t)
            continue

        # pure letters (English): title-case except stopwords
        if re.match(r"^[A-Za-z]+$", t):
            if t.lower() in STOP_WORDS and t.lower() not in PRESERVE_WORDS:
                continue  # drop super-common fillers
            # keep whitelisted acronyms
            if t.upper() in ACRONYM_WHITELIST:
                tokens.append(t.upper())
            else:
                tokens.append(t.capitalize())
            continue

        # Thai or others: keep as-is
        tokens.append(t)

    # collapse multiple spaces
    query = " ".join(tokens).strip()

    # minimal fallback
    return query or question.strip().strip("?!.").strip()

def rewrite_query(user_question: str) -> str:
    """
    Robust query rewriting:
    1) Rule-based normalization (deterministic, safe).
    2) Optional LLM refinement under strict constraints.
    3) Safety checks & fallback to rule-based.
    """
    
    logger.info(f"Rewrite Query for: {user_question}")
    
    base_query = _rule_based_query(user_question)

    try:
        prompt = (
            "You are a search-query formatter. "
            "Given the candidate query, return a SHORT Google-ready query.\n"
            "Hard rules:\n"
            "- Do NOT expand or translate acronyms or letter-number combos (e.g., BNK48 stays BNK48).\n"
            "- Preserve proper nouns and numbers exactly.\n"
            "- Remove filler words; keep core keywords only.\n"
            "- No quotes, no extra text, no punctuation at end.\n\n"
            f"Candidate: {base_query}\n"
            "Output:"
        )
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Return only the refined query. No explanations."},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0}
        )
        llm_out = resp["message"]["content"].strip()
        # Keep it short and not empty
        too_long = len(llm_out.split()) > max(1.5*len(base_query.split()), 12)
        if too_long or not llm_out:
            return base_query.lower()
        return llm_out.lower()
    except Exception:
        # If LLM call fails, use rule-based output
        return base_query.lower()

def search_qdrant(query: str, top_k: int = 3, threshold: float = 0.55):
    logger.info(f"Searching Vector for: {query}")
    
    query_emb = embed_text(query)
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_emb,
        with_payload=True,
        limit=top_k,
        score_threshold=threshold
    ).points
    
    if not results:
        logger.info("No good match in vector, fallback to web search.")
    else:
        logger.info(f"Found {len(results)} results in vector with threshold {threshold}")
    
    return results

def search_duckduckgo(query, max_results=3):
    logger.info(f"Searching DuckDuckGo for: {query}")
    
    search_results = ddgs.text(query=query, max_results=max_results)
    results = []
    for item in search_results:
        results.append({
            "text": item["title"] + " " + item["body"],
            "source": item["href"]
        })
    
    logger.info(f"Found {len(results)} results in DuckDuckGo")
    return results

def summarize_with_llm(question: str, results: list[dict]) -> SummaryResponse:
    
    logger.info("Summarize with LLM...")
    
    context_text = "\n".join([f"- {r['text']} (source: {r['source']})" for r in results])

    system_prompt = """
    You are an AI summarizer. Summarize the context in detail.
    Focus on key points, entities, dates, and important details.
    Respond according to the JSON schema provided in the 'format' parameter.
    """

    user_prompt = f"Question: {question}\n\nContext:\n{context_text}\n\nSummarize now."

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format=SummaryResponse.model_json_schema()
    )

    summary_json = response["message"]["content"]
    summary = SummaryResponse.model_validate_json(summary_json)
    summary.date = datetime.now().strftime("%d/%m/%Y, %H:%M:%S")
    
    return summary

def save_summary_qdrant(summary: SummaryResponse):
    """
    Save summary into Qdrant collection.
    summary: SummaryResponse (Structured Output)
    """
    
    logger.info("Save summary into Qdrant collection...")
    
    # แปลง tags และ sources ให้อยู่ใน payload
    payload = {
        "text": summary.text,
        "sources": summary.sources,
        "tags": summary.tags,
        "date": summary.date
    }

    # สร้าง embedding ของข้อความ summary
    emb = embed_text(summary.text)

    # สร้าง point สำหรับ Qdrant
    point =  PointStruct(
        id=str(uuid.uuid4()),
        vector=emb,
        payload=payload
    )

    # upsert ลง Qdrant
    qdrant.upsert(collection_name=COLLECTION_NAME, points=[point])
    logger.info(f"Saved summary to Qdrant: {payload['text'][:50]}...")

def ai_rag_search(user_question: str):
    search_query = rewrite_query(user_question)
    
    if any(qword in user_question.lower() for qword in ["who","what","where","latest","ข่าว"]):
        threshold = 0.4
    else:
        threshold = 0.5
    vector_results = search_qdrant(search_query, threshold=threshold)
    
    if vector_results:
        return vector_results[0].payload
    else:
        search_results = search_duckduckgo(search_query)
        summary = summarize_with_llm(search_query, search_results)
        save_summary_qdrant(summary)
        
        return {
            "text": summary.text,
            "sources": summary.sources,
            "tags": summary.tags,
            "date": summary.date
        }
    