import os
import json
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from Embedding import embeddings_model

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
load_dotenv(os.path.join(SCRIPT_DIR, "..", ".env"))

CHUNKS_FILE = os.path.join(SCRIPT_DIR, "Clustor.JSON")
LOCAL_QDRANT_PATH = os.path.join(SCRIPT_DIR, "qdrant_db")
COLLECTION_NAME = "appinsnap_knowledge_base"


def load_chunks_as_documents(path: str) -> list:
    """
    Convert the clustered chunks JSON into a list of LangChain Document
    objects, one per chunk.

    Expected structure:
    {
      "clusters": [
        {
          "cluster_id": "C01",
          "cluster_name": "...",
          "cluster_description": "...",
          "chunks": [
            {"chunk_number": 1, "chunk_summary": "...", "chunk_content": "..."},
            ...
          ]
        },
        ...
      ]
    }

    "cluster_id" becomes the retrieval "domain" (used for filtering in
    Retreival.py / Knowledge_agent.py), so no other code needed to change.

    Each chunk also gets a "chunk_id" of the form "<cluster_id>_<chunk_number>"
    (e.g. "C02_5"). This is the "chunk_id" the agent uses to fetch one exact
    chunk's content via get_chuhnk_content() in Retreival.py -- it must stay
    unique and stable, since the agent references it directly.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find: {os.path.abspath(path)}\n"
            f"Make sure your clustered chunks JSON file is in this folder."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    for cluster in data["clusters"]:
        cluster_id = cluster["cluster_id"]
        cluster_name = cluster["cluster_name"]
        cluster_description = cluster.get("cluster_description", "")

        for chunk in cluster["chunks"]:
            documents.append(Document(
                page_content=chunk["chunk_content"],
                metadata={
                    "domain": cluster_id,                 # used for filtering/grouping
                    "domain_name": cluster_name,
                    "domain_description": cluster_description,
                    "title": f"{cluster_name} (chunk {chunk['chunk_number']})",
                    "summary": chunk["chunk_summary"],    # used as the fact's display name
                    "chunk_number": chunk["chunk_number"],
                    "chunk_id": f"{cluster_id}_{chunk['chunk_number']}",  # = fact_id
                    "source": cluster_name,               # no per-chunk URL in new format
                },
            ))
    return documents


def ingest(documents: list) -> QdrantVectorStore:
    """
    Embeds and stores documents in a local Qdrant collection.

    Always wipes any existing collection with the same name first --
    otherwise re-running this after editing Clustor.JSON (or after any
    earlier ingestion with a different chunking scheme) leaves old/stale
    chunks sitting alongside the new ones, and metadata-filtered lookups can
    surface that stale data instead of your current content.
    """
    print(f"Using local Qdrant storage at {LOCAL_QDRANT_PATH}")

    client = QdrantClient(path=LOCAL_QDRANT_PATH)
    if client.collection_exists(COLLECTION_NAME):
        print(f"Removing existing collection '{COLLECTION_NAME}' to avoid stale/duplicate chunks...")
        client.delete_collection(COLLECTION_NAME)
    client.close()

    vectorstore = QdrantVectorStore.from_documents(
        documents,
        embedding=embeddings_model,
        path=LOCAL_QDRANT_PATH,
        collection_name=COLLECTION_NAME,
    )

    print(f"Stored {len(documents)} chunks in Qdrant collection '{COLLECTION_NAME}'")
    return vectorstore


if __name__ == "__main__":
    documents = load_chunks_as_documents(CHUNKS_FILE)
    print(f"Loaded {len(documents)} chunks from {CHUNKS_FILE}")
    ingest(documents)
