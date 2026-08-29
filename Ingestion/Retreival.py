import os
from dotenv import load_dotenv
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

from Embedding import embeddings_model
from Vector_store import LOCAL_QDRANT_PATH, COLLECTION_NAME

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
load_dotenv(os.path.join(SCRIPT_DIR, "..", ".env"))


def get_vector_store() -> QdrantVectorStore:
    """Connects to the existing local Qdrant collection (does not re-embed anything)."""
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings_model,
        path=LOCAL_QDRANT_PATH,
        collection_name=COLLECTION_NAME,
    )


def list_chunks(vectorstore: QdrantVectorStore, domain: str, limit: int = 500) -> list:
    """
    Explore a Cluster: returns every chunk stored under one domain (cluster_id),
    as {"chunk_id", "chunk_name"} dicts -- no embeddings/similarity search
    involved, this is a pure metadata filter (Qdrant scroll) over the data
    that was already embedded and stored during ingestion.

    chunk_id   = the chunk's "chunk_id" metadata (e.g. "C02_5")
    chunk_name = the chunk's "summary" metadata (the chunk_summary from the
                 source JSON)

    Use this first to see what chunks exist inside a cluster, then pick the
    relevant chunk_id(s) and call get_chunk_content() to get their full text.
    """
    points, _ = vectorstore.client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[FieldCondition(key="metadata.domain", match=MatchValue(value=domain))]
        ),
        limit=limit,
        with_payload=True,
    )
    metadata_key = vectorstore.metadata_payload_key

    chunks = []
    for point in points:
        payload = point.payload or {}
        meta = payload.get(metadata_key, {}) or {}
        chunk_id = meta.get("chunk_id")
        if chunk_id:
            chunks.append({"chunk_id": chunk_id, "chunk_name": meta.get("summary", "")})

    def _chunk_number(chunk_id: str) -> int:
        try:
            return int(chunk_id.rsplit("_", 1)[-1])
        except (ValueError, IndexError):
            return 0

    chunks.sort(key=lambda c: _chunk_number(c["chunk_id"]))
    return chunks


def get_chunk_content(vectorstore: QdrantVectorStore, chunk_id: str) -> str:
    """
    Explore a Chunk: given a chunk_id returned by list_chunks() (e.g. "C02_5"),
    returns that exact chunk's full content -- again a direct metadata
    filter (Qdrant scroll) on "chunk_id", not a similarity search.

    Returns None if no chunk with that chunk_id exists.
    """
    points, _ = vectorstore.client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[FieldCondition(key="metadata.chunk_id", match=MatchValue(value=chunk_id))]
        ),
        limit=1,
        with_payload=True,
    )
    if not points:
        return None

    content_key = vectorstore.content_payload_key
    payload = points[0].payload or {}
    return payload.get(content_key, "")


def get_chunks_content(vectorstore: QdrantVectorStore, chunk_ids: list) -> dict:
    """
    Batch version of get_chunk_content(): given several chunk_ids at once,
    fetches all of them in a SINGLE Qdrant query (using MatchAny) instead of
    one query per chunk_id.

    This exists specifically for "list everything" style questions -- a
    cluster can have 30+ chunks, and fetching them one chunk_id per tool call
    would need 30+ back-and-forth rounds with the LLM (slow, and risks
    hitting the tool-call round limit before finishing). Fetching them all
    in one call avoids that entirely.

    Returns a dict {chunk_id: content} -- chunk_ids with no match are simply
    absent from the result (caller should check for missing keys).
    """
    if not chunk_ids:
        return {}

    points, _ = vectorstore.client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[FieldCondition(key="metadata.chunk_id", match=MatchAny(any=chunk_ids))]
        ),
        limit=len(chunk_ids),
        with_payload=True,
    )

    content_key = vectorstore.content_payload_key
    metadata_key = vectorstore.metadata_payload_key

    result = {}
    for point in points:
        payload = point.payload or {}
        meta = payload.get(metadata_key, {}) or {}
        cid = meta.get("chunk_id")
        if cid:
            result[cid] = payload.get(content_key, "")
    return result


def print_chunk(chunk_id: str, content: str):
    """Prints one chunk's id and full content (no truncation)."""
    print("-" * 80)
    print(f"chunk_id={chunk_id}")
    print("-" * 80)
    print(content)
    print()


def interactive_test(vectorstore: QdrantVectorStore):
    """
    Simple manual tester for the lookup functions actually used by the
    agent. Type commands at a prompt ('quit' to exit):

        list:C02                    -> show every chunk_id + name inside cluster C02
        chunk:C02_5                  -> show the full content of that one chunk_id
        chunks:C02_5,C02_6,C02_7      -> show the content of several chunk_ids in one call
    """
    print("\nKnowledge Base Tester -- ask a question (type 'quit' to exit)\n")
    print("Commands: 'list:<cluster_id>', 'chunk:<chunk_id>', or 'chunks:<id1>,<id2>,...'\n")

    while True:
        try:
            raw = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue
        if raw.lower() in ("quit", "exit", "q"):
            break

        if raw.startswith("list:"):
            domain = raw.split(":", 1)[1].strip()
            chunks = list_chunks(vectorstore, domain)
            print(f"\n{len(chunks)} chunk(s) found.\n")
            for c in chunks:
                print(f"  chunk_id={c['chunk_id']} | name={c['chunk_name']}")
            print()
        elif raw.startswith("chunks:"):
            chunk_ids = [c.strip() for c in raw.split(":", 1)[1].split(",") if c.strip()]
            contents = get_chunks_content(vectorstore, chunk_ids)
            print(f"\n{len(contents)}/{len(chunk_ids)} chunk(s) found.\n")
            for cid in chunk_ids:
                if cid in contents:
                    print_chunk(cid, contents[cid])
                else:
                    print(f"  chunk_id={cid} -> NOT FOUND\n")
        elif raw.startswith("chunk:"):
            chunk_id = raw.split(":", 1)[1].strip()
            content = get_chunk_content(vectorstore, chunk_id)
            if content is None:
                print(f"\nNo chunk found with chunk_id '{chunk_id}'.\n")
            else:
                print()
                print_chunk(chunk_id, content)
        else:
            print("Unrecognized command. Use 'list:<cluster_id>', 'chunk:<chunk_id>', or 'chunks:<id1>,<id2>,...'.")


if __name__ == "__main__":
    vectorstore = get_vector_store()
    interactive_test(vectorstore)