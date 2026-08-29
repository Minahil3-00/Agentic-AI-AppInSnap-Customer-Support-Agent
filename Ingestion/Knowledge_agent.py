import os
import json
from typing import List
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from Retreival import list_chunks, get_chunk_content, get_chunks_content, get_vector_store
from Vector_store import CHUNKS_FILE

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
load_dotenv(os.path.join(SCRIPT_DIR, "..", ".env"))

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env")

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

def _load_clusters() -> list:
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        {
            "id": c["cluster_id"],
            "name": c["cluster_name"],
            "description": c.get("cluster_description", ""),
        }
        for c in data["clusters"]
    ]


CLUSTERS = _load_clusters()
_CLUSTER_LIST_TEXT = "\n".join(
    f"- id={c['id']} | name={c['name']} | description={c['description']}"
    for c in CLUSTERS
)

_vectorstore = None


def set_vectorstore(vs):
    global _vectorstore
    _vectorstore = vs

@tool
def explore_cluster(cluster_id: str) -> str:
    """Explore a Cluster: lists every chunk inside it as "chunk_id: short
    name" pairs -- NOT full content, just lightweight labels. Call this
    FIRST after picking a cluster_id from the list in your instructions.
    Use the chunk_id values you see here to call explore_chunks next for
    whichever chunks are actually relevant to the customer's question.

    If the customer's question is broad (e.g. "list all your services",
    "what are all your policies") the short names returned here are
    often enough to answer directly -- in that case you don't need to
    call explore_chunks at all.
    """
    chunks = list_chunks(_vectorstore, cluster_id)
    if not chunks:
        return "No chunks found in this cluster."
    return "\n".join(f"{c['chunk_id']}: {c['chunk_name']}" for c in chunks)


@tool
def explore_chunks(chunk_ids: List[str]) -> str:
    """Explore Chunks: given one or more chunk_id values (from
    explore_cluster), returns each chunk's FULL content. Pass a list with
    just one chunk_id if only one chunk is relevant, or several if the
    customer's question needs information spread across multiple chunks
    -- this fetches them all in a single batched call rather than one
    call per chunk. Only request the chunk_id(s) that are actually
    relevant to the question, not every chunk_id you saw.
    """
    if not chunk_ids:
        return "No chunk_ids provided."
    contents = get_chunks_content(_vectorstore, chunk_ids)
    if not contents:
        return "No matching chunks found."
    parts = []
    for cid in chunk_ids:
        if cid in contents:
            parts.append(f"[{cid}] {contents[cid]}")
        else:
            parts.append(f"[{cid}] NOT FOUND")
    return "\n\n".join(parts)


TOOLS = [explore_cluster, explore_chunks]
TOOL_MAP = {t.name: t for t in TOOLS}
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = f"""You are a helpful customer support assistant for AppInSnap, an IT company based in Islamabad, Pakistan.

AppInSnap's knowledge base is organized into these Clusters (topic areas). Read the customer's
question and decide FOR YOURSELF which cluster_id fits best -- match it to the name/description
below, using your own judgment. Do not guess a cluster_id that isn't in this list.

{_CLUSTER_LIST_TEXT}

You have two tools, meant to be used in sequence to keep token usage low:
1. explore_cluster -- call this with the cluster_id you chose above. Returns every chunk's id and
   a short name (NOT full content) -- lightweight, so this is always cheap even for large clusters.
2. explore_chunks -- call this with the specific chunk_id(s) (one or several) that actually matter
   for the customer's question, to get their full content. Only request what you need.

Workflow:
- If the customer's question is broad ("list everything", "what are all your X") the short names
  from explore_cluster are often sufficient -- answer directly from those without calling
  explore_chunks, to keep the response cheap.
- If the customer's question needs exact detail (a number, deadline, specific wording, a feature
  description) that a short name can't capture reliably, call explore_chunks for just the relevant
  chunk_id(s) to get the exact content before answering.
- If a question could plausibly span more than one cluster, call explore_cluster once per relevant
  cluster_id rather than guessing a single one.

Only answer using information returned by these tools. If the tools don't return enough information
to answer confidently, say so honestly instead of guessing.

Chunk ids and short names are for your own internal reasoning only. NEVER include chunk_id values,
cluster ids, or any other internal identifiers in your reply to the customer -- the customer should
see a clean, natural answer with no references to chunks, clusters, or internal IDs. Write it as
normal prose or a plain bullet list, the way a human support agent would.

Keep the answer concise and professional.
"""

VERIFY_PROMPT_TEMPLATE = """You are a strict fact-checker reviewing a customer support answer before it is sent.

Customer's question:
{question}

Draft answer (about to be sent to the customer):
{draft_answer}

Raw information that was actually retrieved to answer this (the ONLY source of truth -- treat
anything not in here as unconfirmed, even if it sounds plausible):
{context}

Check every specific claim in the draft answer against the retrieved information above. A claim
counts as grounded ONLY if the retrieved information explicitly states it -- being on the same
general topic is NOT enough. In particular, watch for the draft answer repeating the customer's own
specific wording (a use-case, feature, or guarantee) back to them as if confirmed, when the
retrieved information only supports a broader/general version of it.

Output ONLY the final answer to send the customer:
- If every claim is grounded, output the draft answer unchanged.
- If any claim is not grounded, output a corrected version: keep what's grounded, and for anything
  ungrounded, replace it with an honest, appropriately hedged statement (describe the general
  capability that IS supported, and say the specific point wasn't confirmed) instead of removing it
  silently.
Do not explain your reasoning, do not add labels like "Corrected:" -- output only the final
customer-facing answer text, written the way a human support agent would.
"""


def _verify_groundedness(question: str, draft_answer: str, context: str) -> str:
    if not context.strip():
        return draft_answer
    verify_prompt = VERIFY_PROMPT_TEMPLATE.format(
        question=question, draft_answer=draft_answer, context=context
    )
    response = llm.invoke(verify_prompt)
    return response.content.strip()


def _domain_from_chunk_id(chunk_id: str) -> str:
    return chunk_id.rsplit("_", 1)[0] if "_" in chunk_id else chunk_id


def answer_question(vectorstore, question: str) -> dict:
    """
    Runs the agentic tool-calling loop: the LLM decides the cluster_id
    itself (from the cluster list in the system prompt), then explores
    that cluster's chunks (lightweight id+name only), then fetches full
    content only for the specific chunk_id(s) it decides are relevant.
    That draft answer is then passed through a groundedness verification
    pass -- using only the full chunk content actually retrieved -- before
    being returned.
    """
    set_vectorstore(vectorstore)

    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]
    sources = []
    retrieved_context = []  # full chunk content only (from explore_chunks), used for verification

    for round_num in range(7):  # safety cap on tool-call rounds
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            final_answer = _verify_groundedness(
                question, response.content, "\n\n".join(retrieved_context)
            )
            return {"answer": final_answer, "sources": sources}

        for call in response.tool_calls:
            tool_fn = TOOL_MAP[call["name"]]
            result = tool_fn.invoke(call["args"])
            print(f"[debug] round {round_num}: called {call['name']}({call['args']}) -> {len(str(result))} chars")

            if call["name"] == "explore_cluster":
                cluster_id = call["args"].get("cluster_id")
                if cluster_id:
                    sources.append({"domain": cluster_id})
            elif call["name"] == "explore_chunks":
                chunk_ids = call["args"].get("chunk_ids", [])
                for cid in chunk_ids:
                    sources.append({"domain": _domain_from_chunk_id(cid)})
                retrieved_context.append(str(result))

            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return {
        "answer": (
            "I'm having trouble finding that information right now. "
            "Could you rephrase, or would you like me to connect you with our support team?"
        ),
        "sources": sources,
    }


def main():
    vectorstore = get_vector_store()
    print("Knowledge Agent (agentic tools) ready. Type a question (or 'quit' to exit).\n")

    while True:
        question = input("Q> ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        result = answer_question(vectorstore, question)
        print(f"\nA> {result['answer']}\n")
        if result["sources"]:
            clusters_used = sorted(set(s["domain"] for s in result["sources"] if s.get("domain")))
            if clusters_used:
                print(f"Clusters used: {', '.join(clusters_used)}")
        print()


if __name__ == "__main__":
    main()