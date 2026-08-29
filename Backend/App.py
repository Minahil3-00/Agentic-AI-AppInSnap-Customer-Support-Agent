import os
import sys
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))           # .../Backend
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)                         # .../PythonProject2
AGENTS_DIR = os.path.join(PROJECT_ROOT, "Agents")
INGESTION_DIR = os.path.join(PROJECT_ROOT, "Ingestion")

for path in (AGENTS_DIR, INGESTION_DIR):
    if path not in sys.path:
        sys.path.append(path)

from Knowledge_agent import answer_question            # noqa: E402
from Retreival import get_vector_store                  # noqa: E402
from Complaint_Agent import get_firestore_client, handle_complaint  # noqa: E402

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env")

router_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

app = FastAPI(title="AppInSnap Support Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

vectorstore = None
firestore_client = None


@app.on_event("startup")
def startup():
    global vectorstore, firestore_client
    vectorstore = get_vector_store()
    firestore_client = get_firestore_client()
    print("Backend ready: Qdrant + Firestore connected.")


sessions: dict = {}


def get_session(session_id: str) -> dict:
    if session_id not in sessions:
        sessions[session_id] = {
            "awaiting_complaint": False,
            "complaint_details": {},
            "complaint_asked_field": None,
        }
    return sessions[session_id]


def classify_intent(message: str) -> str:
    prompt = f"""Classify the customer's message into EXACTLY ONE category:
"information" or "complaint"

- "information": the customer is asking a question (about services,
  products, pricing, policies, how something works, company details, etc.)
- "complaint": the customer is reporting a problem, an issue, something
  that isn't working, or dissatisfaction with an AppInSnap product/service.

IMPORTANT: If the message is the customer correcting or clarifying what
they actually meant after your previous answer missed the mark (e.g.
"I asked about services, not solutions", "that's not what I meant",
"no, I meant X"), classify it as "information" -- this is conversational
clarification about their question, NOT a complaint about AppInSnap's
product or service.

Return ONLY the single word "information" or "complaint" -- nothing else.

Customer message:
{message}
"""
    response = router_llm.invoke(prompt)
    label = response.content.strip().lower()
    return "complaint" if "complaint" in label else "information"


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    intent: str
    complaint_id: str | None = None
    domain: str | None = None
    category: str | None = None
    department: str | None = None


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    session = get_session(session_id)

    if session["awaiting_complaint"]:
        intent = "complaint"
    else:
        intent = classify_intent(request.message)

    if intent == "complaint":
        result = handle_complaint(
            firestore_client,
            request.message,
            session["complaint_details"],
            session["complaint_asked_field"],
        )

        if result["status"] == "need_more_info":
            session["awaiting_complaint"] = True
            session["complaint_details"] = result["details"]
            session["complaint_asked_field"] = result["asked_field"]
            return ChatResponse(session_id=session_id, reply=result["question"], intent="complaint")
        else:
            session["awaiting_complaint"] = False
            session["complaint_details"] = {}
            session["complaint_asked_field"] = None
            reply = (
                f"Thanks. Your complaint has been registered.\n"
                f"Complaint ID: {result['complaint_id']}\n"
                f"Category: {result['category']}\n"
                f"Routed to: {result['department']}"
            )
            return ChatResponse(
                session_id=session_id,
                reply=reply,
                intent="complaint",
                complaint_id=result["complaint_id"],
                category=result["category"],
                department=result["department"],
            )

    else:  # information
        result = answer_question(vectorstore, request.message)
        top_domain = result["sources"][0]["domain"] if result["sources"] else None
        return ChatResponse(
            session_id=session_id,
            reply=result["answer"],
            intent="information",
            domain=top_domain,
        )


@app.get("/health")
def health():
    return {"status": "ok"}