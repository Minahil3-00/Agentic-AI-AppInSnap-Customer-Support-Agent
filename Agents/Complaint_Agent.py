import os
import re
import json
import random
import string
from datetime import datetime, timezone

from dotenv import load_dotenv
from langchain_groq import ChatGroq

import firebase_admin
from firebase_admin import credentials, firestore

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
load_dotenv(os.path.join(SCRIPT_DIR, "..", ".env"))

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env")

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


FIREBASE_CRED_PATH = os.getenv(
    "FIREBASE_CRED_PATH",
    os.path.join(SCRIPT_DIR, "serviceAccountKey.json"),
)
COMPLAINTS_COLLECTION = "complaints"


def get_firestore_client():
    if not firebase_admin._apps:
        if not os.path.exists(FIREBASE_CRED_PATH):
            raise FileNotFoundError(
                f"Firebase credentials not found at {FIREBASE_CRED_PATH}. "
                "Download serviceAccountKey.json from Firebase Console "
                "(Project Settings -> Service Accounts)."
            )
        cred = credentials.Certificate(FIREBASE_CRED_PATH)
        firebase_admin.initialize_app(cred)
    return firestore.client()


REQUIRED_FIELDS = ["customer_name", "product_or_service", "issue_description"]

DEPARTMENT_MAP = {
    "Billing": "Finance Team",
    "Technical": "Technical Support",
    "Delivery": "Logistics Team",
    "Product Quality": "Quality Assurance",
    "Account": "Account Management",
    "Other": "General Support",
}
CATEGORIES = list(DEPARTMENT_MAP.keys())


def extract_details(conversation_text: str, existing_details: dict = None, asked_field: str = None) -> dict:
    """
    Ask the LLM to pull structured fields out of what the customer has said
    so far, and report which required fields are still missing.

    asked_field: the field we most recently asked the customer about (if
    any). This is critical for short replies like "Hina" or "refund" --
    without knowing what was asked, the LLM has no way to know a bare word
    is answering "what's your name?" versus "what product?".
    """
    existing_details = existing_details or {}

    context_hint = ""
    if asked_field:
        field_questions = {
            "customer_name": "their name",
            "product_or_service": "which product or service",
            "issue_description": "a description of the issue",
        }
        context_hint = (
            f"\nIMPORTANT: the customer was just asked for {field_questions.get(asked_field, asked_field)}. "
            f"Their message below is almost certainly answering that -- even a single word or short "
            f"phrase (e.g. a name, or a product name) should be taken as the value for \"{asked_field}\" "
            f"unless it clearly answers something else or is a new complaint entirely.\n"
        )

    prompt = f"""Extract complaint details from the customer's message(s) below.

Return ONLY valid JSON in this exact shape, nothing else:
{{
  "customer_name": "<string or null>",
  "product_or_service": "<string or null>",
  "issue_description": "<string or null>",
  "missing_fields": ["<field names still missing>"]
}}

Required fields: {REQUIRED_FIELDS}

Already known details (fill gaps, don't discard these unless contradicted):
{json.dumps(existing_details)}
{context_hint}
Customer message(s):
{conversation_text}
"""
    response = llm.invoke(prompt)
    raw = response.content.strip()

    raw = raw.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None

    if not parsed:

        parsed = {f: existing_details.get(f) for f in REQUIRED_FIELDS}
        parsed["missing_fields"] = [f for f in REQUIRED_FIELDS if not parsed.get(f)]
        return parsed
    merged = {**existing_details, **{k: v for k, v in parsed.items() if v}}

    if asked_field and not merged.get(asked_field):
        reply = conversation_text.strip()
        if reply and len(reply.split()) <= 6 and "?" not in reply:
            merged[asked_field] = reply

    merged["missing_fields"] = [f for f in REQUIRED_FIELDS if not merged.get(f)]
    return merged


def next_question_for_missing_field(field: str) -> str:
    prompts = {
        "customer_name": "Could you tell me your name, please?",
        "product_or_service": "Which product or service is this complaint about?",
        "issue_description": "Could you describe the issue in a bit more detail?",
    }
    return prompts.get(field, f"Could you provide your {field.replace('_', ' ')}?")


def classify_complaint(issue_description: str) -> str:
    prompt = f"""Classify the following customer complaint into EXACTLY ONE of these categories:
{CATEGORIES}

Return ONLY the category name, nothing else -- no punctuation, no explanation.

Complaint:
{issue_description}
"""
    response = llm.invoke(prompt)
    category = response.content.strip()
    return category if category in CATEGORIES else "Other"

def select_department(category: str) -> str:
    return DEPARTMENT_MAP.get(category, "General Support")

def generate_complaint_id() -> str:
    year = datetime.now(timezone.utc).year
    suffix = "".join(random.choices(string.digits, k=4))
    return f"CMP-{year}-{suffix}"


def register_complaint(db, details: dict, category: str, department: str) -> str:
    complaint_id = generate_complaint_id()

    doc = {
        "complaint_id": complaint_id,
        "customer_name": details.get("customer_name"),
        "product_or_service": details.get("product_or_service"),
        "issue_description": details.get("issue_description"),
        "category": category,
        "department": department,
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    db.collection(COMPLAINTS_COLLECTION).document(complaint_id).set(doc)
    return complaint_id


def handle_complaint(db, conversation_text: str, existing_details: dict = None, asked_field: str = None) -> dict:
    """
    Run one turn of the complaint pipeline.

    asked_field: the field we asked about last turn (None on the very first
    turn of a new complaint). Passing this through is what lets a bare
    one-word reply like "Hina" be correctly understood as an answer.

    Returns either:
      {"status": "need_more_info", "question": "...", "details": {...}, "asked_field": "..."}
    or:
      {"status": "registered", "complaint_id": "...", "category": "...", "department": "..."}
    """
    details = extract_details(conversation_text, existing_details, asked_field)
    missing = details.get("missing_fields", [])
    missing = [f for f in missing if f in REQUIRED_FIELDS and not details.get(f)]

    if missing:
        return {
            "status": "need_more_info",
            "question": next_question_for_missing_field(missing[0]),
            "details": details,
            "asked_field": missing[0],
        }

    category = classify_complaint(details["issue_description"])
    department = select_department(category)
    complaint_id = register_complaint(db, details, category, department)

    return {
        "status": "registered",
        "complaint_id": complaint_id,
        "category": category,
        "department": department,
    }

def main():
    db = get_firestore_client()
    print("Complaint Agent ready. Describe your issue (or 'quit' to exit).\n")

    details = {}
    asked_field = None
    try:
        while True:
            user_input = input("Customer> ").strip()
            if user_input.lower() in ("quit", "exit"):
                break
            if not user_input:
                continue

            result = handle_complaint(db, user_input, details, asked_field)

            if result["status"] == "need_more_info":
                details = result["details"]
                asked_field = result["asked_field"]
                print(f"Agent> {result['question']}\n")
            else:
                print(
                    f"Agent> Thanks. Your complaint has been registered.\n"
                    f"       Complaint ID: {result['complaint_id']}\n"
                    f"       Category: {result['category']}\n"
                    f"       Routed to: {result['department']}\n"
                )
                details = {}  # reset for a fresh complaint
                asked_field = None

    finally:
        pass  


if __name__ == "__main__":
    main()