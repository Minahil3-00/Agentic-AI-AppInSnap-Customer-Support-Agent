
import os
import sys
from dotenv import load_dotenv
from langchain_groq import ChatGroq

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))          # .../Agents
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)                        # .../PythonProject2
INGESTION_DIR = os.path.join(PROJECT_ROOT, "Ingestion")

for path in (SCRIPT_DIR, INGESTION_DIR):
    if path not in sys.path:
        sys.path.append(path)

from Knowledge_agent import answer_question          # noqa: E402
from Retreival import get_vector_store                # noqa: E402
from Complaint_Agent import get_firestore_client, handle_complaint  # noqa: E402

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env")

router_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


def classify_intent(message: str) -> str:
    prompt = f"""Classify the customer's message into EXACTLY ONE category:
"information" or "complaint"

- "information": the customer is asking a question (about services,
  products, pricing, policies, how something works, company details, etc.)
- "complaint": the customer is reporting a problem, an issue, something
  that isn't working, or dissatisfaction with a product/service.

Return ONLY the single word "information" or "complaint" -- nothing else.

Customer message:
{message}
"""
    response = router_llm.invoke(prompt)
    label = response.content.strip().lower()
    return "complaint" if "complaint" in label else "information"


def main():
    vectorstore = get_vector_store()
    firestore_client = get_firestore_client()

    print("Support Agent ready. Type a message (or 'quit' to exit).\n")

    awaiting_complaint_details = False
    complaint_details = {}
    complaint_asked_field = None

    while True:
        user_input = input("Customer> ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue

        if awaiting_complaint_details:
            intent = "complaint"
        else:
            intent = classify_intent(user_input)

        if intent == "complaint":
            result = handle_complaint(
                firestore_client, user_input, complaint_details, complaint_asked_field
            )

            if result["status"] == "need_more_info":
                awaiting_complaint_details = True
                complaint_details = result["details"]
                complaint_asked_field = result["asked_field"]
                print(f"Agent> {result['question']}\n")
            else:
                awaiting_complaint_details = False
                complaint_details = {}
                complaint_asked_field = None
                print(
                    f"Agent> Thanks. Your complaint has been registered.\n"
                    f"       Complaint ID: {result['complaint_id']}\n"
                    f"       Category: {result['category']}\n"
                    f"       Routed to: {result['department']}\n"
                )

        else:  # information
            result = answer_question(vectorstore, user_input)
            print(f"Agent> {result['answer']}\n")


if __name__ == "__main__":
    main()
