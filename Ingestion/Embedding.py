import os
from dotenv import load_dotenv
from langchain_cohere import CohereEmbeddings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))
load_dotenv(os.path.join(SCRIPT_DIR, "..", ".env"))

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
if not COHERE_API_KEY:
    raise ValueError(
        "COHERE_API_KEY not found in .env. Get a free key at "
        "https://dashboard.cohere.com/api-keys and add it to your .env file."
    )

embeddings_model = CohereEmbeddings(
    model="embed-english-v3.0",
    cohere_api_key=COHERE_API_KEY,
)
