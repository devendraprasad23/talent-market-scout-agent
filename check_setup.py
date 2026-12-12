from dotenv import load_dotenv
import os

load_dotenv()
import langgraph, langchain, pydantic

print("Imports OK")
print("Gemini key loaded:", bool(os.getenv("GOOGLE_API_KEY")))
print("Adzuna ID loaded:", bool(os.getenv("ADZUNA_APP_ID")))