from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

models = [
    "models/gemini-2.0-flash",
    "models/gemini-1.5-flash",
    "models/gemini-1.5-pro",
    "gemini-2.0-flash-001",
    "gemini-1.5-flash-001",
]

for model in models:
    try:
        llm = ChatGoogleGenerativeAI(
            model=model,
            temperature=0.1,
            max_tokens=50
        )
        response = llm.invoke("Say hello.")
        print(f"✅ {model} works!")
        print(f"Response: {response.content}")
        break
    except Exception as e:
        print(f"❌ {model} failed: {str(e)[:60]}")