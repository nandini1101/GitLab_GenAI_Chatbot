import os
import google.generativeai as genai
from dotenv import load_dotenv

def list_models():
    load_dotenv(dotenv_path="c:/Users/hp/Projects/RAG_repo/RAG/RAG_backend/.env")
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        print("API Key not found.")
        return

    genai.configure(api_key=api_key)
    
    print("Available models:")
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(f"- {m.name}")
    except Exception as e:
        print(f"Error listing models: {e}")

if __name__ == "__main__":
    list_models()
