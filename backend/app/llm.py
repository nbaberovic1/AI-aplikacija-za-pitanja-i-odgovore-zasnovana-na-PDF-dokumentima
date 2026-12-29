from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import GOOGLE_API_KEY

vision_llm = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",       
    google_api_key=GOOGLE_API_KEY,
    max_retries=3,           
    timeout=90,      
    max_output_tokens=600    
)

chat_llm = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",
    temperature=0.2,
    response_mime_type="application/json"
)