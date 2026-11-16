from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import GOOGLE_API_KEY

vision_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",       
    google_api_key=GOOGLE_API_KEY,
    max_retries=2,           
    timeout=90,      
    max_output_tokens=600    
)

chat_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.2,
    model_kwargs={"response_mime_type": "application/json"}
)