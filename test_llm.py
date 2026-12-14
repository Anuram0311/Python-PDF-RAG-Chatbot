from dotenv import load_dotenv
from google import genai
import os


# Load API key from .env
load_dotenv()

# Get API key
api_key = os.getenv("GEMINI_API_KEY")

# Connect to Gemini
client = genai.Client(api_key=api_key)

# Send a question to Gemini
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain Python in simple English."
)

# Print the answer
print(response.text)