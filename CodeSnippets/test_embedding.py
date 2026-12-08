
from dotenv import load_dotenv
from openai import OpenAI

import os
load_dotenv()

# Initialize OpenAI client pointed to Ollama / OpenAI
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

response=client.embeddings.create(
    model=os.getenv("EMBED_MODEL"),
    input=["I am a good boy ","My name is Ram","I am a happy person"]
)

print(response.data[0].embedding)   #this will print embedding of first input