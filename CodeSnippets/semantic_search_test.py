
from dotenv import load_dotenv
from openai import OpenAI

import os
load_dotenv()
import numpy 

# Initialize OpenAI client pointed to Ollama / OpenAI
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)


def get_embedding(text):
    response=client.embeddings.create(
    model=os.getenv("EMBED_MODEL"),
    input=text
    )
    return response.data[0].embedding

def cosine_similarity(vec1,vec2):
    dot_product=numpy.dot(vec1,vec2)
    norm_vec1=numpy.linalg.norm(vec1)
    norm_vec2=numpy.linalg.norm(vec2)
    return dot_product/(norm_vec1*norm_vec2)

text1="I love programming "
text2="I enjoy coding"
text3="Messi is the best football player in the world"

embedding1=get_embedding(text1)
embedding2=get_embedding(text2)
embedding3=get_embedding(text3)

cosine_sim_1_2=cosine_similarity(embedding1,embedding2)
cosine_sim_1_3=cosine_similarity(embedding1,embedding3)

print(f"Cosine similarity between '{text1}' and '{text2}': {cosine_sim_1_2}")
print(f"Cosine similarity between '{text1}' and '{text3}': {cosine_sim_1_3}")