# storing KB in DB.Retrieving top k from the vector DB


from dotenv import load_dotenv
from openai import OpenAI

import os
load_dotenv()

# Initialize OpenAI client pointed to Ollama / OpenAI
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)
from dotenv import load_dotenv
from openai import OpenAI
import numpy
import os
load_dotenv()

# Initialize OpenAI client pointed to Ollama / OpenAI
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

EMBED_MODEL=os.getenv("EMBED_MODEL")
KB_FOLDER=os.getenv("KB_FOLDER")
#minimum score for a match. A starting value, not tuned: check the scores on your own questions
MIN_SIMILARITY=float(os.getenv("MIN_SIMILARITY","0.3"))

def get_embedding(text):
    response=client.embeddings.create(
    model=EMBED_MODEL,
    input=text
    )
    return response.data[0].embedding
def cosine_similarity(vec1,vec2):
    dot_product=numpy.dot(vec1,vec2)
    norm_vec1=numpy.linalg.norm(vec1)
    norm_vec2=numpy.linalg.norm(vec2)
    return dot_product/(norm_vec1*norm_vec2)

#load the document in an array from 
def load_documents_from_folder(folder=KB_FOLDER): 


    documents = []
    for filename in os.listdir(folder):
        if filename.endswith(".txt"):  # Assuming text files
            #utf-8 encoding to convert char into bytes ,as computer can only understand bytes
            with open(os.path.join(folder, filename), 'r', encoding='utf-8') as file:
                #one chunk per section: sections are separated by a blank line
                for section in file.read().split("\n\n"):
                    if section.strip():
                        documents.append({
                            "source":filename,
                            "text":section.strip()
                        })
    return documents

#add embedding to the document vector


#add embedding to the document vector
def add_embedding_to_documents(documents):
    for doc in documents:
        vector=get_embedding(doc["text"])
        doc["vector"]=vector


#search for top k documents from the document vector based on the query
def search_top_k_documents(query, documents, k=3, min_similarity=MIN_SIMILARITY):
    query_vector=get_embedding(query)

    results=[]
    for doc in documents:
        similarity=cosine_similarity(query_vector, doc["vector"])
        results.append({
            "similarity":similarity,
            "source":doc["source"],            
            "text":doc["text"],
            "size":len(doc["text"])
            
        })
        results.sort(key=lambda x: x["similarity"], reverse=True) 
    #drop weak matches, so an unrelated question can return nothing
    return [r for r in results[:k] if r["similarity"]>=min_similarity]


def test_search():
    documents=load_documents_from_folder()
    add_embedding_to_documents(documents)
    query="What is the capital of France?"
    top_k_results=search_top_k_documents(query,documents,k=3)
    if not top_k_results:
        print("No relevant documents found.")
    for result in top_k_results:
        print(f"Source: {result['source']}, Similarity: {result['similarity']}, Size: {result['size']}")
        print(f"Text: {result['text']}")
        print("--------------------------------------------------")

test_search()
