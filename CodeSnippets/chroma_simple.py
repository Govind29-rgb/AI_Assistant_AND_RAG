import os
from openai import OpenAI
from dotenv import load_dotenv
import chromadb

load_dotenv()

client=OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL=os.getenv("EMBED_MODEL")

def get_embedding(text):
    response=client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding

chunks={
        "c0":"Leave Policy - Maternity Leave\nMaternity leave is 26 weeks of paid leave for the first two children.",
        "c1":"Medical Policy - Maternity Cover\nHospitalization for childbirth is covered up to 75,000 rupees.",
        "c2":"Travel Expense - Reimbursement\nSubmit expense claims within 30 days of the trip. Approved claims are reimbursed",
        "c3":"Tech Docs - Deployment Windows\nProduction deployments are allowed on Tuesdays and Thursdays between 11 AM and 4",
}

# converting ids into a set of array to pass it to chromadb
idx=list(chunks.keys()) 
documents=list(chunks.values())

embeddings=[]
for s in documents:
    embedding=get_embedding(s)
    embeddings.append(embedding)

# normat chromadb.client does not create a persistent memory ,if we shut off the laptop and gain turn it on ,entire process should not be repeated ,means the chunks created must be saved 



chroma= chromadb.PersistentClient(path="./chromadbStorage")

zorvex_collection=chroma.get_or_create_collection(
    name="zorvex_collection",
    configuration={
        "hnsw":{
            "space":"cosine",
        }
    }
)

# if some id is not there it will be created and added,if it is already there it will be fetched ,thats the use of upsert 
#say if an entry was already there ,and the entry value was updated ,then it will be updated in the db using upsert 

zorvex_collection.upsert( 
    ids=idx,
    documents=documents,
    embeddings=embeddings
)


query="where is the production deployment allowed"
query_embedding=get_embedding(query)

results=zorvex_collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

print(results)