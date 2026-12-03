import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client=OpenAI(
    base_url=os.getenv("Base_URL"),
    api_key=os.getenv("API_KEY")
)

stream=client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[
        {
            "role":"user",
            "content":"Explain API in 100 words."
        }
        
    ],
    stream=True
)

full_response=""
for chunk in stream:
    piece=chunk.choices[0].delta.content
    # if piece is not none then print
    if piece: 
        print(piece,end="",flush=True) 
        full_response+=piece
#here we write end ="" as by default print adds a new line after each print statement ,so to print every token in the same line we use end 
#also we write flush =true so that as soon as a token is generated it is flushed to the console ,allows streaming on the same line 

print(full_response) #this full response will be sent to LLM for history 