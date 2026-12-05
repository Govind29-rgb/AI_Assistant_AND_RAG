import os
from types import SimpleNamespace
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS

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
            "content":"Tell me the weather of pune and delhi"
        }

        
    ],
    tools=TOOLS, 
    stream=True

)

full_response=""
calls ={} #index->tool call --its important as 
#In streaming of tool calls ,LLMs can send the output in interlieved order
#we have to sort it ,for that mapping is needed 

for chunk in stream:
    delta=chunk.choices[0].delta
    # if piece is not none then print

    #following line says if tool call is req or if no tool call is requested
    for tc in (delta.tool_calls or []):
        #following line says if after iterating into tool calls list ,
        #if tool call exists then assign to obj ,else create a new entry in calls dict with index as key and value as a SimpleNamespace object with id,function name and arguments as empty strings
        obj=calls.setdefault(
            tc.index,
            SimpleNamespace(id=None,function=SimpleNamespace(name=" ",arguments=" ")),
        )
        if tc.id:
            obj.id=tc.id
        if tc.function and tc.function.name:
            obj.function.name=tc.function.name
        if tc.function and tc.function.arguments:
            obj.function.arguments=tc.function.arguments

#here we will maintain a sorted order ,to submit to the llm maintain the order 
calls_list=[]
for key in sorted(calls.keys()):
    calls_list.append(calls[key])