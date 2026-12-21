import os
import json 
from datetime import datetime 
from dotenv import load_dotenv 

load_dotenv()

CHAT_FOLDER=os.getenv("CHAT_FOLDER") or "chats"

def load_chat(path):
    try:
        with open(path,"r",encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def save_chat(path, messages):
    os.makedirs(CHAT_FOLDER, exist_ok=True)

    # if the chat is new ,we have to save it .If the chat is already there we need to update it 
    if path is None:
        fileName = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(CHAT_FOLDER, f"{fileName}.json")

    data = {
        "title": messages[0]["content"][:40],
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "messages": messages,
    }

    # Write to a temporary file first, then replace the real file in one step
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)

    return path

#loading the chat 
def load_chat(path):
    with open(path,"r",encoding="utf-8") as f:
        data=json.load()

    return data


#List the saved chats in sorted order 
def list_chats():
    # what if the chat history does not exist
    if not CHAT_FOLDER or not os.path.exists(CHAT_FOLDER):
        return []

    chats=[]
    # so since chats are stored in .json format ,we have to access it one by one 
    for chat_file_name in os.listdir(CHAT_FOLDER):
        if not chat_file_name.endswith(".json"):
            continue

        path=os.path.join(CHAT_FOLDER,chat_file_name)
        data=load_chat(path)
        if data is None:
            print(f"skipped unreadable chat file {chat_file_name}")
            continue

        messages=data.get("messages") or []
        chats.append(
            {
                "path":path,
                "title":data.get("title","(untitled)"),
                "updated":data.get("updated",""),
                "count":len(messages)
            }
        )
    chats.sort(key=lambda c:c["updated"],reverse=True)
    return chats


