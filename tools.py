from datetime import datetime
import json
import requests
from utilities.utilities import log
from rag import search_top_k_chunks


def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def curr_city_weather(city):
    r = requests.get(f"https://wttr.in/{city}?format=2", timeout=5)
    r.raise_for_status()
    return r.text


def where_I_live():
    return "delhi"


def search_knowledge_base(query):
    results = search_top_k_chunks(query, k=5)
    log(f"Knowledge base search: {query}")
    for r in results:
        log(f"  {r['similarity']:.2f}-{r['source']} #{r['chunk_id']}")
    return "\n\n".join(f"[{r['source']} #{r['chunk_id']}]\n{r['text']}" for r in results)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get current date and time (YYYY-MM-DD HH:MM:SS). Only call if asked for time or date.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "curr_city_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "where_I_live",
            "description": "Get user's city. Only call if asked where they live or local weather without a city.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search Zorvex Technologies company policies and docs.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]

FUNCTION_NAME_TO_MAP = {
    "get_current_time": get_current_time,
    "curr_city_weather": curr_city_weather,
    "where_I_live": where_I_live,
    "search_knowledge_base": search_knowledge_base,
}


def run_tool(tool_call):
    name = tool_call.function.name
    args = json.loads(tool_call.function.arguments or "{}")
    log(f"🔧 {name}{args}")
    fn = FUNCTION_NAME_TO_MAP.get(name)
    if not fn:
        return f"❌ Unknown tool: {name}"
    try:
        result = fn(**args)
    except Exception as e:
        result = f"❌ {e}"
    log(f"    ↳ 📄 {result}")
    return result