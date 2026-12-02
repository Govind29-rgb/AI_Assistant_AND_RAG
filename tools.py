from datetime import datetime
import json
from utilities.utilities import log
import requests

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def curr_city_weather(city):
    url=  f"https://wttr.in/{city}?format=2"
    response= requests.get(url, timeout=5)
    response.raise_for_status()  # Raise an exception if something goes wrong 
    return response.text

def where_I_live():
    return "delhi"

TOOLS=[
    {
        "type":"function",
        "function":{
            "name":"get_current_time",
            "description":"Get the current date and time in the format YYYY-MM-DD HH:MM:SS.Only call when the user asks for the time or date",
            "parameters":{
                "type":"object",
                "properties":{},
            }
        }    
        
    },
    {
        "type":"function",
        "function":{
            "name":"curr_city_weather",
            "description":"Get the current weather for a specified city",
            "parameters":{
                "type":"object",
                "properties":{
                    "city":{
                        "type":"string",
                        "description":"The name of the city for which to get weather information"
                    }
                },
                # the following says city parameter must be passed --standard practice for industry
                "required":["city"] 
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"where_I_live",
            "description":"Get the city where I live.ONLY call when the user explicitly asks where they live, or asks for local weather without naming a city.",
            "parameters":{
                "type":"object",
                "properties":{},
            }
        }
    }

]
FUNCTION_NAME_TO_MAP={
    "get_current_time":get_current_time,
    "curr_city_weather":curr_city_weather,
    "where_I_live":where_I_live
}

def run_tool(tool_call):
    func_name = tool_call.function.name
    log(f"🔧 {func_name}{tool_call.function.arguments}")
    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError:
        func_args = {}

    fn = FUNCTION_NAME_TO_MAP.get(func_name)

    if fn:
        try:
            result = fn(**func_args)
        except Exception as e:
            result = f"❌ Error executing {func_name}: {str(e)}"
    else:
        result = f"❌ Error: Function {func_name} not found."

    log(f"    ↳ 📄 {result}")
    return result