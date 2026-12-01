import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from tools import FUNCTION_NAME_TO_MAP, TOOLS

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI client pointed to Ollama / OpenAI
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

# Initialize conversation history
messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful assistant. Respond naturally to casual greetings "
            "and general conversation without calling any tools. ONLY call a tool "
            "when the user explicitly asks for information that requires it (like "
            "asking for the current time or date)."
        ),
    }
]
MAX_STEPS = 10  # Maximum number of steps to prevent infinite loops

while True:
    try:
        user_input = input("User: ")
    except (KeyboardInterrupt, EOFError):
        print("\nExiting the chat...")
        break

    if user_input.lower() in ["exit", "quit", "bye", "goodbye", "stop"]:
        print("Exiting the chat...")
        break

    messages.append({"role": "user", "content": user_input})

    # Handle model generation and potential tool calls in a loop
    final_response = ""

    for step in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS if TOOLS else None,
        )

        msg = response.choices[0].message

        # If the model did NOT request any tool calls, we have our final answer
        if not msg.tool_calls:
            final_response = msg.content or ""
            messages.append({"role": "assistant", "content": final_response})
            break

        # 1. Append the assistant message containing the tool calls to history
        messages.append(msg)

        # 2. Execute each requested tool call and append the results
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            try:
                func_args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                func_args = {}

            fn = FUNCTION_NAME_TO_MAP.get(func_name)

            if fn:
                try:
                    result = fn(**func_args)
                except Exception as e:
                    result = f"Error executing {func_name}: {str(e)}"
            else:
                result = f"Error: Function {func_name} not found."

            # Append the tool execution result back to messages
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })
    else:
        final_response = "Early exit: Max steps reached without a final answer."
        messages.append({"role": "assistant", "content": final_response})

    print(f"Assistant: {final_response or '[Empty response]'}")