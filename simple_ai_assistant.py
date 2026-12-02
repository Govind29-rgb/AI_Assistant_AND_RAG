#standard library imports
import os

#third party imports
import json
from dotenv import load_dotenv
from openai import OpenAI

#
from tools import TOOLS,run_tool
from utilities.utilities import log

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
        user_input = input("🧑 User: ")
    except (KeyboardInterrupt, EOFError):
        print("\n👋 Exiting the chat...")
        break

    if user_input.lower() in ["exit", "quit", "bye", "goodbye", "stop"]:
        print("👋 Exiting the chat...")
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
        log(f"⚙️ Step {step + 1}: Model requested tool calls: {[tc.function.name for tc in msg.tool_calls]}")

        # 1. Append the assistant message containing the tool calls to history
        messages.append(msg)

        # 2. Execute each requested tool call and append the results
        for tool_call in msg.tool_calls:
            result=run_tool(tool_call)
            # Append the tool execution result back to messages
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })
    else:
        final_response = "⚠️ Early exit: Max steps reached without a final answer."
        messages.append({"role": "assistant", "content": final_response})

    print(f"🤖 Assistant: {final_response or '[Empty response]'}")