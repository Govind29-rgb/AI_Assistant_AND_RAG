# standard library imports
import os
from types import SimpleNamespace

# third-party imports
from dotenv import load_dotenv
from openai import OpenAI

# local imports
from tools import TOOLS, run_tool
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


def stream_chat(history):
    full_response = ""
    calls = {}
    label_printed = False

    try:
        stream = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=history,
            tools=TOOLS,
            stream=True,
        )

        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # Streaming of messages
            if delta.content:
                if not label_printed:
                    print("🤖 Assistant: ", end="", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content

            # Streaming of tool calls
            for tc in delta.tool_calls or []:
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
                )
                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments
    except KeyboardInterrupt:
        print("\n👋 Exiting the chat...")

    print()
    calls_list = [calls[key] for key in sorted(calls.keys())]
    return full_response, calls_list


def build_tool_calls_payload(tool_calls):
    """Converts tool calls into dict format for submission to the LLM."""
    return [
        {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            },
        }
        for tool_call in tool_calls
    ]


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

    for step in range(MAX_STEPS):
        full_response, tool_calls = stream_chat(messages)

        # If the model did NOT request any tool calls, we have our final answer
        if not tool_calls:
            messages.append({"role": "assistant", "content": full_response})
            if not full_response:
                print("🤖 Assistant: [Empty response]")
            break

        log(f"⚙️ Step {step + 1}: Model requested tool calls: {[tc.function.name for tc in tool_calls]}")

        # 1. Append the assistant message containing the tool calls to history
        messages.append({
            "role": "assistant",
            "content": full_response or None,
            "tool_calls": build_tool_calls_payload(tool_calls),
        })

        # 2. Execute each requested tool call and append the results
        for tc in tool_calls:
            result = run_tool(tc)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })
    else:
        early_exit_msg = "⚠️ Early exit: Max steps reached without a final answer."
        messages.append({"role": "assistant", "content": early_exit_msg})