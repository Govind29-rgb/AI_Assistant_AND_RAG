# standard library imports
import os
from types import SimpleNamespace

# third-party imports
from dotenv import load_dotenv
from openai import OpenAI

# local imports
from tools import TOOLS, run_tool
from utilities.utilities import log
from memory import list_chats, load_chat, save_chat

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI client pointed to Ollama / OpenAI
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

SYSTEM_MESSAGE = [
    {
        "role": "system",
        "content": (
            "You are a helpful, humble assistant for Zorvex Technologies employees. "
            "Answer general questions (programming, science, advice) from your own knowledge. "
            "Use get_current_time, get_city_weather and get_user_city only for the current time, "
            "the weather, or the user's city. "
            "For ANY question about Zorvex policies, benefits, leave, medical cover, HR, hiring, "
            "tech processes, incident reports or travel expenses, "
            "you MUST first call search_knowledge_base. "
            "Answer company questions ONLY from the text that search_knowledge_base returns. "
            "Do not use outside knowledge for company facts. "
            "After the answer, cite the source like (leave_policy.txt #3). "
            "If the returned text does not contain the answer, say exactly: "
            "I could not find this in the knowledge base. "
            "Keep answers under 100 words."
        ),
    }
]

# Initialize conversation history
messages = list(SYSTEM_MESSAGE)
MAX_STEPS = 10  # Maximum number of steps to prevent infinite loops


def strip_leading_system(history):
    idx = 0
    while idx < len(history) and history[idx].get("role") == "system":
        idx += 1
    return history[idx:]


def save_current_chat(chat_file_path, messages):
    body = strip_leading_system(messages)
    if not body:
        return chat_file_path
    return save_chat(chat_file_path, body)


def stream_chat(history):
    full_response = ""
    calls = {}
    label_printed = False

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


def show_chats(chats):
    for chat_number, chat in enumerate(chats, start=1):
        print(
            f"{chat_number}. {chat['title']} - {chat['count']} messages "
            f"(last updated: {chat['updated']})"
        )


def load_into_messages(data):
    return list(SYSTEM_MESSAGE) + strip_leading_system(data["messages"])


# before starting the chat loop, give option to resume the old chat
# we give messages array every time to the LLM, as they are stateless right
# so we will just append the old chats to the array and send it to the LLM
existing_chats = list_chats()
chat_file_path = None

if existing_chats:
    last_chat = existing_chats[0]
    answer = input(f"Continue your last chat \"{last_chat['title']}\"? (y/n): ").strip().lower()
    if answer == "y":
        data = load_chat(last_chat["path"])
        if data is not None:
            messages = load_into_messages(data)
            chat_file_path = last_chat["path"]
            print(f"Resumed {last_chat['title']} ({len(data['messages'])} messages)")

while True:
    try:
        user_input = input("🧑 User: ")
    except (KeyboardInterrupt, EOFError):
        chat_file_path = save_current_chat(chat_file_path, messages)
        print("\n👋 Exiting the chat...")
        break

    command = user_input.strip().lower()
    if command in ["exit", "quit", "bye", "goodbye", "stop"]:
        chat_file_path = save_current_chat(chat_file_path, messages)
        print("👋 Exiting the chat...")
        break

    # user can also tell /new, /chats, /resume
    # we have to just create an empty array and put system prompt to it
    if command == "/new":
        chat_file_path = save_current_chat(chat_file_path, messages)
        messages = list(SYSTEM_MESSAGE)
        chat_file_path = None
        print("New chat started. The old chat is saved.")
        continue

    # goal is to list all the chats
    if command == "/chats":
        chats = list_chats()
        if chats:
            show_chats(chats)
        else:
            print("No saved chats available")
        continue

    # list the chats, and select the chat to be resumed
    if command == "/resume":
        chats = list_chats()
        if not chats:
            print("No chats to resume")
            continue

        show_chats(chats)
        choice = input("Chat number to resume (press enter to cancel): ").strip()
        if not choice:
            continue

        if not choice.isdigit() or not (1 <= int(choice) <= len(chats)):
            print("Invalid choice")
            continue

        picked_chat = chats[int(choice) - 1]
        data = load_chat(picked_chat["path"])
        if data is None:
            print("Chat could not be loaded")
            continue

        messages = load_into_messages(data)
        chat_file_path = picked_chat["path"]
        print(f"Resumed: {picked_chat['title']} ({len(data['messages'])} messages)")
        continue

    turn_start_len = len(messages)
    messages.append({"role": "user", "content": user_input})

    try:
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
            print(f"🤖 Assistant: {early_exit_msg}")
            messages.append({"role": "assistant", "content": early_exit_msg})
    except KeyboardInterrupt:
        print("\n⏹️ Interrupted. Discarding incomplete turn.")
        del messages[turn_start_len:]
        continue

    chat_file_path = save_current_chat(chat_file_path, messages)