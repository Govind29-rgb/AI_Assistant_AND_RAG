# LLM Tool-Calling Agent

A multi-turn conversational AI agent in Python that decides when to call external tools (function calling), runs them, and uses the results to answer. It works with any OpenAI-compatible API, including local models through Ollama.

The agent is simple_ai_assistant.py with its tools in tools.py. The RAG scripts in CodeSnippets are separate experiments and are not part of the agent yet.

## Features

- **Multi-turn memory:** the full message history (system, user, assistant, tool) is sent on every call, since LLMs are stateless.
- **Function calling loop:** tools are described with JSON schemas; the model chooses a tool, the script executes it, and the result goes back to the model. The loop supports sequential multi-step chains.
- **Provider-agnostic:** BASE_URL, API_KEY and MODEL come from a .env file, so switching between Ollama and a hosted model needs no code change.
- **Robustness:** a MAX_STEPS guard prevents infinite tool loops. Malformed tool arguments, unknown tool names and tool exceptions are handled without crashing the agent.
- **Prompt design:** the system prompt restricts tool use to explicit user requests.
- **Streaming:** replies stream token by token; streamed tool-call fragments are reassembled by index, so parallel calls (e.g. weather for two cities) run in the right order.
- **Debug logging:** set `DEBUG=True` in `.env` to print each step's tool names, arguments and results.

## Tools

| Tool | Description |
|---|---|
| get_current_time | Returns the current date and time |
| curr_city_weather | Current weather for a city via the wttr.in REST API |
| where_I_live | Returns the user's city (hard-coded demo value) |

## Setup

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    copy .env.example .env
    python simple_ai_assistant.py

Edit .env with your own BASE_URL, API_KEY and MODEL. Type exit, quit or bye to leave the chat.

## Roadmap

- RAG: embeddings, chunking, ChromaDB vector store
- Persistent chat memory
- MCP integration

## Stack

Python, OpenAI-compatible Chat Completions API, Ollama, function calling, python-dotenv, requests.
