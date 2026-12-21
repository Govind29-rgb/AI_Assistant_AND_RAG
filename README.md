# AI Assistant: Tool Calling, RAG and Persistent Memory

**A terminal AI assistant built from first principles in Python, with no LangChain or agent framework. It can call tools, answer questions about your own documents with citations, and remember conversations between sessions.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991)
![Ollama](https://img.shields.io/badge/runs%20locally-Ollama-000000)
![No framework](https://img.shields.io/badge/agent%20framework-none-success)

<!-- DEMO: record a 10-20 second terminal GIF (e.g. with asciinema or ScreenToGif), save it as docs/demo.gif and uncomment:
![demo](docs/demo.gif)
-->

## At a glance

- **Agent loop written from scratch.** The model chooses tools through function calling, the code runs them, and the results go back to the model until it can answer.
- **RAG with citations.** Documents are chunked, embedded and searched by cosine similarity. Answers come only from what was retrieved, cite the source, and say "not found" instead of guessing.
- **Streaming with parallel tool calls.** Tool-call fragments that arrive interleaved in the stream are reassembled by index before they run.
- **Persistent memory.** Chats are saved to disk and can be listed, resumed or started fresh.
- **Provider-agnostic.** Any OpenAI-compatible endpoint works, local or hosted, and switching between them is a config change.
- **Defensive by design.** A step limit, error handling for tool failures, a clean `Ctrl+C` and crash-safe saves keep a misbehaving model from breaking the app.

## Why I built this

Frameworks make agents quick to assemble but hide how they work. I wanted to understand the parts that every production assistant depends on, so I built each one myself:

1. How a stateless model holds a conversation
2. How function calling turns text output into actions
3. How retrieval grounds answers in private data instead of the model's guesses
4. How all of this behaves when responses stream

The result is a small codebase where every step of the pipeline is visible and can be explained.

## Architecture

```mermaid
flowchart TD
    U["User (terminal)"] --> A["Agent loop<br/>streaming · history · step limit"]
    A <-->|"messages + tool schemas"| L["LLM<br/>OpenAI-compatible API"]
    A -->|"tool calls"| T["Tool dispatcher"]
    T --> E["External tools<br/>REST APIs, time, ..."]
    T --> S["Knowledge-base search tool"]
    S --> R["Retriever<br/>embed · cosine similarity · top-k"]
    R <--> V[("Vector store<br/>chunks + embeddings")]
    D["Documents"] -.->|"chunk + embed (first run)"| V
    A <--> M[("Chat memory<br/>JSON on disk")]
```

### One turn, end to end

```mermaid
sequenceDiagram
    actor User
    participant Agent as Agent loop
    participant LLM
    participant Tools as Tool dispatcher
    participant Ret as Retriever
    User->>Agent: question
    Agent->>LLM: full history + tool schemas (streamed)
    LLM-->>Agent: tool-call fragments
    Agent->>Tools: reassembled tool calls
    Tools->>Ret: embed query, rank chunks
    Ret-->>Tools: top-k chunks with sources
    Tools-->>Agent: tool results
    Agent->>LLM: history + tool results
    LLM-->>Agent: streamed answer with citation
    Agent-->>User: answer
    Agent->>Agent: save chat to disk
```

## How it works

**Agent loop.** The model keeps no state between calls, so the whole message history (system, user, assistant and tool messages) is sent on every request. If the model asks for tools, they run, their results are added to the history, and the model is called again. This repeats until the model answers in plain text or the step limit is reached.

**Streaming tool calls.** When streaming, a tool call does not arrive in one piece. Its name and JSON arguments are split across many chunks, and parallel calls are interleaved. Each fragment carries an index, so the fragments are merged per index and run in order:

```python
for tc in delta.tool_calls or []:
    obj = calls.setdefault(tc.index, SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")))
    if tc.id:
        obj.id = tc.id
    if tc.function and tc.function.name:
        obj.function.name += tc.function.name
    if tc.function and tc.function.arguments:
        obj.function.arguments += tc.function.arguments
```

**Retrieval (RAG).**
- *Indexing (first run):* each document is split into sections, each section is embedded, and the chunks are cached to disk.
- *Query:* the question is embedded and every chunk is scored by cosine similarity. The top results above a minimum score are returned to the model, each labelled with its source.
- The model sees retrieval as just another tool. Grounding rules in the system prompt make it answer only from those chunks, cite them, and admit when the answer is not there.

**Memory.** After every turn the conversation is written to a JSON file. A temporary file is written first and then swapped in, so a crash mid-save cannot corrupt a saved chat. On startup the assistant offers to resume the last chat.

## Quick start

**Prerequisites:** Python 3, plus an OpenAI-compatible endpoint that serves a chat model with tool-calling support and an embedding model. For a fully local setup, use [Ollama](https://ollama.com) and pull one model of each kind.

```bash
git clone https://github.com/Govind29-rgb/AI_Assistant_AND_RAG.git
cd AI_Assistant_AND_RAG

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
# fill in .env, then:
python simple_ai_assistant.py
```

The first run builds the vector store, which takes a moment. Later runs load it from disk.

### Configuration (`.env`)

| Variable | Purpose | Default |
|---|---|---|
| `BASE_URL` | OpenAI-compatible endpoint | none |
| `API_KEY` | API key (any string for local servers) | none |
| `MODEL` | Chat model with tool-calling support | none |
| `EMBED_MODEL` | Embedding model | none |
| `KB_FOLDER` | Folder of `.txt` documents to index | none |
| `VECTOR_STORE_FILE` | Where embeddings are cached | `vector_store.json` |
| `MIN_SIMILARITY` | Minimum cosine similarity for a match | `0.3` |
| `CHAT_FOLDER` | Where chats are saved | `chats` |
| `DEBUG` | `True` prints every tool call, result and retrieval score | off |

### Chat commands

| Command | Action |
|---|---|
| `/new` | Save the current chat and start a new one |
| `/chats` | List saved chats |
| `/resume` | Pick a saved chat to continue |
| `exit`, `quit`, `bye` | Save and leave |

To use your own documents, put `.txt` files in `KB_FOLDER`, with sections separated by blank lines. Then delete the cached vector store so it is rebuilt.

## Project structure

```
├── simple_ai_assistant.py   agent loop, streaming, tool-call reassembly, chat commands
├── tools.py                 tool schemas, dispatcher, tool implementations
├── rag.py                   chunking, embeddings, vector store, similarity search
├── memory.py                save, load and list chats (atomic writes)
├── utilities/               debug logger
├── knowledge_base/          sample documents
└── CodeSnippets/            standalone experiments behind each feature
                             (streaming, embeddings, semantic search, ChromaDB)
```

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| No agent framework | Every step is visible and can be explained | More code to write and maintain |
| Section-based chunking | Retrieved passages are self-contained, so citations make sense | Needs documents written in short sections |
| JSON file as the vector store | No extra dependency, easy to inspect | Every query scans all chunks in memory, so it suits small collections |
| Similarity threshold | Unrelated questions retrieve nothing instead of misleading context | The default value has not been tuned yet |
| Retrieval exposed as a tool | The model decides when to search, so general questions skip it | Relies on the model choosing to call it |
| Safeguards in code, behaviour in the prompt | A step limit and error handling hold even when the model misbehaves | Prompt rules such as grounding are still followed only on a best-effort basis |

## What I learned

- Conversation memory is only the message list you send again each time, which is why context length and storage matter.
- Streaming and function calling interact: tool arguments arrive in pieces and have to be reassembled by index before anything runs.
- Retrieval quality depends mostly on chunking and the similarity cut-off. Both have to be measured, not guessed.
- A prompt instruction is not a guarantee. Anything critical needs to be enforced in code.

## Testing and evaluation

So far, testing is manual. With `DEBUG=True` you can see every tool call and every retrieval score, which is how I checked that the right chunks come back. **The project has no automated test suite or accuracy numbers yet, and I am not claiming any.** The next step is a small labelled question set with the expected source for each question, which would report retrieval hit-rate@k and run in CI.

## Known limitations

- The vector store does not rebuild automatically when documents change.
- The ChromaDB version exists only as an experiment and is not yet used by the agent.
- Tool names mentioned in the system prompt are currently out of sync with the registered tools.
- If the model sends invalid JSON as tool arguments, the error is not caught inside the tool runner.
- Some tools return placeholder values, and the knowledge base is sample content.

## Roadmap

- [ ] Sync tool names in the system prompt and catch malformed tool arguments
- [ ] Evaluation set and unit tests, running in GitHub Actions
- [ ] Persistent vector database with incremental re-indexing
- [ ] MCP integration for external tools
- [ ] Pass retrieval confidence to the model so it can say when it is unsure
- [ ] Simple web UI

## Tech stack

Python · OpenAI-compatible Chat Completions and Embeddings APIs · Ollama · function calling · streaming · RAG · NumPy (cosine similarity) · ChromaDB (experiment) · python-dotenv · requests
