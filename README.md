# Agentic RAG-Based AI Customer Support System

A local AI customer-support demo built with Python, Flask, LangChain, FAISS and Ollama.

## Features

- Chat interface built with HTML, CSS and JavaScript
- Tool-calling AI agent using an Ollama chat model
- RAG search over PDF, TXT and Markdown documents
- FAISS vector index
- Demo order-tracking tool
- Support-ticket creation tool (saved locally to `data/tickets.json`)

## Requirements

- Windows, macOS or Linux
- Python 3.10 or newer
- Ollama installed and running
- Internet connection for the first model download and Python package installation

## 1. Install Ollama

Download and install Ollama from https://ollama.com/download

Open a terminal and download the models:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

The chat model must support tool calling. `llama3.1` is used as the default.

Make sure Ollama is running. On most desktop installations, it runs in the background. You can test it with:

```bash
ollama run llama3.1
```

Type `/bye` to exit the model chat.

## 2. Open the project in VS Code

Extract the ZIP file, open the `agentic_rag_customer_support` folder in VS Code, then open the VS Code terminal.

## 3. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\\Scripts\\activate.bat
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install Python packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Configure models

Copy `.env.example` to `.env`. The defaults are:

```env
OLLAMA_MODEL=llama3.1
EMBEDDING_MODEL=nomic-embed-text
OLLAMA_BASE_URL=http://localhost:11434
```

You can use another Ollama model that supports tool calling by changing `OLLAMA_MODEL`.

## 6. Add your own company documents

Put company PDF, TXT or Markdown files in the `knowledge_base` folder. A sample FAQ text file is already included.

The FAISS index is built automatically the first time a knowledge-base search is requested. If you change documents later, delete the `faiss_index` folder and restart the app, or call the `/rebuild-index` endpoint with a POST request.

## 7. Run the application

```bash
python app.py
```

Open this address in your browser:

http://127.0.0.1:5000

## 8. Try these demo questions

- What is your return policy?
- How long does delivery take?
- Where is my order? My order ID is ORD1001.
- Track order ORD1002.
- I have a complaint. My name is Sunny and my issue is a delayed delivery.

Demo order IDs are `ORD1001`, `ORD1002` and `ORD1003`.

## How the system works

### Knowledge-base preparation
1. Load PDF/TXT/Markdown documents.
2. Split documents into chunks.
3. Convert chunks into vectors using the Ollama embedding model.
4. Store vectors in FAISS.

### Customer request
1. The browser sends a message to Flask.
2. Flask passes the message and recent conversation history to the agent.
3. The agent decides whether to search the knowledge base, track an order, or create a ticket.
4. The selected tool runs and returns its result.
5. Ollama uses the tool result to formulate the final answer.
6. Flask returns the answer to the browser.

## Important notes

- This is an educational/demo project. Order data is stored in a local JSON file, not connected to a real shop.
- Support tickets are stored locally in `data/tickets.json`; no email or external helpdesk notification is sent.
- Add authentication, authorization, input validation, rate limiting, secure storage and human review before any real customer deployment.
- Never put real customer payment details, passwords or OTPs into this demo.
- The first embedding run downloads the embedding model and may take time.
- If you see a connection error, verify Ollama is running at `http://localhost:11434`.
- If tool calling fails, check that your selected Ollama chat model supports tool calling and update Ollama if necessary.
