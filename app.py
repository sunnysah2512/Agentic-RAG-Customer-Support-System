import json
import os
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
KB_DIR = APP_DIR / "knowledge_base"
DATA_DIR = APP_DIR / "data"
INDEX_DIR = APP_DIR / "faiss_index"
TICKETS_FILE = DATA_DIR / "tickets.json"
ORDERS_FILE = DATA_DIR / "orders.json"

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

DATA_DIR.mkdir(exist_ok=True)
KB_DIR.mkdir(exist_ok=True)

vector_store = None

SYSTEM_PROMPT = """
You are SupportMate, a helpful and professional customer-support AI agent.
You must follow these rules:
1. For questions about company policies, products, delivery, returns, warranty,
   or FAQs, use the search_knowledge_base tool before answering.
2. For a customer's order status, use track_order. Ask for an order ID if missing.
3. For complaints or requests to contact support, use create_support_ticket.
   Ask for the customer's name and a short issue description if missing.
4. Never invent order status, delivery dates, policy details, or ticket IDs.
5. If the knowledge base does not contain the answer, say so clearly and offer
   to create a support ticket.
6. Use the tool results to formulate a clear, concise answer.
7. Do not claim that an action succeeded unless the corresponding tool confirms it.
"""

def load_documents():
    """Load PDF, TXT and Markdown files from the knowledge_base folder."""
    docs = []
    for path in KB_DIR.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                docs.extend(PyPDFLoader(str(path)).load())
            elif suffix in (".txt", ".md"):
                docs.extend(TextLoader(str(path), encoding="utf-8").load())
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
    return docs

def get_vector_store(force_rebuild=False):
    """Create the FAISS index on first use, or load an existing index."""
    global vector_store
    if vector_store is not None and not force_rebuild:
        return vector_store

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )

    if INDEX_DIR.exists() and not force_rebuild:
        try:
            vector_store = FAISS.load_local(
                str(INDEX_DIR),
                embeddings,
                allow_dangerous_deserialization=True
            )
            return vector_store
        except Exception as exc:
            print("Could not load existing FAISS index; rebuilding:", exc)

    documents = load_documents()
    if not documents:
        raise RuntimeError(
            "No documents found. Add a .pdf, .txt, or .md file to the "
            "knowledge_base folder, then restart the app."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )
    chunks = splitter.split_documents(documents)
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(INDEX_DIR))
    print(f"Created FAISS index with {len(chunks)} chunks.")
    return vector_store

def read_json(path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

@tool
def search_knowledge_base(query: str) -> str:
    """Search company FAQs, policies and product documents for information relevant to a customer question."""
    try:
        store = get_vector_store()
        results = store.similarity_search(query, k=4)
        if not results:
            return "No relevant information was found in the company knowledge base."
        formatted = []
        for i, doc in enumerate(results, start=1):
            source = Path(doc.metadata.get("source", "company document")).name
            formatted.append(f"Source {i}: {source}\n{doc.page_content}")
        return "\n\n".join(formatted)
    except Exception as exc:
        return f"Knowledge-base search failed: {exc}"

@tool
def track_order(order_id: str) -> str:
    """Look up a customer's order using its order ID. Use this for order status and delivery questions."""
    orders = read_json(ORDERS_FILE, {})
    order = orders.get(order_id.strip().upper())
    if not order:
        return (
            f"No demo order was found for ID {order_id}. "
            "Ask the customer to check the order ID or contact human support."
        )
    return json.dumps({
        "order_id": order_id.strip().upper(),
        "status": order.get("status"),
        "estimated_delivery": order.get("estimated_delivery"),
        "product": order.get("product")
    })

@tool
def create_support_ticket(customer_name: str, issue: str) -> str:
    """Create a support ticket for a customer complaint or issue that needs human follow-up."""
    if not customer_name.strip() or not issue.strip():
        return "A customer name and issue description are required to create a ticket."
    tickets = read_json(TICKETS_FILE, [])
    ticket_id = "SUP-" + uuid.uuid4().hex[:8].upper()
    ticket = {
        "ticket_id": ticket_id,
        "customer_name": customer_name.strip(),
        "issue": issue.strip(),
        "status": "Open",
        "created_at": datetime.now().isoformat(timespec="seconds")
    }
    tickets.append(ticket)
    write_json(TICKETS_FILE, tickets)
    return json.dumps({
        "success": True,
        "ticket_id": ticket_id,
        "status": "Open",
        "message": "Support ticket created successfully."
    })

TOOLS = [search_knowledge_base, track_order, create_support_ticket]
TOOL_MAP = {item.name: item for item in TOOLS}

def make_agent_response(user_text, history=None):
    """Run a tool-calling agent loop using an Ollama model that supports tools."""
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2
    )
    agent_llm = llm.bind_tools(TOOLS)

    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    # Keep only recent user/assistant messages to limit context size.
    for item in (history or [])[-8:]:
        role = item.get("role")
        content = item.get("content", "")
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=user_text))

    tool_log = []
    for _ in range(5):
        ai_message = agent_llm.invoke(messages)
        messages.append(ai_message)

        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if not tool_calls:
            answer = ai_message.content
            if isinstance(answer, list):
                answer = " ".join(
                    str(part.get("text", "")) if isinstance(part, dict) else str(part)
                    for part in answer
                )
            return str(answer).strip(), tool_log

        for call in tool_calls:
            name = call.get("name")
            args = call.get("args", {})
            call_id = call.get("id", str(uuid.uuid4()))
            selected_tool = TOOL_MAP.get(name)
            if selected_tool is None:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = selected_tool.invoke(args)
                except Exception as exc:
                    result = f"Tool error: {exc}"
            tool_log.append({"tool": name, "result": str(result)})
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call_id
                )
            )

    return (
        "I couldn't complete that request in one attempt. Please rephrase your "
        "question or ask me to create a support ticket.",
        tool_log
    )

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": OLLAMA_MODEL,
        "embedding_model": EMBEDDING_MODEL
    })

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    history = data.get("history", [])
    if not message:
        return jsonify({"error": "Please enter a message."}), 400
    if not isinstance(history, list):
        history = []
    try:
        answer, tool_log = make_agent_response(message, history)
        return jsonify({"answer": answer, "tools_used": tool_log})
    except Exception as exc:
        return jsonify({
            "error": (
                "The AI service could not respond. Check that Ollama is running, "
                "the required models are installed, and the knowledge base is indexed."
            ),
            "details": str(exc)
        }), 500

@app.route("/rebuild-index", methods=["POST"])
def rebuild_index():
    global vector_store
    try:
        vector_store = None
        get_vector_store(force_rebuild=True)
        return jsonify({"message": "FAISS index rebuilt successfully."})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    print(f"Starting SupportMate with Ollama model: {OLLAMA_MODEL}")
    app.run(host="127.0.0.1", port=5000, debug=True)
