 Agentic RAG-Based AI Customer Support System

Overview
The **Agentic RAG-Based AI Customer Support System** is an intelligent customer support application designed to automate customer interactions using AI agents and Retrieval-Augmented Generation (RAG).

The system understands customer queries, retrieves relevant information from company documents, and dynamically selects tools to perform tasks such as order tracking and support ticket creation.


Key Features
- **AI Agent:** Understands customer queries and decides which action to perform.
- **RAG Pipeline:** Retrieves relevant information from company documents.
- **FAISS Vector Database:** Enables semantic similarity search.
- **Ollama LLM:** Generates contextual responses using locally running language models.
- **LangChain:** Integrates LLMs, retrieval systems, and external tools.
- **Flask Backend:** Handles communication between the frontend and AI system.
- **Order Tracking:** Checks order status using demo order records.
- **Support Ticket Creation:** Creates tickets for customer complaints.

  Tech Stack
- Python
- LangChain
- Retrieval-Augmented Generation (RAG)
- FAISS
- Ollama
- Flask
- HTML, CSS, JavaScript

 Workflow
1. Customer submits a query through the chatbot interface.
2. Flask backend receives and forwards the query to the AI agent.
3. AI agent understands the intent and selects an appropriate tool.
4. RAG retrieves relevant information from the FAISS vector database, or an external tool performs the required action.
5. Ollama generates a contextual response.
6. The response is displayed to the customer.

 Objective
To improve customer support efficiency by combining intelligent information retrieval, AI-powered decision-making, and automated support operations.

Future Enhancements
- Multilingual customer support.
- Real-time order tracking API integration.
- Human-agent escalation.
- Customer sentiment analysis.
- Cloud deployment and authentication.
