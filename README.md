# Agentic AI RAG Chatbot

This repository contains a Retrieval-Augmented Generation (RAG) chatbot developed for the AI Engineer interview task. It processes the Agentic AI eBook, indexes it into a vector store, and provides grounded answers to user questions using a LangGraph workflow.

## Project Deliverables and Requirements

1. **Ingest PDF**: Text extraction and chunking from the Agentic AI eBook, followed by embedding generation and storage in Pinecone.
2. **LangGraph RAG Pipeline**: A deterministic workflow that handles:
    - Context-aware query expansion using chat history.
    - Concurrent document retrieval from the vector database.
    - Grounded generation with strict restrictions against external knowledge and hallucinations.
    - Groundedness evaluation to score confidence.
3. **Exposed Chat API**: Exposes a FastAPI REST endpoint and a WebSocket streaming endpoint with session-wise memory.
4. **Structured API Response**: Returns:
    - Final Answer (with inline citations).
    - Retrieved context chunks (including page number metadata).
    - Confidence / Groundedness score (ranging from 0.0 to 1.0).
5. **Test File**: `test.py` uses `websockets` library to connect to the WebSocket endpoint and send test messages and get the streaming response with multi-turn chat support.

---

## System Architecture

The chatbot is built using a linear LangGraph pipeline composed of four primary steps:

1. **generate_queries**: Analyzes the user input and past conversation history to formulate up to 3 distinct sub-queries, resolving ambiguous pronouns (like "it", "this") into clear contextual queries.
2. **retrieve**: Executes Pinecone queries for all sub-queries concurrently using a ThreadPoolExecutor, deduplicates the retrieved chunks, and formats them with source page metadata.
3. **generate_answer**: Generates a response strictly based on the retrieved context, using inline page citations.
4. **evaluate_response**: An LLM-based grading node that compares the final answer against the context and calculates a groundedness confidence score (0.0 to 1.0).

![System Architecture Workflow Graph](workflow.png)

---

## Installation Guide

### Prerequisites
- Python 3.12 or higher installed.
- Access to a Pinecone vector database index.
- An OpenAI-compatible LLM endpoint (such as NVIDIA NIM) or just remove the BASE_URL and use OpenAI LLM

### Setup
1. Clone the repository and navigate to the project directory.
2. Create and activate a virtual environment:
   ```bash
   uv venv
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   uv sync
   ```

### Configuration
Create a `.env` file in the root directory with the following variables:
```env
PINECONE_API_KEY="your-pinecone-api-key"
PINECONE_INDEX_NAME="index-name"
PINECONE_REGION="us-east-1"
PINECONE_CLOUD="aws"

OPENAI_API_KEY="your-nvidia-nim-api-key"
BASE_URL="https://integrate.api.nvidia.com/v1"
OPENAI_MODEL="nvidia/nemotron-3-super-120b-a12b" ## Used this due to its speed
```

---

## Running the Application

### 1. Database Ingestion
Extract text chunks from the PDF and index them into Pinecone:
```bash
python ingest.py
```

### 2. Run the Backend API
Start the FastAPI server:
```bash
uvicorn main:app --reload
```
Once started, the interactive API documentation (Swagger UI) is available in your browser at `http://127.0.0.1:8000/docs`.

### 3. Run the Interactive Client
Run the WebSocket terminal client to start an interactive chat session:
```bash
python test.py
```

---

## Evaluation Queries

You can test the system's accuracy and citation quality using these queries:
1. "What is Agentic AI and how does it stand apart from other AI systems?" (Verifies capabilities described on pages 9-11)
2. "What are the core pillars of an Agentic AI system?" (Verifies definition on page 18)
3. "How should an organization start with implementing Agentic AI?" (Verifies steps on page 52)
4. "Can you explain the Retail Copilot personalization use case?" (Verifies case study on page 57)
5. "What are the four readiness stages for adopting AI solutions?" (Verifies readiness stages on page 50)
