# 🧠 PDF RAG Chatbot with Persistent FAISS & Chat Memory

An interactive Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **LangChain**, **FAISS**, and **Google Gemini (`gemini-3.5-flash-lite`)**. Upload any PDF document and ask context-aware questions with structured responses and persistent memory.

## ✨ Features

- **Document Question-Answering (RAG):** Extracts text from uploaded PDFs, splits it into semantic chunks, and retrieves the most relevant context using FAISS.
- **Persistent Vector Database:** Saves the FAISS index locally (`faiss_index/`) so you don't have to re-process the same PDF across sessions.
- **Persistent Chat Memory:** Remembers previous messages (`chat_history.json`) and reformulates follow-up questions automatically.
- **Structured Output:** Uses **Pydantic** (`with_structured_output`) to deliver clean, consistent answers with key takeaways.
- **Quick Server Shutdown:** Type `exit` or `stop` in the chat input to gracefully close the local Streamlit server.

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **Orchestration:** LangChain
- **LLM & Embeddings:** Google Gemini (`gemini3.5-flash-lite` & `"sentence-transformers/all-MiniLM-L6-v2"`)
- **Vector Store:** FAISS (CPU)
- **Data Validation:** Pydantic

## 🚀 Local Setup & Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com
   cd PDF-RAG-Chatbot-with-FAISS-and-Gemini
   ```
2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```
3. **Set up your API Key:**
   Create a `.env` file in the root directory and add your Gemini API key:

   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
4. **Run the application:**

   ```bash
   streamlit run app.py
   ```
