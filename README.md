# 💬 Chat with PDF

Upload one or more PDFs and ask questions about them in a chat interface. The app finds the most relevant parts of your documents and uses a large language model to answer from them. This approach is called Retrieval-Augmented Generation (RAG).

Built with **Streamlit**, **LangChain**, **FAISS** and **HuggingFace** embeddings.

## Features

- Upload several PDFs at once from the sidebar
- Chat with your documents; follow-up questions remember the earlier conversation
- Answers come from the content of your PDFs
- Embeddings run locally, so only the question and the matching passages are sent to the LLM
- Clear the chat and start over with one click

## How it works

```
PDFs ──► extract text ──► split into chunks ──► embed chunks ──► FAISS index
                          (1000 chars,          (all-MiniLM-L6-v2)
                           200 overlap)
                                                                     │
question ──► find the 2 most relevant chunks ◄───────────────────────┘
                     │
                     ▼
        LLM answers from those chunks + chat history
```

1. **Read**: PyPDF2 pulls the text out of every page.
2. **Split**: the text is cut into overlapping 1000-character chunks, so no idea is lost at a boundary.
3. **Embed**: each chunk becomes a vector, using the `sentence-transformers/all-MiniLM-L6-v2` model running on your machine.
4. **Store**: the vectors go into an in-memory FAISS index.
5. **Answer**: for each question, the 2 closest chunks are retrieved and passed, with the chat history, to the LLM through LangChain's `ConversationalRetrievalChain`.

## Tech stack

| Part | Tool |
|---|---|
| UI | Streamlit |
| PDF parsing | PyPDF2 |
| Orchestration | LangChain |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector store | FAISS |
| LLM | Any OpenAI-compatible endpoint (tested with DeepSeek-V3.2 on Azure) |

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/AnupamPokhrel16/chat-with-pdf.git
cd chat-with-pdf
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the embedding model (about 90 MB).

### 2. Add your API settings

Create a file called `.env` in the project folder:

```env
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_ENDPOINT=https://your-endpoint/openai/v1
AZURE_OPENAI_DEPLOYMENT_NAME=DeepSeek-V3.2
```

`AZURE_OPENAI_DEPLOYMENT_NAME` is optional and defaults to `DeepSeek-V3.2`. Any OpenAI-compatible endpoint and model work, including OpenAI itself.

`.env` is already in `.gitignore`, so your key won't be committed.

### 3. Run

```bash
streamlit run main.py
```

Open the link Streamlit prints (usually http://localhost:8501), upload your PDFs in the sidebar, click **Process Documents**, and start asking questions.

## Limitations

- Scanned PDFs (images of text) have no extractable text, so they won't work without OCR.
- The index lives in memory: reloading the page means processing the PDFs again.
- Only the 2 closest chunks are used per answer, so questions that need the whole document (like "summarise everything") may miss details.

## Author

**Anupam Pokhrel** · [GitHub](https://github.com/AnupamPokhrel16)
