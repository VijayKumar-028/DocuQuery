# DocuQuery

### AI-Powered Document Question Answering System

DocuQuery is an intelligent document question-answering application built using **Retrieval-Augmented Generation (RAG)**. It enables users to extract information from documents, retrieve relevant content through semantic search, and generate context-aware answers using Large Language Models (LLMs).

Instead of relying solely on an LLM's pretrained knowledge, DocuQuery retrieves relevant information from uploaded documents and uses it as context to generate accurate, document-grounded responses.

## Key Features

- **Document Processing:** Extract text from PDF documents.
- **Intelligent Chunking:** Split documents into manageable, overlapping text segments.
- **Semantic Embeddings:** Convert document content into numerical vector representations.
- **Contextual Retrieval:** Identify relevant document passages based on user queries.
- **AI-Powered Responses:** Generate answers using retrieved document context.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| FastAPI | Backend API |
| PyMuPDF | PDF text extraction |
| FastEmbed | Text embedding generation |
| NumPy | Numerical computation |
| FAISS | Vector similarity search |
| Groq API | LLM inference |

## Architecture

```text
             Document Upload
                    |
                    v
              PDF Extraction
                    |
                    v
               Text Chunking
                    |
                    v
             Embedding Generation
                    |
                    v
              Vector Indexing
                    |
                    v
              User Question
                    |
                    v
             Semantic Retrieval
                    |
                    v
             Relevant Context
                    |
                    v
                Groq LLM
                    |
                    v
              AI-Generated Answer
```

## Project Structure

```text
DocuQuery/
│
├── rag.py
├── README.md
├── .gitignore
└── ...
```

## Getting Started

### Prerequisites

- Python 3.11+
- uv (Python package manager)
- Groq API key

### Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd DocuQuery
```

Create and activate a virtual environment:

```bash
uv venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
uv pip install pymupdf numpy fastembed openai
```

### Environment Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API credentials private. Never commit `.env` to version control.

## Project Status

Under active development.

## License

MIT License
