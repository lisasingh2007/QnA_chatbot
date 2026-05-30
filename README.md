# FAQ chatbot using LangChain, Groq and RAG
A Retrieval-Augmented Generation (RAG) based FAQ chatbot that answers questions using a custom knowledge base built from CSV data.
It uses LangChain, ChromaDB, and Groq LLM (Llama 3.3 70B) to generate accurate, context-based responses.

Users can:

- Build a knowledge base from FAQ data
- Ask natural language questions
- Get answers grounded only in the dataset
- Use a simple Streamlit UI

## Technologies used:
- Python 
- Streamlit 
- LangChain 
- Groq API (Llama 3.3 70B) 
- ChromaDB (Vector Database) 
- HuggingFace Embeddings 
- CSV-based knowledge base 

## Project structure:
├── main.py                # Streamlit frontend
├── langchain_helper.py    # LLM + RAG pipeline logic
├── codebasics_faqs.csv    # Knowledge base dataset
├── chroma_db/             # Vector database storage
├── .env                   # Environment variables for API keys
├── q_n_a.ipynb            # Jupyter notebook for testing and development
├── README.md
└── chroma_db/             # Vector database storage

## How the RAG pipeline works:
1. **Load data:** The FAQ dataset is loaded from a CSV file using LangChain’s CSVLoader.
2. **Convert to embeddings:** Text data is converted into vector embeddings using: `sentence-transformers/all-mpnet-base-v2`
3. **store in vector DB:** Embeddings are stored in ChromaDB for efficient similarity search.
4. **Retrieval and LLM:** When a user asks a question:
- Relevant documents are retrieved (top-k = 3)
- Passed into a prompt template
= Groq LLM generates a final answer only from context

## Example usage:
- if a user asks "Do you have a JavaScript course?" the chatbot only responds on the CSV knowlege base. If not found, it replies "I don't know"

# Key features of the chatbot:
- Retrieval-Augmented Generation (RAG)
- Context-aware answering
- Hallucination control (answers only from data)
- Fast inference via Groq LLM
- Simple CSV-based knowledge ingestion
- Streamlit UI for interaction

The key desgin choice is that this system avoids hallucinations by forcing the model to answer only from the retrieved context. If no relevant information exists, it explicitly says "I don't know"

## Future improvements:
- Add PDF / website ingestion
- Add chat history memory
- Add authentication for private datasets
- Improve UI with chat bubbles
