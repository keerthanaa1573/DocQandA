"""
Personal Document Q&A System - Backend
Uses: FastAPI + LangChain + ChromaDB + Google Gemini (FREE)

Get your free API key at: https://aistudio.google.com/app/apikey
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import os
import tempfile
import shutil
from typing import List

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate




app = FastAPI(title="Document Q&A API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Global State ----------
vectorstore = None
qa_chain = None
uploaded_files = []

# ---------- API Key ----------
# Paste your Gemini key here OR set env variable GEMINI_API_KEY
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyB2rl5rWAdCeRewSWZx7MtFMmgbn7qfTEk")

# ---------- Request/Response Models ----------
class QuestionRequest(BaseModel):
    question: str
    chat_history: List[dict] = []

class AnswerResponse(BaseModel):
    answer: str
    sources: List[str]

# ---------- Step 1: Load & Chunk Document ----------
def load_document(file_path: str, filename: str):
    """Parse file and split into small chunks for embedding."""
    if filename.endswith(".pdf"):
        loader = PyMuPDFLoader(file_path)
    elif filename.endswith(".txt"):
        loader = TextLoader(file_path)
    else:
        raise ValueError("Only PDF and TXT files are supported.")

    documents = loader.load()

    # Tag each chunk with its source filename
    for doc in documents:
        doc.metadata["source"] = filename

    # Split into 500-char chunks with 50-char overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(documents)
    return chunks

# ---------- Step 2: Embed & Store ----------
def build_vectorstore(chunks):
    """Convert chunks to vectors using Gemini embeddings, store in ChromaDB."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",  # Free Gemini embedding model
        google_api_key=GEMINI_API_KEY
    )
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"  # Saved locally on disk
    )
    return db

# ---------- Step 3: Build Q&A Chain ----------
def build_qa_chain(db):
    """Build conversational chain: retriever + Gemini LLM + memory."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",          # Free tier, fast model
        google_api_key=GEMINI_API_KEY,
        temperature=0,                      # 0 = factual, not creative
        convert_system_message_to_human=True  # Required for Gemini
    )

    # Keeps track of past Q&A in the conversation
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # Prompt: force LLM to only use document context
    prompt = PromptTemplate.from_template("""
You are a helpful assistant answering questions based on uploaded documents.
Use ONLY the information in the context below to answer.
If the answer is not in the context, say "I couldn't find that in the uploaded documents."

Context:
{context}

Chat History:
{chat_history}

Question: {question}
Answer:""")

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": 4}),  # Top 4 chunks
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return chain

# ---------- API Routes ----------

@app.get("/")
def root():
    return {"status": "DocMind API running with Gemini"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload PDF or TXT → chunk → embed → store in ChromaDB."""
    global vectorstore, qa_chain, uploaded_files

    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(400, "Only PDF and TXT files supported.")

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        chunks = load_document(tmp_path, file.filename)

        # First file: create new store. More files: add to existing store.
        if vectorstore is None:
            vectorstore = build_vectorstore(chunks)
        else:
            vectorstore.add_documents(chunks)

        qa_chain = build_qa_chain(vectorstore)
        uploaded_files.append(file.filename)

        return {
            "message": f"Indexed {file.filename}",
            "chunks_created": len(chunks),
            "total_files": len(uploaded_files)
        }
    finally:
        os.unlink(tmp_path)

@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question → retrieve relevant chunks → Gemini answers."""
    if qa_chain is None:
        raise HTTPException(400, "No documents uploaded yet.")

    result = qa_chain.invoke({"question": request.question})

    sources = list(set([
        doc.metadata.get("source", "Unknown")
        for doc in result.get("source_documents", [])
    ]))

    return AnswerResponse(answer=result["answer"], sources=sources)

@app.get("/files")
def list_files():
    return {"files": uploaded_files}

@app.delete("/reset")
def reset():
    global vectorstore, qa_chain, uploaded_files
    vectorstore = None
    qa_chain = None
    uploaded_files = []
    if os.path.exists("./chroma_db"):
        shutil.rmtree("./chroma_db")
    return {"message": "Reset successful"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)