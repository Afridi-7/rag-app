"""
Enhanced Multimodal RAG System with FastAPI
============================================
Supports text, tables, and images with AI summarization.
Version: 3.0.0
"""

import os
import json
from pathlib import Path
from typing import List, Dict
from datetime import datetime

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(3, ge=1, le=10)

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict]
    processing_time: float

class IngestResponse(BaseModel):
    message: str
    filename: str
    chunks_created: int
    processing_time: float

# ============================================================================
# RAG CORE FUNCTIONS
# ============================================================================

def parse_pdf(file_path: str):
    """Parse PDF with multimodal extraction"""
    try:
        return partition_pdf(
            filename=file_path,
            strategy="hi_res",
            infer_table_structure=True,
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
        )
    except Exception:
        # Fallback to fast strategy
        return partition_pdf(
            filename=file_path,
            strategy="fast",
            infer_table_structure=True
        )

def chunk_elements(elements):
    """Create chunks from elements"""
    return chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500
    )

def extract_multimodal_content(chunk) -> Dict:
    """Extract text, tables, and images from chunk"""
    content = {
        "text": getattr(chunk, "text", "") or "",
        "tables": [],
        "images": []
    }
    
    orig_elems = getattr(getattr(chunk, "metadata", None), "orig_elements", []) or []
    
    for elem in orig_elems:
        elem_type = type(elem).__name__
        if elem_type == "Table":
            table_html = getattr(getattr(elem, "metadata", None), "text_as_html", None)
            if table_html:
                content["tables"].append(table_html)
        elif elem_type == "Image":
            img_b64 = getattr(getattr(elem, "metadata", None), "image_base64", None)
            if img_b64:
                content["images"].append(img_b64)
    
    return content

def create_ai_summary(text: str, tables: List[str], images: List[str], llm) -> str:
    """Generate AI-enhanced searchable summary"""
    prompt = [
        "Create a comprehensive, searchable description for RAG retrieval.",
        f"\nTEXT:\n{text or '(no text)'}",
    ]
    
    if tables:
        prompt.append("\nTABLES:")
        for i, tbl in enumerate(tables, 1):
            prompt.append(f"Table {i}:\n{tbl}")
    
    prompt.append(
        "\nTASK: Generate a description with:\n"
        "- Key facts, numbers, and data\n"
        "- Main topics and entities\n"
        "- Questions this answers\n"
        "- Visual descriptions (if images)\n"
        "- Search keywords\n\n"
        "DESCRIPTION:"
    )
    
    content = [{"type": "text", "text": "\n".join(prompt)}]
    
    for img in images[:3]:  # Limit images
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img}"}
        })
    
    try:
        response = llm.invoke([HumanMessage(content=content)])
        return response.content
    except Exception:
        # Fallback
        preview = text[:300] + ("..." if len(text) > 300 else "")
        extras = []
        if tables: extras.append(f"{len(tables)} table(s)")
        if images: extras.append(f"{len(images)} image(s)")
        return preview + (f" [{', '.join(extras)}]" if extras else "")

def process_chunks_to_documents(chunks, llm) -> List[Document]:
    """Convert chunks to enhanced documents"""
    documents = []
    
    for idx, chunk in enumerate(chunks):
        content = extract_multimodal_content(chunk)
        
        # Create AI summary if multimodal content exists
        if content["tables"] or content["images"]:
            enhanced_text = create_ai_summary(
                content["text"], 
                content["tables"], 
                content["images"],
                llm
            )
        else:
            enhanced_text = content["text"]
        
        if enhanced_text:
            doc = Document(
                page_content=enhanced_text,
                metadata={
                    "chunk_id": idx,
                    "original_content": json.dumps({
                        "raw_text": content["text"],
                        "tables_html": content["tables"],
                        "images_base64": content["images"]
                    })
                }
            )
            documents.append(doc)
    
    return documents

def create_vectorstore(documents: List[Document], persist_dir: str = "vector_db"):
    """Create and persist vector store"""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"}
    )
    vectorstore.persist()
    return vectorstore

def generate_answer(query: str, retrieved_docs: List[Document], llm) -> str:
    """Generate final answer using LLM"""
    prompt = [f"Question: {query}\n\nContext:\n"]
    
    for i, doc in enumerate(retrieved_docs, 1):
        prompt.append(f"\n--- Document {i} ---")
        
        if "original_content" in doc.metadata:
            orig = json.loads(doc.metadata["original_content"])
            if orig.get("raw_text"):
                prompt.append(f"TEXT:\n{orig['raw_text']}\n")
            for j, tbl in enumerate(orig.get("tables_html", []), 1):
                prompt.append(f"TABLE {j}:\n{tbl}\n")
    
    prompt.append("\nProvide a clear answer citing the documents. If insufficient info, state that.\n\nAnswer:")
    
    content = [{"type": "text", "text": "\n".join(prompt)}]
    
    # Add images
    for doc in retrieved_docs:
        if "original_content" in doc.metadata:
            orig = json.loads(doc.metadata["original_content"])
            for img in orig.get("images_base64", [])[:2]:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img}"}
                })
    
    response = llm.invoke([HumanMessage(content=content)])
    return response.content

# ============================================================================
# RAG PIPELINE CLASS
# ============================================================================

class RAGPipeline:
    def __init__(self):
        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError("GOOGLE_API_KEY not set")
        
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
        self.vectorstore = None
        self.persist_dir = "vector_db"
        print("✅ RAG Pipeline initialized")
    
    def ingest(self, pdf_path: str) -> int:
        """Ingest PDF and create vector store"""
        print(f"📄 Processing: {pdf_path}")
        
        # Parse, chunk, process
        elements = parse_pdf(pdf_path)
        chunks = chunk_elements(elements)
        documents = process_chunks_to_documents(chunks, self.llm)
        
        if not documents:
            raise ValueError("No content extracted from PDF")
        
        # Create vector store
        self.vectorstore = create_vectorstore(documents, self.persist_dir)
        print(f"✅ Indexed {len(documents)} chunks")
        return len(documents)
    
    def query(self, question: str, top_k: int = 3) -> tuple:
        """Query the system"""
        if not self.vectorstore:
            raise ValueError("No documents loaded")
        
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": top_k})
        docs = retriever.invoke(question)
        answer = generate_answer(question, docs, self.llm)
        
        return answer, docs
    
    def load_existing(self):
        """Load existing vector store"""
        if Path(self.persist_dir).exists():
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"}
            )
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=embeddings
            )
            print("✅ Loaded existing vector store")

# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="Multimodal RAG API",
    description="RAG system with text, tables, and images support",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = None
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.on_event("startup")
async def startup():
    global pipeline
    pipeline = RAGPipeline()
    pipeline.load_existing()
    print("🚀 API ready")

@app.get("/")
async def root():
    return {
        "name": "Multimodal RAG API",
        "version": "3.0.0",
        "features": ["text", "tables", "images", "AI summaries"],
        "endpoints": {
            "health": "GET /health",
            "ingest": "POST /ingest",
            "query": "POST /query",
            "docs": "GET /docs"
        }
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "vectorstore_loaded": pipeline.vectorstore is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    """Upload and process PDF"""
    start = datetime.now()
    
    if not file.filename.endswith('.pdf'):
        raise HTTPException(400, "Only PDF files allowed")
    
    try:
        # Save file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            f.write(await file.read())
        
        # Process
        num_chunks = pipeline.ingest(str(file_path))
        
        return IngestResponse(
            message="Document processed successfully",
            filename=file.filename,
            chunks_created=num_chunks,
            processing_time=(datetime.now() - start).total_seconds()
        )
    except Exception as e:
        raise HTTPException(500, f"Processing failed: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query documents"""
    start = datetime.now()
    
    if not pipeline.vectorstore:
        raise HTTPException(400, "No documents loaded. Upload a PDF first.")
    
    try:
        answer, docs = pipeline.query(request.question, request.top_k)
        
        sources = []
        for doc in docs:
            source = {
                "content": doc.page_content[:250] + "...",
                "chunk_id": doc.metadata.get("chunk_id", 0)
            }
            if "original_content" in doc.metadata:
                orig = json.loads(doc.metadata["original_content"])
                source["has_tables"] = len(orig.get("tables_html", [])) > 0
                source["has_images"] = len(orig.get("images_base64", [])) > 0
            sources.append(source)
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            processing_time=(datetime.now() - start).total_seconds()
        )
    except Exception as e:
        raise HTTPException(500, f"Query failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)