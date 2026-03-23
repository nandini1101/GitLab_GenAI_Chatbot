from flask import Flask, request, jsonify
import os
from pypdf import PdfReader
# from retriever import train_RAG, getAnswer, add_more_data_to_RAG
from flask_cors import CORS
import re
import datasets
from datasets import load_dataset
from langchain.docstore.document import Document as LangchainDocument
from langchain.text_splitter import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_community.vectorstores import FAISS as LCFAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder
# from tqdm.notebook import tqdm
import pandas as pd
from typing import Optional, List, Tuple
from datasets import Dataset
import matplotlib.pyplot as plt
import os
import google.generativeai as genai
import time
import pathlib
import json
from functools import lru_cache

import json
import os
from datetime import datetime
from gitlab_scraper import GitLabScraper
from dotenv import load_dotenv

load_dotenv()
# Environment variable for Gemini API Key if not provided in Config
# Example: GEMINI_API_KEY=your_key_here

# Import our authentication modules
# from database import DatabaseService
# from auth_service import AuthService, require_auth, get_current_user
# from config import Config

# Project Configuration
class Config:
    # File Storage Configuration
    UPLOAD_FOLDER = './user_documents'
    VECTOR_DB_FOLDER = './user_vector_dbs'
    
    # Google Gemini Configuration
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
    
    # Embedding Model Configuration
    EMBEDDING_MODEL = "thenlper/gte-small"

app = Flask(__name__)
CORS(app)

config = Config()

# --- Data storage roots (using 'guest' as default for public access)
USER_DATA_DIR = pathlib.Path("./user_data")
USER_INDEX_DIR = pathlib.Path("./user_indexes")
USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
USER_INDEX_DIR.mkdir(parents=True, exist_ok=True)

# In-memory cache of per-user FAISS stores
USER_VDB_CACHE = {}  # { user_key: FAISS }

# A simple in-memory "database" to store the document text
TRAINED_TEXT = ""#
pd.set_option(
    "display.max_colwidth", None
)

# Configure the API key for Google Gemini
genai.configure(api_key=Config.GEMINI_API_KEY)

# Initialize the Gemini model
model = genai.GenerativeModel('gemini-2.5-flash')

# Initialize cross-encoder for reranking
try:
    cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    print("Cross-encoder initialized successfully")
except Exception as e:
    print(f"Warning: Could not initialize cross-encoder: {e}")
    cross_encoder = None

EMBEDDIG_MODEL = Config.EMBEDDING_MODEL
MARKDOWN_SEPARATORS = ["\n#{1,6} ", "```\n","\n\\*\\*\\*+\n","\n---+\n","\n\n","\n"," ","",]
KNOWLEDGE_VECTOR_DATABASE = None
tokenizer = AutoTokenizer.from_pretrained(EMBEDDIG_MODEL)

def safe_key(s: str):
    # normalize to filesystem-safe directory name
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", s or "anonymous")

def get_user_key():
    """Direct access enabled - return 'guest'."""
    return 'guest'

def user_dirs(user_key: str):
    data_dir = USER_DATA_DIR / user_key
    index_dir = USER_INDEX_DIR / user_key
    data_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, index_dir

def index_files_exist(index_dir: pathlib.Path):
    print(index_dir)
    print((index_dir / "index.faiss").exists())
    print((index_dir / "index.pkl").exists())
    return (index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists()

# one embeddings instance (thread-safe for CPU usage)
@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDIG_MODEL,
        multi_process=False,                 # simpler in Flask
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    
def load_user_index(user_key: str):
    """Return a per-user FAISS index. Load from disk or memory cache."""
    if user_key in USER_VDB_CACHE:
        return USER_VDB_CACHE[user_key]
    _, index_dir = user_dirs(user_key)
    if index_files_exist(index_dir):
        vdb = LCFAISS.load_local(
            str(index_dir),
            get_embeddings(),
            allow_dangerous_deserialization=True
        )
        USER_VDB_CACHE[user_key] = vdb
        return vdb
    return None

def save_user_index(user_key: str, vdb):
    """Persist FAISS index to disk and cache in memory."""
    _, index_dir = user_dirs(user_key)
    vdb.save_local(str(index_dir))
    USER_VDB_CACHE[user_key] = vdb

def create_hybrid_retriever(user_key: str):
    """Create a hybrid retriever combining BM25 and semantic search."""
    try:
        data_dir, _ = user_dirs(user_key)
        chunks_path = data_dir / "chunks.json"

        if not chunks_path.exists():
            print(f"Chunks file not found for user {user_key}")
            return None

        # Load chunks from file
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)

        docs = [
            LangchainDocument(page_content=item["content"], metadata=item["metadata"])
            for item in chunks_data
        ]

        if not docs:
            print(f"No documents found for user {user_key}")
            return None

        # Create BM25 retriever and set its k value
        bm25_retriever = BM25Retriever.from_documents(docs)
        bm25_retriever.k = 20

        # Create semantic retriever
        vdb = load_user_index(user_key)
        if vdb is None:
            print(f"Vector database not found for user {user_key}")
            return bm25_retriever  # Fallback to BM25 only

        semantic_retriever = vdb.as_retriever(search_kwargs={"k": 20})

        # Create ensemble retriever with weights favoring semantic search
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, semantic_retriever],
            weights=[0.3, 0.7]  # 30% BM25, 70% semantic
        )

        return ensemble_retriever
        
    except Exception as e:
        print(f"Error creating hybrid retriever for user {user_key}: {e}")
        return None

def rerank_documents(query: str, documents, top_k: int = 5):
    """Rerank documents using cross-encoder for better relevance."""
    if not documents or len(documents) <= top_k:
        return documents
    
    # Check if cross-encoder is available
    if cross_encoder is None:
        print("Warning: Cross-encoder not available, returning original documents")
        return documents[:top_k]

    try:
        # Prepare pairs for cross-encoder
        pairs = [[query, doc.page_content] for doc in documents]

        # Get relevance scores
        scores = cross_encoder.predict(pairs)

        # Sort documents by scores (higher is better)
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Return top-k documents
        return [doc for doc, score in scored_docs[:top_k]]
    except Exception as e:
        print(f"Warning: Reranking failed: {e}, returning original documents")
        return documents[:top_k]

def split_documents(knowledge_base, tokenizer_name=EMBEDDIG_MODEL, min_chunk_size=256, max_chunk_size=1024, overlap_ratio=0.3):
    """
    Advanced document chunking with dynamic sizes and better overlap strategy.
    """
    docs_processed = []

    # Initialize tokenizer once
    print(f"DEBUG: Initializing tokenizer {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    for i, doc in enumerate(knowledge_base):
        if i % 50 == 0:
            print(f"DEBUG: Splitting document {i}/{len(knowledge_base)}")
        text = doc.page_content
        text_length = len(text)

        # Dynamic chunk size based on document length
        if text_length < 1000:
            chunk_size = min_chunk_size
        elif text_length < 5000:
            chunk_size = min_chunk_size * 2
        else:
            chunk_size = max_chunk_size

        # Better overlap calculation (30% instead of 10%)
        chunk_overlap = int(chunk_size * overlap_ratio)

        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer,
            separators=MARKDOWN_SEPARATORS,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
            strip_whitespace=True,
        )

        chunks = text_splitter.split_documents([doc])

        # Add metadata to chunks
        for j, ch in enumerate(chunks):
            meta = (doc.metadata or {}).copy()
            meta["chunk_id"] = j
            meta["chunk_size"] = chunk_size
            meta["overlap"] = chunk_overlap
            ch.metadata = meta

        docs_processed.extend(chunks)

    # Remove duplicates while preserving order
    seen_texts = set()
    docs_processed_unique = []
    for doc in docs_processed:
        if doc.page_content not in seen_texts:
            seen_texts.add(doc.page_content)
            docs_processed_unique.append(doc)

    return docs_processed_unique


def train_RAG():
    global KNOWLEDGE_VECTOR_DATABASE
    data_path = "./extracted_text.txt"
    print(data_path)

    print(os.path.isfile(data_path)) 

    ds = datasets.load_dataset("text",data_files=data_path,split="train")
    print(ds)

    RAW_BASE = [
        LangchainDocument(page_content=doc["text"])
        for doc in ds
    ]
    start = time.time()
    docs_processed = split_documents(RAW_BASE, tokenizer_name=EMBEDDIG_MODEL)
    end = time.time()
    elapsed_time = end - start
    print(f"Document processing time: {elapsed_time:.4f} seconds")

    start = time.time()
    print("building embedding model started")
    
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDIG_MODEL,
        multi_process=True,
        # model_kwargs={"device": "cuda"},
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    print("building embedding model completed")
    end = time.time()
    elapsed_time = end - start
    print(f"Building embeddings time: {elapsed_time:.4f} seconds")

    start = time.time()
    print("vector storage embedding model started")
    KNOWLEDGE_VECTOR_DATABASE = FAISS.from_documents(
        documents=docs_processed,
        embedding=embedding_model,
        distance_strategy=DistanceStrategy.COSINE
    )
    print("vector storage embedding model completed")
    end = time.time()
    elapsed_time = end - start
    print(f"Vector storage time: {elapsed_time:.4f} seconds")

def getAnswer(user_question):
    print('Getting answer')
    start = time.time()
    retrieved_docs = KNOWLEDGE_VECTOR_DATABASE.similarity_search(
        query=user_question,
        k=3
    )
    print('Retrieved documents')
    end = time.time()
    elapsed_time = end - start
    print(f"Retrieving time: {elapsed_time:.4f} seconds")
    retrieved_docs_text = [
        doc.page_content for doc in retrieved_docs
    ]
    print(retrieved_docs_text)

    # Correctly format the context with no extra spaces inside {}
    context_sup = "\nExtracted documents:\n"
    context_sup += "".join(
        [f"Document {str(i)}:::\n" + doc for i, doc in enumerate(retrieved_docs_text)]
    )

    # Directly define the RAG_PROMPT_TEMPLATE
    RAG_PROMPT_TEMPLATE = """
    You are an assistant representing our institute. 
    Answer the user’s question clearly, concisely, and in a professional yet friendly tone.

    Rules:
    1. If the user greets you or asks a social/casual question 
    (e.g., “hi”, “hello”, “how are you?”, “thanks”), 
    respond politely and naturally without relying on the knowledge base.  
    Example: “Hello! We’re doing well and happy to assist you.”  

    2. If the user asks for factual or detailed information, 
    use only the information from the provided context.  
    - Rephrase the information into a coherent and positive response.  
    - Use “we” or “our” where appropriate.  
    - Never copy text verbatim.  

    3. If the context does not provide relevant information to answer the factual question, 
    respond with:  
    “The information you are asking for is not available in our knowledge base.”  

    4. Do not mention the words “context”, “documents”, or how the answer was generated.  
    5. Never invent or assume facts that are not in the knowledge base.  

    ---
    Context:
    {context}

    Question:
    {question}

    """

    final_prompt = RAG_PROMPT_TEMPLATE.format(context=context_sup, question=user_question)

    # Make the API call to Google Gemini
    response = model.generate_content(final_prompt)
    return response.text

def add_more_data_to_RAG():
    print("New data is being added")
    global KNOWLEDGE_VECTOR_DATABASE
    
    data_path = "./extracted_new_text.txt"
    
    ds = datasets.load_dataset("text",data_files=data_path,split="train")
    
    NEW_RAW_BASE = [
        LangchainDocument(page_content=doc["text"])
        for doc in ds
    ]
    
    # Split the new documents into chunks
    new_docs_processed = split_documents(NEW_RAW_BASE, tokenizer_name=EMBEDDIG_MODEL)

    start = time.time()
    print("Updating the vector storage with new documents")
    
    # Add the new documents to the existing FAISS index
    KNOWLEDGE_VECTOR_DATABASE.add_documents(new_docs_processed)
    
    print("Vector storage update completed")
    end = time.time()
    elapsed_time = end - start
    print(f"Vector storage update time: {elapsed_time:.4f} seconds")

def extract_text_with_bbox_handling(page):
    """
    Extract text from a page while handling bbox errors by trying different approaches.
    """
    text_parts = []
    
    try:
        # Method 1: Try extracting with different layout parameters
        try:
            text = page.extract_text(
                extraction_mode="layout",
                layout_mode_space_vertically=True,
                layout_mode_scale_weight=1.0
            )
            if text and text.strip():
                text_parts.append(text)
        except Exception as e:
            pass
            
        # Method 2: Try plain extraction with different parameters
        try:
            text = page.extract_text(
                extraction_mode="plain",
                layout_mode_space_vertically=False
            )
            if text and text.strip() and text not in text_parts:
                text_parts.append(text)
        except Exception as e:
            pass
            
        # Method 3: Try to access page resources and extract text from form fields or annotations
        try:
            page_obj = page.get_object()
            
            # Check for form fields
            if '/Annots' in page_obj:
                annots = page_obj['/Annots']
                for annot_ref in annots:
                    try:
                        annot = annot_ref.get_object()
                        if '/Contents' in annot:
                            content = annot['/Contents']
                            if isinstance(content, str) and content.strip():
                                text_parts.append(content)
                    except Exception as e:
                        continue
                        
            # Check for form fields in AcroForm
            if '/Resources' in page_obj:
                resources = page_obj['/Resources']
                if '/Font' in resources:
                    # If fonts are present, the page likely has text
                    # Try one more extraction attempt
                    pass
                    
        except Exception as e:
            pass
            
        # Method 4: Try extracting text in smaller bounding boxes (if supported)
        # This is a fallback for pages with complex layouts
        try:
            # Get page dimensions
            page_obj = page.get_object()
            if '/MediaBox' in page_obj:
                media_box = page_obj['/MediaBox']
                if len(media_box) >= 4:
                    # Try extracting from top and bottom halves separately
                    width = float(media_box[2])
                    height = float(media_box[3])
                    
                    # Top half
                    try:
                        text_top = page.extract_text(
                            extraction_mode="layout",
                            clip_bbox=(0, height/2, width, height)
                        )
                        if text_top and text_top.strip():
                            text_parts.append(text_top)
                    except Exception as e:
                        pass
                        
                    # Bottom half
                    try:
                        text_bottom = page.extract_text(
                            extraction_mode="layout", 
                            clip_bbox=(0, 0, width, height/2)
                        )
                        if text_bottom and text_bottom.strip():
                            text_parts.append(text_bottom)
                    except Exception as e:
                        pass
        except Exception as e:
            pass
    
    except Exception as e:
        print(f"Advanced bbox handling failed: {e}")
    
    # Combine all extracted text parts
    if text_parts:
        combined_text = " ".join(text_parts)
        # Clean up the combined text
        combined_text = clean_text(combined_text)
        return combined_text
    
    return ""

def clean_text(text):
    # Remove any replacement characters and non-printable characters
    # Keep only ASCII printable characters and common Unicode ranges
    text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    # Optionally, remove non-ASCII characters:
    text = re.sub(r'[^\x20-\x7E]', '', text)
    # Replace multiple spaces with a single space
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ============================================================================
    
    # file = request.files['document']
    
    # if file.filename == '':
    #     return jsonify({"success": False, "error": "No selected file"}), 400
    
    # if file and file.filename.endswith('.pdf'):
    #     try:
    #         # Extract text from the PDF
    #         reader = PyPDF2.PdfReader(file)
    #         TRAINED_TEXT = ""
    #         for page in reader.pages:
    #             # TRAINED_TEXT += page.extract_text().replace("\n", " ")
    #             raw_text = page.extract_text().replace("\n", " ")
    #             if raw_text:
    #                 cleaned = clean_text(raw_text)
    #                 TRAINED_TEXT += cleaned + " "
    #         # print(TRAINED_TEXT)
    #         # Specify the filename
    #         filename = "extracted_text.txt"

    #         # Open a file in write mode and save the TRAINED_TEXT content
    #         with open(filename, "w") as file:
    #             file.write(TRAINED_TEXT)
            
    #         train_RAG()

            
    #         return jsonify({"success": True, "message": "Training successful"}), 200
        
    #     except Exception as e:
    #         return jsonify({"success": False, "error": str(e)}), 500
    
    # return jsonify({"success": False, "error": "Invalid file type"}), 400

@app.route('/train', methods=['POST'])
def train():
    user_key = get_user_key()
    if not user_key:
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    if 'document' not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400

    f = request.files['document']
    if not f.filename or not f.filename.endswith('.pdf'):
        return jsonify({"success": False, "error": "Invalid file type"}), 400

    try:
        data_dir, _ = user_dirs(user_key)
        # persist original file (optional, but useful)
        original_path = data_dir / f.filename
        f.save(str(original_path))

        # Validate PDF file
        if not f.filename.lower().endswith('.pdf'):
            return jsonify({"success": False, "error": "Only PDF files are supported"}), 400

        # Check file size (limit to 50MB)
        if f.content_length and f.content_length > 50 * 1024 * 1024:
            return jsonify({"success": False, "error": "File size too large. Maximum 50MB allowed."}), 400

        # extract text → save user-specific
        try:
            print(f"Processing PDF: {original_path}")
            reader = PdfReader(str(original_path))
            print(f"PDF has {len(reader.pages)} pages")
            
            extracted = []
            for page_num, page in enumerate(reader.pages):
                try:
                    page_text = ""
                    
                    # Try standard text extraction first
                    try:
                        raw = page.extract_text() or ""
                        if raw.strip():
                            page_text = raw
                    except Exception as e:
                        if "bbox" in str(e).lower():
                            print(f"bbox error on page {page_num + 1}, trying alternative extraction...")
                            # Try alternative extraction methods for bbox errors
                            try:
                                # Try with different extraction mode
                                raw = page.extract_text(extraction_mode="layout") or ""
                                if raw.strip():
                                    page_text = raw
                            except Exception as e2:
                                print(f"Layout extraction also failed: {e2}")
                                # Try extracting text from individual elements
                                try:
                                    page_text = extract_text_with_bbox_handling(page)
                                except Exception as e3:
                                    print(f"All extraction methods failed for page {page_num + 1}: {e3}")
                        else:
                            raise e  # Re-raise non-bbox errors
                    
                    # If still no text, try layout mode as fallback
                    if not page_text.strip():
                        try:
                            raw = page.extract_text(extraction_mode="layout") or ""
                            if raw.strip():
                                page_text = raw
                        except Exception as layout_error:
                            print(f"Layout extraction failed for page {page_num + 1}: {layout_error}")
                    
                    if page_text.strip():  # Check if there's actual content
                        cleaned = clean_text(page_text.replace("\n", " "))
                        if cleaned.strip():  # Only add non-empty cleaned text
                            extracted.append(cleaned)
                            print(f"Extracted {len(cleaned)} characters from page {page_num + 1}")
                        else:
                            print(f"No clean text extracted from page {page_num + 1}")
                    else:
                        print(f"No text found on page {page_num + 1}")
                        
                except Exception as page_error:
                    print(f"Warning: Could not extract text from page {page_num + 1}: {page_error}")
                    continue
            
            print(f"Total extracted text length: {sum(len(text) for text in extracted)}")
            
            if not extracted:
                return jsonify({"success": False, "error": "No readable text found in the PDF. The document may contain only images, be scanned, or have an unsupported format. Please try a different PDF or convert it to text format."}), 400
                
            full_text = " ".join(extracted).strip()
            print(f"Final text length: {len(full_text)}")
            
        except Exception as pdf_error:
            print(f"PDF processing error: {pdf_error}")
            return jsonify({"success": False, "error": f"Failed to process PDF: {str(pdf_error)}. Please ensure the PDF is not password-protected, corrupted, or in an unsupported format."}), 400

        text_path = data_dir / "extracted_text.txt"
        text_path.write_text(full_text, encoding="utf-8")

        # build docs (with metadata)
        ds = datasets.load_dataset("text", data_files=str(text_path), split="train")
        RAW_BASE = [
            LangchainDocument(page_content=doc["text"], metadata={"user": user_key, "filename": f.filename})
            for doc in ds
        ]
        chunks = split_documents(RAW_BASE, tokenizer_name=EMBEDDIG_MODEL)

        # Save chunks for BM25 retriever
        chunks_path = data_dir / "chunks.json"
        chunks_data = [{"content": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks]
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)

        # build per-user FAISS
        emb = get_embeddings()
        vdb = LCFAISS.from_documents(documents=chunks, embedding=emb, distance_strategy=DistanceStrategy.COSINE)
        save_user_index(user_key, vdb)

        return jsonify({"success": True, "message": "Training successful"}), 200

    except Exception as e:
        print("TRAIN error:", e)
        return jsonify({"success": False, "error": str(e)}), 500


        # 1. Scrape (or load if already exists to save time)
        text_path = data_dir / "gitlab_extracted_text.txt"
        repo_abs_path = os.path.join(os.getcwd(), "handbook")

        if text_path.exists() and text_path.stat().st_size > 1000:
            print(f"DEBUG: Found existing extracted text for {user_key} at {text_path}, skipping scraping.")
            full_text = text_path.read_text(encoding="utf-8")
        else:
            print(f"DEBUG: Starting GitLab sync for {user_key} at {repo_abs_path}")
            if not os.path.exists(repo_abs_path):
                return {"success": False, "error": f"Repository handbook not found at {repo_abs_path}"}, 404
                
            scraper = GitLabScraper(repo_path=repo_abs_path)
            full_text = scraper.sync(pages_per_source=200)
            
            if not full_text.strip():
                print("DEBUG: Scraper returned empty text.")
                return {"success": False, "error": "No markdown content found in the handbook repository."}, 400

            # Save extracted text
            text_path.write_text(full_text, encoding="utf-8")

        # Process into Langchain Documents
        pages = full_text.split("\n\n---PAGE BREAK---\n\n")
        RAW_BASE = [
            LangchainDocument(page_content=page, metadata={"user": user_key, "source": "GitLab Handbook"})
            for page in pages if page.strip()
        ]

        chunks = split_documents(RAW_BASE, tokenizer_name=EMBEDDIG_MODEL)

        # Save chunks for BM25 retriever
        chunks_path = data_dir / "chunks.json"
        chunks_data = [{"content": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks]
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)

        # Build/Update per-user FAISS
        emb = get_embeddings()
        vdb = LCFAISS.from_documents(documents=chunks, embedding=emb, distance_strategy=DistanceStrategy.COSINE)
        save_user_index(user_key, vdb)

        print(f"DEBUG: Sync completed successfully for {user_key}")
        return {"success": True, "message": "GitLab Handbook synced successfully!"}, 200

    except Exception as e:
        print("DEBUG: SYNC error helper:", e)
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}, 500

@app.route('/sync_gitlab', methods=['POST'])
def sync_gitlab():
    result, status = perform_gitlab_sync('guest')
    return jsonify(result), status


# @app.route('/add_more_data', methods=['POST'])
# @require_auth
# def add_more_data():
#     if 'document' not in request.files:
#         return jsonify({"success": False, "error": "No file uploaded"}), 400
    
#     file = request.files['document']
    
#     if file.filename == '':
#         return jsonify({"success": False, "error": "No selected file"}), 400
    
#     if file and file.filename.endswith('.pdf'):
#         try:
#             # Extract text from the PDF
#             reader = PyPDF2.PdfReader(file)
#             new_text = ""
#             for page in reader.pages:
#                 new_text += page.extract_text().replace("\n", " ")
            
#             # new_docs = [LangchainDocument(page_content=new_text)]
#             filename = "extracted_new_text.txt"

#             # Open a file in write mode and save the TRAINED_TEXT content
#             with open(filename, "w") as file:
#                 file.write(new_text)
            
#             # Add the new data to the existing RAG model
#             add_more_data_to_RAG()
            
#             return jsonify({"success": True, "message": "Data added successfully"}), 200
        
#         except Exception as e:
#             return jsonify({"success": False, "error": str(e)}), 500
    
#     return jsonify({"success": False, "error": "Invalid file type"}), 400

@app.route('/add_more_data', methods=['POST'])
def add_more_data():
    user_key = get_user_key()
    if not user_key:
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    if 'document' not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400

    f = request.files['document']
    if not f.filename or not f.filename.endswith('.pdf'):
        return jsonify({"success": False, "error": "Invalid file type"}), 400

    try:
        data_dir, _ = user_dirs(user_key)
        new_path = data_dir / f"extra_{int(time.time())}_{f.filename}"
        f.save(str(new_path))

        # Validate PDF file
        if not f.filename.lower().endswith('.pdf'):
            return jsonify({"success": False, "error": "Only PDF files are supported"}), 400

        # Check file size (limit to 50MB)
        if f.content_length and f.content_length > 50 * 1024 * 1024:
            return jsonify({"success": False, "error": "File size too large. Maximum 50MB allowed."}), 400

        reader = PdfReader(str(new_path))
        extracted = []
        for page_num, page in enumerate(reader.pages):
            try:
                page_text = ""
                
                # Try standard text extraction first
                try:
                    raw = page.extract_text() or ""
                    if raw.strip():
                        page_text = raw
                except Exception as e:
                    if "bbox" in str(e).lower():
                        print(f"bbox error on page {page_num + 1}, trying alternative extraction...")
                        # Try alternative extraction methods for bbox errors
                        try:
                            # Try with different extraction mode
                            raw = page.extract_text(extraction_mode="layout") or ""
                            if raw.strip():
                                page_text = raw
                        except Exception as e2:
                            print(f"Layout extraction also failed: {e2}")
                            # Try extracting text from individual elements
                            try:
                                page_text = extract_text_with_bbox_handling(page)
                            except Exception as e3:
                                print(f"All extraction methods failed for page {page_num + 1}: {e3}")
                    else:
                        raise e  # Re-raise non-bbox errors
                
                # If still no text, try layout mode as fallback
                if not page_text.strip():
                    try:
                        raw = page.extract_text(extraction_mode="layout") or ""
                        if raw.strip():
                            page_text = raw
                    except Exception as layout_error:
                        print(f"Layout extraction failed for page {page_num + 1}: {layout_error}")
                
                if page_text.strip():
                    cleaned = clean_text(page_text.replace("\n", " "))
                    if cleaned.strip():
                        extracted.append(cleaned)
                        print(f"Extracted {len(cleaned)} characters from page {page_num + 1}")
                    else:
                        print(f"No clean text extracted from page {page_num + 1}")
                else:
                    print(f"No text found on page {page_num + 1}")
                    
            except Exception as page_error:
                print(f"Warning: Could not extract text from page {page_num + 1}: {page_error}")
                continue
        
        if not extracted:
            return jsonify({"success": False, "error": "No readable text found in the PDF. The document may contain only images, be scanned, or have an unsupported format. Please try a different PDF or convert it to text format."}), 400
            
        new_text = " ".join(extracted).strip()

        tmp_txt = data_dir / f"extracted_new_text_{int(time.time())}.txt"
        tmp_txt.write_text(new_text, encoding="utf-8")

        ds = datasets.load_dataset("text", data_files=str(tmp_txt), split="train")
        NEW_RAW_BASE = [
            LangchainDocument(page_content=doc["text"], metadata={"user": user_key, "filename": new_path.name})
            for doc in ds
        ]
        new_chunks = split_documents(NEW_RAW_BASE, tokenizer_name=EMBEDDIG_MODEL)

        # Load existing chunks and append new ones
        chunks_path = data_dir / "chunks.json"
        if chunks_path.exists():
            with open(chunks_path, "r", encoding="utf-8") as f:
                existing_chunks = json.load(f)
        else:
            existing_chunks = []

        # Add new chunks with metadata
        new_chunks_data = [{"content": chunk.page_content, "metadata": chunk.metadata} for chunk in new_chunks]
        existing_chunks.extend(new_chunks_data)

        # Save updated chunks
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(existing_chunks, f, ensure_ascii=False, indent=2)

        vdb = load_user_index(user_key)
        emb = get_embeddings()
        if vdb is None:
            # if no prior index, create one
            vdb = LCFAISS.from_documents(new_chunks, emb, distance_strategy=DistanceStrategy.COSINE)
        else:
            vdb.add_documents(new_chunks)
        save_user_index(user_key, vdb)

        return jsonify({"success": True, "message": "Data added successfully"}), 200

    except Exception as e:
        print("ADD DATA error:", e)
        return jsonify({"success": False, "error": str(e)}), 500


# @app.route('/isModelTrained', methods=['GET'])
# @require_auth
# def is_model_trained():
    # """Check if the model has been trained"""
    # try:
    #     # Check if the vector database exists and if the extracted text file exists
    #     is_trained = KNOWLEDGE_VECTOR_DATABASE is not None and os.path.exists("./extracted_text.txt")
    #     return jsonify({"isTrained": is_trained}), 200
    # except Exception as e:
    #     return jsonify({"isTrained": False, "error": str(e)}), 500

@app.route('/isModelTrained', methods=['GET'])
def is_model_trained():
    user_key = 'guest'
    _, index_dir = user_dirs(user_key)
    return jsonify({"isTrained": index_files_exist(index_dir)}), 200


# @app.route('/ask', methods=['POST'])
# @require_auth
# def ask():
#     global TRAINED_TEXT
#     if not TRAINED_TEXT:
#         return jsonify({"answer": "No training data available. Please train the model first."}), 400
    
#     data = request.get_json()
#     question = data.get('question', '').lower()
    
#     if not question:
#         return jsonify({"answer": "Please provide a question."}), 400
    
#     response_text = getAnswer(question)
#     print(response_text)
    
#     return jsonify({"answer": response_text}), 200

@app.route('/ask', methods=['POST'])
def ask():
    user_key = 'guest'

    vdb = load_user_index(user_key)
    if vdb is None:
        print(f"Index missing for {user_key}, triggering automatic sync...")
        result, status = perform_gitlab_sync('guest')
        if status != 200:
            return jsonify({"answer": f"Automatic sync failed: {result.get('error')}. Please ensure the handbook repository is present."}), status
        
        # Reload index after sync
        vdb = load_user_index(user_key)
        if vdb is None:
            return jsonify({"answer": "Failed to load index after automatic sync."}), 500

    data_dir, _ = user_dirs(user_key)
    data = request.get_json() or {}
    question = (data.get('question') or "").strip()
    if not question:
        return jsonify({"answer": "Please provide a question."}), 400

    try:
        start = time.time()

        # Use hybrid retriever for better retrieval
        hybrid_retriever = create_hybrid_retriever(user_key)
        # print('Hybrid Retriever:', hybrid_retriever)
        if hybrid_retriever:
            # Get more documents initially for reranking to capture multiple occurrences
            retrieved_docs = hybrid_retriever.invoke(question)
        else:
            # Fallback to semantic search only
            retrieved_docs = vdb.similarity_search(query=question, k=20)

        # Apply reranking to get top 10 most relevant documents
        reranked_docs = rerank_documents(question, retrieved_docs, top_k=10)
        
        if not reranked_docs:
            return jsonify({"answer": "I'm sorry, but that information is not available in the GitLab Handbook."}), 200

        elapsed = time.time() - start
        print(f"[{user_key}] Retrieved and reranked {len(reranked_docs)} docs in {elapsed:.3f}s")

        retrieved_docs_text = [doc.page_content for doc in reranked_docs]

        print('Retrieved Docs Text:', retrieved_docs_text)

        context_sup = "\nExtracted documents:\n" + "".join(
            [f"Document {i}:::\n{doc}" for i, doc in enumerate(retrieved_docs_text)]
        )

        RAG_PROMPT_TEMPLATE = """
        
        You are an assistant representing the GitLab Handbook.
        Answer the user's question clearly, concisely, and in a professional yet conversational tone based on the provided handbook excerpts.
        Rules:
        Greetings & Casual Questions
        Only if the user is greeting you (e.g., "hi", "hello"), reply politely.
        Example: "Hello! I am the GitLab Assistant. How can I help you today?"
        
        Informational Queries
        Use ONLY the information from the provided context (GitLab Handbook).
        If the knowledge base does not cover the user's query or if the information is missing, respond EXACTLY with:
        "I'm sorry, but that information is not available in the GitLab Handbook."
        
        Never copy text verbatim. Use "our" or "we" when referring to GitLab.
        Do not mention "context", "documents", or how the response was generated.
        
        Context:
        {context}
        Question:
        {question}
        """

        final_prompt = RAG_PROMPT_TEMPLATE.format(context=context_sup, question=question)
        response = model.generate_content(final_prompt)
        # Path for conversation.json
        file_path = os.path.join(data_dir, "conversation.json")

        # Load existing conversations or start a new list
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                try:
                    conversations = json.load(f)
                except json.JSONDecodeError:
                    conversations = []
        else:
            conversations = []
        # Create new conversation entry
        entry = {
            "question": question,
            "context":  context_sup,
            "answer": response.text,
            "timestamp": datetime.now().isoformat()
        }

        # Append and save back
        conversations.append(entry)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(conversations, f, indent=4, ensure_ascii=False)

        
        return jsonify({"answer": response.text}), 200

    except Exception as e:
        print("ASK error:", e)
        return jsonify({"answer": f"Error: {str(e)}"}), 500


# @app.teardown_appcontext
# def close_db_connection(exception=None):
#     """Close database connection when app context ends"""
#     if hasattr(app, 'db_service'):
#         app.db_service.close_connection()

if __name__ == '__main__':
    app.run()

