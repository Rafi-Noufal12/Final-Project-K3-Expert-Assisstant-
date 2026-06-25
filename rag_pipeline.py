import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader             # Untuk mengubah knowledge document jadi format yang bisa diproses LangChain
from langchain_text_splitters import RecursiveCharacterTextSplitter     # Untuk chunking
from langchain_huggingface import HuggingFaceEmbeddings                 # Untuk embedding
from langchain_community.vectorstores import FAISS                      # Vector database
from langchain_groq import ChatGroq                                     # Connect ke Groq API
from langchain.chains import RetrievalQA                                # Orkestrator
from langchain.prompts import PromptTemplate 

load_dotenv()

#======Konfigurasi=======

# File Location
DATA_PATH = "Data/Internal_K3_Regulations_And_Procedures.txt"

# File System Prompt 
SYSTEM_PROMPT_PATH = "system_prompt.txt"

# Embedded Model
# Changing model multilingual for understanding Indonesian Language
EMBEDDING_MODEL ="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# LLM Model that answer the question
LLM_MODEL = "llama-3.3-70b-versatile"

# Chunking every the cut text (dalam karakter)
CHUNK_SIZE = 440 

# Overlap the segments so that the context remains unbroken.
CHUNK_OVERLAP = 100

# Number of segments taken for each question
TOP_K_RESULT = 4

#------- Build Pipeline Function ------

def build_rag_pipeline():
    """
    Build a complete RAG pipeline from scratch.
    
    Returns:
        chain: RetrievalQA object ready to answer questions
        num_chunks: Number of text chunks successfully indexed
    """
    
    # STEP 1: LOAD — Reading the Data
    loader = TextLoader(DATA_PATH, encoding="utf-8")
    documents = loader.load()
    
    # STEP 2: CHUNK — Splitting the Data
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n---\n", "\n\n", "\n", " "]
    )
    chunks = splitter.split_documents(documents)
    
    # STEP 3: EMBEDDING — Converting Text to Vectors
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    
    # STEP 4: VECTOR DATABASE — Storing Embeddings in FAISS
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # STEP 5: RETRIEVER — Configuring the Search Mechanism
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": TOP_K_RESULT}
    )
    
    # STEP 6: LLM — Initializing the Language Model via Groq
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0.3,
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    # STEP 7: PROMPT — Load System Prompt from File
    # ✅ Perhatikan indentasi di sini!
    with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
        prompt_template_text = f.read()      # ← Ada 4 spasi di depan!
    
    prompt = PromptTemplate(
        template=prompt_template_text,
        input_variables=["context", "question"]
    )
    
    # STEP 8: CHAIN — Integrating All Components
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    return chain, len(chunks)
    
    
    
    
    
    
    