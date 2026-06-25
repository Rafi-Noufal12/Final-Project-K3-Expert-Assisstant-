# K3 Expert Assistant
K3 Expert Assistant is chatbot for internal PPKD Jakara Barat which was designed for increasing safety awareness and knowledge to support longterm sustainable safe environment and preventing fatality.

# System Architecture
```
INTERNAL K3 REGULATIONS AND PROCEDURES (TXT)
       |
  Document Loader        <- reading the file
       |
  Text Splitter          <- chunk document into smaller document
       |
HuggingFace Embeddings   <- Changing text to number vectore
       |
  FAISS Vector Store     <- Saved the vector for quickly search  
       |
    Retriever            <- Finding relevant chunk when query exist 
       |
 Groq LLM (Llama 3.3)   <-  Arrange the answer from the taken chunk
       |
  Final Answer
```
# Tech Tools
- LLM: Groq API + Llama 3.3 70B Versatile
- RAG Framework: LangChain
- Embeddings: HuggingFace (paraphrase-multilingual-MiniLM-L12-v2)
- Vector Store: FAISS (lokal, tidak perlu server)
- UI: Streamlit


# Answer Question
        "- What PPE is required for the Welding class?\n"
        "- What is the evacuation procedure during a fire?\n"
        "- What are the hazards and safety procedures for Automotive Engineering?\n"
        "- What is the recommended AC temperature for the English class?\n"
        "- What should I do if a workplace accident occurs?\n"
        "- List the K3 procedures for the Hospitality class!\n"
        "- How do I properly use a fire extinguisher (APAR)?\n"
        "- What are the earthquake emergency procedures at PPKD?"

