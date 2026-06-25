import streamlit as st
from rag_pipeline import build_rag_pipeline

# ================================================================
# PAGE CONFIGURATION
# ================================================================
st.set_page_config(
    page_title="K3 Expert Assistant - PPKD Jakarta Barat",
    page_icon="🛡️",
    layout="centered"
)

# ================================================================
# HEADER
# ================================================================
st.title("🛡️ K3 Expert Assistant")
st.caption(
    "Official AI Assistant for Occupational Health and Safety (K3) "
    "PPKD Jakarta Barat 2026 — "
    "K3 procedure information based on internal regulations"
)

# ================================================================
# LOAD RAG PIPELINE
# ================================================================
# Using st.cache_resource so the pipeline is built only once
# Without this, the pipeline would rebuild on every user interaction
@st.cache_resource(show_spinner=False)
def load_pipeline():
    return build_rag_pipeline()

# Show loading progress to the user
if "pipeline_loaded" not in st.session_state:
    with st.status("Loading K3 system...", expanded=True) as status:
        st.write("📄 Reading K3 regulation document...")
        st.write("✂️ Splitting document into chunks...")
        st.write("🧠 Building embedding vectors...")
        st.write("💾 Storing to vector database...")
        st.write("🤖 Initializing language model...")
        chain, num_chunks = load_pipeline()
        st.session_state.chain = chain
        st.session_state.num_chunks = num_chunks
        st.session_state.pipeline_loaded = True
        status.update(
            label=f"✅ System ready! {num_chunks} document chunks successfully indexed.",
            state="complete"
        )

chain = st.session_state.chain

# ================================================================
# INITIALIZE CHAT HISTORY
# ================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ================================================================
# DISPLAY EXAMPLE QUESTIONS (only when no chat yet)
# ================================================================
if not st.session_state.messages:
    st.info(
        "**💡 Example questions you can ask:**\n\n"
        "- What PPE is required for the Welding class?\n"
        "- What is the evacuation procedure during a fire?\n"
        "- What are the hazards and safety procedures for Automotive Engineering?\n"
        "- What is the recommended AC temperature for the English class?\n"
        "- What should I do if a workplace accident occurs?\n"
        "- List the K3 procedures for the Hospitality class!\n"
        "- How do I properly use a fire extinguisher (APAR)?\n"
        "- What are the earthquake emergency procedures at PPKD?"
    )

# ================================================================
# DISPLAY CHAT HISTORY
# ================================================================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ================================================================
# USER INPUT
# ================================================================
if user_input := st.chat_input("Ask something about K3 procedures at PPKD Jakarta Barat..."):

    # Save and display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate answer from RAG chain
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching K3 procedures in database..."):
            result = chain.invoke({"query": user_input})
            answer = result["result"]
            source_docs = result["source_documents"]

        st.markdown(answer)

        # Display source document references (collapsible)
    with st.expander("📖 View references from K3 regulation document"):
        for i, doc in enumerate(source_docs, 1):
            content = doc.page_content
        
        # ============================================================
        # CLEAN CONTENT FROM === AND ---
        # ============================================================
            lines = content.split("\n")
            clean_lines = []
            seen_lines =set()
            
            for line in lines:
                line = line.strip()
            # skip === and ---
                if line.startswith("===") or line.startswith("---"):
                    continue
                if not line:
                    continue
                if line in seen_lines:
                    continue
                seen_lines.add(line)
                clean_lines.append(line)
        
            clean_content = "\n".join(clean_lines)

            with st.container(border=True):
                st.markdown(f"**Reference {i}:**")
                st.text(clean_content)
                st.divider()
        
        # ============================================================
        # EKSTRAK NAMA KATEGORI
        # ============================================================
        if "CATEGORY" in content:
            category_lines = content.split("\n")
            category = next((line for line in category_lines if "CATEGORY" in line), f"Reference {i}")
        else:
            category = f"Reference {i}"
        
        # ============================================================
        # TAMPILKAN DENGAN BORDER
        # ============================================================
        with st.container(border=True):
            st.markdown(f"**{category}:**")
            st.text(clean_content)
            st.divider()
    # Save assistant response to history
    
    st.session_state.messages.append({"role": "assistant", "content": answer})

# ================================================================
# SIDEBAR
# ================================================================
with st.sidebar:
    st.header("🛡️ About This App")
    st.markdown(
        "This application uses **RAG** technology "
        "_(Retrieval-Augmented Generation)_ to answer questions "
        "based on the internal K3 regulation document of "
        "PPKD Jakarta Barat 2026.\n\n"
        "Answers are based **strictly** on the regulation document, "
        "not general AI knowledge, to ensure accuracy and "
        "compliance with applicable K3 standards."
    )

    st.divider()

    st.subheader("📋 Available Units/Departments")
    st.markdown(
        "1. 🔧 Automotive Engineering\n"
        "2. ❄️ Refrigeration Engineering (AC)\n"
        "3. 📊 Data Science\n"
        "4. 🏨 Hospitality\n"
        "5. 👗 Fashion Design\n"
        "6. 📱 Digital Marketing\n"
        "7. 🌍 English Language\n"
        "8. ⚡ Welding\n"
        "9. 📋 Office Employees and Staff\n"
        "10. 🚨 Emergency Procedures"
    )

    st.divider()

    st.subheader("⚠️ Question Categories")
    st.markdown(
        "**You can ask about:**\n"
        "- 🛡️ Personal Protective Equipment (PPE)\n"
        "- ⚠️ Potential Hazards\n"
        "- 📋 Safe Work Procedures\n"
        "- 🔥 Fire Emergency Procedures\n"
        "- 🌍 Earthquake Emergency Procedures\n"
        "- 🏥 Workplace Accident Procedures"
    )

    st.divider()

    st.subheader("⚙️ System Architecture")
    st.markdown(
        "```\n"
        "K3 Regulation Document (TXT)\n"
        "          ↓\n"
        "     Document Loader\n"
        "          ↓\n"
        "     Text Splitter\n"
        "          ↓\n"
        "  HuggingFace Embeddings\n"
        "  (Multilingual MiniLM)\n"
        "          ↓\n"
        "   FAISS Vector Store\n"
        "          ↓\n"
        "       Retriever (k=4)\n"
        "          ↓\n"
        "   Groq LLM (Llama 3.3)\n"
        "  (temperature=0.3)\n"
        "          ↓\n"
        "     Final Answer\n"
        "```"
    )

    st.divider()

    st.subheader("📊 Statistics")
    if "num_chunks" in st.session_state:
        st.metric(
            label="Total Document Chunks",
            value=st.session_state.num_chunks
        )
    st.metric(
        label="System Status",
        value="✅ Active" if "pipeline_loaded" in st.session_state else "⏳ Loading..."
    )

    st.divider()

    if st.button("🔄 Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()