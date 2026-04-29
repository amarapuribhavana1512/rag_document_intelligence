import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="RAG App", page_icon="📄", layout="wide")
st.title("📄 RAG Document Intelligence App")
st.markdown("Upload any PDF and ask questions!")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "retriever" not in st.session_state:
    st.session_state.retriever = None

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    st.info("Reading PDF...")
    loader = PyPDFLoader(tmp_path)
    documents = loader.load()
    st.success(f"Read {len(documents)} pages!")
    st.info("Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    st.success(f"Created {len(chunks)} chunks!")
    st.info("Creating embeddings...")
    embeddings = load_embedding_model()
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    st.success("Done! Ready to answer questions!")
    os.unlink(tmp_path)
    return vectorstore

def build_rag_chain(vectorstore):
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.1,
        max_tokens=1000
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    prompt = PromptTemplate.from_template(
        "You are a helpful AI assistant.\n"
        "Answer questions based ONLY on the context below.\n"
        "If answer not found say: I could not find this in the document.\n\n"
        "Context: {context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose PDF", type=["pdf"])
    if uploaded_file:
        st.success(f"File: {uploaded_file.name}")
        if not st.session_state.pdf_processed:
            if st.button("Process PDF", type="primary"):
                with st.spinner("Processing..."):
                    try:
                        vs = process_pdf(uploaded_file)
                        chain, retriever = build_rag_chain(vs)
                        st.session_state.rag_chain = chain
                        st.session_state.retriever = retriever
                        st.session_state.pdf_processed = True
                        st.success("Ready! Ask questions now!")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
    if st.session_state.pdf_processed:
        st.success("Document is ready!")
        if st.button("Upload New PDF"):
            st.session_state.pdf_processed = False
            st.session_state.rag_chain = None
            st.session_state.chat_history = []
            st.session_state.retriever = None
            st.rerun()
    st.divider()
    st.markdown("""
**How It Works:**
1. Upload PDF
2. AI reads all pages
3. Splits into chunks
4. Creates embeddings
5. Stores in FAISS
6. Ask questions!
7. Llama 3 answers!

**Tech Stack:**
- LangChain
- FAISS Vector DB
- HuggingFace Embeddings
- Llama 3 via Groq
- Streamlit
    """)

with col2:
    st.header("Chat With Document")
    if not st.session_state.pdf_processed:
        st.info("Upload and process a PDF first!")
    else:
        for msg in st.session_state.chat_history:
            st.chat_message(msg["role"]).write(msg["content"])
        question = st.chat_input("Ask anything...")
        if question:
            st.chat_message("user").write(question)
            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })
            with st.spinner("Searching..."):
                try:
                    answer = st.session_state.rag_chain.invoke(question)
                    source_docs = st.session_state.retriever.invoke(question)
                    st.chat_message("assistant").write(answer)
                    with st.expander("Sources Used"):
                        for i, doc in enumerate(source_docs):
                            page_num = doc.metadata.get("page", 0) + 1
                            st.markdown(f"**Chunk {i+1}** (Page {page_num}):\n{doc.page_content[:300]}...")
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        if st.session_state.chat_history:
            st.divider()
            if st.button("Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()