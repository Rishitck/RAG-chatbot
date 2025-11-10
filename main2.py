import os
import time
import datetime
from pathlib import Path
from dotenv import load_dotenv

# LangChain + OpenAI
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Local imports
from scraper import run_scraper_for_symbol
from utils import extract_symbol_from_question  # your symbol extractor

# =========================
# CONFIGURATION
# =========================

# Load environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("❌ Missing OPENAI_API_KEY in environment or .env file")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY  # ensures downstream packages see it

DATA_DIR = Path("nse_pdfs")
VECTOR_DIR = Path("chroma_store")
CSV_PATH = Path("nse_announcements.csv")

DATA_DIR.mkdir(exist_ok=True)
VECTOR_DIR.mkdir(exist_ok=True)

# =========================
# HELPER FUNCTIONS
# =========================

def load_documents():
    """Load all PDFs quickly (text-only, no OCR)."""
    pdf_files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    docs = []
    for path in pdf_files:
        loader = PyPDFLoader(path)
        docs.extend(loader.load())
    return docs

def split_documents(docs):
    """Split long documents into chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    return splitter.split_documents(docs)

def create_vector_store(chunks):
    """Create a Chroma vector store from document chunks."""
    embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    vector_store = Chroma.from_documents(chunks, embeddings, persist_directory=str(VECTOR_DIR))
    return vector_store

def initialize_rag_chain(vector_store, model_name="gpt-4-turbo", k=5):
    """Create a Runnable RAG chain (modern LangChain style)."""
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    llm = ChatOpenAI(model_name=model_name, temperature=0, api_key=OPENAI_API_KEY)

    template = """
    You are a financial assistant. Use the retrieved context (company filings, announcements, reports)
    to answer the user's question. If you don't know, say you don't know.
    Keep the answer concise and factual.

    Question: {question}
    Context: {context}
    Answer:
    """
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# =========================
# MAIN INTERACTIVE LOOP
# =========================

if __name__ == "__main__":
    current_symbol = None
    rag_chain = None

    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() == "quit":
            break
        if not question:
            continue

        symbol = extract_symbol_from_question(question)

        if symbol:
            if symbol != current_symbol:
                print(f"📈 Detected company: {symbol}")
                print(f"\n🕵️ Running scraper for {symbol}...\n")

                run_scraper_for_symbol(symbol, str(DATA_DIR))

                documents = load_documents()
                if not documents:
                    print("⚠️ No documents found — scraper may have failed.")
                    continue

                chunks = split_documents(documents)
                vector_store = create_vector_store(chunks)
                rag_chain = initialize_rag_chain(vector_store)

                current_symbol = symbol
            else:
                print(f"💡 Using cached data for {symbol}.")
        else:
            print("⚠️ No specific company found in the question.")
            if not rag_chain:
                continue

        try:
            start_time = time.time()
            answer = rag_chain.invoke(question)
            print(f"\nAnswer: {answer}")
            print(f"\n⏱️ Response time: {time.time() - start_time:.2f}s")
        except Exception as e:
            print(f"❌ Error: {e}")
