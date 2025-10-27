import os
from dotenv import load_dotenv
import openai
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_KEY") # Replace with your actual key
DATA_PATH = "data"
CHROMA_PATH = "chroma_db"
MODEL_NAME = "gpt-4-turbo"  # or "gpt-3.5-turbo"

# Set OpenAI API key
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
openai.api_key = OPENAI_API_KEY

def load_documents():
    """Load all PDFs from the data directory"""
    loader = PyPDFDirectoryLoader(DATA_PATH)
    documents = loader.load()
    return documents

def split_documents(documents):
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

def create_vector_store(chunks):
    """Create and persist vector store"""
    embeddings = OpenAIEmbeddings()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    vector_store.persist()
    return vector_store

def initialize_rag_chain(vector_store):
    """Initialize the RAG chain"""
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    llm = ChatOpenAI(model_name=MODEL_NAME, temperature=0)
    
    template = """
    You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
    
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

def main():
    # Create data directory if it doesn't exist
    os.makedirs(DATA_PATH, exist_ok=True)
    
    # Load and process documents
    print("Loading documents...")
    documents = load_documents()
    if not documents:
        print(f"No PDFs found in {DATA_PATH}. Please add PDF files to this directory.")
        return
    
    print(f"Loaded {len(documents)} documents")
    
    print("Splitting documents into chunks...")
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks")
    
    print("Creating vector store...")
    vector_store = create_vector_store(chunks)
    print(f"Vector store saved to {CHROMA_PATH}")
    
    print("Initializing RAG chain...")
    rag_chain = initialize_rag_chain(vector_store)
    
    # Interactive Q&A loop
    print("\nRAG system ready! Ask questions (type 'quit' to exit):")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() == 'quit':
            break
        if not question:
            continue
            
        try:
            answer = rag_chain.invoke(question)
            print(f"Answer: {answer}")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()