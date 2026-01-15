
######### Revised ##################


import os
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever
import ollama

# Constants (Best Practice)
DOC_PATH = "./data/e-Memo User Manual.pdf"  # Or r"./data/..." for raw string
MODEL_NAME = "llama3.2" # Or whatever model you're using
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_STORE_NAME = "simple-rag"

# Configure logging (Best Practice)
log_file_path = "rag_app.log"
logging.basicConfig(filename=log_file_path, level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

def ingest_pdf(doc_path):
    """Load PDF document."""
    try:
        if not os.path.exists(doc_path):
            raise FileNotFoundError(f"PDF file not found at: {doc_path}")

        loader = PyPDFLoader(file_path=doc_path)
        data = loader.load()
        logging.info("PDF loaded successfully.")
        return data
    except FileNotFoundError as e:
        logging.error(f"File not found: {e}") # Log specific file not found error
        return None  # Return None if file not found
    except Exception as e: # Catch other potential errors during loading
        logging.exception(f"Error loading PDF: {e}")
        return None # Return none if any error

def split_documents(documents):
    """Split documents into smaller chunks."""
    try:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=300)
        chunks = text_splitter.split_documents(documents)
        logging.info("Documents split into chunks.")
        return chunks
    except Exception as e:
        logging.exception(f"Error splitting documents: {e}")
        return None

def create_vector_db(chunks):
    """Create a vector database from document chunks."""
    try:
        ollama.pull(EMBEDDING_MODEL) # Pull model only when needed
        embedding = OllamaEmbeddings(base_url='http://localhost:11434', model=EMBEDDING_MODEL)
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            collection_name=VECTOR_STORE_NAME,
        )
        logging.info("Vector database created.")
        return vector_db
    except Exception as e:
        logging.exception(f"Error creating vector database: {e}")
        return None

def create_retriever(vector_db, llm):
    """Create a multi-query retriever."""
    try:
        QUERY_PROMPT = PromptTemplate(
            input_variables=["question"],
            template="""You are an AI language model assistant. Your task is to generate five
            different versions of the given user question to retrieve relevant documents from
            a vector database. By generating multiple perspectives on the user question, your
            goal is to help the user overcome some of the limitations of the distance-based
            similarity search. Provide these alternative questions separated by newlines.
            Original question: {question}""",
        )

        retriever = MultiQueryRetriever.from_llm(
            vector_db.as_retriever(), llm, prompt=QUERY_PROMPT
        )
        logging.info("Retriever created.")
        return retriever
    except Exception as e:
        logging.exception(f"Error creating retriever: {e}")
        return None

def create_chain(retriever, llm):
    """Create the chain."""
    try:
        RAG_PROMPT = ChatPromptTemplate.from_template("""Answer the question based ONLY on the following context:
        {context}
        Question: {question}
        """)

        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )

        logging.info("Chain created successfully.")
        return chain
    except Exception as e:
        logging.exception(f"Error creating chain: {e}")
        return None


def main():
    """Main function to orchestrate the RAG pipeline."""
    try:
        logging.info("Starting RAG application...")

        data = ingest_pdf(DOC_PATH)
        if data is None: # Check if loading failed
            return # Exit early

        chunks = split_documents(data)
        if chunks is None: # Check if splitting failed
            return # Exit early

        vector_db = create_vector_db(chunks)
        if vector_db is None:  # Check if vector db creation failed
            return  # Exit early

        llm = ChatOllama(model=MODEL_NAME)

        retriever = create_retriever(vector_db, llm)
        if retriever is None: # Check if retriever creation failed
            return # Exit early

        chain = create_chain(retriever, llm)
        if chain is None: # Check if chain creation failed
            return # Exit early

        question = "What is this document about?"
        logging.info(f"User question: {question}")

        res = chain.invoke(input=question)
        logging.info("Answer generated.")

        print("Response:")
        print(res)

        logging.info("RAG application completed.")

    except Exception as e: # Catch any unexpected top-level errors
        logging.exception(f"A top-level error occurred: {e}")
        print(f"A top-level error occurred: {e}")


if __name__ == "__main__":
    main()