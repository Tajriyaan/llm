from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain.document_loaders import PyPDFLoader
import os

doc_path = r"./data/e-Memo User Manual.pdf"

# Local PDF file uploads
if doc_path:
    print("Loading PDF with PyPDFLoader...")
    loader = PyPDFLoader(file_path=doc_path)
    data = loader.load()
    print("Done loading!")
    
    # Preview first page content
    content = data[0].page_content
    print(content[:100])
else:
    print("Upload a PDF file")


# ==== End of PDF Ingestion ====


# ==== Extract Text from PDF Files and Split into Small Chunks ====

from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Split and chunk
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=300)
chunks = text_splitter.split_documents(data)
print("done splitting....")

print(f"Number of chunks: {len(chunks)}")
print(f"Example chunk: {chunks[23]}")

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama.embeddings import OllamaEmbeddings

# ===== Step 1: Load and Split Documents =====
doc_path = "./data/e-Memo User Manual.pdf"
loader = PyPDFLoader(file_path=doc_path)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)

# ===== Step 2: Pull the Model from Ollama (if not done already) =====
# Ensure you have Ollama installed and configured
# ollama.pull("nomic-embed-text")  # Uncomment this if the model isn't already pulled

# ===== Step 3: Add Chunks to the Vector Database =====
embedding = OllamaEmbeddings(base_url='http://localhost:11434', model="nomic-embed-text")


# vector_db = Chroma.from_documents(
#     documents=chunks,
#     embedding=embedding,
#     collection_name="simple-rag",
# )

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama.embeddings import OllamaEmbeddings

# ===== Step 1: Load and Split Documents =====
doc_path = "./data/e-Memo User Manual.pdf"
loader = PyPDFLoader(file_path=doc_path)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)

# ===== Step 2: Pull the Model from Ollama (if not done already) =====
# Ensure you have Ollama installed and configured
# ollama.pull("nomic-embed-text")  # Uncomment this if the model isn't already pulled

# ===== Step 3: Add Chunks to the Vector Database =====
embedding = OllamaEmbeddings(base_url='http://localhost:11434', model="nomic-embed-text")


vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    collection_name="simple-rag",
)

print("Done adding to vector database....")


# print("done adding to vector database....")


print("Starting LLM")

## === Retrieval ===
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_ollama import ChatOllama

from langchain_core.runnables import RunnablePassthrough
from langchain.retrievers.multi_query import MultiQueryRetriever

model = "llama3.2"

# set up our model to use
llm = ChatOllama(model=model)

# a simple technique to generate multiple questions from a single question and then retrieve documents
# based on those questions, getting the best of both worlds.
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


# RAG prompt
template = """Answer the question based ONLY on the following context:
{context}
Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)


chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


res = chain.invoke(input=("what is the document about?",))
# res = chain.invoke(
#     input=("what are the main points as a business owner I should be aware of?",)
# )
# res = chain.invoke(input=("how to report BOI?",))

print("Query: \n", template)

print("Generating Answer: \n")
print(res)

print("...\n")


print("Completed\n")