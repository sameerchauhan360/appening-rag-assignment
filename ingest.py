import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_pinecone import PineconeEmbeddings, PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_REGION = os.getenv("PINECONE_REGION")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD")

if not PINECONE_API_KEY:
    raise ValueError("missing Pincone Api key")


def ingest_pdf(pdf_path: str):
    loader = PyMuPDFLoader(pdf_path)

    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )

    chunks = text_splitter.split_documents(pages)

    embeddings = PineconeEmbeddings(
        model="llama-text-embed-v2", pinecone_api_key=PINECONE_API_KEY
    )

    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
        pinecone_api_key=PINECONE_API_KEY,
    )


def get_retriever():
    embeddings = PineconeEmbeddings(
        model="llama-text-embed-v2", pinecone_api_key=PINECONE_API_KEY
    )

    vectorstore = PineconeVectorStore(
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
        pinecone_api_key=PINECONE_API_KEY,
    )

    return vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5})


if __name__ == "__main__":
    pdf_file = "Ebook-Agentic-AI.pdf"
    # if not os.path.exists(pdf_file):
    #     print(
    #         f"❌ Error: {pdf_file} not found in this folder. Make sure it is present."
    #     )
    # else:
    #     ingest_pdf(pdf_file)
    query = "What are the types of ai agent?"
    retriever = get_retriever()
    retrieved_docs = retriever.invoke(query)
    print(retrieved_docs)
    # for i, doc in enumerate(retrieved_docs):
    #     print(f"Chunk: {i+1} (Page {doc.metadata.get('Page', '')})")
    #     print(f"Content: {doc.page_content}")
