from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.document_loader import load_document 

def get_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings


def create_vector_store():
    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name="research_documents",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    return vector_store

def index_documents(file_path: str):
    documents = load_document(file_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []

    for document in documents:

        split_texts = text_splitter.split_text(
            document["content"]
        )

        for chunk in split_texts:

            chunks.append({
                "content": chunk,
                "source": document["source"],
                "page": document["page"]
            })

    vector_store = create_vector_store()

    vector_store.add_texts(
        texts=[chunk["content"] for chunk in chunks],
        metadatas=[
            {
                "source": chunk["source"],
                "page": chunk["page"] or 0
            }
            for chunk in chunks
        ]
    )

    return len(chunks)


def retrieve_documents(query: str, k: int = 4):

    vector_store = create_vector_store()

    results = vector_store.similarity_search(
        query,
        k=k
    )

    return results
