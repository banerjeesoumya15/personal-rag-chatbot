from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from pypdf import PdfReader

from personal_rag_chatbot.config import (
    DATA_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_text_file(file_path: Path) -> Document:
    text = file_path.read_text(encoding="utf-8")

    return Document(
        page_content=text,
        metadata={
            "source": str(file_path),
        },
    )


def load_pdf_file(file_path: Path) -> list[Document]:
    reader = PdfReader(str(file_path))
    documents = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        documents.append(
            Document(
                page_content=text,
                metadata = {
                    "source": str(file_path),
                    "page": page_number,
                },
            )
        )

    return documents


def load_documents(data_dir: Path) -> list[Document]:
    documents = []

    if not data_dir.exists():
        return documents

    for file_path in data_dir.iterdir():
        if file_path.is_dir():
            continue

        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            documents.append(load_pdf_file(file_path))
        
        elif suffix in [".txt", ".md"]:
            documents.append(load_text_file(file_path))
        else:
            print(f"Skipping unsupported file: {file_path.name}")

    return documents

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_documents(documents)

def ingest_documents():

    DATA_DIR.mkdir(exist_ok=True)
    CHROMA_DIR.mkdir(exist_ok=True)

    print("Lodaing documents...")
    documents = load_documents(DATA_DIR)

    if not documents:
        print("No documents found in the data directory.")
        return

    print(f"Loaded {len(documents)} documents")

    print("Splitting documents...")
    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL,
                                  base_url=OLLAMA_BASE_URL)

    print("Creating vector database...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )

    print("Ingestion complete.")
    print(f"Vector database saved to: {CHROMA_DIR}")

if __name__=="__main__":
    ingest_documents()