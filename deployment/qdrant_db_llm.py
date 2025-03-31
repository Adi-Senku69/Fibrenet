from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance
from watchdog.observers import Observer
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from concurrent.futures import ThreadPoolExecutor
from watchdog.events import FileSystemEventHandler
import threading



# Configuration
WATCH_DIRECTORY = "./docs"  # Change this
QDRANT_COLLECTION = "pdf-store"
QDRANT_URL = "http://qdrant:6333"

client = QdrantClient(QDRANT_URL)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
executor = ThreadPoolExecutor(max_workers=4)  # Adjust as needed
all_pdfs_processed = threading.Event()


# Global retriever variable (will be updated dynamically)
retriever = None


class PDFHandler(FileSystemEventHandler):
    """Handles new PDF uploads and updates Qdrant automatically."""

    def on_created(self, event):
        if event.is_directory or not event.src_path.endswith(".pdf"):
            return

        print(f"New PDF detected: {event.src_path}")
        self.process_pdf(event.src_path)

    def process_pdf(self, file_path):
        """Processes a single PDF and updates the Qdrant vector store."""
        global retriever

        loader = PyMuPDFLoader(file_path, mode="page", extract_tables="markdown")
        docs = loader.load()

        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=50)
        docs_split = text_splitter.split_documents(docs)

        # Ensure Qdrant collection exists
        if not client.collection_exists(collection_name=QDRANT_COLLECTION):
            client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            )

        # Add documents to Qdrant
        vector_store = QdrantVectorStore.from_existing_collection(
            collection_name=QDRANT_COLLECTION,
            embedding=embeddings,
            url=QDRANT_URL
        )
        vector_store.add_documents(docs_split)

        # Update retriever with fresh data
        retriever = vector_store.as_retriever(search_type="mmr")

        print(f"Updated Qdrant with {file_path}")


def update_retriever():
    """Manually refreshes the retriever (useful before querying)."""
    global retriever

    retriever = QdrantVectorStore.from_existing_collection(
        collection_name=QDRANT_COLLECTION,
        embedding=embeddings,
        url=QDRANT_URL
    ).as_retriever(search_type="mmr")


def get_retriever():
    """Returns the latest retriever that queries the updated Qdrant collection."""
    if retriever is None:
        update_retriever()  # Ensure retriever is always fresh
    return retriever


# Start the file watcher in a background thread
def start_qdrant_monitor():
    """Starts the file watcher for new PDFs."""
    event_handler = PDFHandler()
    observer = Observer()
    observer.schedule(event_handler, WATCH_DIRECTORY, recursive=False)
    observer.start()

    print("Watching for new PDFs...")
    observer.join()


threading.Thread(target=start_qdrant_monitor, daemon=True).start()

