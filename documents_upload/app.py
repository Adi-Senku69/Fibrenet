from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from typing import List
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import os


app = FastAPI()

UPLOAD_FOLDER = "/app/docs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

QDRANT_COLLECTION = "pdf-store"
QDRANT_URL = "http://qdrant:6333"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

client = QdrantClient(QDRANT_URL)

if not client.collection_exists(collection_name=QDRANT_COLLECTION):
    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
    )

async def process_pdf(path: str):
    loader = PyMuPDFLoader(path, mode="page", extract_tables="markdown")
    docs = loader.load()

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=50)
    docs_split = text_splitter.split_documents(docs)
    # Add documents to Qdrant
    if not client.collection_exists(collection_name=QDRANT_COLLECTION):
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
        )
    vector_store = QdrantVectorStore.from_existing_collection(
        collection_name=QDRANT_COLLECTION,
        embedding=embeddings,
        url=QDRANT_URL
    )
    vector_store.add_documents(docs_split)

@app.get("/")
def to_check():
    return {"message": "Server is running"}


@app.post("/upload")
async def upload(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No file provided")

    for file in files:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        # print(file_path)
        with open(file_path, "wb") as f:
            f.write(file.file.read())

        background_tasks.add_task(process_pdf, file_path)

    return {"message": "File(s) uploaded successfully"}

@app.delete("/delete")
def upload():
    path = UPLOAD_FOLDER
    files = os.listdir(path)
    for file in files:
        del_path = os.path.join(path, file)
        os.remove(del_path)

    if client.collection_exists(collection_name=QDRANT_COLLECTION):
        client.delete_collection(QDRANT_COLLECTION)

    return {"message": "File(s) removed successfully"}

