from fastapi import FastAPI, File, UploadFile, HTTPException
from typing import List
import os

app = FastAPI()

UPLOAD_FOLDER = "/app/docs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.get("/")
def to_check():
    return {"message": "Server is running"}


@app.post("/upload")
def upload(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No file provided")

    for file in files:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        print(file_path)
        with open(file_path, "wb") as f:
            f.write(file.file.read())

    return {"message": "File(s) uploaded successfully"}

@app.delete("/delete")
def upload():
    path = "/app/docs"
    files = os.listdir(path)
    for file in files:
        del_path = os.path.join(path, file)
        os.remove(del_path)

    return {"message": "File(s) removed successfully"}

