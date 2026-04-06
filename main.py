from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, String, JSON, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from pydantic import BaseModel, create_model
from typing import List, Dict, Any
from mistralai import Mistral
import shutil
import os
import time
import uuid
import requests
import tempfile
from datetime import datetime

# ==========================================
# 1. DATABASE CONFIGURATION (PostgreSQL)
# ==========================================
# Replace 'postgres' and 'password' with your pgAdmin4 credentials
SQLALCHEMY_DATABASE_URL = "postgresql://postgres:sholas%40123@localhost/pdf_extractor_db"

engine = create_engine(SQLALCHEMY_DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Model for tracking jobs
class JobRecord(Base):
    __tablename__ = "extraction_jobs"
    job_id = Column(String, primary_key=True, index=True)
    filename = Column(String)
    status = Column(String, default="pending") # pending, processing, completed, failed
    result = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

# Create tables if they don't exist
Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ==========================================
# 2. APP CONFIGURATION
# ==========================================
app = FastAPI(title="Enterprise PDF Extractor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = "jkPWmWFqdTeMWn58ESzvh0ANq9YCPf7l"  # NOTE: Move this to a .env file for production!

class SchemaExtractor(BaseModel):
    header_fields: List[str]
    line_item_fields: List[str]

class RPMLimiter:
    def __init__(self, max_rpm: int = 60):
        self.max_rpm = max_rpm
        self.timestamps = []

    def check_and_wait(self):
        now = time.time()
        self.timestamps = [t for t in self.timestamps if now - t < 60]
        if len(self.timestamps) >= self.max_rpm:
            oldest = self.timestamps[0]
            wait_time = 60 - (now - oldest)
            print(f"⚠️ RPM limit reached. Waiting {wait_time:.1f}s...")
            time.sleep(wait_time)
            self.timestamps = self.timestamps[1:]
        self.timestamps.append(time.time())

# ==========================================
# 3. BACKGROUND WORKER LOGIC
# ==========================================
def process_pdf_background(job_id: str, file_path: str, filename: str, prompt: str):
    """
    This function runs entirely in the background. It updates the PostgreSQL 
    database as it progresses. The browser is not waiting for this to finish!
    """
    # Create a fresh database session for the background thread
    db = SessionLocal()
    job = db.query(JobRecord).filter(JobRecord.job_id == job_id).first()
    
    if not job:
        db.close()
        return

    # Mark as processing
    job.status = "processing"
    db.commit()

    client = Mistral(api_key=API_KEY)
    limiter = RPMLimiter(max_rpm=60)
    
    try:
        print(f"🚀 STARTING BACKGROUND JOB | ID: {job_id} | File: {filename}")
        
        # --- Step 0: Schema Extraction ---
        limiter.check_and_wait()
        schema_res = client.chat.parse(
            model="mistral-large-latest",
            messages=[
                {"role": "system", "content": "You are a schema builder. Identify header and line item fields."},
                {"role": "user", "content": prompt}
            ],
            response_format=SchemaExtractor
        )
        h_keys = schema_res.choices[0].message.parsed.header_fields or ["general_info"]
        l_keys = schema_res.choices[0].message.parsed.line_item_fields or ["item_details"]

        # --- Step 1: File Upload & OCR ---
        with open(file_path, "rb") as f:
            uploaded_file = client.files.upload(file={"file_name": filename, "content": f.read()}, purpose="ocr")

        signed_url = client.files.get_signed_url(file_id=uploaded_file.id)
        time.sleep(1)

        ocr_res = None
        for attempt in range(3):
            try:
                limiter.check_and_wait()
                ocr_res = client.ocr.process(model="mistral-ocr-latest", document={"type": "document_url", "document_url": signed_url.url})
                break
            except Exception as e:
                if attempt == 2: raise Exception(f"OCR failed: {str(e)}")
                time.sleep(3)

        if not ocr_res or not ocr_res.pages:
            raise Exception("OCR returned no pages.")

        # --- Step 2: Header Extraction ---
        limiter.check_and_wait()
        header_res = client.chat.parse(
            model="mistral-large-latest",
            messages=[
                {"role": "system", "content": f"Extract header fields: {h_keys}\n\nDocument:\n{ocr_res.pages[0].markdown}"},
                {"role": "user", "content": prompt}
            ],
            response_format=create_model("HeaderModel", **{k: (str, ...) for k in h_keys})
        )
        header_data = header_res.choices[0].message.parsed.model_dump()

        # --- Step 3: Line Item Extraction ---
        all_transactions = []
        RowModel = create_model("RowModel", **{k: (str, ...) for k in l_keys})
        LineItemSchema = create_model("LineItemSchema", transactions=(List[RowModel], ...))

        for i, page in enumerate(ocr_res.pages):
            print(f"📦 Job {job_id}: Processing Page {i+1}/{len(ocr_res.pages)}...")
            limiter.check_and_wait()
            
            # Handle rate limits gracefully inside the loop
            success = False
            retries = 3
            wait = 5
            while not success and retries > 0:
                try:
                    chat_res = client.chat.parse(
                        model="mistral-large-latest",
                        messages=[
                            {"role": "system", "content": f"Extract line items: {l_keys}\n\nDocument:\n{page.markdown}"},
                            {"role": "user", "content": prompt}
                        ],
                        response_format=LineItemSchema
                    )
                    all_transactions.extend(chat_res.choices[0].message.parsed.transactions)
                    success = True
                except Exception as e:
                    retries -= 1
                    if "429" in str(e):
                        print(f"⚠️ Rate limit hit. Background worker pausing for {wait}s...")
                        time.sleep(wait)
                        wait *= 2
                    elif retries == 0:
                        raise Exception(f"Failed on page {i+1}: {str(e)}")

        # --- Final Compilation ---
        final_result = {
            "header": header_data,
            "line_items": [t.model_dump() for t in all_transactions],
            "meta": {
                "total_pages_processed": len(ocr_res.pages),
                "status": "success"
            }
        }

        # Update DB with success
        job.status = "completed"
        job.result = final_result
        db.commit()
        print(f"✅ BACKGROUND JOB {job_id} COMPLETED SUCCESSFULLY.")

    except Exception as e:
        # Catch ANY failure and report it to the database so the frontend knows!
        print(f"❌ BACKGROUND JOB {job_id} FAILED: {str(e)}")
        job.status = "failed"
        job.error_message = str(e)
        db.commit()
        
    finally:
        # Always clean up the temporary file from the hard drive
        db.close()
        if os.path.exists(file_path):
            os.remove(file_path)

# ==========================================
# 4. API ENDPOINTS
# ==========================================
@app.post("/upload-pdf")
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    prompt: str = Form(...),
    db: Session = Depends(get_db)
):
    """Endpoint 1: Accepts the file, queues the job, returns immediately."""
    job_id = uuid.uuid4().hex[:8]
    
    # Save file to a secure temp location
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, f"job_{job_id}_{file.filename}")
    
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Create Database Record
    new_job = JobRecord(job_id=job_id, filename=file.filename, status="pending")
    db.add(new_job)
    db.commit()

    # Hand off to the background worker
    background_tasks.add_task(process_pdf_background, job_id, temp_path, file.filename, prompt)

    return {"status": "queued", "job_id": job_id, "message": "Document is processing in the background."}


@app.get("/status/{job_id}")
def get_job_status(job_id: str, db: Session = Depends(get_db)):
    """Endpoint 2: The frontend polls this endpoint to check progress."""
    job = db.query(JobRecord).filter(JobRecord.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    response = {
        "job_id": job.job_id,
        "status": job.status,
    }

    if job.status == "completed":
        response["result"] = job.result
    elif job.status == "failed":
        response["error"] = job.error_message

    return response