
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from dotenv import load_dotenv
from contextlib import asynccontextmanager
from groq import Groq
import os
import json
import logging
from pathlib import Path
import tempfile
import traceback
import httpx
from datetime import datetime
from utils.form_deconstructor  import process_doc_with_llm
from utils.feedback import process_page_feedback, summarize_feedback
from utils.form_reader import process_any_file
from prompts.prompts import FEEDBACK_SUMMARIZATION_PROMPT
from utils.verify_jwt import verify_jwt_token


BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

log_file = LOG_DIR / "formZtract.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class InMemoryStore:
    """Holds the most recently processed form data for the lifetime of the process."""

    def __init__(self):
        self.pdf_path: str | None = None
        self.pdf_name: str | None = None
        self.json_data: list | None = None

    def save(self, pdf_path: str, pdf_name: str, json_data: list) -> None:
        self.pdf_path = pdf_path
        self.pdf_name = pdf_name
        self.json_data = json_data

    def is_empty(self) -> bool:
        return self.pdf_path is None or self.json_data is None

    def clear(self) -> None:
        self.pdf_path = None
        self.pdf_name = None
        self.json_data = None


store = InMemoryStore()
groq_client = None
STORAGE_SERVICE_URL = None


async def initialize_components():
    load_dotenv('.env')
    global groq_client, STORAGE_SERVICE_URL
    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    STORAGE_SERVICE_URL = os.environ.get("STORAGE_SERVICE_URL")
    
    # Load storage base path from StorageService .env
    storage_env_path = Path(__file__).parent.parent / "StorageService" / ".env"
    if storage_env_path.exists():
        from dotenv import dotenv_values
        storage_config = dotenv_values(storage_env_path)
        os.environ["STORAGE_BASE_PATH"] = storage_config.get("STORAGE_BASE_PATH")


@asynccontextmanager
async def startup_event(app: FastAPI):
    await initialize_components()
    yield
    logger.info("Application has ended...")


app = FastAPI(title="FormZtract API", lifespan=startup_event)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger.info("=" * 50)
logger.info("FormZtract Backend Started")
logger.info(f"Log file: {log_file}")
logger.info("=" * 50)


@app.post("/form-deconstructor")
async def form_deconstructor_endpoint(
    file: UploadFile = File(...),
    template_name: str = Form(...)
):
    try:
        suffix = Path(file.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = Path(tmp.name)
            file_bytes = await file.read()
            tmp.write(file_bytes)

        logger.info(f"File uploaded: {file.filename} (size: {len(file_bytes)} bytes)")
        logger.info(f"Template name: {template_name}")

        extracted_fields = await process_doc_with_llm(str(temp_path), groq_client)

        store.save(
            pdf_path=str(temp_path),
            pdf_name=template_name if template_name else file.filename,
            json_data=extracted_fields,
        )

        logger.info(f"Data stored in memory — file: {temp_path}")

      

        return JSONResponse({
            "status": "success",
            "message": "Form uploaded successfully",
            "file_path": str(temp_path),
            "file_name": template_name if template_name else file.filename,
            "fields": extracted_fields
        })

    except Exception as e:
        logger.error(f"Error in form-deconstructor: {str(e)}")
        return JSONResponse({"error": str(e)}, status_code=500)




if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8111, reload=True)