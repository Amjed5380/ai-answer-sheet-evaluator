from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.database import init_db, engine
from app.api.auth_routes import router as auth_router
from app.api.basket_routes import router as basket_router
from app.api.extraction_routes import router as extraction_router
from app.api.sheet_routes import router as sheet_router
from app.api.similarity_routes import router as similarity_router
from app.api.student_routes import router as student_router
from app.utils.logging_config import logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    settings.ensure_dirs()
    logger.info("=" * 60)
    logger.info("AI Answer Sheet Evaluator Backend Starting")
    logger.info(f"Database URL Dialect: {engine.dialect.name}")
    logger.info(f"Configured Gemini Model: {settings.GEMINI_MODEL}")
    logger.info(f"Configured Embedding Model: {settings.EMBEDDING_MODEL}")
    logger.info(f"Max PDF Size: {settings.MAX_PDF_SIZE_MB} MB")
    logger.info(f"Supabase PDF Bucket: {settings.SUPABASE_PDF_BUCKET}")
    logger.info(f"Cache Directory: {settings.STORAGE_DIR}")
    has_gemini = bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY != "your_api_key_here")
    has_openrouter = bool(settings.OPENROUTER_API_KEY and settings.OPENROUTER_API_KEY != "your_openrouter_api_key_here")
    logger.info(f"Gemini API Key Configured: {has_gemini}")
    logger.info(f"OpenRouter API Key Configured: {has_openrouter}")
    
    # Initialize DB tables automatically on startup
    init_db()
    
    logger.info("=" * 60)
    yield
    # Shutdown logic (if any)
    logger.info("AI Answer Sheet Evaluator Backend Shutdown.")

app = FastAPI(
    title="AI Answer Sheet Evaluator",
    description="Automated Handwritten Answer Sheet Digitization, Evaluation, and Grounded Feedback API",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS for local development with Vite
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(basket_router)
app.include_router(sheet_router)
app.include_router(similarity_router)
app.include_router(student_router)
app.include_router(extraction_router)

@app.get("/")
def root():
    return {
        "message": "AI Answer Sheet Evaluator API is running.",
        "docs": "/docs",
        "health": "/api/health",
        "database": engine.dialect.name,
    }
