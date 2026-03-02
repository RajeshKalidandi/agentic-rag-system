"""Main FastAPI application for the Agentic RAG system.

This module contains the main FastAPI application setup with:
- Lifespan context manager for startup/shutdown
- CORS middleware configuration
- Route mounting at /api/v1
- Health check endpoint
- Logging configuration
"""

from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.config import settings
from src.observability.logging_config import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events.

    Handles:
    - Startup: Configure logging and initialize resources
    - Shutdown: Cleanup resources

    Args:
        app: The FastAPI application instance
    """
    # Startup: Configure logging
    configure_logging()

    # Initialize any required resources here
    # e.g., warm up models, check database connections

    yield

    # Shutdown: Cleanup resources
    # e.g., close database connections, flush metrics


# Create FastAPI application
app = FastAPI(
    title="Rajesh - Agentic RAG System",
    description="Production-grade Agentic RAG with observability and reliability",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routes at /api/v1
app.include_router(router)


@app.get("/health")
async def health_check():
    """Health check endpoint.

    Returns the current health status of the service.

    Returns:
        dict: Health status with version and timestamp
    """
    return {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/")
async def root():
    """Root endpoint.

    Returns basic information about the API.

    Returns:
        dict: API information
    """
    return {
        "name": "Rajesh - Agentic RAG System",
        "version": "1.0.0",
        "description": "Production-grade Agentic RAG with observability and reliability",
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
