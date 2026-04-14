from fastapi import FastAPI
from src.api.routes import router

app = FastAPI(
    title="Agentic AI RAG System",
    description="PDF based semantic search using FAISS + LLM",
    version="1.0"
)

# include routes
app.include_router(router)


@app.get("/")
def home():
    return {
        "message": "RAG API is running 🚀"
    }
    