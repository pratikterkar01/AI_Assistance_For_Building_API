import uvicorn
from utils.config import get_settings
settings = get_settings()
if __name__ == "__main__":
    uvicorn.run(
        "program:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info",
    )