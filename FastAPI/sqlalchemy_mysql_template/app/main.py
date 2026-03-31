from fastapi import FastAPI

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.db.base import Base
from app.db.session import engine
from app.schemas.response import ApiResponse, success_response

app = FastAPI(title=settings.app_name)
register_exception_handlers(app)


@app.on_event("startup")
def on_startup() -> None:
    Base.metadata.create_all(bind=engine)


@app.get("/health", response_model=ApiResponse[dict[str, str]])
def health_check() -> ApiResponse[dict[str, str]]:
    return success_response({"status": "ok"})


app.include_router(api_router, prefix="/api/v1")
