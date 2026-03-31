from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    code: int
    message: str
    data: T | None = None


def success_response(data: T | None = None, message: str = "success", code: int = 0) -> ApiResponse[T]:
    return ApiResponse(code=code, message=message, data=data)
