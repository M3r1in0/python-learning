from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.db.session import get_db
from app.schemas.response import ApiResponse, success_response
from app.schemas.user import UserCreate, UserRead
from app.services.user_service import create_user, get_user_by_id, get_user_by_username, list_users

router = APIRouter()
# 这是一个“类型别名”：
# - Session：表示这是 SQLAlchemy 的数据库会话对象
# - Depends(get_db)：告诉 FastAPI，这个参数不要手动传，而是调用 get_db() 自动提供
# 以后在接口函数里写 db: DbSession，就等价于：
# db: Session = Depends(get_db)
# 这样写可以少重复，并且类型提示更清楚。
DbSession = Annotated[Session, Depends(get_db)]
"""
DbSession = Annotated[Session, Depends(get_db)]
#                      ^^^^^^^  ^^^^^^^^^^^^^^^
#                         |           |
#                    原始类型    附加的依赖信息
"""


@router.post("", response_model=ApiResponse[UserRead], status_code=status.HTTP_201_CREATED)
def create_user_api(user_in: UserCreate, db: DbSession) -> ApiResponse[UserRead]:
    existing_user = get_user_by_username(db, user_in.username)
    if existing_user:
        raise AppException("Username already exists", code=40001, status_code=status.HTTP_400_BAD_REQUEST)

    user = create_user(db, user_in)
    return success_response(UserRead.model_validate(user), message="User created")


@router.get("", response_model=ApiResponse[list[UserRead]])
def list_users_api(db: DbSession) -> ApiResponse[list[UserRead]]:
    users = list_users(db)
    return success_response([UserRead.model_validate(user) for user in users])


@router.get("/{user_id}", response_model=ApiResponse[UserRead])
def get_user_api(user_id: int, db: DbSession) -> ApiResponse[UserRead]:
    user = get_user_by_id(db, user_id)
    if not user:
        raise AppException("User not found", code=40401, status_code=status.HTTP_404_NOT_FOUND)

    return success_response(UserRead.model_validate(user))
