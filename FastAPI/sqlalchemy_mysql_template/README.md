# FastAPI + SQLAlchemy 2.x + MySQL 模板

这是一套偏标准、适合学习和中小项目起步的目录结构：

- `FastAPI`
- `SQLAlchemy 2.x`
- `MySQL`
- `Alembic`
- `Pydantic Settings`

当前模板默认使用同步 SQLAlchemy，会更稳定、也更容易理解。

另外模板里已经接好了：

- 全局异常处理
- 统一返回体 `{"code": ..., "message": ..., "data": ...}`
- API 版本前缀 `/api/v1`

## 目录结构

```text
sqlalchemy_mysql_template/
├─ app/
│  ├─ api/
│  │  └─ v1/
│  │     ├─ endpoints/
│  │     │  └─ users.py
│  │     └─ router.py
│  ├─ core/
│  │  └─ config.py
│  ├─ db/
│  │  ├─ base.py
│  │  └─ session.py
│  ├─ models/
│  │  └─ user.py
│  ├─ schemas/
│  │  └─ user.py
│  ├─ services/
│  │  └─ user_service.py
│  └─ main.py
├─ .env.example
├─ alembic.ini
├─ requirements.txt
└─ start.py
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 配置环境变量

复制 `.env.example` 为 `.env`，然后修改 MySQL 连接信息。

示例：

```env
APP_NAME=FastAPI SQLAlchemy MySQL Template
APP_HOST=127.0.0.1
APP_PORT=8000

MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=123456
MYSQL_DATABASE=demo_db
MYSQL_ECHO=false
```

## 运行项目

```bash
python start.py
```

或者：

```bash
uvicorn app.main:app --reload
```

## 初始化表

这个模板为了方便学习，在应用启动时会自动执行 `Base.metadata.create_all(...)`。

正式项目建议只使用 Alembic 管理表结构：

```bash
alembic revision --autogenerate -m "init"
alembic upgrade head
```

## 接口示例

- `GET /health`
- `POST /api/v1/users`
- `GET /api/v1/users`
- `GET /api/v1/users/{user_id}`

成功响应示例：

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "status": "ok"
  }
}
```

异常响应示例：

```json
{
  "code": 40401,
  "message": "User not found",
  "data": null
}
```

## 为什么这里先用同步 SQLAlchemy

对于 MySQL 项目，FastAPI 搭配同步 SQLAlchemy 依然非常常见，原因是：

- 配置简单
- 资料多
- 调试方便
- MySQL 的异步驱动链路通常比 PostgreSQL 更绕一些

如果你后面想升级成异步版，一般会改成：

- `create_async_engine`
- `async_sessionmaker`
- MySQL URL 改为 `mysql+asyncmy://...`
- 路由和 service 中数据库操作改成 `await session.execute(...)`

## `api/v1` 是什么意思

这里的 `v1` 表示 API Version 1，也就是“接口第 1 个版本”。

这样设计的好处是：

- 后面接口升级时不容易把老前端直接改崩
- 你可以同时保留 `/api/v1/users` 和 `/api/v2/users`
- 团队协作时更适合长期维护

如果你现在只是本地学习，小项目也可以先不分版本，直接写成：

- `/users`
- `/orders`

但只要项目准备长期维护，我还是建议保留 `v1` 目录。
