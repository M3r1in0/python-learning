# 模板1：无参数
def decorator(func):          # ← 这一层固定接收函数
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

# 模板2：带参数
def decorator(param):         # ← 这一层接收参数（数量任意）
    def outer(func):          # ← 这一层固定接收函数
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return outer


"""
无参数装饰器：
@decorator
    ↓
decorator(func) → wrapper
    ↑
  必须接收函数

带参数装饰器：
@decorator(x)
    ↓
decorator(x) → outer(func) → wrapper
    ↑            ↑
  接收参数    必须接收函数

"""