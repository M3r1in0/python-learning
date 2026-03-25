# 形式1：无参数，处理任意函数
def decorator1(func):
    def wrapper(*args, **kwargs):
        # 添加功能
        return func(*args, **kwargs)
    return wrapper

# 形式2：带参数，处理任意函数
def decorator2(param):
    def outer(func):
        def wrapper(*args, **kwargs):
            # 可以使用 param
            return func(*args, **kwargs)
        return wrapper
    return outer

# 形式3：通用形式（同时支持两种）
def decorator3(arg=None):
    if callable(arg):  # 直接装饰函数
        func = arg
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    else:  # 带参数调用
        def outer(func):
            def wrapper(*args, **kwargs):
                # 可以使用 arg
                return func(*args, **kwargs)
            return wrapper
        return outer