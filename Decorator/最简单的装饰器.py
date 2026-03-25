def my_decorator(func):
    """装饰器：在函数执行前后打印信息"""
    def wrapper():
        print("执行前")
        func()
        print("执行后")
    return wrapper

@my_decorator
def say_hello():
    print("Hello!")

say_hello()

# 输出：
# 执行前
# Hello!
# 执行后