# 普通装饰器（无参数）
# @my_decorator
# def func():
#     pass
# 等价于
# func = my_decorator(func)

# 带参数的装饰器
# @decorator2("参数")
# def func():
#     pass
# # 等价于
# func = decorator2("参数")(func)
#          ↑          ↑
#       先调用     再调用返回的函数