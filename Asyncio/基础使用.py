import asyncio


async def fetch_data(url):
    """模拟网络请求"""
    print(f"开始获取 {url}")
    await asyncio.sleep(2)  # 模拟IO操作
    print(f"完成获取 {url}")
    return f"数据来自 {url}"


async def main():
    # 并发执行多个任务
    tasks = [
        fetch_data("https://api1.com"),
        fetch_data("https://api2.com"),
        fetch_data("https://api3.com")
    ]

    results = await asyncio.gather(*tasks)
    print(results)


# 运行
asyncio.run(main())

"""
await 后面的东西有什么用？
await 后面跟的是一个"需要等待的事情"，告诉程序："这里有个耗时操作，你先去忙别的，等它完成了再回来继续执行"。

python
await asyncio.sleep(2)  # "等2秒钟，你先去干别的"
await response.text()   # "等网络数据返回，你先去干别的"
await queue.get()       # "等队列有数据，你先去干别的"
async 标记的函数有什么意义？
async 标记的函数是一个"可以被暂停"的函数，可以在执行到 await 时暂停，让出CPU，等await的事情完成后，再继续执行。

python
async def fetch():  # 这个函数可以被暂停
    print("开始")
    await asyncio.sleep(2)  # 在这里暂停，去干别的
    print("结束")   # 2秒后回来继续执行
"""