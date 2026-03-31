import asyncio
import time


"""
asyncio 常用方法总结

一、程序入口
1. asyncio.run(coro)
   运行一个协程，最常见的入口方法。

2. async def 函数名():
   定义协程函数，调用后不会立刻执行，而是返回协程对象。

3. await xxx
   等待一个可等待对象执行完成，比如协程、Task、Future。


二、最常用的等待与并发
1. asyncio.sleep(seconds)
   异步休眠，不会阻塞整个事件循环。

2. asyncio.create_task(coro)
   把协程包装成任务，交给事件循环并发执行。

3. asyncio.gather(*tasks)
   并发执行多个任务，并按顺序收集结果。

4. asyncio.wait(tasks)
   等待一组任务完成，可拿到 done / pending，更灵活。

5. asyncio.as_completed(tasks)
   谁先完成就先处理谁，适合“先返回先消费”的场景。


三、超时与取消
1. asyncio.wait_for(coro, timeout=秒数)
   给协程增加超时限制。

2. task.cancel()
   取消任务。

3. asyncio.CancelledError
   任务被取消时常见的异常。


四、同步代码和 asyncio 混用
1. asyncio.to_thread(func, *args)
   把阻塞的同步函数放到线程里执行，避免卡住事件循环。

2. loop.run_in_executor(...)
   更底层的线程池/进程池方案，现在一般优先用 to_thread。


五、任务同步工具
1. asyncio.Queue
   异步队列，生产者消费者模型常用。

2. asyncio.Lock
   异步锁，避免多个协程同时修改共享资源。

3. asyncio.Event
   事件通知，一个协程 set，另一个协程 wait。

4. asyncio.Semaphore
   控制并发数量，比如限制同时最多 3 个请求。
"""


async def demo_sleep():
    print("demo_sleep: 开始")
    await asyncio.sleep(1)
    print("demo_sleep: 结束")


async def fetch_data(name, delay):
    print(f"{name} 开始")
    await asyncio.sleep(delay)
    print(f"{name} 结束")
    return f"{name} 的结果"


async def demo_gather():
    results = await asyncio.gather(
        fetch_data("任务A", 1),
        fetch_data("任务B", 2),
        fetch_data("任务C", 1.5),
    )
    print("demo_gather:", results)


async def demo_create_task():
    task1 = asyncio.create_task(fetch_data("task1", 1))
    task2 = asyncio.create_task(fetch_data("task2", 1.2))
    result1 = await task1
    result2 = await task2
    print("demo_create_task:", result1, result2)


async def demo_wait():
    tasks = [
        asyncio.create_task(fetch_data("wait1", 1)),
        asyncio.create_task(fetch_data("wait2", 2)),
    ]
    done, pending = await asyncio.wait(tasks)
    print("demo_wait done:", len(done))
    print("demo_wait pending:", len(pending))


async def demo_as_completed():
    tasks = [
        asyncio.create_task(fetch_data("fast", 1)),
        asyncio.create_task(fetch_data("slow", 2)),
        asyncio.create_task(fetch_data("mid", 1.5)),
    ]
    for finished_task in asyncio.as_completed(tasks):
        result = await finished_task
        print("demo_as_completed:", result)


async def demo_wait_for():
    try:
        result = await asyncio.wait_for(fetch_data("超时任务", 3), timeout=1)
        print(result)
    except asyncio.TimeoutError:
        print("demo_wait_for: 任务超时")


async def demo_cancel():
    task = asyncio.create_task(fetch_data("可取消任务", 3))
    await asyncio.sleep(1)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        print("demo_cancel: 任务已取消")


def blocking_io(seconds):
    time.sleep(seconds)
    return f"同步阻塞 {seconds} 秒后返回"


async def demo_to_thread():
    result = await asyncio.to_thread(blocking_io, 2)
    print("demo_to_thread:", result)


async def producer(queue):
    for i in range(3):
        await asyncio.sleep(0.5)
        await queue.put(i)
        print(f"producer 放入: {i}")


async def consumer(queue):
    for _ in range(3):
        item = await queue.get()
        print(f"consumer 取出: {item}")
        queue.task_done()


async def demo_queue():
    queue = asyncio.Queue()
    await asyncio.gather(producer(queue), consumer(queue))


counter = 0
lock = asyncio.Lock()


async def safe_add():
    global counter
    async with lock:
        temp = counter
        await asyncio.sleep(0.1)
        counter = temp + 1


async def demo_lock():
    global counter
    counter = 0
    await asyncio.gather(*(safe_add() for _ in range(5)))
    print("demo_lock counter:", counter)


async def worker(name, semaphore):
    async with semaphore:
        print(f"{name} 开始执行")
        await asyncio.sleep(1)
        print(f"{name} 执行完成")


async def demo_semaphore():
    semaphore = asyncio.Semaphore(2)
    await asyncio.gather(*(worker(f"worker{i}", semaphore) for i in range(5)))


async def main():
    print("\n1. sleep")
    await demo_sleep()

    print("\n2. gather")
    await demo_gather()

    print("\n3. create_task")
    await demo_create_task()

    print("\n4. wait")
    await demo_wait()

    print("\n5. as_completed")
    await demo_as_completed()

    print("\n6. wait_for")
    await demo_wait_for()

    print("\n7. cancel")
    await demo_cancel()

    print("\n8. to_thread")
    await demo_to_thread()

    print("\n9. queue")
    await demo_queue()

    print("\n10. lock")
    await demo_lock()

    print("\n11. semaphore")
    await demo_semaphore()


if __name__ == "__main__":
    asyncio.run(main())
