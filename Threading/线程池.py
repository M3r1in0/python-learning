from concurrent.futures import ThreadPoolExecutor
import time


def task(n):
    time.sleep(n)
    return f"任务 {n} 完成"


with ThreadPoolExecutor(max_workers=3) as executor:
    # 提交多个任务
    futures = [executor.submit(task, i) for i in range(5)]

    # 获取结果
    for future in futures:
        print(future.result())