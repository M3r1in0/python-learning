from multiprocessing import Pool
import time


def cpu_intensive(n):
    """CPU密集型任务"""
    count = 0
    for i in range(n):
        count += i ** 2
    return count


if __name__ == "__main__":
    numbers = [10 ** 7, 10 ** 7, 10 ** 7, 10 ** 7]

    # 使用进程池
    with Pool(processes=4) as pool:
        start = time.time()
        results = pool.map(cpu_intensive, numbers)
        end = time.time()

    print(f"结果: {results}")
    print(f"耗时: {end - start:.2f}秒")