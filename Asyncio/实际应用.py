import asyncio
import aiohttp  # 异步HTTP客户端


async def download_file(session, url):
    """异步下载文件"""
    async with session.get(url) as response:
        content = await response.read()
        print(f"下载完成: {url}")
        return content


async def main():
    urls = [
        "https://example.com/file1.jpg",
        "https://example.com/file2.jpg",
        "https://example.com/file3.jpg"
    ]

    async with aiohttp.ClientSession() as session:
        tasks = [download_file(session, url) for url in urls]
        results = await asyncio.gather(*tasks)

    return results


asyncio.run(main())