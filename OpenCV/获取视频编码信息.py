import subprocess
import json


def get_video_codec_info(url):
    """使用 ffprobe 获取视频编码信息"""
    cmd = [
        'ffprobe',
        '-v', 'quiet',
        '-print_format', 'json',
        '-show_streams',
        url
    ]
    try:
        # 使用 stdout 和 stderr 参数，兼容性更好
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8'
        )
        info = json.loads(result.stdout)

        for stream in info.get('streams', []):
            if stream.get('codec_type') == 'video':
                print(f"编码格式：{stream.get('codec_name')}")
                print(f"编码长名：{stream.get('codec_long_name')}")
                return stream.get('codec_name')
    except FileNotFoundError:
        print("错误：未找到 ffprobe 命令")
        print("请安装 FFmpeg：https://ffmpeg.org/download.html")
        print("或者使用 conda 安装：conda install -c conda-forge ffmpeg")
    except json.JSONDecodeError:
        print("错误：无法解析 ffprobe 输出结果")
    except Exception as e:
        print(f"发生错误：{e}")


if __name__ == '__main__':
    url = 'http://121.204.224.138:8081/rtp/20250908102038330000_20250908102038330000.live.flv?originTypeStr=rtp_push'
    get_video_codec_info(url)