from fight_detection import Fight_utils
from moviepy.editor import *

# 示例：对测试视频进行打斗检测
input_video_path = './videos/1.mp4'
output_video_path = './videos/detected_fights.mp4'
sequence = True  # 是否使用序列处理
skip_frames = 0  # 跳过帧数，根据需求调整
show_info = True  # 是否显示处理信息

# 执行打斗检测
Fight_utils.fightDetection(input_video_path, sequence, skip_frames, output_video_path, showInfo)

# 显示结果视频
output_clip = VideoFileClip(output_video_path, audio=False).resize((300, None))
output_clip.ipython_display()



# 解析实时流
streaming_url = 'http://example.com/stream'  # 替换为实际的流地址
Fight_utils.start_streaming(streaming_url)