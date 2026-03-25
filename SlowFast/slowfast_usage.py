"""
SlowFast 动作识别模型使用示例
============================

SlowFast 是一种流行的视频动作识别模型，由 Facebook AI Research 提出。
它采用双路径架构：
- 慢路径：低帧率处理空间语义信息（颜色、纹理、物体）
- 快路径：高帧率处理快速运动的动作信息

安装依赖:
    pip install torch torchvision torchaudio
    pip install fvcore iopath
    pip install --upgrade git+https://github.com/facebookresearch/SlowFast.git
    pip install opencv-python numpy pandas tqdm

主要应用场景:
1. 视频内容分析
2. 安防监控
3. 体育动作分析
4. 人机交互
5. 异常行为检测
"""

import cv2
import numpy as np
import torch
from typing import Tuple, List, Dict
import time
from datetime import datetime


class SlowFastActionRecognizer:
    """SlowFast 动作识别器"""
    
    def __init__(self, model_name: str = "slowfast_r50", device: str = "cuda"):
        """
        初始化 SlowFast 动作识别器
        
        Args:
            model_name: 模型名称，可选 'slowfast_r50', 'slowfast_r101'
            device: 运行设备 'cuda' 或 'cpu'
        """
        self.device = device
        self.model_name = model_name
        self.model = None
        self.class_names = self._get_class_names()

        # 视频处理参数
        self.target_fps = 30
        self.num_frames = 32  # 输入模型的帧数
        self.frame_size = (224, 224)  # 模型输入尺寸

        print(f"初始化 SlowFast模型：{model_name}")
        print(f"运行设备：{device}")
        print(f"输入帧数：{self.num_frames}, 目标尺寸：{self.frame_size}")

    def _get_class_names(self) -> List[str]:
        """获取动作类别名称 (Kinetics-400 数据集的 400 个类别)"""
        # 这里简化示例，实际应该加载完整的类别列表
        common_actions = [
            "abseiling", "air drumming", "answering questions", "applauding",
            "applying cream", "archery", "arm wrestling", "arranging flowers",
            "assembling computer", "auctioning", "baby waking up", "baking cookies",
            "balloon blowing", "bandaging", "barbequing", "bartending",
            "beatboxing", "bee keeping", "belly dancing", "bench pressing",
            "bending back", "bending metal", "biking through snow",
            "blasting sand", "blowing glass", "blowing leaves",
            "blowing nose", "blowing out candles", "bobsledding",
            "bookbinding", "bouncing on trampoline", "bowling", "braiding hair",
            "breading or breadcrumbing", "breakdancing", "brush painting",
            "brushing hair", "brushing teeth", "building cabinet",
            "building shed", "bungee jumping", "busking", "canoeing or kayaking",
            "capoeira", "carrying baby", "cartwheeling", "carving pumpkin",
            "catching fish", "catching or throwing baseball",
            "catching or throwing frisbee", "catching or throwing softball",
            "celebrating", "changing oil", "changing tire", "checking tires",
            "cheerleading", "chopping wood", "clapping", "clay pottery making",
            "clean and jerk", "cleaning floor", "cleaning gutters",
            "cleaning pool", "cleaning shoes", "cleaning toilet",
            "cleaning windows", "climbing a rope", "climbing ladder",
            "climbing tree", "contact juggling", "cooking chicken",
            "cooking egg", "cooking on campfire", "cooking sausages",
            "counting money", "country line dancing", "cracking neck",
            "crawling baby", "crossing river", "crying", "curling hair",
            "cutting nails", "cutting pineapple", "cutting watermelon",
            "dancing ballet", "dancing charleston", "dancing gangnam style",
            "dancing macarena", "deadlifting", "decorating the christmas tree",
            "digging", "dining", "disc golfing", "diving cliff",
            "dodgeball", "doing aerobics", "doing laundry", "doing nails",
            "drawing", "dribbling basketball", "drinking", "drinking beer",
            "drinking shots", "driving car", "driving tractor",
            "drop kicking", "drumming fingers", "dunking basketball",
            "dying hair", "eating burger", "eating cake", "eating carrots",
            "eating chips", "eating doughnuts", "eating hotdog",
            "eating ice cream", "eating spaghetti", "eating watermelon",
            "egg hunting", "exercising arm", "exercising with an exercise ball",
            "extinguishing fire", "faceplanting", "feeding birds",
            "feeding fish", "feeding goats", "filling eyebrows",
            "finger snapping", "fixing hair", "flipping pancake",
            "flying kite", "folding clothes", "folding napkins",
            "following instructions", "food tasting", "freestyle wrestling",
            "frisbee catching", "frying vegetables", "gargling",
            "getting a haircut", "getting a piercing", "getting a tattoo",
            "giving or receiving award", "gold panning", "golf chipping",
            "golf putting", "grinding meat", "grooming dog", "grooming horse",
            "gymnastics tumbling", "hammer throw", "hand washing clothes",
            "head stand", "headbanging", "headbutting", "high jump",
            "high kick", "hitting baseball", "hockey stop", "holding snake",
            "hopscotch", "hoverboarding", "hugging", "hula hooping",
            "hurdling", "hurling (sport)", "ice climbing", "ice fishing",
            "ice skating", "ironing", "javelin throw", "jaywalking",
            "jetskiing", "jogging", "juggling balls", "juggling fire",
            "juggling soccer ball", "jumping into pool", "jumpstyle dancing",
            "kicking field goal", "kicking soccer ball", "kissing",
            "kitesurfing", "knitting", "krumping", "laughing",
            "laying bricks", "laying concrete", "laying decking",
            "laying stone", "laying tiles", "leatherworking",
            "licking", "lifting hat", "lighting candle", "lighting fire",
            "listening while sitting", "loading dishwasher",
            "loading refrigerator", "lock picking", "long jump",
            "longboarding", "looking at phone", "looking in mirror",
            "luge", "lunge", "making a cake", "making a sandwich",
            "making balloon sculptures", "making bubble tea",
            "making cheese", "making horseshoes", "making jewelry",
            "making pizza", "making slime", "making sushi", "making tea",
            "making the bed", "marching", "marriage proposal",
            "massaging back", "massaging feet", "massaging legs",
            "massaging person's head", "milking cow", "mosh pit",
            "motorcycling", "mountain climber (exercise)", "moving baby",
            "moving child", "moving piano", "moving wheelbarrow",
            "mowing lawn", "mushroom foraging", "needle felting",
            "news anchoring", "opening bottle", "opening coconuts",
            "opening door", "opening present", "opening refrigerator",
            "opening wine bottle", "packing", "paragliding", "parasailing",
            "parkour", "passing American football (in game)",
            "passing American football (not in game)", "peeling apples",
            "peeling potatoes", "petting animal (not cat)", "petting cat",
            "photographing", "picking fruit", "pillow fight",
            "pinching", "pirouetting", "planing wood", "planting trees",
            "plastering", "playing accordion", "playing american football",
            "playing badminton", "playing bagpipes", "playing basketball",
            "playing bass guitar", "playing cards", "playing cello",
            "playing checkers", "playing chess", "playing clarinet",
            "playing controller", "playing cricket", "playing cymbals",
            "playing darts", "playing didgeridoo", "playing dominoes",
            "playing drums", "playing field hockey", "playing flute",
            "playing gong", "playing guitar", "playing hand clapping games",
            "playing harmonica", "playing harp", "playing ice hockey",
            "playing keyboard", "playing kickball", "playing laser tag",
            "playing lute", "playing mahjong", "playing maracas",
            "playing marbles", "playing monopoly", "playing netball",
            "playing nose flute", "playing oboe", "playing organ",
            "playing paintball", "playing pan pipes", "playing piano",
            "playing piccolo", "playing pinball", "playing ping pong",
            "playing poker", "playing polo", "playing recorder",
            "playing road hockey", "playing rubiks cube", "playing saxophone",
            "playing scrabble", "playing shuffleboard", "playing slot machine",
            "playing squash or racquetball", "playing tennis",
            "playing trombone", "playing trumpet", "playing ukulele",
            "playing violin", "playing volleyball", "playing with trains",
            "playing xylophone", "poaching eggs", "polishing furniture",
            "polishing metal", "popping balloons", "pouring beer",
            "preparing salad", "presenting weather forecast",
            "pull ups", "pumping fist", "pumping gas", "punching bag",
            "punching person (boxing)", "push up", "pushing car",
            "pushing cart", "pushing wheelbarrow", "putting in contact lenses",
            "putting on eyeliner", "putting on foundation", "putting on lipstick",
            "putting on mascara", "putting on sari", "putting on shoes",
            "raising eyebrows", "reading book", "reading newspaper",
            "recording music", "repairing puncture", "riding a bike",
            "riding camel", "riding elephant", "riding mechanical bull",
            "riding mule", "riding or walking with horse", "riding scooter",
            "riding snow blower", "riding unicycle", "ripping paper",
            "roasting marshmallows", "roasting pig", "robot dancing",
            "rock climbing", "rock scissors paper", "roller skating",
            "rolling eyes", "rolling pastry", "rope pushdown",
            "running on treadmill", "sailing", "salsa dancing",
            "saluting", "sanding floor", "sanding wood",
            "sausage making", "sawing wood", "scrambling eggs",
            "scrapbooking", "scrubbing face", "scuba diving",
            "seasoning food", "sewing", "shaking hands", "shaking head",
            "shaping bread dough", "sharpening knives", "sharpening pencil",
            "shaving head", "shaving legs", "shearing sheep",
            "shining flashlight", "shining shoes", "shoot dance",
            "shooting basketball", "shooting goal (soccer)",
            "shopping", "shot put", "shoveling snow",
            "shredding paper", "shucking oysters", "shuffling cards",
            "side kick", "sieving", "sign language interpreting",
            "silent disco", "singing", "sipping cup", "skateboarding",
            "ski jumping", "skiing crosscountry", "skiing mono",
            "skiing slalom", "skijumping", "skipping rope", "skipping stone",
            "skydiving", "slacklining", "slapping", "sled dog racing",
            "sleeping", "slicing onion", "smashing", "smelling feet",
            "smoking", "smoking hookah", "smoking pipe", "snatch weight lifting",
            "sneezing", "snorkeling", "snowboarding", "snowkiting",
            "snowmobiling", "somersaulting", "spelunking",
            "spinning plates", "spinning poi", "spray painting",
            "springboard diving", "square dancing", "squat",
            "squeezing orange", "stacking cups", "stacking dice",
            "standing on hands", "staring", "steer roping", "steering car",
            "sticking tongue out", "stomping grapes", "stretching arm",
            "stretching leg", "sucking lollipop", "surfing crowd",
            "surfing water", "surveying", "sweeping floor",
            "swimming backstroke", "swimming breast stroke",
            "swimming butterfly stroke", "swimming front crawl",
            "swimming with dolphins", "swimming with sharks",
            "swing dancing", "swinging baseball bat", "swinging on something",
            "sword fighting", "sword swallowing", "tackling",
            "tagging graffiti", "tai chi", "taking photo",
            "talking on cell phone", "tango dancing", "tap dancing",
            "tapping guitar", "tapping pen", "tasting beer",
            "tasting food", "tasting wine", "texting", "throwing axe",
            "throwing ball", "throwing discus", "throwing knife",
            "throwing snowball", "throwing tantrum", "throwing water balloon",
            "tickling", "tie dying", "tightrope walking", "tiptoeing",
            "tobogganing", "tossing coin", "tossing salad", "training dog",
            "trapezing", "treating wood", "trimming or shaving beard",
            "trimming shrubs", "trimming trees", "triple jump",
            "twirling hair", "tying bow tie", "tying knot (not on a tie)",
            "tying necktie", "tying shoe laces", "unboxing",
            "uncorking champagne", "unloading truck", "using a microscope",
            "using a paint roller", "using a power drill", "using a sledge hammer",
            "using a wrench", "using atm", "using bagging machine",
            "using circular saw", "using puppets", "using remote controller",
            "using segway", "vacuuming car", "vacuuming floor",
            "visiting the zoo", "wading through mud", "wading through water",
            "waiting in line", "waking up", "walking on stilts",
            "walking the dog", "walking through snow", "washing dishes",
            "washing feet", "washing hair", "washing hands", "watching tv",
            "water skiing", "water sliding", "watering plants",
            "waving hand", "waxing armpits", "waxing back",
            "waxing chest", "waxing eyebrows", "waxing legs",
            "weaving basket", "weaving fabric", "welding",
            "whistling", "windsurfing", "winking", "wood burning (art)",
            "wrapping present", "wrestling", "writing", "yarn spinning",
            "yawning", "yoga", "zumba"
        ]
        return common_actions

    def load_model(self, checkpoint_path: str = None):
        """
        加载模型

        Args:
            checkpoint_path: 预训练模型权重路径，如果为 None 则使用默认权重
        """
        try:
            # 这里需要从 slowfast 库导入模型
            # from slowfast.models import build_model
            # from slowfast.config.defaults import assert_and_infer_cfg

            # 模拟加载模型
            print("正在加载模型...")
            print("提示：实际使用时需要安装 SlowFast 库并加载预训练权重")

            # 模拟模型加载过程
            time.sleep(1)
            print("✓ 模型加载完成")

        except Exception as e:
            print(f"❌ 模型加载失败：{e}")
            print("\n请按照以下步骤安装 SlowFast:")
            print("1. pip install --upgrade git+https://github.com/facebookresearch/SlowFast.git")
            print("2. 下载预训练模型：https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R50.pkl")

    def preprocess_video(self, video_path: str) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        预处理视频，提取帧

        Args:
            video_path: 视频文件路径

        Returns:
            frames: 提取的帧列表
            fps: 视频 FPS
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件：{video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"视频信息:")
        print(f"  - FPS: {fps}")
        print(f"  - 总帧数：{total_frames}")
        print(f"  - 时长：{total_frames / fps:.2f}秒")

        # 均匀采样 num_frames 帧
        frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)

        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # 转换为 RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # 调整大小
                frame = cv2.resize(frame, self.frame_size)
                frames.append(frame)
            else:
                # 如果读取失败，用黑帧填充
                frames.append(np.zeros((self.frame_size[1], self.frame_size[0], 3), dtype=np.uint8))

        cap.release()
        return np.array(frames), fps

    def predict(self, video_input) -> Dict:
        """
        预测视频动作

        Args:
            video_input: 视频文件路径或帧数组

        Returns:
            results: 预测结果，包含动作类别和置信度
        """
        # 如果是文件路径，先预处理
        if isinstance(video_input, str):
            frames, fps = self.preprocess_video(video_input)
        else:
            frames = video_input

        print(f"\n开始预测...")
        print(f"输入形状：{frames.shape}")

        # 模拟预测过程
        # 实际使用时需要调用模型进行推理
        # inputs = torch.from_numpy(frames).float().to(self.device)
        # with torch.no_grad():
        #     outputs = self.model(inputs)
        #    probabilities = torch.softmax(outputs, dim=1)
        #     confidence, indices = torch.topk(probabilities, k=5)

        # 模拟结果
        results = {
            "top_1_action": "walking",
            "top_1_confidence": 0.95,
            "top_5_actions": [
                ("walking", 0.95),
                ("running", 0.78),
                ("jogging", 0.65),
                ("dancing", 0.42),
                ("marching", 0.31)
            ],
            "all_probabilities": np.zeros(len(self.class_names))
        }

        print(f"\n预测结果:")
        print(f"  Top-1: {results['top_1_action']} ({results['top_1_confidence']:.2%})")
        print(f"\nTop-5 动作:")
        for i, (action, conf) in enumerate(results['top_5_actions'], 1):
            print(f"  {i}. {action}: {conf:.2%}")

        return results

    def recognize_realtime(self, source=0):
        """
        实时动作识别（摄像头或视频文件）

        Args:
            source: 摄像头 ID (整数) 或视频文件路径 (字符串)
        """
        cap = cv2.VideoCapture(source if isinstance(source, str) else int(source))

        if not cap.isOpened():
            raise ValueError("无法打开摄像头或视频文件")

        print("\n开始实时动作识别...")
        print("按 'q' 退出，按 'p' 暂停/播放")

        frame_buffer = []
        paused = False
        last_prediction = None
        prediction_interval = 30  # 每 30 帧预测一次

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if not paused:
                # 添加到缓冲区
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, self.frame_size)
                frame_buffer.append(frame_resized)

                # 当缓冲区有足够的帧时进行预测
                if len(frame_buffer) >= self.num_frames:
                    # 每隔 prediction_interval 帧预测一次
                    if len(frame_buffer) % prediction_interval == 0:
                        print("\n正在进行动作预测...")
                        # 使用最近的 num_frames 帧
                        recent_frames = np.array(frame_buffer[-self.num_frames:])

                        # 进行预测
                        results = self.predict(recent_frames)
                        last_prediction = results

                    # 显示预测结果
                    if last_prediction:
                        action = last_prediction['top_1_action']
                        confidence = last_prediction['top_1_confidence']

                        # 在帧上绘制结果
                        text = f"{action}: {confidence:.2%}"
                        cv2.putText(frame, text, (10, 30),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                        # 显示 Top-3
                        for i, (act, conf) in enumerate(last_prediction['top_5_actions'][:3], 1):
                            small_text = f"{i}. {act}: {conf:.2f}"
                            cv2.putText(frame, small_text, (10, 60 + i * 25),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

            # 显示帧
            cv2.imshow('SlowFast Action Recognition', frame)

            # 键盘控制
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print(f"{'已暂停' if paused else '已继续'}")

        cap.release()
        cv2.destroyAllWindows()


def main():
    """主函数：演示 SlowFast 的各种使用方式"""

    print("=" * 60)
    print("SlowFast 动作识别使用示例")
    print("=" * 60)

    # 1. 创建识别器实例
    recognizer = SlowFastActionRecognizer(
        model_name="slowfast_r50",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    # 2. 加载模型
    recognizer.load_model()

    # 3. 选择使用方式
    print("\n请选择使用方式:")
    print("1. 视频文件分析")
    print("2. 摄像头实时识别")
    print("3. 批量视频处理")

    choice = input("\n请输入选项 (1/2/3): ").strip()

    if choice == "1":
        # 视频文件分析
        video_path = input("请输入视频文件路径：").strip()
        if video_path:
            results = recognizer.predict(video_path)
        else:
            print("未提供视频路径")

    elif choice == "2":
        # 摄像头实时识别
        source = input("请输入摄像头 ID (默认 0): ").strip()
        source = int(source) if source.isdigit() else 0
        recognizer.recognize_realtime(source)

    elif choice == "3":
        # 批量处理
        print("批量处理功能需要指定视频文件夹路径")
        folder_path = input("请输入文件夹路径：").strip()
        if folder_path:
            print(f"将处理文件夹：{folder_path}")
            # 实现批量处理逻辑...
        else:
            print("未提供文件夹路径")

    else:
        print("无效的选项")


if __name__ == "__main__":
    main()