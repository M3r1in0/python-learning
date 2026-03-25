"""
SlowFast 配置文件示例
====================

包含常用的配置参数和模型设置
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import yaml


@dataclass
class ModelConfig:
    """模型配置"""
    # 模型名称
    name: str = "slowfast_r50"
    
    # Backbone 类型
    backbone: str = "resnet50"
    
    # 输入帧数
    num_frames: int = 32
    
    # 输入尺寸
    input_size: Tuple[int, int] = (224, 224)
    
    # 类别数
    num_classes: int = 400  # Kinetics-400
    
    # Slow 路径参数
    slow_config: dict = field(default_factory=lambda: {
        'fps': 8,           # 帧率
        'channels': 64,     # 通道数
        'block': 'bottleneck'
    })
    
    # Fast 路径参数
    fast_config: dict = field(default_factory=lambda: {
        'fps': 32,          # 帧率
        'channels': 8,      # 通道数
        'block': 'bottleneck'
    })
    
    # 侧向连接
    lateral_connection: bool = True
    
    # 预训练权重路径
    pretrained_weights: Optional[str] = None


@dataclass
class DataConfig:
    """数据配置"""
    # 数据集路径
    train_path: str = "./data/train"
    val_path: str = "./data/val"
    test_path: str = "./data/test"

    # 数据增强
    augmentations: List[str] = field(default_factory=lambda: [
        'random_crop',
        'random_flip',
        'color_jitter',
        'random_rotation'
    ])

    # 归一化参数
    mean: List[float] = field(default_factory=lambda: [0.45, 0.45, 0.45])
    std: List[float] = field(default_factory=lambda: [0.225, 0.225, 0.225])

    # Batch size
    batch_size: int = 8

    # Workers 数量
    num_workers: int = 4


@dataclass
class TrainConfig:
    """训练配置"""
    # 优化器
    optimizer: str = "sgd"
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4

    # 学习率调度
    lr_scheduler: str = "cosine"
    warmup_epochs: int = 5
    total_epochs: int = 100

    # 损失函数
    loss_function: str = "cross_entropy"

    # 标签平滑
    label_smoothing: float = 0.1

    # GPU 配置
    gpus: List[int] = field(default_factory=lambda: [0])
    distributed: bool = False


@dataclass
class InferenceConfig:
    """推理配置"""
    # 设备
    device: str = "cuda"

    # 置信度阈值
    conf_threshold: float = 0.5

    # Top-K
    topk: int = 5

    # 是否保存结果
    save_results: bool = True
    output_dir: str = "./output"

    # 实时推理
    realtime: bool = False
    camera_id: int = 0


def get_default_config() -> dict:
    """获取默认配置"""
    return {
        'model': ModelConfig(),
        'data': DataConfig(),
        'train': TrainConfig(),
        'inference': InferenceConfig()
    }


def save_config(config_path: str = "slowfast_config.yaml"):
    """保存配置到 YAML 文件"""
    config = get_default_config()

    # 转换为字典
    config_dict = {
        'model': {
            'name': config['model'].name,
            'backbone': config['model'].backbone,
            'num_frames': config['model'].num_frames,
            'input_size': config['model'].input_size,
            'num_classes': config['model'].num_classes,
            'slow_config': config['model'].slow_config,
            'fast_config': config['model'].fast_config,
            'lateral_connection': config['model'].lateral_connection,
            'pretrained_weights': config['model'].pretrained_weights
        },
        'data': {
            'train_path': config['data'].train_path,
            'val_path': config['data'].val_path,
            'test_path': config['data'].test_path,
            'augmentations': config['data'].augmentations,
            'mean': config['data'].mean,
            'std': config['data'].std,
            'batch_size': config['data'].batch_size,
            'num_workers': config['data'].num_workers
        },
        'train': {
            'optimizer': config['train'].optimizer,
            'learning_rate': config['train'].learning_rate,
            'momentum': config['train'].momentum,
            'weight_decay': config['train'].weight_decay,
            'lr_scheduler': config['train'].lr_scheduler,
            'warmup_epochs': config['train'].warmup_epochs,
            'total_epochs': config['train'].total_epochs,
            'loss_function': config['train'].loss_function,
            'label_smoothing': config['train'].label_smoothing,
            'gpus': config['train'].gpus,
            'distributed': config['train'].distributed
        },
        'inference': {
            'device': config['inference'].device,
            'conf_threshold': config['inference'].conf_threshold,
            'topk': config['inference'].topk,
            'save_results': config['inference'].save_results,
            'output_dir': config['inference'].output_dir,
            'realtime': config['inference'].realtime,
            'camera_id': config['inference'].camera_id
        }
    }

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)

    print(f"配置已保存到：{config_path}")
    return config_dict


def load_config(config_path: str = "slowfast_config.yaml") -> dict:
    """从 YAML 文件加载配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


# Kinetics 数据集类别映射 (部分示例)
KINETICS_CLASSES = {
    0: "abseiling",
    1: "air drumming",
    2: "answering questions",
    3: "applauding",
    4: "applying cream",
    5: "archery",
    6: "arm wrestling",
    7: "arranging flowers",
    8: "assembling computer",
    9: "auctioning",
    # ... 更多类别
    40: "beatboxing",
    80: "bobsledding",
    120: "cleaning floor",
    160: "cooking chicken",
    200: "dancing ballet",
    240: "eating burger",
    280: "fixing hair",
    320: "headstand",
    360: "juggling balls",
    399: "zumba"
}


# 常用模型权重下载链接
MODEL_WEIGHTS_URL = {
    'slowfast_r50_kinetics400':
        'https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R50.pkl',
    'slowfast_r101_kinetics400':
        'https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R101.pkl',
    'slowfast_r50_kinetics600':
        'https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics600/SLOWFAST_8x8_R50.pkl',
}


if __name__ == "__main__":
    # 生成默认配置
    config = save_config()

    print("\n配置预览:")
    print("=" * 60)
    for section, items in config.items():
        print(f"\n{section.upper()}:")
        for key, value in items.items():
            print(f"  {key}: {value}")