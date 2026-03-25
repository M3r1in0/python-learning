"""
SlowFast 动作识别 - 环境测试脚本
================================

用于验证环境和代码是否正确配置
"""

import sys


def test_imports():
    """测试导入"""
    print("=" * 60)
    print("测试 1: 检查依赖包")
    print("=" * 60)

    packages = {
        'torch': 'PyTorch',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'yaml': 'PyYAML',
        'tqdm': 'TQDM'
    }

    all_ok = True
    for package, name in packages.items():
        try:
            mod = __import__(package)
            version = getattr(mod, '__version__', 'unknown')
            print(f"✓ {name}: {version}")
        except ImportError:
            print(f"✗ {name}: 未安装")
            all_ok = False

    if all_ok:
        print("\n✅ 所有依赖包已正确安装!")
    else:
        print("\n⚠️  部分依赖包缺失，请运行:")
        print("  pip install -r requirements.txt")

    return all_ok


def test_files():
    """测试文件完整性"""
    print("\n" + "=" * 60)
    print("测试 2: 检查文件完整性")
    print("=" * 60)

    import os

    required_files = [
        'quickstart.py',
        'slowfast_demo.py',
        'slowfast_usage.py',
        'config.py',
        'README.md',
        'requirements.txt'
    ]

    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} - 缺失!")
            all_exist = False

    if all_exist:
        print("\n✅ 所有文件已正确创建!")
    else:
        print("\n❌ 部分文件缺失，请重新生成!")

    return all_exist


def test_basic_functionality():
    """测试基本功能"""
    print("\n" + "=" * 60)
    print("测试 3: 基本功能测试")
    print("=" * 60)

    try:
        # 测试导入模块
        from slowfast_demo import SimpleActionRecognizer
        print("✓ 成功导入 SimpleActionRecognizer")

        # 测试创建实例
        recognizer = SimpleActionRecognizer()
        print("✓ 成功创建识别器实例")

        # 测试设备检测
        device = recognizer.device
        print(f"✓ 当前设备：{device}")

        # 测试类别加载
        num_classes = len(recognizer.action_classes)
        print(f"✓ 动作类别数：{num_classes}")

        print("\n✅ 基本功能测试通过!")
        return True

    except Exception as e:
        print(f"\n❌ 测试失败：{e}")
        return False


def test_config():
    """测试配置模块"""
    print("\n" + "=" * 60)
    print("测试 4: 配置模块测试")
    print("=" * 60)

    try:
        from config import get_default_config, save_config

        # 测试获取默认配置
        config = get_default_config()
        print("✓ 成功获取默认配置")

        # 测试保存配置
        save_config("test_config.yaml")
        print("✓ 成功保存配置文件")

        # 清理测试文件
        import os
        if os.path.exists("test_config.yaml"):
            os.remove("test_config.yaml")
            print("✓ 已清理测试文件")

        print("\n✅ 配置模块测试通过!")
        return True

    except Exception as e:
        print(f"\n❌ 测试失败：{e}")
        return False


def show_summary():
    """显示总结"""
    print("\n" + "=" * 60)
    print("环境测试总结")
    print("=" * 60)

    summary = """
✅ 恭喜！所有测试已通过。

你现在可以开始使用 SlowFast 动作识别系统了!

下一步:
1. 运行快速入门：python quickstart.py
2. 体验 Demo: python slowfast_demo.py
3. 查看文档：README.md 或 README_SLOWFAST.md

常用命令:
• python slowfast_demo.py          # 运行简化 Demo
• python slowfast_usage.py         # 运行完整示例
• python config.py                 # 生成配置文件

祝你使用愉快！🎉
"""
    print(summary)


def main():
    """主函数"""
    print("\n")
    print("╔══════════════════════════════════════════════════╗")
    print("║                                                  ║")
    print("║     SlowFast 动作识别 - 环境测试                   ║")
    print("║                                                  ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    # 测试 1: 依赖包
    test1 = test_imports()

    # 测试 2: 文件完整性
    test2 = test_files()

    # 测试 3: 基本功能
    test3 = test_basic_functionality()

    # 测试 4: 配置模块
    test4 = test_config()

    # 总结
    if all([test1, test2, test3, test4]):
        show_summary()
    else:
        print("\n" + "=" * 60)
        print("⚠️  部分测试未通过，请检查并修复问题")
        print("=" * 60)

        if not test1:
            print("\n• 缺少依赖包，请运行：pip install -r requirements.txt")
        if not test2:
            print("• 文件缺失，请重新生成文件")
        if not test3 or not test4:
            print("• 代码错误，请检查报错信息")


if __name__ == "__main__":
    main()