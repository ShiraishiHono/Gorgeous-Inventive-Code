"""
Main.py —— 数字识别程序启动入口

运行后询问操作类型：
    0 = 识别照片中的手写数字（支持同一行多个数字）
    1 = 识别单个手写数字（基于 MNIST 训练）
    2 = 识别连续英文单词（延续神经网络版本，没有加入 OCR）
    3 = 功能简介（调用独立的简介子系统）

子系统程序分别位于：
    photo_digit.py        照片手写数字识别（完全独立）
    handwritten_digit.py  手写数字识别（完全独立）
    English_word.py       英文单词识别（完全独立）
    Introduction.py       功能简介（完全独立）

文件互不导入、互不共用代码和数据文件夹。
删除其中一个文件后，其他模块仍可通过本入口或单独运行正常使用。
"""

import importlib.util
import sys
from pathlib import Path

# Main.py 所在的文件夹；子系统程序必须和 Main.py 放在同一个文件夹
BASE_DIR = Path(__file__).resolve().parent

# 选项 → (模块文件名, 显示名称)
# 注意：这里的模块文件名必须与你文件夹中实际的 .py 文件名大小写一致
RECOGNIZERS = {
    "0": ("photo_digit", "照片手写数字识别"),
    "1": ("handwritten_digit", "手写数字识别"),
    "2": ("English_word", "英语字母识别"),
    "3": ("Introduction", "功能简介"),
}


def ask_choice():
    """反复询问，直到用户输入有效选项；输入 q 退出。"""
    while True:
        print("\n请选择需要执行的操作：")
        print("  0 —— 识别照片中的手写数字（支持多数字）")
        print("  1 —— 识别手写数字（单数字）")
        print("  2 —— 英语连续单词识别（English_word.py）")
        print("  3 —— 功能简介（Introduction.py）")
        print("  q —— 退出程序")
        choice = input("请输入 0、1、2、3 或 q：").strip().lower()
        if choice in RECOGNIZERS or choice == "q":
            return choice
        print("输入无效，请输入 0、1、2、3 或 q。")


def load_recognizer(module_name):
    """按文件路径导入 Main.py 旁边的子系统程序；文件不存在时返回 None。"""
    file_path = BASE_DIR / f"{module_name}.py"
    if not file_path.is_file():
        return None
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as error:
        del sys.modules[module_name]
        print(f"缺少依赖库：{error.name}。请先在终端运行：pip install numpy pillow")
        sys.exit(1)
    return module


def main():
    print("=" * 50)
    print("        数字识别程序（NumPy 神经网络）")
    print("=" * 50)
    while True:
        choice = ask_choice()
        if choice == "q":
            print("程序已退出。")
            return
        module_name, title = RECOGNIZERS[choice]
        module = load_recognizer(module_name)
        if module is None:
            print(f"未找到 {module_name}.py，“{title}”功能不可用。")
            print(f"程序查找的文件夹是：{BASE_DIR}")
            others = sorted(p.name for p in BASE_DIR.iterdir() if p.is_file())
            print(f"该文件夹中现有文件：{', '.join(others) or '（空）'}")
            continue
        print(f"\n—— 进入：{title} ——")
        module.run()


if __name__ == "__main__":
    main()
