"""
web_app.py —— 手写数字与英文单词识别 Web 交互平台（零额外依赖）

功能特点：
    1. 无需安装 Flask / FastAPI，仅使用 Python 标准库 + 项目已有的 numpy / pillow。
    2. 自动加载同目录下的三个独立识别子系统：
         - photo_digit.py        照片手写数字识别（多数字）
         - handwritten_digit.py  单张手写数字识别（MNIST）
         - English_word.py / english_word.py  连续英文单词识别（EMNIST）
    3. 网页支持可折叠侧边栏切换三种识别方式，展示详尽的程序原理、功能流程、
       训练轮次与各轮次准确率曲线/表格，并提供拖拽上传照片与实时识别结果可视化。

运行方式：
    python web_app.py
    然后在浏览器打开 http://127.0.0.1:8000
"""

import base64
import csv
import importlib.util
import io
import json
import sys
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8001

# =====================================================================
# 1. 动态加载子系统与模型缓存
# =====================================================================
MODULE_CANDIDATES = {
    "photo_digit": ["photo_digit.py"],
    "handwritten_digit": ["handwritten_digit.py"],
    "english_word": ["English_word.py", "english_word.py"],
}

_loaded_modules = {}
_loaded_models = {}
_model_mtimes = {}


def find_module_file(key):
    for name in MODULE_CANDIDATES[key]:
        p = BASE_DIR / name
        if p.is_file():
            return p
    return None


def get_module(key):
    if key in _loaded_modules:
        return _loaded_modules[key]
    path = find_module_file(key)
    if path is None:
        return None
    mod_name = f"subsys_{key}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _loaded_modules[key] = mod
    return mod


def get_model(key):
    mod = get_module(key)
    if mod is None:
        return None
    mtime = mod.MODEL_PATH.stat().st_mtime_ns if mod.MODEL_PATH.exists() else None
    if key in _loaded_models and _model_mtimes.get(key) == mtime:
        return _loaded_models[key]
    if key == "handwritten_digit":
        model = mod.MLP.load(mod.MODEL_PATH) if mtime is not None else None
    else:
        model = mod.load_model()
    _loaded_models[key] = model
    _model_mtimes[key] = mtime
    return model


# =====================================================================
# 2. 各子系统详尽元数据与训练轮次准确率数据
# =====================================================================
def read_history(key):
    """只读取本地实际训练记录，不生成或推测准确率。"""
    paths = {"photo_digit": "photo_data", "handwritten_digit": "handwritten1_data", "english_word": "english_data"}
    csv_path = BASE_DIR / paths[key] / "history.csv"
    if not csv_path.is_file():
        return []
    rows = []
    try:
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append({
                    "epoch": int(row["epoch"]),
                    "train_acc": round(float(row["train_acc"]) * 100, 2) if row.get("train_acc") else None,
                    "val_acc": round(float(row["val_acc"]) * 100, 2),
                    "loss": round(float(row.get("val_ce") or row["loss"]), 4),
                })
        return rows
    except (OSError, KeyError, TypeError, ValueError):
        return []


SYSTEM_INFO = {
    "photo_digit": {
        "id": "photo_digit",
        "name": "照片手写数字识别",
        "subtitle": "支持同一行连续多数字 · 真实拍照场景优化",
        "file": "photo_digit.py",
        "data_dir": "photo_data/",
        "summary": (
            "面向真实手机拍照场景的多数字识别系统。用户可在白纸上横向书写多个数字（如“2025”），"
            "拍照上传后，程序自动校正方向、消除纸张阴影与光照不均、分割出每个独立数字，并逐一送入"
            "纯 NumPy 手写神经网络完成识别。"
        ),
        "basic_info": [
            {"label": "网络结构", "value": "784 → 256 → 128 → 10（2 个隐藏层）"},
            {"label": "参数规模", "value": "约 235,146 个可训练参数"},
            {"label": "训练数据集", "value": "MNIST（55,000 训练 / 5,000 验证 / 10,000 测试）"},
            {"label": "激活与损失", "value": "隐藏层 ReLU + 输出层 Softmax，交叉熵 + L2 正则 (1e-4)"},
            {"label": "优化策略", "value": "Adam 优化器（初始 lr=1e-3，第 70% 轮衰减为 0.3 倍）"},
            {"label": "默认训练轮次", "value": "12 轮（每轮实时随机数据增强）"},
        ],
        "features": [
            {"title": "EXIF 方向校正与缩放", "desc": "自动按手机拍摄方向摆正照片，并将大图等比缩放到 800px 以内加快处理。"},
            {"title": "纸张背景估计与去阴影", "desc": "通过下采样 MaxFilter 与高斯模糊估计纸张亮度，有效去除光照不均和阴影干扰。"},
            {"title": "大津法 (Otsu) 自动阈值", "desc": "自适应计算区分笔迹与背景的最佳阈值，同时兼容白底黑字与深底浅字。"},
            {"title": "8 邻域连通区域分割", "desc": "自动过滤噪点与边缘阴影，合并左右重叠的断笔（如“4”“5”），按从左到右排序。"},
            {"title": "仿拍照数据增强", "desc": "训练时随机施加 ±15° 旋转、0.8~1.15 缩放、平移、笔画粗细变化、高斯模糊与噪点。"},
            {"title": "笔画加粗与重心居中", "desc": "将细笔画加粗至接近 MNIST 比例（字高 12%），缩放至 20×20 并按重心居中到 28×28。"},
        ],
        "epochs_source": "暂无训练记录",
        "epochs": [],
    },
    "handwritten_digit": {
        "id": "handwritten_digit",
        "name": "单张手写数字识别",
        "subtitle": "经典单数字识别 · 带早停与混淆矩阵评估",
        "file": "handwritten_digit.py",
        "data_dir": "handwritten1_data/",
        "summary": (
            "面向单个手写数字图片的高效识别系统。网络结构轻量化，训练速度快，内置 MD5 数据完整性校验、"
            "验证集早停机制（Early Stopping）、训练历史 CSV 记录以及 10×10 混淆矩阵分析，适合单数字图片测试与算法验证。"
        ),
        "basic_info": [
            {"label": "网络结构", "value": "784 → 128 → 10（1 个隐藏层）"},
            {"label": "参数规模", "value": "约 101,770 个可训练参数"},
            {"label": "训练数据集", "value": "MNIST（55,000 训练 / 5,000 验证 / 10,000 测试，含 MD5 校验）"},
            {"label": "激活与损失", "value": "隐藏层 ReLU + Log-Softmax，交叉熵 + L2 正则 (1e-4)"},
            {"label": "优化策略", "value": "Adam 优化器 (lr=1e-3) + 早停机制 (Patience=5)"},
            {"label": "默认训练轮次", "value": "最多 30 轮（验证集误差连续 5 轮不降则提前停止）"},
        ],
        "features": [
            {"title": "MD5 完整度校验", "desc": "下载 MNIST 四个压缩包时自动比对 MD5 哈希值，确保训练数据无损坏。"},
            {"title": "自动反色与对比度增强", "desc": "自动检测图片边缘亮度，将白底黑字转换为 MNIST 标准的黑底白字并做对比度拉伸。"},
            {"title": "平移数据增强", "desc": "训练时以 50% 概率对整批图片做 ±2 像素随机平移，提升位置鲁棒性。"},
            {"title": "早停与历史归档", "desc": "自动保存验证集最优模型，并将每轮准确率与损失写入 history.csv。"},
            {"title": "混淆矩阵分析", "desc": "在 10,000 张测试集上生成 10×10 混淆矩阵，直观定位易混淆数字对。"},
            {"title": "数值梯度检查", "desc": "内置有限差分梯度校验，确保手写反向传播相对误差小于 1e-6。"},
        ],
        "epochs_source": "暂无训练记录",
        "epochs": [],
    },
    "english_word": {
        "id": "english_word",
        "name": "连续英文单词识别",
        "subtitle": "纯 NumPy 神经网络 · 26 字母分类 + 自动空格分词",
        "file": "English_word.py",
        "data_dir": "english_data/",
        "summary": (
            "完全不使用第三方 OCR 库的连续英文单词识别系统。基于 EMNIST Letters 数据集训练 26 分类神经网络，"
            "能够从照片中自动合并字母 i/j 的点与主体、按字间距自适应插入空格，将连续手写英文字母拼接为完整单词或短语。"
        ),
        "basic_info": [
            {"label": "网络结构", "value": "784 → 384 → 192 → 26（2 个隐藏层）"},
            {"label": "参数规模", "value": "约 380,378 个可训练参数"},
            {"label": "训练数据集", "value": "EMNIST Letters（124,800 训练 / 20,800 测试，A-Z 合并大小写）"},
            {"label": "激活与损失", "value": "隐藏层 ReLU + 输出层 Softmax，交叉熵 + L2 正则 (1e-4)"},
            {"label": "优化策略", "value": "Adam 优化器（初始 lr=1e-3，第 70% 轮衰减为 0.3 倍）"},
            {"label": "默认训练轮次", "value": "15 轮（每轮带随机仿射与模糊数据增强）"},
        ],
        "features": [
            {"title": "EMNIST 方向自动修正", "desc": "读取 EMNIST 原始数据时自动执行转置（transpose），修正数据集默认的旋转镜像问题。"},
            {"title": "i / j 字母点自动合并", "desc": "分割连通区域时，将水平位置重叠且纵向相邻的上下两部分合并为同一个字母。"},
            {"title": "字间距自适应分词", "desc": "统计相邻字母间距，当间距显著大于中位字宽时自动插入空格，输出连续英文短语。"},
            {"title": "多镜像断点校验下载", "desc": "内置浏览器请求头与 Zip 完整性校验，支持手动放入 gzip.zip 自动解压。"},
            {"title": "高容量 26 分类网络", "desc": "相比数字识别将隐藏层扩展至 384→192，更好地区分 O/Q、I/L、U/V 等相似字母。"},
            {"title": "可视化调试条带", "desc": "输出网络实际看到的每个 28×28 字母图像，便于排查粘连或断笔问题。"},
        ],
        "epochs_source": "暂无训练记录",
        "epochs": [],
    },
}


def build_status_payload():
    payload = {}
    for key, info in SYSTEM_INFO.items():
        item = dict(info)
        file_path = find_module_file(key)
        item["file_exists"] = file_path is not None
        item["actual_file"] = file_path.name if file_path else info["file"]
        try:
            model = get_model(key) if file_path else None
            item["model_ready"] = model is not None
        except Exception as error:
            item["model_ready"] = False
            item["model_error"] = str(error)
        item["epochs"] = read_history(key)
        item["epochs_source"] = (f"本地训练记录（{info['data_dir']}history.csv，共 {len(item['epochs'])} 轮；损失：单数字为验证交叉熵，其他为训练损失）"
                                  if item["epochs"] else "暂无真实训练记录；完成训练后将自动显示。旧模型若无日志需重新训练，不能还原历史准确率。")
        payload[key] = item
    return payload


# =====================================================================
# 3. 图像推理接口（调用真实本地子系统）
# =====================================================================
def array_strip_to_base64(X):
    """将 (N, 784) 的 28x28 图像拼成放大条带并转为 base64 PNG。"""
    strip = np.hstack([np.pad(x.reshape(28, 28), 2, constant_values=0.25) for x in X])
    img = Image.fromarray((np.clip(strip, 0, 1) * 255).astype(np.uint8))
    nearest = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
    img = img.resize((img.width * 5, img.height * 5), nearest)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_recognition(mode, img_bytes, suffix=".png"):
    mod = get_module(mode)
    if mod is None:
        return {"ok": False, "error": f"未找到 {mode} 对应的子系统文件，请确认它与 web_app.py 在同一目录。"}
    model = get_model(mode)
    if model is None:
        return {
            "ok": False,
            "error": "该子系统尚未完成训练，请先在终端运行对应脚本（或 Main.py）完成首次训练后再在网页中识别。",
        }

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(img_bytes)
        tmp_path = Path(tmp.name)

    try:
        if mode == "photo_digit":
            gray = mod.open_photo(tmp_path)
            ink = mod.ink_map(gray)
            mask = ink > max(mod.otsu(ink), 15)
            warning = "照片中深色区域较多，可能光线偏暗或背景非白纸，结果仅供参考。" if mask.mean() > 0.3 else ""
            groups = mod.segment(mask)
            if not groups:
                return {"ok": False, "error": "未在照片中检测到清晰数字，请用深色笔写在白纸上并拍清楚后重试。"}
            X = np.stack([mod.to_mnist(ys, xs).ravel() for ys, xs in groups])
            probs = mod.predict(model, X)
            items = []
            chars = []
            for i, p in enumerate(probs, 1):
                top2 = np.argsort(p)[::-1][:2]
                d1, d2 = int(top2[0]), int(top2[1])
                chars.append(str(d1))
                items.append({
                    "index": i,
                    "char": str(d1),
                    "confidence": round(float(p[d1]) * 100, 1),
                    "second_char": str(d2),
                    "second_conf": round(float(p[d2]) * 100, 1),
                    "uncertain": bool(p[d1] < 0.6),
                })
            return {
                "ok": True,
                "result": "".join(chars),
                "warning": warning,
                "items": items,
                "debug_image": array_strip_to_base64(X),
            }

        elif mode == "handwritten_digit":
            x = mod.prepare_image(tmp_path)
            probs = model.predict_proba(x)[0]
            top3 = np.argsort(probs)[::-1][:3]
            d1, d2 = int(top3[0]), int(top3[1])
            warning = "可信度较低，请确认图片中仅包含一个清晰的手写数字。" if probs[d1] < 0.6 else ""
            return {
                "ok": True,
                "result": str(d1),
                "warning": warning,
                "items": [{
                    "index": 1,
                    "char": str(d1),
                    "confidence": round(float(probs[d1]) * 100, 1),
                    "second_char": str(d2),
                    "second_conf": round(float(probs[d2]) * 100, 1),
                    "uncertain": bool(probs[d1] < 0.6),
                }],
                "top3": [{"char": str(int(d)), "confidence": round(float(probs[d]) * 100, 1)} for d in top3],
                "debug_image": array_strip_to_base64(x),
            }

        elif mode == "english_word":
            gray = mod.open_photo(tmp_path)
            ink = mod.ink_map(gray)
            mask = ink > max(mod.otsu(ink), 15)
            warning = "照片中深色区域较多，可能光线偏暗或背景非白纸，结果仅供参考。" if mask.mean() > 0.3 else ""
            groups = mod.segment_letters(mask)
            spaces = mod.detect_spaces(groups)
            if not groups:
                return {"ok": False, "error": "未在照片中检测到清晰英文字母，请用深色笔在白纸上书写印刷体或分体字母后重试。"}
            X = np.stack([mod.to_emnist(ys, xs).ravel() for ys, xs in groups])
            probs = mod.predict(model, X)
            items = []
            text_parts = []
            for i, p in enumerate(probs):
                if i > 0 and i - 1 in spaces:
                    text_parts.append(" ")
                top2 = np.argsort(p)[::-1][:2]
                c1, c2 = mod.LETTERS[int(top2[0])], mod.LETTERS[int(top2[1])]
                text_parts.append(c1)
                items.append({
                    "index": i + 1,
                    "char": c1,
                    "confidence": round(float(p[top2[0]]) * 100, 1),
                    "second_char": c2,
                    "second_conf": round(float(p[top2[1]]) * 100, 1),
                    "uncertain": bool(p[top2[0]] < 0.5),
                    "space_before": i > 0 and i - 1 in spaces,
                })
            return {
                "ok": True,
                "result": "".join(text_parts),
                "warning": warning,
                "items": items,
                "debug_image": array_strip_to_base64(X),
            }

        return {"ok": False, "error": f"未知的识别模式：{mode}"}
    except Exception as err:
        return {"ok": False, "error": f"识别过程出错：{err}"}
    finally:
        tmp_path.unlink(missing_ok=True)


# =====================================================================
# 4. 前端单页应用（HTML / CSS / JS）
# =====================================================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>手写数字与英文识别平台 · NumPy 神经网络</title>
<style>
  :root {
    --bg: #f4f6fb;
    --surface: #ffffff;
    --surface-2: #f8fafc;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --primary: #2563eb;
    --primary-hover: #1d4ed8;
    --primary-soft: #eff6ff;
    --success: #16a34a;
    --success-soft: #f0fdf4;
    --warn: #d97706;
    --warn-soft: #fffbeb;
    --danger: #dc2626;
    --danger-soft: #fef2f2;
    --sidebar-w: 280px;
    --radius: 14px;
    --shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    min-height: 100vh;
    display: flex;
  }

  /* 侧边栏 */
  .sidebar {
    width: var(--sidebar-w);
    background: #0f172a;
    color: #e2e8f0;
    display: flex;
    flex-direction: column;
    position: fixed;
    top: 0; left: 0; bottom: 0;
    z-index: 30;
    transition: transform 0.25s ease;
  }
  .sidebar.collapsed { transform: translateX(-100%); }
  .sidebar-header {
    padding: 22px 20px 18px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .brand { font-size: 16px; font-weight: 700; color: #fff; letter-spacing: 0.3px; }
  .brand small { display: block; font-size: 11px; font-weight: 400; color: #94a3b8; margin-top: 2px; }
  .nav-list { padding: 16px 12px; flex: 1; display: flex; flex-direction: column; gap: 8px; }
  .nav-btn {
    width: 100%;
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    color: #cbd5e1;
    padding: 13px 14px;
    border-radius: 10px;
    cursor: pointer;
    transition: all 0.18s ease;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .nav-btn:hover { background: rgba(255,255,255,0.06); color: #fff; }
  .nav-btn.active {
    background: rgba(37, 99, 235, 0.22);
    border-color: rgba(59, 130, 246, 0.5);
    color: #fff;
  }
  .nav-btn-top { display: flex; align-items: center; justify-content: space-between; font-size: 14px; font-weight: 600; }
  .nav-btn-sub { font-size: 11.5px; color: #94a3b8; }
  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    display: inline-block; flex-shrink: 0;
  }
  .dot.ready { background: #22c55e; box-shadow: 0 0 8px rgba(34,197,94,0.6); }
  .dot.unready { background: #f59e0b; }
  .sidebar-footer {
    padding: 14px 18px;
    border-top: 1px solid rgba(255,255,255,0.08);
    font-size: 12px;
    color: #94a3b8;
  }

  /* 主区域 */
  .main-wrap {
    flex: 1;
    margin-left: var(--sidebar-w);
    transition: margin-left 0.25s ease;
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .main-wrap.expanded { margin-left: 0; }

  /* 顶部栏 */
  .topbar {
    position: sticky; top: 0; z-index: 20;
    background: rgba(255,255,255,0.88);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .topbar-left { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .toggle-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 500;
  }
  .toggle-btn:hover { background: var(--surface-2); }
  .top-tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .top-tab {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--muted);
    padding: 6px 13px;
    border-radius: 999px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 500;
    transition: all 0.15s;
  }
  .top-tab.active {
    background: var(--primary);
    border-color: var(--primary);
    color: #fff;
  }

  /* 内容容器 */
  .content {
    max-width: 1120px;
    width: 100%;
    margin: 0 auto;
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 22px 24px;
    box-shadow: var(--shadow);
  }
  .hero-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }
  .hero-title { font-size: 24px; font-weight: 700; }
  .hero-sub { font-size: 13.5px; color: var(--muted); margin-top: 3px; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
  }
  .badge.ready { background: var(--success-soft); color: var(--success); border: 1px solid #bbf7d0; }
  .badge.unready { background: var(--warn-soft); color: var(--warn); border: 1px solid #fde68a; }

  .summary-text {
    font-size: 14.5px;
    color: #334155;
    background: var(--surface-2);
    border-left: 4px solid var(--primary);
    padding: 13px 16px;
    border-radius: 0 10px 10px 0;
  }

  .section-title {
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .section-meta { font-size: 12px; font-weight: 400; color: var(--muted); }

  /* 基本信息网格 */
  .info-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
  }
  .info-item {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .info-label { font-size: 12px; color: var(--muted); margin-bottom: 3px; }
  .info-value { font-size: 13.5px; font-weight: 600; color: var(--text); }

  /* 功能网格 */
  .feature-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
  }
  .feature-item {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 15px;
    background: #fff;
  }
  .feature-title { font-size: 13.5px; font-weight: 700; color: var(--primary); margin-bottom: 4px; }
  .feature-desc { font-size: 13px; color: #475569; }

  /* 训练曲线与表格 */
  .train-layout {
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 900px) {
    .train-layout { grid-template-columns: 1fr; }
    .sidebar { transform: translateX(-100%); }
    .sidebar.mobile-open { transform: translateX(0); }
    .main-wrap { margin-left: 0; }
  }
  .chart-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
  }
  .chart-legend {
    display: flex; gap: 16px; font-size: 12px; color: var(--muted); margin-bottom: 8px;
  }
  .legend-dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 5px; }
  .table-wrap {
    max-height: 290px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 10px; text-align: center; border-bottom: 1px solid var(--border); }
  th { background: var(--surface-2); position: sticky; top: 0; font-weight: 600; color: var(--muted); }

  /* 上传与识别区 */
  .recognize-grid {
    display: grid;
    grid-template-columns: 1fr 1.15fr;
    gap: 20px;
  }
  @media (max-width: 860px) {
    .recognize-grid { grid-template-columns: 1fr; }
  }
  .dropzone {
    border: 2px dashed #cbd5e1;
    border-radius: 12px;
    background: var(--surface-2);
    padding: 26px 18px;
    text-align: center;
    cursor: pointer;
    transition: all 0.18s;
    min-height: 220px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--primary);
    background: var(--primary-soft);
  }
  .preview-img {
    max-width: 100%;
    max-height: 220px;
    border-radius: 8px;
    border: 1px solid var(--border);
    object-fit: contain;
    display: none;
  }
  .actions { display: flex; gap: 10px; margin-top: 14px; }
  .btn {
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
  }
  .btn-primary { background: var(--primary); color: #fff; flex: 1; }
  .btn-primary:hover { background: var(--primary-hover); }
  .btn-primary:disabled { opacity: 0.55; cursor: not-allowed; }
  .btn-secondary { background: var(--surface-2); color: var(--text); border: 1px solid var(--border); }
  .btn-secondary:hover { background: #e2e8f0; }

  /* 结果区 */
  .result-panel {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    min-height: 270px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .result-big {
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    text-align: center;
  }
  .result-big-label { font-size: 12px; color: var(--muted); }
  .result-big-val {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: 3px;
    color: var(--primary);
    margin-top: 4px;
    word-break: break-all;
  }
  .alert {
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 13px;
  }
  .alert.warn { background: var(--warn-soft); color: var(--warn); border: 1px solid #fde68a; }
  .alert.error { background: var(--danger-soft); color: var(--danger); border: 1px solid #fecaca; }
  .char-list { display: flex; flex-direction: column; gap: 8px; }
  .char-row {
    background: #fff;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 13px;
  }
  .bar-bg { flex: 1; height: 8px; background: #e2e8f0; border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--primary); border-radius: 99px; }
  .debug-box {
    background: #0f172a;
    border-radius: 10px;
    padding: 12px;
    text-align: center;
  }
  .debug-box p { font-size: 12px; color: #94a3b8; margin-bottom: 8px; }
  .debug-box img { max-width: 100%; border-radius: 4px; image-rendering: pixelated; }
</style>
</head>
<body>

<!-- 侧边栏 -->
<aside class="sidebar" id="sidebar">
  <div class="sidebar-header">
    <div class="brand">
      神经网络识别平台
      <small>Pure NumPy · 本地实时推理</small>
    </div>
  </div>
  <nav class="nav-list" id="sidebarNav"></nav>
  <div class="sidebar-footer">
    绿点 = 模型已就绪<br/>黄点 = 需先在终端训练模型
  </div>
</aside>

<!-- 主区域 -->
<div class="main-wrap" id="mainWrap">
  <header class="topbar">
    <div class="topbar-left">
      <button class="toggle-btn" id="toggleSidebarBtn">☰ 隐藏/展开侧边栏</button>
      <div class="top-tabs" id="topTabs"></div>
    </div>
  </header>

  <main class="content">
    <!-- 1. 概述卡片 -->
    <section class="card">
      <div class="hero-header">
        <div>
          <h1 class="hero-title" id="sysTitle">加载中...</h1>
          <div class="hero-sub" id="sysSub"></div>
        </div>
        <span class="badge" id="sysBadge">检测中</span>
      </div>
      <div class="summary-text" id="sysSummary"></div>
    </section>

    <!-- 2. 基本信息与核心功能 -->
    <section class="card">
      <div class="section-title">
        <span>程序基本信息</span>
        <span class="section-meta" id="sysFileMeta"></span>
      </div>
      <div class="info-grid" id="infoGrid"></div>
    </section>

    <section class="card">
      <div class="section-title">
        <span>核心功能与处理流程</span>
        <span class="section-meta">独立子系统架构</span>
      </div>
      <div class="feature-grid" id="featureGrid"></div>
    </section>

    <!-- 3. 训练轮次与各轮次准确率 -->
    <section class="card">
      <div class="section-title">
        <span>训练轮次与各轮次准确率</span>
        <span class="section-meta" id="epochSource"></span>
      </div>
      <div class="train-layout">
        <div class="chart-box">
          <div class="chart-legend">
            <span><i class="legend-dot" style="background:#2563eb"></i>验证集准确率 (%)</span>
            <span><i class="legend-dot" style="background:#10b981"></i>训练集准确率 (%)</span>
          </div>
          <div id="chartContainer"></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>轮次</th>
                <th>训练准确率</th>
                <th>验证准确率</th>
                <th>损失值</th>
              </tr>
            </thead>
            <tbody id="epochTableBody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- 4. 照片上传与识别结果 -->
    <section class="card">
      <div class="section-title">
        <span>照片输入与实时识别</span>
        <span class="section-meta">PNG / JPG / BMP / WebP；HEIC 需额外支持</span>
      </div>
      <div class="recognize-grid">
        <div>
          <div class="dropzone" id="dropzone">
            <input type="file" id="fileInput" accept="image/*" hidden />
            <img id="previewImg" class="preview-img" alt="上传预览" />
            <div id="dropHint">
              <div style="font-size:15px;font-weight:600;color:#1e293b;">点击选择或拖拽照片到此处</div>
              <div style="font-size:12.5px;color:#64748b;margin-top:4px;">建议白纸深色笔书写，光线均匀、拍摄清晰</div>
            </div>
          </div>
          <div class="actions">
            <button class="btn btn-primary" id="recognizeBtn" disabled>开始识别</button>
            <button class="btn btn-secondary" id="clearBtn">清空</button>
          </div>
        </div>

        <div class="result-panel" id="resultPanel">
          <div style="margin:auto;text-align:center;color:#64748b;font-size:14px;">
            请先在左侧上传一张照片，然后点击“开始识别”查看输出结果。
          </div>
        </div>
      </div>
    </section>
  </main>
</div>

<script>
const ORDER = ["photo_digit", "handwritten_digit", "english_word"];
let systems = {};
let currentMode = "photo_digit";
let selectedImageDataUrl = null;
let selectedFileName = "upload.png";

const sidebar = document.getElementById("sidebar");
const mainWrap = document.getElementById("mainWrap");
const sidebarNav = document.getElementById("sidebarNav");
const topTabs = document.getElementById("topTabs");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const previewImg = document.getElementById("previewImg");
const dropHint = document.getElementById("dropHint");
const recognizeBtn = document.getElementById("recognizeBtn");
const clearBtn = document.getElementById("clearBtn");
const resultPanel = document.getElementById("resultPanel");

document.getElementById("toggleSidebarBtn").addEventListener("click", () => {
  if (window.innerWidth <= 900) {
    sidebar.classList.toggle("mobile-open");
  } else {
    sidebar.classList.toggle("collapsed");
    mainWrap.classList.toggle("expanded");
  }
});

async function init() {
  const res = await fetch("/api/status");
  systems = await res.json();
  renderNav();
  selectMode(currentMode);
}

function renderNav() {
  sidebarNav.innerHTML = "";
  topTabs.innerHTML = "";
  ORDER.forEach((key) => {
    const s = systems[key];
    const btn = document.createElement("button");
    btn.className = "nav-btn" + (key === currentMode ? " active" : "");
    btn.innerHTML = `
      <div class="nav-btn-top">
        <span>${s.name}</span>
        <span class="dot ${s.model_ready ? "ready" : "unready"}" title="${s.model_ready ? "模型已就绪" : "尚未训练"}"></span>
      </div>
      <div class="nav-btn-sub">${s.actual_file}</div>
    `;
    btn.onclick = () => selectMode(key);
    sidebarNav.appendChild(btn);

    const tab = document.createElement("button");
    tab.className = "top-tab" + (key === currentMode ? " active" : "");
    tab.textContent = s.name;
    tab.onclick = () => selectMode(key);
    topTabs.appendChild(tab);
  });
}

function selectMode(key) {
  currentMode = key;
  renderNav();
  const s = systems[key];

  document.getElementById("sysTitle").textContent = s.name;
  document.getElementById("sysSub").textContent = s.subtitle;
  document.getElementById("sysSummary").textContent = s.summary;
  document.getElementById("sysFileMeta").textContent = `脚本：${s.actual_file} ｜ 数据目录：${s.data_dir}`;

  const badge = document.getElementById("sysBadge");
  if (s.model_ready) {
    badge.className = "badge ready";
    badge.textContent = "● 模型已就绪，可直接识别";
  } else if (s.file_exists) {
    badge.className = "badge unready";
    badge.textContent = "● 模型未训练（请先在终端训练）";
  } else {
    badge.className = "badge unready";
    badge.textContent = "● 未找到脚本文件";
  }

  document.getElementById("infoGrid").innerHTML = s.basic_info.map(
    (item) => `<div class="info-item"><div class="info-label">${item.label}</div><div class="info-value">${item.value}</div></div>`
  ).join("");

  document.getElementById("featureGrid").innerHTML = s.features.map(
    (f) => `<div class="feature-item"><div class="feature-title">${f.title}</div><div class="feature-desc">${f.desc}</div></div>`
  ).join("");

  document.getElementById("epochSource").textContent = s.epochs_source;
  renderChart(s.epochs);
  document.getElementById("epochTableBody").innerHTML = s.epochs.map(
    (r) => `<tr><td>第 ${r.epoch} 轮</td><td>${r.train_acc == null ? '未记录' : r.train_acc.toFixed(2) + '%'}</td><td><strong>${r.val_acc.toFixed(2)}%</strong></td><td>${r.loss.toFixed(4)}</td></tr>`
  ).join("");

  resultPanel.innerHTML = `<div style="margin:auto;text-align:center;color:#64748b;font-size:14px;">当前模式：<strong>${s.name}</strong><br/>请在左侧上传照片并点击“开始识别”。</div>`;
}

function renderChart(epochs) {
  if (!epochs.length) {
    document.getElementById("chartContainer").textContent = "暂无训练记录";
    return;
  }
  const W = 520, H = 240, padL = 42, padR = 16, padT = 16, padB = 30;
  const allVals = epochs.flatMap(e => [e.train_acc, e.val_acc]).filter(v => v != null);
  const minY = Math.max(0, Math.floor((Math.min(...allVals) - 4) / 5) * 5);
  const maxY = 100;
  const xAt = (i) => padL + (epochs.length === 1 ? 0 : (i / (epochs.length - 1)) * (W - padL - padR));
  const yAt = (v) => padT + ((maxY - v) / Math.max(1, maxY - minY)) * (H - padT - padB);

  let grid = "";
  for (let k = 0; k <= 4; k++) {
    const val = minY + (k / 4) * (maxY - minY);
    const y = yAt(val);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${val.toFixed(0)}%</text>`;
  }

  const valPts = epochs.map((e, i) => `${xAt(i)},${yAt(e.val_acc)}`).join(" ");
  const trPts = epochs.map((e, i) => e.train_acc == null ? '' : `${xAt(i)},${yAt(e.train_acc)}`).filter(Boolean).join(" ");
  const dots = epochs.map((e, i) => `
    <circle cx="${xAt(i)}" cy="${yAt(e.val_acc)}" r="3.5" fill="#2563eb"><title>第${e.epoch}轮 验证准确率: ${e.val_acc}%</title></circle>
    ${e.train_acc == null ? '' : `<circle cx="${xAt(i)}" cy="${yAt(e.train_acc)}" r="3" fill="#10b981"><title>第${e.epoch}轮 训练准确率: ${e.train_acc}%</title></circle>`}
    <text x="${xAt(i)}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#64748b">${e.epoch}</text>
  `).join("");

  document.getElementById("chartContainer").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="auto">
      ${grid}
      <polyline fill="none" stroke="#10b981" stroke-width="2" points="${trPts}" />
      <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${valPts}" />
      ${dots}
    </svg>
  `;
}

// 文件上传处理
dropzone.addEventListener("click", (e) => { if (e.target !== fileInput) fileInput.click(); });
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  if ((!file.type.startsWith('image/') && !/\.(heic|heif)$/i.test(file.name)) || file.size > 10 * 1024 * 1024) {
    alert('请选择不超过 10 MB 的图片。');
    return;
  }
  selectedFileName = file.name || "upload.png";
  const reader = new FileReader();
  reader.onload = (e) => {
    selectedImageDataUrl = e.target.result;
    previewImg.src = selectedImageDataUrl;
    previewImg.style.display = "block";
    dropHint.style.display = "none";
    recognizeBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

clearBtn.addEventListener("click", () => {
  selectedImageDataUrl = null;
  fileInput.value = "";
  previewImg.style.display = "none";
  dropHint.style.display = "block";
  recognizeBtn.disabled = true;
  resultPanel.innerHTML = `<div style="margin:auto;text-align:center;color:#64748b;font-size:14px;">已清空，请重新上传照片。</div>`;
});

recognizeBtn.addEventListener("click", async () => {
  if (!selectedImageDataUrl) return;
  recognizeBtn.disabled = true;
  recognizeBtn.textContent = "识别中...";
  resultPanel.innerHTML = `<div style="margin:auto;text-align:center;color:#2563eb;font-size:14px;">正在调用本地 NumPy 神经网络进行推理，请稍候...</div>`;

  const requestMode = currentMode;
  try {
    const res = await fetch("/api/recognize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: requestMode,
        filename: selectedFileName,
        image: selectedImageDataUrl,
      }),
    });
    const data = await res.json();
    if (currentMode !== requestMode) return;
    if (!data.ok) {
      resultPanel.textContent = data.error;
    } else {
      let html = `
        <div class="result-big">
          <div class="result-big-label">识别结果</div>
          <div class="result-big-val">${data.result}</div>
        </div>
      `;
      if (data.warning) {
        html += `<div class="alert warn">提示：${data.warning}</div>`;
      }
      if (data.items && data.items.length) {
        html += `<div class="char-list">` + data.items.map((it) => `
          <div class="char-row">
            <strong>#${it.index}：${it.char}</strong>
            <div class="bar-bg"><div class="bar-fill" style="width:${it.confidence}%"></div></div>
            <span style="min-width:52px;text-align:right;font-weight:600;">${it.confidence}%</span>
            <span style="color:#64748b;font-size:12px;">次选: ${it.second_char} (${it.second_conf}%)</span>
          </div>
        `).join("") + `</div>`;
      }
      if (data.debug_image) {
        html += `
          <div class="debug-box">
            <p>神经网络实际看到的 28×28 预处理图像</p>
            <img src="${data.debug_image}" alt="网络输入预览" />
          </div>
        `;
      }
      resultPanel.innerHTML = html;
    }
  } catch (err) {
    resultPanel.textContent = `请求失败：${err.message}`;
  } finally {
    recognizeBtn.disabled = !selectedImageDataUrl;
    recognizeBtn.textContent = "开始识别";
  }
});

init();
</script>
</body>
</html>
"""


# =====================================================================
# 5. HTTP 服务端
# =====================================================================
class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[Web] {self.address_string()} - {fmt % args}")

    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            self.send_json(build_status_payload())
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        if self.path != "/api/recognize":
            self.send_error(404, "Not Found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 14 * 1024 * 1024:
                self.send_json({"ok": False, "error": "请求过大或为空，图片不能超过 10 MB。"}, 413)
                return
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            mode = data.get("mode", "")
            filename = data.get("filename", "upload.png")
            img_data_url = data.get("image", "")
            if "," not in img_data_url:
                self.send_json({"ok": False, "error": "无效的图片数据。"}, 400)
                return
            if mode not in MODULE_CANDIDATES:
                self.send_json({"ok": False, "error": "未知识别方式。"}, 400)
                return
            img_bytes = base64.b64decode(img_data_url.split(",", 1)[1], validate=True)
            if not img_bytes or len(img_bytes) > 10 * 1024 * 1024:
                self.send_json({"ok": False, "error": "图片为空或超过 10 MB。"}, 400)
                return
            suffix = Path(filename).suffix.lower()
            suffix = suffix if suffix in {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.heic', '.heif'} else '.img'
            result = run_recognition(mode, img_bytes, suffix=suffix)
            self.send_json(result)
        except Exception as err:
            self.send_json({"ok": False, "error": f"服务器处理失败：{err}"}, 500)


def run():
    server = ThreadingHTTPServer((HOST, PORT), WebHandler)
    url = f"http://{HOST}:{PORT}"
    print("=" * 55)
    print(f"  手写识别 Web 平台已启动：{url}")
    print("  按 Ctrl+C 可停止服务")
    print("=" * 55)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
        server.server_close()


if __name__ == "__main__":
    run()

