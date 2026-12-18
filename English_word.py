"""
english_word.py —— 照片中的连续英文单词识别（完全独立，可单独运行）

使用场景：
    在白纸上用深色笔写英文单词（字母之间不要连笔，单词之间留出明显空格）
    → 手机拍照 → 交给程序 → 自动分割字母、识别空格并拼出连续的英文单词

整体流程：
    1. 训练：用 EMNIST Letters（手写英文字母 A~Z，共 26 类，不区分大小写）
       训练纯 NumPy 神经网络，并加入旋转、缩放、平移、粗细、模糊、噪点等数据增强
    2. 照片预处理：自动摆正 → 转灰度 → 去除光照不均 → 大津法二值化
       → 连通区域分割出每个字母 → 合并 i/j 等上下断开的笔画
       → 根据相邻字母的水平间距自动判断是否插入空格 → 转为 28×28 标准格式
    3. 神经网络识别：正向传播得到 A~Z 的概率，取最大者并拼接成单词

神经网络：784 → 384 → 192 → 26，ReLU + Softmax，交叉熵 + L2 正则，Adam 优化
全部用 NumPy 矩阵运算手写实现（正向传播、反向传播、梯度检查）

依赖：pip install numpy pillow        （识别 iPhone 的 HEIC 照片还需 pip install pillow-heif）
数据和模型保存在本文件旁边的 english_data/ 文件夹，不与其他程序共用。
"""

import gzip
import string
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:  # 可选：支持 iPhone 的 HEIC 照片
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

AFFINE = getattr(Image, "Transform", Image).AFFINE
BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
NEAREST = getattr(Image, "Resampling", Image).NEAREST

DATA_DIR = Path(__file__).resolve().parent / "english_data"
MODEL_PATH = DATA_DIR / "english_model.npz"
DEBUG_PATH = DATA_DIR / "last_input.png"

LETTERS = string.ascii_uppercase  # 'A' ~ 'Z'，共 26 类
LAYERS = [784, 384, 192, 26]

EMNIST_ZIP_URLS = [
    "https://rds.westernsydney.edu.au/Institutes/MARCS/BENS/EMNIST/gzip.zip",
    "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
    "https://www.itl.nist.gov/iaui/vip/cs_links/EMNIST/gzip.zip",
]
FILES = {
    "train_x": "emnist-letters-train-images-idx3-ubyte.gz",
    "train_y": "emnist-letters-train-labels-idx1-ubyte.gz",
    "test_x": "emnist-letters-test-images-idx3-ubyte.gz",
    "test_y": "emnist-letters-test-labels-idx1-ubyte.gz",
}

np.seterr(divide="ignore", over="ignore", invalid="ignore")


# =====================================================================
# 1. 数据：下载并读取 EMNIST Letters（26 个英文字母）
# =====================================================================
def download_with_progress(url, dst):
    """带浏览器 User-Agent 请求头下载（绕过部分服务器的 403 拦截），并显示进度。"""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        chunk_size = 1 << 18  # 256 KB
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100 / total
                print(f"\r  已下载 {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)",
                      end="", flush=True)
            else:
                print(f"\r  已下载 {done / 1e6:.1f} MB", end="", flush=True)
    print()


def ensure_emnist():
    """确保 4 个 EMNIST Letters 文件存在；若缺失则自动下载 gzip.zip 并只解压所需文件。"""
    DATA_DIR.mkdir(exist_ok=True)
    if all((DATA_DIR / name).exists() for name in FILES.values()):
        return

    # 支持用户手动把 gzip.zip 或 emnist_gzip.zip 放到 english_data/ 文件夹
    zip_path = DATA_DIR / "gzip.zip"
    if not zip_path.exists():
        zip_path = DATA_DIR / "emnist_gzip.zip"

    # 如果已存在残留的损坏文件或非 zip 文件，先自动清理
    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        print(f"检测到无效或损坏的压缩包 {zip_path.name}，正在删除并重新下载……")
        zip_path.unlink(missing_ok=True)

    if not zip_path.exists():
        zip_path = DATA_DIR / "gzip.zip"
        print("首次使用需要下载 EMNIST 数据集（约 535MB，仅需下载一次）……")
        downloaded = False
        for url in EMNIST_ZIP_URLS:
            try:
                print(f"正在从 {url} 下载 ...")
                download_with_progress(url, zip_path)
                if not zipfile.is_zipfile(zip_path):
                    raise ValueError("下载到的内容不是有效的 zip 文件（可能被重定向到了网页）")
                downloaded = True
                break
            except Exception as error:
                print(f"\n  下载失败：{error}")
                zip_path.unlink(missing_ok=True)
        if not downloaded:
            raise RuntimeError(
                "无法自动下载 EMNIST 数据集。\n"
                "请用浏览器手动下载：https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip\n"
                "或前往 Kaggle 搜索 'EMNIST' 下载 gzip.zip，\n"
                f"然后将下载好的完整 gzip.zip 直接放入文件夹：{DATA_DIR}，再重新运行即可（程序会自动解压）。"
            )

    print("正在解压 EMNIST Letters 数据文件……")
    needed = set(FILES.values())
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            fname = Path(member).name
            if fname in needed:
                with zf.open(member) as src, open(DATA_DIR / fname, "wb") as dst:
                    dst.write(src.read())
    zip_path.unlink(missing_ok=True)  # 解压完删除大压缩包，节省空间


def load_images(name):
    with gzip.open(DATA_DIR / name, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    imgs = data.reshape(-1, 28, 28)
    # EMNIST 原始图像是转置存储的，必须对每张图做转置才能摆正
    return np.transpose(imgs, (0, 2, 1)).copy()


def load_labels(name):
    with gzip.open(DATA_DIR / name, "rb") as f:
        # EMNIST Letters 的标签是 1~26，减 1 转为 0~25（对应 A~Z）
        return np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64) - 1


def load_emnist():
    ensure_emnist()
    return (
        load_images(FILES["train_x"]),
        load_labels(FILES["train_y"]),
        load_images(FILES["test_x"]),
        load_labels(FILES["test_y"]),
    )


# =====================================================================
# 2. 数据增强：模拟真实拍照效果
# =====================================================================
def augment(batch_u8, rng):
    out = np.empty((len(batch_u8), 784), np.float32)
    for i, arr in enumerate(batch_u8):
        img = Image.fromarray(arr)
        theta = np.deg2rad(rng.uniform(-12, 12))
        s = rng.uniform(0.85, 1.15)
        dx, dy = rng.uniform(-2.0, 2.0, size=2)
        cos, sin = np.cos(theta), np.sin(theta)
        a, b, d, e = cos / s, sin / s, -sin / s, cos / s
        c = 14 - a * (14 + dx) - b * (14 + dy)
        f = 14 - d * (14 + dx) - e * (14 + dy)
        img = img.transform((28, 28), AFFINE, (a, b, c, d, e, f), resample=BILINEAR)
        r = rng.random()
        if r < 0.25:
            img = img.filter(ImageFilter.MaxFilter(3))
        elif r < 0.35:
            img = img.filter(ImageFilter.MinFilter(3))
        if rng.random() < 0.25:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
        x = np.asarray(img, np.float32) / 255.0
        if rng.random() < 0.4:
            x = x + rng.normal(0, 0.05, x.shape).astype(np.float32)
        out[i] = np.clip(x, 0, 1).ravel()
    return out


# =====================================================================
# 3. 神经网络：纯 NumPy 实现（784 → 384 → 192 → 26）
# =====================================================================
def init_params(sizes, seed=0):
    rng = np.random.default_rng(seed)
    params = {}
    for i in range(len(sizes) - 1):
        params[f"W{i + 1}"] = rng.normal(0, np.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1])).astype(np.float32)
        params[f"b{i + 1}"] = np.zeros(sizes[i + 1], dtype=np.float32)
    return params


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def forward(params, X):
    n = len(params) // 2
    cache = {"A0": X}
    A = X
    for i in range(1, n + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        A = np.maximum(Z, 0) if i < n else softmax(Z)
        cache[f"Z{i}"], cache[f"A{i}"] = Z, A
    return A, cache


def loss_fn(params, probs, y, l2):
    m = len(y)
    ce = -np.log(probs[np.arange(m), y] + 1e-12).mean()
    reg = 0.5 * l2 * sum(np.sum(v ** 2) for k, v in params.items() if k.startswith("W"))
    return float(ce + reg)


def backward(params, cache, y, l2):
    n = len(params) // 2
    m = len(y)
    grads = {}
    dZ = cache[f"A{n}"].copy()
    dZ[np.arange(m), y] -= 1
    dZ /= m
    for i in range(n, 0, -1):
        grads[f"W{i}"] = cache[f"A{i - 1}"].T @ dZ + l2 * params[f"W{i}"]
        grads[f"b{i}"] = dZ.sum(axis=0)
        if i > 1:
            dZ = (dZ @ params[f"W{i}"].T) * (cache[f"Z{i - 1}"] > 0)
    return grads


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def predict(params, X, batch=1000):
    return np.vstack([forward(params, X[i:i + batch])[0] for i in range(0, len(X), batch)])


def accuracy(params, X, y):
    return float((predict(params, X).argmax(axis=1) == y).mean())


# =====================================================================
# 4. 训练、保存、读取
# =====================================================================
def save_model(params):
    DATA_DIR.mkdir(exist_ok=True)
    np.savez(MODEL_PATH, **params)


def load_model():
    if not MODEL_PATH.exists():
        return None
    try:
        data = np.load(MODEL_PATH)
        params = {k: data[k] for k in data.files}
        for i in range(len(LAYERS) - 1):
            if params[f"W{i + 1}"].shape != (LAYERS[i], LAYERS[i + 1]):
                return None
        return params
    except Exception:
        return None


def train(epochs=15, batch=256, lr=1e-3, l2=1e-4):
    train_x, train_y, _, _ = load_emnist()
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(train_x))
    val_idx, tr_idx = idx[:10000], idx[10000:]
    X_val = train_x[val_idx].reshape(-1, 784).astype(np.float32) / 255.0
    y_val = train_y[val_idx]

    params = init_params(LAYERS)
    opt = Adam(params, lr)
    best = 0.0
    print(f"开始训练英文识别模型：共 {epochs} 轮，每轮 {len(tr_idx)} 张，网络 {LAYERS}……")
    for epoch in range(1, epochs + 1):
        start = time.time()
        order = rng.permutation(tr_idx)
        total_loss = 0.0
        for s in range(0, len(order), batch):
            bi = order[s:s + batch]
            X_b, y_b = augment(train_x[bi], rng), train_y[bi]
            probs, cache = forward(params, X_b)
            batch_loss = loss_fn(params, probs, y_b, l2)
            if not np.isfinite(batch_loss):
                raise RuntimeError("训练出现数值错误（损失变成 nan），请调小学习率后重试。")
            total_loss += batch_loss * len(bi)
            opt.step(params, backward(params, cache, y_b, l2))
        if epoch == int(epochs * 0.7):
            opt.lr *= 0.3
        acc = accuracy(params, X_val, y_val)
        mark = ""
        if acc > best:
            best = acc
            save_model(params)
            mark = "  ← 已保存"
        print(f"第 {epoch:2d} 轮  损失 {total_loss / len(order):.4f}  "
              f"验证准确率 {acc:.2%}  用时 {time.time() - start:.1f}s{mark}")
    print(f"训练完成，最佳验证准确率 {best:.2%}")
    return load_model()


# =====================================================================
# 5. 照片预处理：分割字母 + 自动识别单词间的空格
# =====================================================================
def open_photo(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    scale = 1000 / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), LANCZOS)
    return img


def ink_map(gray_img):
    gray = np.asarray(gray_img, np.float64)
    w, h = gray_img.size
    small = gray_img.resize((max(1, w // 4), max(1, h // 4)), BILINEAR)
    small = small.filter(ImageFilter.MaxFilter(5))
    small = small.filter(ImageFilter.GaussianBlur(max(w, h) / 80))
    bg = np.asarray(small.resize((w, h), BILINEAR), np.float64)
    if np.median(gray) < 110:
        return np.clip(gray - (255 - bg), 0, None)
    return np.clip(bg - gray, 0, None)


def otsu(values):
    v = np.clip(values, 0, 255).astype(np.uint8)
    hist = np.bincount(v.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    sigma = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return int(np.argmax(sigma))


def find_components(mask):
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack, ys, xs = [(y0, x0)], [], []
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        comps.append((np.array(ys), np.array(xs)))
    return comps


def segment_letters(mask):
    """分割出每个字母，并按从左到右排序。返回 [(ys, xs), ...]。"""
    H, W = mask.shape
    groups = []
    for ys, xs in find_components(mask):
        if len(ys) < 12:
            continue
        if ys.min() == 0 or xs.min() == 0 or ys.max() == H - 1 or xs.max() == W - 1:
            continue
        if xs.max() - xs.min() > 0.8 * W:
            continue
        groups.append([ys, xs])
    if not groups:
        return []

    # 合并左右范围重叠的部分（例如 i、j 上方的点，或断开的笔画）
    groups.sort(key=lambda g: g[1].min())
    merged = [groups[0]]
    for ys, xs in groups[1:]:
        pys, pxs = merged[-1]
        overlap = min(pxs.max(), xs.max()) - max(pxs.min(), xs.min())
        narrow = min(pxs.max() - pxs.min(), xs.max() - xs.min()) + 1
        if overlap >= 0.45 * narrow:
            merged[-1] = [np.concatenate([pys, ys]), np.concatenate([pxs, xs])]
        else:
            merged.append([ys, xs])

    # 过滤掉明显过小的污渍碎片
    max_h = max(g[0].max() - g[0].min() + 1 for g in merged)
    return [g for g in merged if g[0].max() - g[0].min() + 1 >= 0.3 * max_h]


def detect_spaces(groups):
    """根据相邻字母的水平间距，返回需要在哪些索引后插入空格。"""
    if len(groups) < 2:
        return set()
    widths = [g[1].max() - g[1].min() + 1 for g in groups]
    gaps = [groups[i + 1][1].min() - groups[i][1].max() for i in range(len(groups) - 1)]
    median_w = float(np.median(widths))
    # 间距大于中位字母宽度的 55% 时判定为单词间的空格
    threshold = max(0.55 * median_w, 8.0)
    return {i for i, gap in enumerate(gaps) if gap > threshold}


def to_emnist(ys, xs):
    """将单个字母笔迹转为 28×28 黑底白字、重心居中的标准格式。"""
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    pad = max(h, w) // 5 + 2
    patch = np.zeros((h + 2 * pad, w + 2 * pad), bool)
    patch[ys - ys.min() + pad, xs - xs.min() + pad] = True

    inner = patch[1:-1, 1:-1]
    interior = inner & patch[:-2, 1:-1] & patch[2:, 1:-1] & patch[1:-1, :-2] & patch[1:-1, 2:]
    perimeter = max(1, int((inner & ~interior).sum()))
    stroke = 2 * patch.sum() / perimeter
    k = int(round(0.11 * max(h, w) - stroke))
    img = Image.fromarray(patch.astype(np.uint8) * 255)
    if k >= 2:
        img = img.filter(ImageFilter.MaxFilter(min(k | 1, 15)))

    arr = np.asarray(img, np.float64)
    r, c = np.nonzero(arr)
    arr = arr[r.min():r.max() + 1, c.min():c.max() + 1]
    h, w = arr.shape
    s = 20 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = Image.fromarray(arr.astype(np.uint8)).resize((nw, nh), LANCZOS)
    canvas = np.zeros((28, 28), np.float32)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top:top + nh, left:left + nw] = np.clip(np.asarray(small, np.float32), 0, 255)

    total = canvas.sum()
    if total > 0:
        cy = (canvas.sum(axis=1) * np.arange(28)).sum() / total
        cx = (canvas.sum(axis=0) * np.arange(28)).sum() / total
        canvas = np.roll(canvas, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))
    return canvas / max(float(canvas.max()), 1e-9)


def save_debug(X):
    strip = np.hstack([np.pad(x.reshape(28, 28), 2, constant_values=0.3) for x in X])
    img = Image.fromarray((strip * 255).astype(np.uint8))
    img.resize((img.width * 5, img.height * 5), NEAREST).save(DEBUG_PATH)


def recognize(params, path):
    gray = open_photo(path)
    ink = ink_map(gray)
    mask = ink > max(otsu(ink), 15)
    if mask.mean() > 0.3:
        print("提示：照片中深色区域较多，可能光线较暗或背景不是白纸，结果可能不准。")
    groups = segment_letters(mask)
    if not groups:
        print("没有在照片中找到英文字母。请用深色笔写在白纸上，字母间不要连笔。")
        return

    space_after = detect_spaces(groups)
    X = np.stack([to_emnist(ys, xs).ravel() for ys, xs in groups])
    probs = predict(params, X)
    save_debug(X)

    chars = []
    for i, p in enumerate(probs):
        idx = int(p.argmax())
        ch = LETTERS[idx]
        chars.append(ch)
        second = int(np.argsort(p)[-2])
        note = "（不太确定）" if p[idx] < 0.5 else ""
        print(f"  第 {i + 1:2d} 个字母：{ch}   置信度 {p[idx]:.1%}   "
              f"第二可能：{LETTERS[second]}（{p[second]:.1%}）{note}")
        if i in space_after:
            chars.append(" ")
            print("  --- [检测到空格] ---")

    print(f"\n识别结果：{''.join(chars)}")
    print(f"网络实际看到的图片已保存到：{DEBUG_PATH}")


# =====================================================================
# 6. 梯度检查
# =====================================================================
def gradient_check(eps=1e-5, l2=1e-3):
    rng = np.random.default_rng(0)
    params = {k: v.astype(np.float64) for k, v in init_params([6, 5, 4, 3], seed=1).items()}
    X = rng.normal(size=(4, 6))
    y = rng.integers(0, 3, 4)
    probs, cache = forward(params, X)
    grads = backward(params, cache, y, l2)
    worst = 0.0
    for k in params:
        numeric = np.zeros_like(params[k])
        for idx in np.ndindex(params[k].shape):
            old = params[k][idx]
            params[k][idx] = old + eps
            plus = loss_fn(params, forward(params, X)[0], y, l2)
            params[k][idx] = old - eps
            minus = loss_fn(params, forward(params, X)[0], y, l2)
            params[k][idx] = old
            numeric[idx] = (plus - minus) / (2 * eps)
        diff = np.linalg.norm(numeric - grads[k]) / (
            np.linalg.norm(numeric) + np.linalg.norm(grads[k]) + 1e-12)
        worst = max(worst, diff)
        print(f"  {k}: 相对误差 {diff:.2e}")
    print("梯度检查通过 ✓" if worst < 1e-6 else "梯度检查未通过，反向传播可能有误。")


# =====================================================================
# 7. 菜单
# =====================================================================
def ask_path():
    raw = input("请输入照片路径（可把照片直接拖进来）：").strip().strip("'\"")
    path = Path(raw.replace("\\ ", " ")).expanduser()
    if not path.is_file():
        print(f"找不到文件：{path}")
        return None
    return path


def run():
    DATA_DIR.mkdir(exist_ok=True)
    params = load_model()
    if params is None:
        print("还没有训练好的英文识别模型，现在开始第一次训练。")
        params = train()
    while True:
        print("\n【照片连续英文单词识别】")
        print("  1 —— 识别一张照片")
        print("  2 —— 重新训练模型")
        print("  3 —— 测试准确率（EMNIST Letters 测试集）")
        print("  4 —— 梯度检查")
        print("  0 —— 返回 / 退出")
        choice = input("请选择：").strip()
        if choice == "1":
            path = ask_path()
            if path:
                try:
                    recognize(params, path)
                except Exception as error:
                    print(f"识别失败：{error}")
        elif choice == "2":
            params = train()
        elif choice == "3":
            _, _, test_x, test_y = load_emnist()
            acc = accuracy(params, test_x.reshape(-1, 784).astype(np.float32) / 255.0, test_y)
            print(f"测试集准确率：{acc:.2%}（共 {len(test_y)} 张）")
        elif choice == "4":
            gradient_check()
        elif choice == "0":
            return
        else:
            print("输入无效。")


if __name__ == "__main__":
    run()
