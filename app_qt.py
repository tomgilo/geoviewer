# -*- coding: utf-8 -*-
"""地学遥感数据查看器 —— 原生 Windows 桌面版（PySide6 + matplotlib）。

替代原 Streamlit 网页版，提供真正的本地窗口（非浏览器）：

- 复用 src/loaders.py（统一读 TIF/NC/HDF/图片，返回 array/transform/crs/nodata）
- 复用 src/processing.py（分类、重投影、写出等纯逻辑）
- 渲染统一走 matplotlib（QtAgg 后端，原生嵌入 PySide6 窗口）
- 支持拖拽文件/图片直接进入（含 PNG/JPG/BMP 普通图片）

功能分 7 个标签页：
  浏览 / 看分区 / 像素块分类 / 坐标系与配准 / 量测&拾取 / 时间动画 / 使用说明

运行：.venv/Scripts/python.exe app_qt.py
"""

from __future__ import annotations

import os
import sys
import json
import math
import time
import atexit
import tempfile
import threading
from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("QtAgg")  # 必须在导入 pyplot 之前；自动使用 PySide6/PyQt 后端
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_cm
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.widgets import RectangleSelector

from pyproj import Geod
from PIL import Image

from PySide6 import QtWidgets
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QTabWidget, QListWidget, QListWidgetItem, QComboBox, QPushButton, QLabel,
    QCheckBox, QLineEdit, QSlider, QSpinBox, QTextBrowser, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox, QDialog, QDialogButtonBox,
    QTextEdit, QGroupBox, QScrollArea, QDoubleSpinBox, QFrame, QSizePolicy,
    QProgressBar, QMenu, QSplitter, QToolButton, QProgressDialog,
)
from PySide6.QtCore import Qt, QTimer, QUrl, QMimeData, QThread, Signal, QSettings, QEventLoop
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont, QColor

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import loaders, processing
from src.loaders import crs_label, open_layer, read_slice
from src.processing import (
    detect_categorical, reclassify_by_thresholds, roi_to_class_mask,
    merge_class_masks, kmeans_classify, export_classification,
    reproject_slice, crs_summary, write_geotiff, resample_to_grid,
)

_GEOD = Geod(ellps="WGS84")

# 栅格计算/时间序列等“计算图层”写出的临时 GeoTIFF：进程退出时统一清理
_RESULT_TEMPS = set()


def _safe_filename(name):
    """把图层名清洗成合法文件名（去掉 Windows 非法字符，保底 noname）。"""
    bad = '<>:"/\\|?*'
    s = "".join("_" if (c in bad or ord(c) < 32) else c for c in str(name)).strip(" .")
    return s or "noname"


@atexit.register
def _cleanup_result_temps():
    for p in list(_RESULT_TEMPS):
        try:
            os.remove(p)
        except OSError:
            pass
    _RESULT_TEMPS.clear()


# ---------------------------------------------------------------------------
# matplotlib 中文字体修复（防止标题/图例/分类标签出现方块乱码）
# ---------------------------------------------------------------------------
def _setup_cjk_font():
    """让 matplotlib 能显示中文。

    默认 rcParams['font.sans-serif'] 以 DejaVu Sans 开头，不含中文字形，
    导致中文文件名 / 分类名在标题与图例中渲染为豆腐块（乱码）。
    这里把可用的中文字体按优先级插到最前，并关闭 unicode_minus 负号问题。
    """
    try:
        import matplotlib.font_manager as fm
        available = {f.name for f in fm.fontManager.ttflist}
        for cand in ("Microsoft YaHei", "SimHei", "Microsoft JhengHei",
                     "DengXian", "Noto Sans CJK SC", "Source Han Sans SC",
                     "SimSun", "sans-serif"):
            if cand in available:
                plt.rcParams["font.sans-serif"] = (
                    [cand] + [f for f in plt.rcParams["font.sans-serif"] if f != cand]
                )
                break
        plt.rcParams["axes.unicode_minus"] = False  # 负号 '−' 用 ASCII '-'
    except Exception:
        pass


_setup_cjk_font()


# ---------------------------------------------------------------------------
# 人性化界面 QSS 主题（专业深色 GIS 风格）
# ---------------------------------------------------------------------------
QSS_DARK = """
QMainWindow, QDialog, QWidget { background: #2b2f36; color: #e8eaed;
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 13px; }
QMenuBar { background: #22262c; color: #e8eaed; border-bottom: 1px solid #3a3f47; }
QMenuBar::item { padding: 5px 12px; background: transparent; border-radius: 4px; }
QMenuBar::item:selected { background: #3d4552; }
QMenu { background: #2b3038; color: #e8eaed; border: 1px solid #454c56; }
QMenu::item { padding: 6px 26px; }
QMenu::item:selected { background: #4a90d9; }
QTabWidget::pane { border: 1px solid #3a3f47; background: #2b2f36; top: -1px; }
QTabBar::tab { background: #22262c; color: #b8bec7; padding: 8px 16px;
    margin-right: 2px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background: #3d4552; color: #ffffff; font-weight: bold; }
QTabBar::tab:hover:!selected { background: #323842; }
QGroupBox { border: 1px solid #454c56; border-radius: 8px; margin-top: 12px;
    padding-top: 8px; font-weight: bold; color: #cfd4db; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
QPushButton { background: #3d4450; color: #e8eaed; border: 1px solid #4d5561;
    border-radius: 6px; padding: 6px 14px; min-height: 20px; }
QPushButton:hover { background: #495262; border-color: #5b6572; }
QPushButton:pressed { background: #323842; }
QPushButton:disabled { background: #2e323a; color: #6b7280; border-color: #3a3f47; }
QPushButton#primary { background: #4a90d9; border-color: #5a9de0; color: #ffffff; font-weight: bold; }
QPushButton#primary:hover { background: #5a9de0; }
QPushButton#danger { background: #a0444a; border-color: #b0525a; color: #ffffff; }
QPushButton#danger:hover { background: #b0525a; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {
    background: #22262c; color: #e8eaed; border: 1px solid #454c56;
    border-radius: 5px; padding: 5px 8px; selection-background-color: #4a90d9; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus {
    border-color: #4a90d9; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background: #2b3038; color: #e8eaed;
    border: 1px solid #454c56; selection-background-color: #4a90d9; }
QListWidget { background: #22262c; color: #e8eaed; border: 1px solid #3a3f47;
    border-radius: 6px; padding: 4px; outline: 0; }
QListWidget::item { padding: 7px 9px; border-radius: 4px; margin: 1px 0; }
QListWidget::item:selected { background: #4a90d9; color: #ffffff; }
QListWidget::item:hover:!selected { background: #323842; }
QTableWidget { background: #22262c; color: #e8eaed; gridline-color: #3a3f47;
    border: 1px solid #3a3f47; border-radius: 6px; }
QTableWidget::item { padding: 4px; }
QHeaderView::section { background: #323842; color: #cfd4db; padding: 6px;
    border: none; border-right: 1px solid #3a3f47; border-bottom: 1px solid #3a3f47; }
QCheckBox { spacing: 7px; color: #e8eaed; }
QCheckBox::indicator { width: 17px; height: 17px; border-radius: 4px;
    border: 1px solid #565d68; background: #22262c; }
QCheckBox::indicator:checked { background: #4a90d9; border-color: #4a90d9; }
QSlider::groove:horizontal { height: 6px; background: #22262c;
    border-radius: 3px; border: 1px solid #3a3f47; }
QSlider::handle:horizontal { width: 16px; height: 16px; margin: -6px 0;
    border-radius: 8px; background: #4a90d9; }
QSlider::handle:horizontal:hover { background: #6aa5e3; }
QProgressBar { background: #22262c; border: 1px solid #3a3f47; border-radius: 6px;
    height: 16px; text-align: center; color: #cfd4db; }
QProgressBar::chunk { background: #4a90d9; border-radius: 5px; }
QTextBrowser { background: #22262c; color: #dfe3e8; border: 1px solid #3a3f47;
    border-radius: 6px; padding: 8px; }
QScrollBar:vertical { background: #2b2f36; width: 11px; margin: 0; }
QScrollBar::handle:vertical { background: #4a505c; min-height: 26px; border-radius: 5px; }
QScrollBar::handle:vertical:hover { background: #5b6472; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #2b2f36; height: 11px; margin: 0; }
QScrollBar::handle:horizontal { background: #4a505c; min-width: 26px; border-radius: 5px; }
QScrollBar::handle:horizontal:hover { background: #5b6472; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QStatusBar { background: #22262c; color: #9aa0a8; border-top: 1px solid #3a3f47; }
QToolTip { background: #3a3f47; color: #e8eaed; border: 1px solid #4d5561; padding: 4px 8px; }
"""

QSS_LIGHT = ""  # 浅色：使用系统默认（保持原生观感）

# 常用色图（与 matplotlib 一致）
COMMON_COLORMAPS = [
    "viridis", "plasma", "inferno", "magma", "turbo",
    "Spectral_r", "RdYlBu_r", "RdYlGn", "YlGnBu", "Blues",
    "Greens", "Reds", "BrBG", "RdBu_r", "PiYG", "coolwarm",
    "jet", "terrain", "gist_earth", "gray",
]

# 分类离散色板（hex）
CATEGORICAL_PALETTE = [
    "#d7191c", "#fdae61", "#ffd117", "#a6d96a", "#1a9641",
    "#66bd63", "#abdda4", "#2c7bb6", "#f46d43", "#9e0142",
    "#5e4fa2", "#3288bd", "#fee08b", "#66c2a5", "#e6f598",
]


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _basename(path):
    return path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _mpl_cmap(name):
    try:
        return plt.get_cmap(name)
    except Exception:
        return plt.get_cmap("viridis")


def _extent_from(transform, height, width):
    """rasterio Affine -> matplotlib imshow extent [left, right, bottom, top]。"""
    left = float(transform.c)
    top = float(transform.f)
    right = left + width * float(transform.a)
    bottom = top + height * float(transform.e)
    return [left, right, bottom, top]


def _safe_index(lst, val):
    try:
        return lst.index(val)
    except Exception:
        return 0


def _geo_length(coords, crs):
    """折线路径总长度（米）。地理系用测地线，投影系按平面（假设米）。"""
    if len(coords) < 2:
        return 0.0
    if crs is not None and getattr(crs, "is_geographic", False):
        tot = 0.0
        for i in range(len(coords) - 1):
            _, _, d = _GEOD.inv(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1])
            tot += d
        return tot
    tot = 0.0
    for i in range(len(coords) - 1):
        tot += math.hypot(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1])
    return tot


def _geo_area(coords, crs):
    """多边形面积（平方米）。地理系用测地线，投影系用 shoelace（假设米）。"""
    if len(coords) < 3:
        return 0.0
    if crs is not None and getattr(crs, "is_geographic", False):
        lons = [p[0] for p in coords]
        lats = [p[1] for p in coords]
        area, _ = _GEOD.polygon_area_perimeter(lons, lats)
        return abs(area)
    s = 0.0
    for i in range(len(coords)):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % len(coords)]
        s += x1 * y2 - x2 * y1
    return abs(s / 2.0)


def _fmt_length(m):
    """距离自动单位：>= 10000 m 用 km，否则 m（亚米级保留 2 位小数）。"""
    if m is None or not np.isfinite(m):
        return "—"
    if m >= 10000:
        return f"{m / 1000:,.2f} km"
    if m >= 1:
        return f"{m:,.1f} m"
    return f"{m:,.2f} m"


def _fmt_area(a):
    """面积自动单位：>= 1e6 m² 用 km²；>= 1e4 m² 用公顷；否则 m²。"""
    if a is None or not np.isfinite(a):
        return "—"
    if a >= 1e6:
        return f"{a / 1e6:,.2f} km²"
    if a >= 1e4:
        return f"{a / 1e4:,.2f} 公顷"
    return f"{a:,.1f} m²"


def _value_at(arr, transform, x, y):
    """按坐标反算行列号读取栅格值（NaN/越界返回 None）。"""
    if transform is None:
        return None
    try:
        col, row = (~transform) * (x, y)
    except Exception:
        return None
    r, c = int(round(row)), int(round(col))
    if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
        v = arr[r, c]
        return None if not np.isfinite(v) else float(v)
    return None


def _array_to_rgba(arr, cmap_name, cat_mode=False, class_values=None, class_colors=None):
    """2D 数组 -> RGBA(uint8)，用于图层叠加混合。分类图按离散色板着色。"""
    d = np.asarray(arr, dtype=np.float32)
    if cat_mode and class_values:
        palette = class_colors or CATEGORICAL_PALETTE
        rgb = np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)
        for i, v in enumerate(class_values):
            col = _hex_to_rgb(palette[i % len(palette)])
            rgb[d == v] = col
        a = np.isfinite(d).astype(np.uint8) * 255
        return np.dstack([rgb, a])
    finite = d[np.isfinite(d)]
    if finite.size:
        lo, hi = np.nanpercentile(finite, [2, 98])
    else:
        lo, hi = 0.0, 1.0
    if hi <= lo:
        hi = lo + 1e-9
    norm = np.clip((d - lo) / (hi - lo), 0, 1)
    cmap = _mpl_cmap(cmap_name)
    rgba = cmap(norm)
    rgba[~np.isfinite(d)] = 0
    return (rgba * 255).astype(np.uint8)


def _composite_rgba(layers_rgba_alpha, dh, dw):
    """标准 over 算子 alpha 混合多图层 RGBA。layers_rgba_alpha: list[(rgba, alpha)]。"""
    out_rgb = np.zeros((dh, dw, 3), dtype=np.float64)
    out_a = np.zeros((dh, dw), dtype=np.float64)
    for rgba, alpha in layers_rgba_alpha:
        sa = (rgba[..., 3].astype(np.float64) / 255.0) * alpha
        srgb = rgba[..., :3].astype(np.float64)
        new_a = sa + out_a * (1 - sa)
        denom = np.where(new_a > 0, new_a, 1.0)
        for c in range(3):
            out_rgb[..., c] = (srgb[..., c] * sa + out_rgb[..., c] * out_a * (1 - sa)) / denom
        out_a = new_a
    out = np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8),
                     np.clip(out_a * 255, 0, 255).astype(np.uint8)])
    return out


# ---------------------------------------------------------------------------
# 渲染到 matplotlib axes
# ---------------------------------------------------------------------------
class _LoadWorker(QThread):
    """后台加载栅格数据，避免大文件阻塞 UI。"""
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            layer = open_layer(self.path)
            self.finished_ok.emit(layer)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


def _clear_colorbars(fig):
    """移除 Figure 上所有 colorbar 及其专属 axes（防止重复叠加导致图例堆叠）。

    同时清空各 Axes 的 _colorbars 注册表，避免反复重绘时该列表无限增长
    （colorbar.make_axes 每次都会 append，delaxes 不会清理它）。
    """
    for cax in list(getattr(fig, "_geoviewer_cbars", [])):
        try:
            fig.delaxes(cax)
        except Exception:
            pass
    fig._geoviewer_cbars = []
    for ax in fig.axes:
        if ax is not None:
            try:
                ax._colorbars = []
            except Exception:
                pass


def _restore_ax_position(ax):
    """渲染前把 axes 还原为初始全幅位置。

    原因：fig.colorbar(im, ax=ax) 会永久压缩 ax 的位置（用 which='both'），
    且会改写 _originalPosition。若每次重绘不还原，连续切换图层时 ax 会被反复
    向左压缩、越缩越小（"图像往左飘/变小"现象）。在 MapView.__init__ 里已记录
    初始全幅位置，这里每帧渲染前还原一次即可。

    注意：orig 存为普通元组（非 Bbox），还原时用 list 重建 Bbox。因为
    matplotlib 的 Bbox.set 会共享底层 _points 数组，若直接传 Bbox，
    apply_aspect() 原地改写 _points 会连带污染存储的"原始"位置，导致再次累积压缩。
    """
    orig = getattr(ax, "_geoviewer_orig_pos", None)
    if orig is not None:
        ax.set_position(list(orig))


def _imshow_arr(ax, arr, extent, vmin=None, vmax=None, cmap="viridis",
                colorbar=True, title="", crs=None):
    _restore_ax_position(ax)   # 还原全幅位置，避免 colorbar 反复压缩导致漂移/缩小
    ax.clear()
    # 先清掉旧的 colorbar axes，否则切变量/重绘会越叠越多
    _clear_colorbars(ax.figure)
    if arr is None or not np.isfinite(arr).any():
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        return None
    a = np.where(np.isfinite(arr), arr, np.nan)
    if vmin is None or vmax is None:
        f = a[np.isfinite(a)]
        lo = float(np.nanpercentile(f, 2)) if f.size else 0.0
        hi = float(np.nanpercentile(f, 98)) if f.size else 1.0
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    if vmax <= vmin:
        vmax = vmin + 1e-9
    asp = _geo_aspect(extent, crs)
    if extent is None:
        im = ax.imshow(a, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax,
                       aspect="auto" if asp is None else asp)
    else:
        im = ax.imshow(a, extent=extent, origin="upper", cmap=cmap,
                       vmin=vmin, vmax=vmax,
                       aspect="auto" if asp is None else asp)
    # 地理校正用 datalim：保持 axes 框位置固定（不重排盒子，避免反复重绘累积漂移/
    # 缩小），通过扩展数据范围（四周留白）来满足纬度方向比例，图像本身比例正确。
    if asp is not None:
        ax.set_aspect(asp, adjustable="datalim")
    if colorbar:
        # use_gridspec=False：用 figure 坐标系的 make_axes 分配 colorbar，
        # 避免 make_axes_gridspec 每次把主 axes 的 subplotspec 再嵌套一层、
        # 反复切换图层时主图框被持续向左压缩变小（"图像往左飘/变小"根因）。
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                                use_gridspec=False)
        ax.figure._geoviewer_cbars = [cb.ax]  # 记录，下次清理
    ax.set_title(title)
    return im


def _imshow_categorical(ax, arr, class_values, labels, extent, title="", crs=None):
    """唯一值分类图：离散着色 + 右侧图例。"""
    _restore_ax_position(ax)
    ax.clear()
    # 清掉旧 colorbar：从连续图切到分类图时，残留 colorbar 会与本图 legend 重叠
    _clear_colorbars(ax.figure)
    K = len(class_values)
    if K == 0 or arr is None:
        ax.set_title(title)
        return
    palette = (CATEGORICAL_PALETTE * ((K // len(CATEGORICAL_PALETTE)) + 1))[:K]
    cmap = ListedColormap([palette[i] for i in range(K)])
    val_to_idx = {float(v): i for i, v in enumerate(class_values)}
    rec = np.full(arr.shape, np.nan, dtype=np.float32)
    for v, idx in val_to_idx.items():
        rec[arr == v] = idx
    asp = _geo_aspect(extent, crs)
    if extent is None:
        im = ax.imshow(rec, origin="upper", cmap=cmap, vmin=-0.5, vmax=K - 0.5,
                       aspect="auto" if asp is None else asp)
    else:
        im = ax.imshow(rec, extent=extent, origin="upper", cmap=cmap,
                       vmin=-0.5, vmax=K - 0.5,
                       aspect="auto" if asp is None else asp)
    # 地理校正用 datalim：保持 axes 框位置固定，避免反复重绘累积漂移/缩小。
    if asp is not None:
        ax.set_aspect(asp, adjustable="datalim")
    ax.set_title(title)
    handles = [Patch(facecolor=palette[i], label=f"{class_values[i]:g}：{labels[i]}") for i in range(K)]
    # 类别多时自动多列排列 + 缩小字号，避免图例占满画面
    ncol = 1 if K <= 10 else (2 if K <= 25 else 3)
    fs = 8 if K <= 15 else (7 if K <= 30 else 6)
    ax.legend(handles=handles, loc="upper right", fontsize=fs, framealpha=0.9,
              title=f"分类（{K}）", borderaxespad=0.0, ncol=ncol)


def _imshow_discrete(ax, class_arr, labels, extent, title="", crs=None):
    """分区/分类结果离散着色 + 图例。

    类别码从 1 开始、0 为背景/缺失：先把出现的非零类别重映射为 0..K-1，
    0 变 NaN 不绘制，保证图例色块与图面颜色一一对应（避免 1-based 码导致
    图例整体错位、多出一个不存在的类别）。
    """
    _restore_ax_position(ax)
    ax.clear()
    _clear_colorbars(ax.figure)  # 同上，防止旧 colorbar 与 legend 重叠
    arr = np.asarray(class_arr)
    vals = sorted({float(v) for v in np.unique(arr) if np.isfinite(v) and v != 0})
    K = len(vals)
    if K == 0:
        ax.set_title(title)
        return
    palette = (CATEGORICAL_PALETTE * ((K // len(CATEGORICAL_PALETTE)) + 1))[:K]
    cmap = ListedColormap(palette)
    rec = np.full(arr.shape, np.nan, dtype=np.float32)
    for i, v in enumerate(vals):
        rec[arr == v] = i
    asp = _geo_aspect(extent, crs)
    if extent is None:
        ax.imshow(rec, origin="upper", cmap=cmap, vmin=-0.5, vmax=K - 0.5,
                  aspect="auto" if asp is None else asp)
    else:
        ax.imshow(rec, extent=extent, origin="upper", cmap=cmap,
                  vmin=-0.5, vmax=K - 0.5,
                  aspect="auto" if asp is None else asp)
    # 地理校正用 datalim：保持 axes 框位置固定，避免反复重绘累积漂移/缩小。
    if asp is not None:
        ax.set_aspect(asp, adjustable="datalim")
    ax.set_title(title)
    handles = [Patch(facecolor=palette[i],
                     label=labels[i] if i < len(labels) else f"类别 {vals[i]:g}")
               for i in range(K)]
    # 类别多时自动多列排列 + 缩小字号，避免图例占满画面
    ncol = 1 if K <= 10 else (2 if K <= 25 else 3)
    fs = 8 if K <= 15 else (7 if K <= 30 else 6)
    ax.legend(handles=handles, loc="upper right", fontsize=fs, framealpha=0.9,
              title=f"类别（{K}）", borderaxespad=0.0, ncol=ncol)


def _stretch_channel(a, pct=(2, 98)):
    """单通道按 2–98 分位线性拉伸到 uint8（NaN/缺失掩为 0）。"""
    a = np.asarray(a, dtype=np.float32)
    f = a[np.isfinite(a)]
    if f.size == 0:
        return np.zeros(a.shape, dtype=np.uint8)
    lo, hi = np.percentile(f, pct)
    if hi <= lo:
        hi = lo + 1e-9
    out = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    out[~np.isfinite(a)] = 0.0
    return (out * 255.0 + 0.5).astype(np.uint8)


def _rgb_composite(r, g, b, pct=(2, 98)):
    """三通道各自分位拉伸后拼成 (H, W, 3) uint8 真彩色图。"""
    return np.dstack([_stretch_channel(r, pct),
                      _stretch_channel(g, pct),
                      _stretch_channel(b, pct)])


def _write_rgb_tif(out_path, rgb, transform, crs):
    """把 (H, W, 3) uint8 真彩色数组写成 3 波段 GeoTIFF。"""
    import rasterio

    profile = {
        "driver": "GTiff", "height": rgb.shape[0], "width": rgb.shape[1],
        "count": 3, "dtype": "uint8", "crs": crs, "transform": transform,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(rgb.transpose(2, 0, 1))
    return out_path


def _imshow_rgb(ax, rgb, extent, title="", crs=None):
    """显示真彩色合成图（RGB uint8，无 colorbar）。"""
    _restore_ax_position(ax)
    ax.clear()
    _clear_colorbars(ax.figure)
    asp = _geo_aspect(extent, crs)
    if extent is None:
        ax.imshow(rgb, origin="upper", aspect="auto" if asp is None else asp)
    else:
        ax.imshow(rgb, extent=extent, origin="upper",
                  aspect="auto" if asp is None else asp)
    if asp is not None:
        ax.set_aspect(asp, adjustable="datalim")
    ax.set_title(title)


# ---------------------------------------------------------------------------
# 画布封装（每个 tab 用一份）
# ---------------------------------------------------------------------------
class MapView(QWidget):
    def __init__(self, title="", with_toolbar=True):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.fig = plt.Figure(figsize=(6, 5))
        self.ax = self.fig.add_subplot(111)
        # 记录初始全幅位置（普通元组，非 Bbox），供 _restore_ax_position 在每次
        # 重绘前还原，避免 colorbar 反复压缩 axes 造成图像漂移/缩小。
        self.ax._geoviewer_orig_pos = tuple(self.ax.get_position(original=True).bounds)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(200)  # 折叠/拖小工具区时仍能看清图
        if with_toolbar:
            self.toolbar = NavigationToolbar(self.canvas, self)
            layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        self._pick_points = []  # [(x,y), ...]
        self._pick_cb = None
        # 鼠标滚轮以光标为中心缩放主图（matplotlib Qt 后端把 wheel 转成 scroll_event）
        self.canvas.mpl_connect("scroll_event", self._on_scroll)

    def _on_scroll(self, event):
        ax = event.inaxes
        if ax is not self.ax or event.xdata is None or event.ydata is None:
            return
        if not event.step:
            return
        k = 0.82 if event.step > 0 else 1.0 / 0.82
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        cx, cy = float(event.xdata), float(event.ydata)
        ax.set_xlim(cx - (cx - x0) * k, cx + (x1 - cx) * k)
        ax.set_ylim(cy - (cy - y0) * k, cy + (y1 - cy) * k)
        self.canvas.draw_idle()

    def draw(self):
        self.canvas.draw_idle()

    def clear_ax(self):
        self.ax.clear()
        self.draw()

    def connect_pick(self, callback):
        """点击画布触发 callback(x, y)。"""
        self._pick_cb = callback

        def _on_click(event):
            if event.xdata is None or event.ydata is None:
                return
            if self._pick_cb is not None:
                self._pick_cb(event.xdata, event.ydata)

        self.canvas.mpl_connect("button_press_event", _on_click)


def _extent(transform, arr):
    return _extent_from(transform, arr.shape[0], arr.shape[1]) \
        if transform is not None else None


def _geo_aspect(extent, crs):
    """地理坐标系下按纬度校正显示纵横比，避免等经纬度跨度被横向拉伸。

    返回 matplotlib 的 aspect 值（y 轴单位 / x 轴单位 的屏幕比例），或 None
    （交由 imshow 默认 'auto'，即不校正）：
      - 投影坐标系（米等）：返回 None（1:1 物理等距，无需校正）。
      - 地理坐标系（度，crs 明确为地理系）：aspect = 1 / cos(中心纬度)。这样
        屏幕上的 1°纬度视觉长度 = 1°经度 / cos(纬度)，与真实地表距离比例一致，
        例如 28–30°N、98–100°E 各跨 2° 时，南北向比东西向长 1/cos(29°)≈1.14 倍。
    说明：仅当 crs 明确为地理坐标系时校正。普通图片(crs=None)与投影 TIF 不校正，
    避免把像素图或投影坐标误判为经纬度而引入新的形变。
    """
    if extent is None or len(extent) < 4:
        return None
    left, right, bottom, top = extent
    if not (crs is not None and getattr(crs, "is_geographic", False)):
        return None
    if not (right > left and top > bottom):
        return None
    lat_center = (bottom + top) / 2.0
    clat = math.cos(math.radians(lat_center))
    if clat < 1e-3:
        clat = 1e-3  # 极地保护，避免 aspect 爆炸
    return 1.0 / clat


class CollapsibleBox(QWidget):
    """可折叠容器：点击标题（▶/▼）展开或收起内容，让参数区不再挤压图像区。"""

    def __init__(self, title="", expanded=True):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.toggle_btn = QToolButton()
        self.toggle_btn.setText(title)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setStyleSheet(
            "QToolButton{border:none;font-weight:bold;color:#cfd4db;padding:3px;text-align:left;}"
            "QToolButton:hover{color:#ffffff;}")
        self.toggle_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_btn.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle_btn.toggled.connect(self._on_toggle)
        lay.addWidget(self.toggle_btn)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 0, 4, 4)
        self.body_layout.setSpacing(5)
        self.body.setVisible(expanded)
        lay.addWidget(self.body)

    def _on_toggle(self, checked):
        self.body.setVisible(checked)
        self.toggle_btn.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GeoViewer · 地学遥感数据查看器")
        self.resize(1360, 840)
        self.setMinimumSize(1080, 680)
        self.states = []  # 图层状态列表
        self.next_id = 1
        self._dirty = False  # 工程是否有未保存的修改（关闭时据此提示保存）
        self._hover_rgb = None
        self.roi = {"boxes": {}, "class_id": 1, "class_names": {1: "类别 1"}}
        self._recent = []  # 最近打开的文件路径
        self._dark = True  # 默认深色（人性化护眼，可切换）
        self._settings = QSettings("GeoViewer", "GeoViewer")
        self._build_ui()
        self._restore_layout()

    # ---- UI 骨架 ----
    def _build_ui(self):
        menubar = self.menuBar()
        fmenu = menubar.addMenu("文件(&F)")
        open_act = fmenu.addAction("打开文件...  (Ctrl+O)")
        open_act.setShortcut("Ctrl+O")
        open_act.triggered.connect(self.open_file)
        self._recent_menu = fmenu.addMenu("最近打开")
        fmenu.addSeparator()
        save_proj = fmenu.addAction("保存工程...  (Ctrl+S)")
        save_proj.setShortcut("Ctrl+S")
        save_proj.triggered.connect(self._save_project)
        load_proj = fmenu.addAction("加载工程...  (Ctrl+L)")
        load_proj.setShortcut("Ctrl+L")
        load_proj.triggered.connect(self._load_project)
        fmenu.addSeparator()
        quit_act = fmenu.addAction("退出  (Ctrl+Q)")
        quit_act.setShortcut("Ctrl+Q")
        quit_act.triggered.connect(self.close)

        vmenu = menubar.addMenu("视图(&V)")
        self._theme_act = vmenu.addAction("切换为浅色主题")
        self._theme_act.triggered.connect(self._toggle_theme)
        vmenu.addSeparator()
        fit_act = vmenu.addAction("重置视图  (回到全图)")
        fit_act.setShortcut("Ctrl+R")
        fit_act.triggered.connect(self.browse_go)

        hmenu = menubar.addMenu("帮助(&H)")
        help_act = hmenu.addAction("使用说明  (F1)")
        help_act.setShortcut("F1")
        help_act.triggered.connect(lambda: self.tabs.setCurrentIndex(12))
        about_act = hmenu.addAction("关于 GeoViewer")
        about_act.triggered.connect(self._show_about)

        central = QWidget()
        self.setCentralWidget(central)
        hlayout = QHBoxLayout(central)
        hlayout.setContentsMargins(8, 8, 8, 8)
        hlayout.setSpacing(8)

        # 左侧图层面板（放入可拖动的 Splitter，用户可调宽度）
        left = QWidget()
        left.setObjectName("leftPanel")
        left.setMinimumWidth(230)
        left.setMaximumWidth(460)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(8, 8, 8, 8)
        lv.setSpacing(6)

        title = QLabel("图 层")
        tf = QFont(); tf.setPointSize(13); tf.setBold(True)
        title.setFont(tf)
        lv.addWidget(title)

        self.open_btn = QPushButton("＋ 打开文件…")
        self.open_btn.setObjectName("primary")
        self.open_btn.setToolTip("打开 TIF / NC / HDF / 图片（Ctrl+O）")
        self.open_btn.clicked.connect(self.open_file)
        lv.addWidget(self.open_btn)

        self.listw = QListWidget()
        self.listw.setToolTip("已加载的图层；勾选控制可见性，右键可移除")
        self.listw.currentRowChanged.connect(lambda r: self._on_list_selected(r))
        self.listw.itemChanged.connect(self._on_layer_visibility)
        self.listw.setContextMenuPolicy(Qt.CustomContextMenu)
        self.listw.customContextMenuRequested.connect(self._layer_context_menu)
        lv.addWidget(self.listw, 1)

        row = QHBoxLayout()
        self.up_btn = QPushButton("↑")
        self.up_btn.setToolTip("上移图层（调整叠加顺序）")
        self.up_btn.clicked.connect(lambda: self._move_layer(-1))
        row.addWidget(self.up_btn)
        self.down_btn = QPushButton("↓")
        self.down_btn.setToolTip("下移图层")
        self.down_btn.clicked.connect(lambda: self._move_layer(1))
        row.addWidget(self.down_btn)
        self.del_btn = QPushButton("移除")
        self.del_btn.setToolTip("移除选中图层")
        self.del_btn.clicked.connect(self.remove_selected)
        row.addWidget(self.del_btn, 1)
        self.clear_btn = QPushButton("清空")
        self.clear_btn.setObjectName("danger")
        self.clear_btn.setToolTip("移除全部图层")
        self.clear_btn.clicked.connect(self.clear_all)
        row.addWidget(self.clear_btn)
        lv.addLayout(row)

        self.status_label = QLabel("💡 可直接把文件/图片拖入窗口")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color:#8a9099; font-size:12px; padding:4px 2px;")
        lv.addWidget(self.status_label)

        # 右侧标签页
        self.tabs = QTabWidget()
        self._build_browse_tab()
        self._build_zone_tab()
        self._build_classify_tab()
        self._build_crs_tab()
        self._build_measure_tab()
        self._build_anim_tab()
        self._build_calc_tab()
        self._build_clip_tab()
        self._build_ts_tab()
        self._build_ncslice_tab()
        self._build_swipe_tab()
        self._build_transect_tab()
        self._build_help_tab()

        # 右侧：左侧分组导航栏 + 内容区（隐藏 tab 栏，用导航栏切换）
        right = QWidget()
        right_layout = QHBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        self.nav_list = QListWidget()
        self.nav_list.setFixedWidth(140)
        self.nav_list.setFrameShape(QFrame.NoFrame)
        self.nav_list.setSpacing(2)
        right_layout.addWidget(self.nav_list)
        right_layout.addWidget(self.tabs, 1)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(left)
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setCollapsible(1, False)
        self.splitter.setSizes([280, 1220])
        hlayout.addWidget(self.splitter)

        self.setAcceptDrops(True)
        self.tabs.tabBar().hide()  # 隐藏顶部 tab 栏，改用左侧导航
        self._build_nav()
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.statusBar().showMessage("就绪 ｜ 文件 → 打开，或直接拖拽文件到窗口")
        self._apply_theme()
        self._refresh_recent_menu()
        self._refresh_layer_combos()  # 初始化各图层下拉与动画提示（空工程占位）

    # ---- 左侧分组导航栏 ----
    def _build_nav(self):
        self.nav_list.clear()
        self._nav_to_tab = {}
        # (分组名, [tab索引...])，分组名 None 表示无分组
        groups = [
            (None, [0]),
            ("分析", [1, 2, 6, 7, 8, 10, 11]),
            ("工具", [3, 4, 5, 9]),
            ("帮助", [12]),
        ]
        row = 0
        for group_name, tab_indices in groups:
            if group_name:
                sep = QListWidgetItem(f"  {group_name}")
                sep.setFlags(Qt.NoItemFlags)
                sep.setForeground(QColor("#6B7280"))
                f = sep.font()
                f.setBold(True)
                f.setPointSize(9)
                sep.setFont(f)
                self.nav_list.addItem(sep)
                row += 1
            for ti in tab_indices:
                text = self.tabs.tabText(ti)
                item = QListWidgetItem(f"  {text}")
                self.nav_list.addItem(item)
                self._nav_to_tab[row] = ti
                row += 1
        self.nav_list.currentRowChanged.connect(self._on_nav_changed)
        self.nav_list.setCurrentRow(0)  # 默认选中浏览

    def _on_nav_changed(self, nav_row):
        ti = self._nav_to_tab.get(nav_row)
        if ti is not None:
            self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(ti)
            self.tabs.blockSignals(False)
            self._on_tab_changed(ti)

    # ---- 启动自动恢复上次工程 ----
    def _auto_restore_project(self):
        last = self._settings.value("last_project", "")
        if last and os.path.isfile(last):
            self._load_project_path(last, silent=True)
            self.statusBar().showMessage(f"已恢复上次工程：{os.path.basename(last)}", 4000)

    # ---- 面板宽度记忆 ----
    def _save_layout(self):
        if hasattr(self, "splitter"):
            self._settings.setValue("splitter_state", bytes(self.splitter.saveState()))

    def _restore_layout(self):
        state = self._settings.value("splitter_state")
        if state and hasattr(self, "splitter"):
            try:
                self.splitter.restoreState(state)
            except Exception:
                pass

    def closeEvent(self, event):
        self._save_layout()
        # 仅在工程有未保存修改时提醒；仅打开查看未改动则直接关闭
        if self.states and getattr(self, "_dirty", False):
            reply = QMessageBox.question(
                self, "保存工程", "当前工程有未保存的修改，是否保存？",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                QMessageBox.Yes)
            if reply == QMessageBox.Cancel:
                event.ignore()
                return
            if reply == QMessageBox.Yes:
                if not self._save_project():
                    # 用户在保存对话框点了取消，阻止关闭
                    event.ignore()
                    return
        event.accept()

    # ---- 主题 ----
    def _apply_theme(self):
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(QSS_DARK if self._dark else QSS_LIGHT)

    def _toggle_theme(self):
        self._dark = not self._dark
        self._apply_theme()
        self._theme_act.setText("切换为浅色主题" if self._dark else "切换为深色主题")
        self.statusBar().showMessage("已切换为" + ("深色主题" if self._dark else "浅色主题"), 3000)

    # ---- 最近打开 ----
    def _remember_recent(self, path):
        if path in self._recent:
            self._recent.remove(path)
        self._recent.insert(0, path)
        del self._recent[8:]
        self._refresh_recent_menu()

    def _refresh_recent_menu(self):
        self._recent_menu.clear()
        if not self._recent:
            self._recent_menu.addAction("（空）").setEnabled(False)
            return
        for p in self._recent:
            act = self._recent_menu.addAction(os.path.basename(p))
            act.setToolTip(p)
            act.triggered.connect(lambda _=False, q=p: self.add_layer(q))

    # ---- 图层右键菜单 ----
    def _layer_context_menu(self, pos):
        row = self.listw.currentRow()
        if row < 0:
            return
        m = QMenu(self)
        rm = m.addAction("移除该图层")
        rm.triggered.connect(self.remove_selected)
        m.exec(self.listw.mapToGlobal(pos))

    def _show_about(self):
        QMessageBox.about(self, "关于 GeoViewer",
                          "<b>GeoViewer · 地学遥感数据查看器</b><br><br>"
                          "本地 Windows 桌面程序（PySide6 + matplotlib）<br>"
                          "支持 GeoTIFF / NetCDF / HDF / 普通图片<br><br>"
                          "浏览 · 分区 · 分类 · 配准 · 量测 · 时间动画")

    # ---- 拖拽 ----
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        added = 0
        for u in urls:
            path = u.toLocalFile()
            if path and os.path.isfile(path):
                if self.add_layer(path):
                    added += 1
        if added:
            self.statusBar().showMessage(f"已通过拖拽添加 {added} 个图层。")
        event.acceptProposedAction()

    # ---- 图层管理 ----
    def _make_state(self, layer):
        stt = {
            "id": self.next_id, "layer": layer, "kind": layer.kind, "name": layer.name,
            "crs_label": crs_label(layer.crs), "crs": layer.crs,
            "colormap": "viridis", "auto_stretch": True,
            "vmin": None, "vmax": None, "sel": {},
            "cat_mode": False, "cat_labels": {},
            "visible": True,
        }
        self.next_id += 1
        if layer.kind == "tif":
            stt["sel"] = {"band": 1}
            stt["bands"] = layer.bands
            # 多波段（>=3）可切换 R/G/B 真彩色合成显示
            stt["rgb"] = False
            stt["rgb_bands"] = [1, 2, 3] if len(layer.bands) >= 3 else [1, 1, 1]
        elif layer.kind == "nc":
            v0 = layer.variables[0] if layer.variables else None
            stt["sel"] = {"variable": v0,
                          "t": 0 if getattr(layer, "time_labels", None) else None,
                          "extra": {}}
            stt["variables"] = layer.variables
            stt["time_labels"] = getattr(layer, "time_labels", []) or []
            stt["extra_dims"] = layer.extra_dims
        elif layer.kind == "hdf":
            s0 = layer.sds_list[0] if layer.sds_list else None
            stt["sel"] = {"sds": s0}
            stt["sds"] = layer.sds_list
        return stt

    def open_file(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "打开数据", "",
            "地学数据 (*.tif *.tiff *.nc *.hdf *.h4 *.h5 *.hdf5 *.he5 *.png *.jpg *.jpeg *.bmp);;矢量边界 (*.shp *.geojson *.gpkg *.json);;所有文件 (*.*)",
        )
        added = 0
        for p in paths:
            if p and os.path.isfile(p) and self.add_layer(p):
                added += 1
        if added:
            self.statusBar().showMessage(f"已打开 {added} 个文件。")

    def add_layer(self, path, display_name=None, computed=False):
        # 矢量文件（shp/geojson/gpkg）作为边界叠加层加载，不走栅格 open_layer
        ext = os.path.splitext(path)[1].lower()
        if ext in (".shp", ".geojson", ".gpkg", ".json"):
            return self._add_boundary(path)
        # 后台线程加载，显示进度对话框
        progress = QProgressDialog(f"正在加载：{os.path.basename(path)}", "取消", 0, 0, self)
        progress.setWindowTitle("加载数据")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(300)
        result = {}
        loop = QEventLoop()
        worker = _LoadWorker(path)

        def _on_ok(layer):
            result["layer"] = layer
            try:
                progress.canceled.disconnect()
            except Exception:
                pass
            loop.quit()

        def _on_fail(err):
            result["error"] = err
            loop.quit()

        def _on_cancel():
            if "layer" in result:
                return  # 已成功，忽略误触发的取消
            worker.requestInterruption()
            result["cancelled"] = True
            loop.quit()

        worker.finished_ok.connect(_on_ok)
        worker.failed.connect(_on_fail)
        progress.canceled.connect(_on_cancel)
        # 延迟启动，确保 loop.exec() 先运行，避免信号竞态丢失
        QTimer.singleShot(0, worker.start)
        loop.exec()
        progress.close()
        # 优先判断成功（避免 offscreen 下 QProgressDialog 误触发 canceled）
        if "layer" in result:
            pass
        elif "cancelled" in result:
            return False
        elif "error" in result:
            QMessageBox.critical(self, "打开失败", f"{path}\n\n{result['error']}")
            return False
        else:
            return False
        layer = result["layer"]
        if display_name:
            layer.name = display_name
        stt = self._make_state(layer)
        if computed:
            stt["computed"] = True
        self.states.append(stt)
        item = QListWidgetItem(f"[{stt['kind'].upper()}] {stt['name']}\n{stt['crs_label']}")
        item.setData(Qt.UserRole, stt["id"])
        item.setToolTip(path)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked)
        self.listw.addItem(item)
        # 先重建各下拉（保留原选择），再显式激活新图层：
        # 若反过来先 setCurrentRow 再刷新下拉，下拉会被重置到第 0 项，
        # 接着 browse_go 又把 browse_state 对回第 0 项 → 新加载的图层不显示。
        self._refresh_layer_combos()
        if not computed:
            self._remember_recent(path)
        self._dirty = True
        self._activate_layer_row(len(self.states) - 1)
        self.statusBar().showMessage(f"已加载：{stt['name']}", 4000)
        return True

    def _on_layer_visibility(self, item):
        sid = item.data(Qt.UserRole)
        for stt in self.states:
            if stt["id"] == sid:
                stt["visible"] = (item.checkState() == Qt.Checked)
                break
        self._dirty = True
        self.browse_go()

    def _activate_layer_row(self, row):
        """选中指定行并同步浏览下拉/渲染（不依赖 Qt 的行变化信号是否触发）。"""
        if not (0 <= row < len(self.states)):
            return
        self.listw.blockSignals(True)
        self.listw.setCurrentRow(row)
        self.listw.blockSignals(False)
        self._on_list_selected(row)

    def _move_layer(self, direction):
        row = self.listw.currentRow()
        if row < 0:
            return
        new_row = row + direction
        if new_row < 0 or new_row >= self.listw.count():
            return
        # 交换 states
        self.states[row], self.states[new_row] = self.states[new_row], self.states[row]
        # 交换 listw items（takeItem 后插入）
        item = self.listw.takeItem(row)
        self.listw.insertItem(new_row, item)
        self._refresh_layer_combos()
        self._dirty = True
        self._activate_layer_row(new_row)

    def _add_boundary(self, path):
        """将矢量文件作为边界叠加层加载到浏览图。"""
        import geopandas as gpd
        try:
            gdf = gpd.read_file(path)
            if gdf.empty:
                QMessageBox.warning(self, "打开失败", f"{path}\n\n矢量文件为空。")
                return False
        except Exception as e:
            QMessageBox.critical(self, "打开失败", f"{path}\n\n{str(e)}")
            return False
        self._boundary_path = path
        self._boundary_enabled = True
        # 同步浏览 tab 折叠区里的控件（如果已构建）
        if hasattr(self, "browse_boundary_chk"):
            self.browse_boundary_chk.blockSignals(True)
            self.browse_boundary_chk.setChecked(True)
            self.browse_boundary_chk.blockSignals(False)
        if hasattr(self, "browse_boundary_path"):
            self.browse_boundary_path.setText(path)
        crs_info = f"，CRS={gdf.crs}" if gdf.crs is not None else ""
        self._dirty = True
        self.statusBar().showMessage(
            f"已加载边界：{os.path.basename(path)}（{len(gdf)} 个要素{crs_info}）", 5000)
        self.browse_go()
        # 切到浏览 tab
        self.tabs.setCurrentIndex(0)
        return True

    def remove_selected(self):
        row = self.listw.currentRow()
        if row < 0:
            self.statusBar().showMessage("请先在图层列表选中要移除的图层", 3000)
            return
        stt = self.states.pop(row)
        self._cleanup_computed_file(stt)
        self.listw.blockSignals(True)
        self.listw.takeItem(row)
        self.listw.blockSignals(False)
        self._refresh_layer_combos()
        self._dirty = True
        if self.states:
            self._activate_layer_row(min(row, len(self.states) - 1))
        else:
            self.browse_state = None
            self._hover_arr = None
            self.browse_go()
        self.statusBar().showMessage(f"已移除：{stt['name']}", 3000)

    def clear_all(self):
        for stt in self.states:
            self._cleanup_computed_file(stt)
        self.states.clear()
        self.listw.blockSignals(True)
        self.listw.clear()
        self.listw.blockSignals(False)
        self.browse_state = None
        self._hover_arr = None
        self._hover_rgb = None
        self._refresh_layer_combos()
        for sv in (self.browse_view, self.zone_view, self.classify_view,
                   self.measure_view, self.anim_view):
            sv.ax.clear()
            sv.draw()
        self._dirty = True
        self.browse_go()  # 重建浏览控件并显示“尚未加载”提示

    def _cleanup_computed_file(self, stt):
        """移除计算图层时顺带删掉它独占的临时 GeoTIFF（不删用户自己的文件）。"""
        layer = stt.get("layer")
        p = getattr(layer, "path", "") if layer is not None else ""
        if stt.get("computed") and p in _RESULT_TEMPS:
            try:
                os.remove(p)
            except OSError:
                pass
            _RESULT_TEMPS.discard(p)

    # ---- 工程保存 / 恢复 ----
    def _save_project(self):
        if not self.states:
            QMessageBox.information(self, "提示", "没有可保存的图层。")
            return False
        path, _ = QFileDialog.getSaveFileName(
            self, "保存工程", "", "GeoViewer 工程 (*.gvproj);;所有文件 (*.*)")
        if not path:
            return False
        # 计算图层（栅格计算/时间序列）的结果原本写在 %TEMP%，工程不能引用临时路径；
        # 保存时导出到 <工程名>_data/ 目录，之后重开工程仍能加载。
        proj_dir = os.path.dirname(os.path.abspath(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        data_dir = os.path.join(proj_dir, f"{stem}_data")
        used_names = set()
        export_errors = []
        data = {
            "version": 1,
            "active_index": self.listw.currentRow(),
            "tab_index": self.tabs.currentIndex(),
            "layers": [],
        }
        for s in self.states:
            layer = s["layer"]
            rec_path = layer.path
            if s.get("computed"):
                try:
                    arr_i, tr_i, crs_i, nd_i = self._slice(s)
                    fn = _safe_filename(s.get("name") or "result")
                    if not fn.lower().endswith((".tif", ".tiff")):
                        fn += ".tif"
                    base, ext = os.path.splitext(fn)
                    k = 2
                    while fn in used_names:
                        fn = f"{base}_{k}{ext}"
                        k += 1
                    used_names.add(fn)
                    os.makedirs(data_dir, exist_ok=True)
                    exp = os.path.join(data_dir, fn)
                    write_geotiff(exp, arr_i, tr_i, crs_i, dtype="float32",
                                  nodata=np.nan if nd_i is None else nd_i)
                    rec_path = exp
                except Exception as e:  # noqa: BLE001
                    export_errors.append(f"{s.get('name', '')}：{e}")
            data["layers"].append({
                "path": rec_path,
                "name": s.get("name") or layer.name,
                "kind": layer.kind,
                "sel": s.get("sel", {}),
                "colormap": s.get("colormap", "viridis"),
                "auto_stretch": s.get("auto_stretch", True),
                "vmin": s.get("vmin"),
                "vmax": s.get("vmax"),
                "cat_mode": s.get("cat_mode", False),
                "cat_labels": s.get("cat_labels", {}),
                "visible": s.get("visible", True),
                "rgb": s.get("rgb", False),
                "rgb_bands": s.get("rgb_bands", [1, 2, 3]),
            })
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self._dirty = False
            self.statusBar().showMessage(f"工程已保存：{path}", 5000)
            if hasattr(self, "_settings"):
                self._settings.setValue("last_project", path)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))
            return False
        if export_errors:
            QMessageBox.warning(self, "部分计算图层未能导出",
                                "以下计算图层仍指向临时文件，重开工程可能丢失：\n"
                                + "\n".join(export_errors))
        return True

    def _load_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "加载工程", "", "GeoViewer 工程 (*.gvproj);;所有文件 (*.*)")
        if not path:
            return
        self._load_project_path(path)

    def _load_project_path(self, path, silent=False):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            if not silent:
                QMessageBox.critical(self, "加载失败", str(e))
            return
        self.clear_all()
        errors = []
        for ld in data.get("layers", []):
            p = ld.get("path", "")
            if not os.path.isfile(p):
                errors.append(f"文件不存在：{p}")
                continue
            try:
                layer = open_layer(p)
            except Exception as e:
                errors.append(f"{os.path.basename(p)}：{e}")
                continue
            stt = self._make_state(layer)
            if ld.get("name"):
                layer.name = ld["name"]
                stt["name"] = ld["name"]
            stt["sel"] = ld.get("sel", stt["sel"])
            stt["colormap"] = ld.get("colormap", "viridis")
            stt["auto_stretch"] = ld.get("auto_stretch", True)
            stt["vmin"] = ld.get("vmin")
            stt["vmax"] = ld.get("vmax")
            stt["cat_mode"] = ld.get("cat_mode", False)
            stt["cat_labels"] = ld.get("cat_labels", {})
            stt["visible"] = ld.get("visible", True)
            if stt["kind"] == "tif":
                stt["rgb"] = bool(ld.get("rgb", False)) and len(stt.get("bands", [])) >= 3
                bands = ld.get("rgb_bands", [1, 2, 3])
                if isinstance(bands, (list, tuple)) and len(bands) == 3:
                    stt["rgb_bands"] = [int(x) for x in bands]
            self.states.append(stt)
            item = QListWidgetItem(
                f"[{stt['kind'].upper()}] {stt['name']}\n{stt['crs_label']}")
            item.setData(Qt.UserRole, stt["id"])
            item.setToolTip(p)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if stt["visible"] else Qt.Unchecked)
            self.listw.addItem(item)
        self._refresh_layer_combos()
        if self.states:
            idx = min(max(data.get("active_index", 0), 0), len(self.states) - 1)
            self._activate_layer_row(idx)
        else:
            self.browse_go()
        self._dirty = False
        if hasattr(self, "_settings"):
            self._settings.setValue("last_project", path)
        msg = f"已加载 {len(self.states)} 个图层"
        if errors:
            msg += "\n\n以下图层加载失败：\n" + "\n".join(errors)
        if silent:
            self.statusBar().showMessage(msg.splitlines()[0], 5000)
        else:
            QMessageBox.information(self, "加载工程", msg)

    def _state_by_id(self, sid):
        for s in self.states:
            if s["id"] == sid:
                return s
        return None

    def _on_list_selected(self, row):
        if 0 <= row < len(self.states):
            self.browse_state = self.states[row]
            self.browse_sel_combo.blockSignals(True)
            self.browse_sel_combo.setCurrentIndex(row)
            self.browse_sel_combo.blockSignals(False)
            self.browse_go()

    def _refresh_layer_combos(self):
        combos = [self.browse_sel_combo, self.zone_sel_combo, self.classify_sel_combo,
                  self.measure_sel_combo, self.anim_sel_combo,
                  self.calc_a_combo, self.calc_b_combo,
                  self.align_src_combo, self.align_ref_combo,
                  self.clip_src_combo,
                  self.swipe_a, self.swipe_b, self.transect_layer]
        for c in combos:
            prev = c.currentIndex()
            c.blockSignals(True)
            c.clear()
            for s in self.states:
                c.addItem(f"[{s['kind'].upper()}] {s['name']}")
            # 保留原选择（新增/删除图层后不要把每个下拉都重置到第 0 项）
            if 0 <= prev < c.count():
                c.setCurrentIndex(prev)
            c.blockSignals(False)
        # 量测/动画的可选范围不同，按需过滤显示由各自刷新处理
        if len(self.states) == 0:
            self.browse_info.setText("尚未加载任何数据。")
        self._refresh_measure_combo()
        self._refresh_anim_combo()
        # NC 切片导出下拉只显示 NC 图层
        prev_nc = self.ncslice_layer.currentIndex()
        self.ncslice_layer.blockSignals(True)
        self.ncslice_layer.clear()
        for s in self.states:
            if s["kind"] == "nc":
                self.ncslice_layer.addItem(s["name"])
        if 0 <= prev_nc < self.ncslice_layer.count():
            self.ncslice_layer.setCurrentIndex(prev_nc)
        self.ncslice_layer.blockSignals(False)
        self._ncslice_refresh_vars()

    # ---- 取切片 ----
    def _slice(self, stt):
        arr, tr, crs, nd = read_slice(stt["layer"], stt["sel"])
        return arr, tr, crs, nd

    # =====================================================================
    # 浏览
    # =====================================================================
    def _build_browse_tab(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        # 固定顶行1：图层 + 叠加（始终可见）
        top = QWidget()
        tl = QHBoxLayout(top)
        tl.setContentsMargins(4, 2, 4, 2)
        tl.setSpacing(6)
        tl.addWidget(QLabel("图层："))
        self.browse_sel_combo = QComboBox()
        self.browse_sel_combo.currentIndexChanged.connect(lambda i: self._browse_select(i))
        tl.addWidget(self.browse_sel_combo, 1)
        self.browse_overlay_chk = QCheckBox("叠加显示（多图层同坐标系）")
        self.browse_overlay_chk.toggled.connect(self.browse_go)
        tl.addWidget(self.browse_overlay_chk)

        # 固定顶行2：NC 变量 / 时间步 / 额外维度（始终可见——这是 NC 的核心切换，绝不能折叠）
        # 由 _rebuild_browse_controls 动态填充；TIF 的波段、HDF 的 SDS 也放这里
        self.browse_dim_widget = QWidget()
        self.browse_dim_layout = QHBoxLayout(self.browse_dim_widget)
        self.browse_dim_layout.setContentsMargins(4, 0, 4, 0)
        self.browse_dim_layout.setSpacing(6)

        # 可折叠显示控制区（只放美化项：色图/拉伸/分类标签/导出），默认折叠
        params = CollapsibleBox("▼ 显示设置（色图 / 拉伸 / 分类标签 / 导出）", expanded=False)
        self.browse_ctrl = QScrollArea()
        self.browse_ctrl.setWidgetResizable(True)
        self.browse_ctrl.setFrameShape(QFrame.NoFrame)
        self.browse_ctrl_widget = QWidget()
        self.browse_ctrl_layout = QVBoxLayout(self.browse_ctrl_widget)
        self.browse_ctrl_layout.setContentsMargins(2, 2, 2, 2)
        self.browse_ctrl_layout.setSpacing(5)
        self.browse_ctrl.setWidget(self.browse_ctrl_widget)
        params.body_layout.addWidget(self.browse_ctrl)

        self.browse_view = MapView("浏览")
        self.browse_view.connect_pick(None)
        # 鼠标悬停取值 + 双击重置视图
        self.browse_view.canvas.mpl_connect('motion_notify_event', self._on_hover)
        self.browse_view.canvas.mpl_connect('button_press_event', self._on_browse_click)

        self.browse_info = QLabel("")
        self.browse_info.setWordWrap(True)
        self.browse_info.setStyleSheet("color:#9aa7ff; padding:2px;")

        topwrap = QWidget()
        twl = QVBoxLayout(topwrap)
        twl.setContentsMargins(0, 0, 0, 0)
        twl.setSpacing(2)
        twl.addWidget(top)
        twl.addWidget(self.browse_dim_widget)
        twl.addWidget(params)

        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(topwrap)
        vsplit.addWidget(self.browse_view)
        vsplit.setStretchFactor(0, 0)
        vsplit.setStretchFactor(1, 1)
        vsplit.setCollapsible(1, False)
        vsplit.setSizes([150, 720])
        root.addWidget(vsplit, 1)
        root.addWidget(self.browse_info)

        self.tabs.addTab(w, "🗺️ 浏览")
        self.browse_state = None

    def _browse_select(self, idx):
        if 0 <= idx < len(self.states):
            self.browse_state = self.states[idx]
            self.listw.blockSignals(True)
            self.listw.setCurrentRow(idx)
            self.listw.blockSignals(False)
            self.browse_go()

    def _clear_layout(self, layout):
        """彻底清空布局：控件立即销毁并删除对应布局项（避免重复堆叠）。"""
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    @staticmethod
    def _fmt_time_short(s):
        """把时间标签压缩成下拉框里易读的短形式。如 '2020-01-01 14:00:00'→'01-01 14:00'。"""
        s = str(s)
        try:
            date, _, tm = s.partition(" ")
            parts = date.split("-")
            if len(parts) == 3:
                date = f"{parts[1]}-{parts[2]}"
            tm = tm[:5]  # HH:MM
            return (date + " " + tm).strip() if tm else date
        except Exception:
            return s[:16]

    def _rebuild_browse_controls(self):
        # 防止信号重入导致的重复堆叠：重建期间加锁
        if getattr(self, "_rebuilding", False):
            return
        self._rebuilding = True
        try:
            # 清空两个区：固定维度区（dim）+ 折叠显示区（ctrl）
            self._clear_layout(self.browse_dim_layout)
            self._clear_layout(self.browse_ctrl_layout)
            stt = self.browse_state
            if stt is None:
                return
            self._fill_browse_controls(stt)
        finally:
            self._rebuilding = False

    def _fill_browse_controls(self, stt):
        dimlay = self.browse_dim_layout   # 维度切换（变量/时间/波段/SDS）→ 始终可见
        lay = self.browse_ctrl_layout     # 显示设置（色图/拉伸/分类）→ 折叠区

        if stt["kind"] == "tif":
            dimlay.addWidget(QLabel("波段："))
            cb = QComboBox()
            cb.addItems([str(b) for b in stt.get("bands", [1])])
            cb.setCurrentText(str(stt["sel"].get("band", 1)))
            cb.currentTextChanged.connect(lambda t: self._set_browse_sel("band", int(t)))
            dimlay.addWidget(cb, 1)
        elif stt["kind"] == "nc":
            dimlay.addWidget(QLabel("变量："))
            cb = QComboBox()
            cb.addItems(stt["variables"])
            cb.setCurrentText(str(stt["sel"].get("variable")))
            cb.currentTextChanged.connect(lambda t: self._set_browse_var(t))
            dimlay.addWidget(cb, 1)
            if stt["time_labels"]:
                dimlay.addWidget(QLabel("时间："))
                tcb = QComboBox()
                tcb.addItems([self._fmt_time_short(x) for x in stt["time_labels"]])
                tcb.setCurrentIndex(stt["sel"].get("t") if stt["sel"].get("t") is not None else 0)
                tcb.setToolTip(" / ".join(str(x) for x in stt["time_labels"][:6]) + " …")
                tcb.currentIndexChanged.connect(lambda i: self._set_browse_sel("t", i))
                dimlay.addWidget(tcb, 1)
            extra = stt["extra_dims"].get(stt["sel"].get("variable"), [])
            for d in extra:
                dimlay.addWidget(QLabel(f"{d}："))
                dcb = QComboBox()
                vals = list(range(int(stt["layer"]._ds[stt["sel"].get("variable")].sizes.get(d, 1))))
                dcb.addItems([str(v) for v in vals])
                dcb.setCurrentText(str(stt["sel"].get("extra", {}).get(d, 0)))
                dcb.currentTextChanged.connect(
                    lambda t, _d=d: self._set_browse_extra(_d, int(t)))
                dimlay.addWidget(dcb)
        elif stt["kind"] == "hdf":
            dimlay.addWidget(QLabel("子数据集："))
            cb = QComboBox()
            cb.addItems(stt["sds"])
            cb.setCurrentText(str(stt["sel"].get("sds")))
            cb.currentTextChanged.connect(lambda t: self._set_browse_sel("sds", t))
            dimlay.addWidget(cb, 1)
        dimlay.addStretch(1)

        # 多波段 TIF：R/G/B 真彩色合成（放在显示设置折叠区，不占维度行）
        rgb_capable = stt["kind"] == "tif" and len(stt.get("bands", [])) >= 3
        rgb_on = self._rgb_active(stt)
        if rgb_capable:
            rgb_box = QGroupBox("多波段真彩色合成（R/G/B）")
            rbl = QVBoxLayout(rgb_box)
            rgb_chk = QCheckBox("启用 R/G/B 合成（替换单波段伪彩色显示）")
            rgb_chk.setChecked(rgb_on)
            rgb_chk.toggled.connect(lambda c: self._set_browse("rgb", c))
            rbl.addWidget(rgb_chk)
            rrow = QHBoxLayout()
            rgb_bands = list(stt.get("rgb_bands", [1, 2, 3]))
            while len(rgb_bands) < 3:
                rgb_bands.append(1)
            for i, nm in enumerate(("R", "G", "B")):
                rrow.addWidget(QLabel(f"{nm}："))
                cb = QComboBox()
                cb.addItems([str(b) for b in stt.get("bands", [])])
                cb.setCurrentText(str(rgb_bands[i]))
                cb.setEnabled(rgb_on)
                cb.currentTextChanged.connect(lambda t, _i=i: self._set_rgb_band(_i, t))
                rrow.addWidget(cb, 1)
            rbl.addLayout(rrow)
            lay.addWidget(rgb_box)

        # 色图 + 拉伸
        h = QHBoxLayout()
        h.addWidget(QLabel("色图："))
        self.browse_cmap = QComboBox()
        self.browse_cmap.addItems(COMMON_COLORMAPS)
        self.browse_cmap.setCurrentText(stt["colormap"])
        self.browse_cmap.currentTextChanged.connect(lambda t: self._set_browse("colormap", t))
        h.addWidget(self.browse_cmap, 1)
        self.cmap_rev_btn = QPushButton("⇅")
        self.cmap_rev_btn.setToolTip("反转色图（Ctrl+I）")
        self.cmap_rev_btn.setFixedWidth(32)
        self.cmap_rev_btn.clicked.connect(self._toggle_cmap_reverse)
        h.addWidget(self.cmap_rev_btn)
        self.browse_autostretch = QCheckBox("自动拉伸")
        self.browse_autostretch.blockSignals(True)
        self.browse_autostretch.setChecked(stt["auto_stretch"])
        self.browse_autostretch.blockSignals(False)
        self.browse_autostretch.toggled.connect(self._toggle_autostretch)
        h.addWidget(self.browse_autostretch)
        lay.addLayout(h)

        self.browse_vmin = QDoubleSpinBox()
        self.browse_vmax = QDoubleSpinBox()
        self.browse_vmin.setRange(-1e9, 1e9)
        self.browse_vmax.setRange(-1e9, 1e9)
        if stt["vmin"] is not None:
            self.browse_vmin.setValue(float(stt["vmin"]))
        if stt["vmax"] is not None:
            self.browse_vmax.setValue(float(stt["vmax"]))
        self.browse_vmin.valueChanged.connect(lambda v: self._set_browse("vmin", v))
        self.browse_vmax.valueChanged.connect(lambda v: self._set_browse("vmax", v))
        self.browse_vmin.setEnabled(not stt["auto_stretch"])
        self.browse_vmax.setEnabled(not stt["auto_stretch"])
        hv = QHBoxLayout()
        hv.addWidget(QLabel("最小值：")); hv.addWidget(self.browse_vmin)
        hv.addWidget(QLabel("最大值：")); hv.addWidget(self.browse_vmax)
        lay.addLayout(hv)

        # 直方图交互拉伸
        hist_box = QGroupBox("直方图拉伸（拖动红线调整范围）")
        hist_layout = QVBoxLayout(hist_box)
        self.hist_fig = Figure(figsize=(4, 1.4))
        self.hist_canvas = FigureCanvas(self.hist_fig)
        self.hist_ax = self.hist_fig.add_axes([0.08, 0.2, 0.88, 0.7])
        hist_layout.addWidget(self.hist_canvas)
        lay.addWidget(hist_box)
        self.hist_canvas.mpl_connect('button_press_event', self._hist_press)
        self.hist_canvas.mpl_connect('motion_notify_event', self._hist_motion)
        self.hist_canvas.mpl_connect('button_release_event', self._hist_release)
        self._hist_drag = None

        # 分类模式
        self.browse_cat = QCheckBox("按分类图显示（离散色 + 标签）")
        self.browse_cat.toggled.connect(lambda c: self._set_browse("cat_mode", c))
        lay.addWidget(self.browse_cat)
        if stt["cat_mode"]:
            self.browse_edit_labels = QPushButton("🏷️ 编辑分类标签")
            self.browse_edit_labels.clicked.connect(lambda: self._edit_labels(stt))
            lay.addWidget(self.browse_edit_labels)

        # 导出
        self.browse_export = QPushButton("导出当前显示为 GeoTIFF...")
        self.browse_export.clicked.connect(self._browse_export)
        lay.addWidget(self.browse_export)
        if rgb_on:
            # RGB 模式下单波段色图/拉伸/直方图/分类开关不适用
            for w in (self.browse_cmap, self.cmap_rev_btn, self.browse_autostretch,
                      self.browse_vmin, self.browse_vmax, self.browse_cat,
                      self.hist_canvas):
                w.setEnabled(False)
            self.browse_export.setToolTip("RGB 模式将导出 3 波段 uint8 真彩色 GeoTIFF")

        # 矢量边界叠加（shp/geojson/gpkg，状态存在 self 属性，控件随图层重建）
        bound_box = QGroupBox("矢量边界叠加")
        bl = QVBoxLayout(bound_box)
        self.browse_boundary_chk = QCheckBox("显示边界")
        self.browse_boundary_chk.setChecked(getattr(self, "_boundary_enabled", False))
        self.browse_boundary_chk.toggled.connect(self._toggle_boundary)
        bl.addWidget(self.browse_boundary_chk)
        brow = QHBoxLayout()
        self.browse_boundary_path = QLineEdit(getattr(self, "_boundary_path", ""))
        self.browse_boundary_path.setPlaceholderText("shp / geojson / gpkg")
        self.browse_boundary_path.editingFinished.connect(self._set_boundary_path)
        brow.addWidget(self.browse_boundary_path, 1)
        bbtn = QPushButton("…")
        bbtn.setFixedWidth(30)
        bbtn.clicked.connect(self._pick_boundary)
        brow.addWidget(bbtn)
        bl.addLayout(brow)
        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("颜色："))
        self.browse_boundary_color = QLineEdit(getattr(self, "_boundary_color", "#ff4444"))
        self.browse_boundary_color.setFixedWidth(70)
        self.browse_boundary_color.editingFinished.connect(self._set_boundary_color)
        style_row.addWidget(self.browse_boundary_color)
        style_row.addWidget(QLabel("线宽："))
        self.browse_boundary_lw = QDoubleSpinBox()
        self.browse_boundary_lw.setRange(0.1, 10.0)
        self.browse_boundary_lw.setSingleStep(0.5)
        self.browse_boundary_lw.setValue(getattr(self, "_boundary_lw", 1.0))
        self.browse_boundary_lw.valueChanged.connect(self._set_boundary_lw)
        style_row.addWidget(self.browse_boundary_lw)
        style_row.addStretch()
        bl.addLayout(style_row)
        lay.addWidget(bound_box)

        lay.addStretch(1)

    def _set_browse(self, key, val):
        if self.browse_state is None:
            return
        self.browse_state[key] = val
        self.browse_go()

    def _toggle_cmap_reverse(self):
        if self.browse_state is None:
            return
        c = self.browse_state.get("colormap", "viridis")
        new = c[:-2] if c.endswith("_r") else c + "_r"
        self.browse_state["colormap"] = new
        # 下拉若有对应项则同步显示，否则保持（matplotlib 支持 _r 后缀）
        idx = self.browse_cmap.findText(new)
        if idx >= 0:
            self.browse_cmap.blockSignals(True)
            self.browse_cmap.setCurrentIndex(idx)
            self.browse_cmap.blockSignals(False)
        self.browse_go()

    # ---- 直方图交互拉伸 ----
    def _update_histogram(self, finite=None):
        """更新直方图。finite 若已由 browse_go 算好则直接复用，避免再整幅读一次文件。"""
        if not hasattr(self, "hist_ax") or self.browse_state is None:
            return
        if finite is None:
            arr, _, _, _ = self._slice(self.browse_state)
            finite = arr[np.isfinite(arr)]
        self.hist_ax.clear()
        if len(finite) == 0:
            self.hist_canvas.draw_idle()
            return
        self.hist_ax.hist(finite, bins=50, color='#5b9bd5', alpha=0.75)
        stt = self.browse_state
        if stt.get("auto_stretch", True):
            vmin = float(np.nanmin(finite))
            vmax = float(np.nanmax(finite))
        else:
            vmin = stt.get("vmin") if stt.get("vmin") is not None else float(np.nanmin(finite))
            vmax = stt.get("vmax") if stt.get("vmax") is not None else float(np.nanmax(finite))
        self._hist_vmin_line = self.hist_ax.axvline(vmin, color='#e74c3c', linewidth=1.5)
        self._hist_vmax_line = self.hist_ax.axvline(vmax, color='#e74c3c', linewidth=1.5)
        self.hist_ax.set_yticks([])
        self.hist_ax.tick_params(labelsize=7)
        self.hist_canvas.draw_idle()

    def _hist_press(self, event):
        if event.inaxes != self.hist_ax or self.browse_state is None:
            return
        if not hasattr(self, "_hist_vmin_line"):
            return
        vmin_x = self._hist_vmin_line.get_xdata()[0]
        vmax_x = self._hist_vmax_line.get_xdata()[0]
        self._hist_drag = 'min' if abs(event.xdata - vmin_x) < abs(event.xdata - vmax_x) else 'max'

    def _hist_motion(self, event):
        if self._hist_drag is None or event.inaxes != self.hist_ax or self.browse_state is None:
            return
        stt = self.browse_state
        stt["auto_stretch"] = False
        self.browse_autostretch.blockSignals(True)
        self.browse_autostretch.setChecked(False)
        self.browse_autostretch.blockSignals(False)
        self.browse_vmin.setEnabled(True)
        self.browse_vmax.setEnabled(True)
        val = float(event.xdata)
        if self._hist_drag == 'min':
            stt["vmin"] = val
            self._hist_vmin_line.set_xdata([val, val])
            self.browse_vmin.blockSignals(True)
            self.browse_vmin.setValue(val)
            self.browse_vmin.blockSignals(False)
        else:
            stt["vmax"] = val
            self._hist_vmax_line.set_xdata([val, val])
            self.browse_vmax.blockSignals(True)
            self.browse_vmax.setValue(val)
            self.browse_vmax.blockSignals(False)
        self.hist_canvas.draw_idle()
        self.browse_go()

    def _hist_release(self, event):
        self._hist_drag = None

    def _set_browse_sel(self, key, val):
        if self.browse_state is None:
            return
        self.browse_state["sel"][key] = val
        self.browse_go()

    def _set_browse_var(self, var):
        if self.browse_state is None:
            return
        self.browse_state["sel"]["variable"] = var
        self.browse_state["sel"]["extra"] = {}
        self._rebuild_browse_controls()
        self.browse_go()

    def _set_browse_extra(self, dim, val):
        if self.browse_state is None:
            return
        self.browse_state["sel"].setdefault("extra", {})[dim] = val
        self.browse_go()

    def _toggle_autostretch(self, checked):
        if self.browse_state is None:
            return
        self.browse_state["auto_stretch"] = checked
        self.browse_vmin.setEnabled(not checked)
        self.browse_vmax.setEnabled(not checked)
        self.browse_go()

    # ---- 矢量边界叠加 ----
    def _toggle_boundary(self, checked):
        self._boundary_enabled = checked
        self.browse_go()

    def _set_boundary_path(self):
        self._boundary_path = self.browse_boundary_path.text().strip()
        self.browse_go()

    def _pick_boundary(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择矢量边界", "",
            "矢量文件 (*.shp *.geojson *.gpkg *.json);;所有文件 (*.*)")
        if path:
            self._boundary_path = path
            self.browse_boundary_path.setText(path)
            self._boundary_enabled = True
            self.browse_boundary_chk.setChecked(True)
            self.browse_go()

    def _set_boundary_color(self):
        self._boundary_color = self.browse_boundary_color.text().strip() or "#ff4444"
        self.browse_go()

    def _set_boundary_lw(self, v):
        self._boundary_lw = float(v)
        self.browse_go()

    def _render_boundary(self, ax, crs):
        """在当前 ax 上叠加矢量边界线。坐标系自动转换到图层 CRS。"""
        if not getattr(self, "_boundary_enabled", False):
            return
        path = getattr(self, "_boundary_path", "")
        if not path or not os.path.isfile(path):
            return
        import geopandas as gpd
        try:
            gdf = gpd.read_file(path)
            if gdf.empty:
                return
            if gdf.crs is not None and crs is not None:
                try:
                    if gdf.crs != crs:
                        gdf = gdf.to_crs(crs)
                except Exception:
                    pass
            gdf.plot(ax=ax, facecolor="none",
                     edgecolor=getattr(self, "_boundary_color", "#ff4444"),
                     linewidth=getattr(self, "_boundary_lw", 1.0))
        except Exception:
            pass

    def _rgb_active(self, stt):
        """当前图层是否处于多波段 R/G/B 真彩色合成显示。"""
        return bool(stt is not None and stt.get("kind") == "tif"
                    and stt.get("rgb") and len(stt.get("bands", [])) >= 3)

    def _read_rgb(self, stt):
        """读取 R/G/B 三个波段（1-based 波段号），返回 [(arr_r, arr_g, arr_b)], tr, crs, nd。"""
        layer = stt["layer"]
        bands = stt.get("rgb_bands", [1, 2, 3])
        arrs = []
        tr = crs = nd = None
        for b in bands:
            a, t, c, n = layer.read_2d(band=int(b))
            arrs.append(a)
            tr, crs, nd = t, c, n
        return arrs, tr, crs, nd

    def _set_rgb_band(self, pos, text):
        stt = self.browse_state
        if stt is None:
            return
        try:
            val = int(text)
        except (TypeError, ValueError):
            return
        bands = list(stt.get("rgb_bands", [1, 2, 3]))
        while len(bands) < 3:
            bands.append(1)
        bands[pos] = val
        stt["rgb_bands"] = bands
        stt["rgb"] = True
        self.browse_go()

    def browse_go(self):
        # 容错：若 browse_state 与图层下拉不同步（如切换图层后），先对齐到下拉当前项
        idx = self.browse_sel_combo.currentIndex()
        if 0 <= idx < len(self.states) and self.browse_state is not self.states[idx]:
            self.browse_state = self.states[idx]
        stt = self.browse_state
        self.browse_view.ax.clear()
        self._hover_rgb = None
        if stt is None:
            self.browse_view.draw()
            self.browse_info.setText("尚未加载任何数据。")
            return
        self._rebuild_browse_controls()
        rgb_on = self._rgb_active(stt)
        if rgb_on:
            try:
                (ar, ag, ab), tr, crs, nd = self._read_rgb(stt)
            except Exception as e:  # noqa: BLE001
                self.browse_view.draw()
                self.browse_info.setText(f"读取 RGB 波段失败：{e}")
                return
            h, w = ar.shape
            scale = max(1, int(np.ceil(max(h, w) / 1200)))
            if scale > 1:
                dr, dg, db = ar[::scale, ::scale], ag[::scale, ::scale], ab[::scale, ::scale]
            else:
                dr, dg, db = ar, ag, ab
            extent = _extent(tr, ar)  # 用原始尺寸算 extent（下采样仅降分辨率，不改地理范围）
            self._hover_arr = ar
            self._hover_rgb = (ar, ag, ab)
            self._hover_tr = tr
            self._hover_crs = crs
            self._browse_full_extent = extent
            bands = stt.get("rgb_bands", [1, 2, 3])
            rgb = _rgb_composite(dr, dg, db)
            title = (f"{stt['name']}\n{stt['crs_label']} ｜ "
                     f"RGB=({bands[0]},{bands[1]},{bands[2]})")
            _imshow_rgb(self.browse_view.ax, rgb, extent, title, crs=crs)
            finite = ar[np.isfinite(ar)]
            stat = (f"min={np.nanmin(finite):.4g} max={np.nanmax(finite):.4g}"
                    if finite.size else "无有效像元")
            self.browse_info.setText(
                f"真彩色合成：R=波段{bands[0]}、G=波段{bands[1]}、B=波段{bands[2]}"
                f"（三通道各按 2–98% 拉伸）｜ shape={ar.shape} ｜ 红波段 {stat}")
            if hasattr(self, "hist_ax"):
                self.hist_ax.clear()
                self.hist_canvas.draw_idle()
        else:
            try:
                arr, tr, crs, nd = self._slice(stt)
            except Exception as e:  # noqa: BLE001
                self.browse_view.draw()
                self.browse_info.setText(f"读取失败：{e}")
                return
            if arr is None:
                self.browse_view.draw()
                return
            d = _downsample(arr)
            extent = _extent(tr, arr)
            self._hover_arr = arr
            self._hover_tr = tr
            self._hover_crs = crs
            self._browse_full_extent = extent
            title = f"{stt['name']}\n{stt['crs_label']}"

            # 分类自动识别（在降采样数组上判定，不重复降采样）
            det, class_values = detect_categorical(d)
            if "cat_auto" not in stt:
                stt["cat_auto"] = det
                stt["cat_mode"] = det
            self.browse_cat.blockSignals(True)
            self.browse_cat.setChecked(stt.get("cat_mode", False))
            self.browse_cat.blockSignals(False)
            finite = arr[np.isfinite(arr)]
            if stt.get("cat_mode", False) and class_values:
                labels = [stt["cat_labels"].get(v, f"类别 {v:g}") for v in class_values]
                _imshow_categorical(self.browse_view.ax, d, class_values, labels, extent, title, crs=crs)
                # 统计
                counts = {v: int(np.sum(finite == v)) for v in class_values}
                self.browse_info.setText(f"已识别为分类（唯一值）图，共 {len(class_values)} 类。\n"
                                         f"各类别像元数：{counts}")
            else:
                vmin = None if stt["auto_stretch"] else stt["vmin"]
                vmax = None if stt["auto_stretch"] else stt["vmax"]
                _imshow_arr(self.browse_view.ax, d, extent, vmin=vmin, vmax=vmax,
                            cmap=stt["colormap"], title=title, crs=crs)
                if finite.size:
                    self.browse_info.setText(
                        f"有效像元占比 {finite.size/arr.size*100:.1f}% ｜ "
                        f"min={np.nanmin(finite):.4g} max={np.nanmax(finite):.4g} ｜ "
                        f"mean={np.nanmean(finite):.4g} std={np.nanstd(finite):.4g}")
                else:
                    self.browse_info.setText("（无有效像元）")

        # 叠加显示（多图层且一致时，仅叠加可见图层；RGB 模式下保持真彩色）
        visible = [s for s in self.states if s.get("visible", True)]
        if (not rgb_on) and len(visible) > 1 and self.browse_overlay_chk.isChecked():
            self._render_overlay(visible)
        # 矢量边界叠加
        self._render_boundary(self.browse_view.ax, crs)
        # 比例尺
        self._add_scalebar(self.browse_view.ax, extent, crs)
        self.browse_view.draw()
        # 直方图（在 draw 之后更新，避免阻塞渲染）；复用已算好的有效值数组，避免二次整幅读取
        if not rgb_on:
            self._update_histogram(finite)
        self.statusBar().showMessage(f"{stt['name']}  shape={ar.shape if rgb_on else arr.shape}  crs={stt['crs_label']}")

    def _add_scalebar(self, ax, extent, crs):
        """在左下角画比例尺（度数 + 估算公里数）。"""
        if extent is None:
            return
        x0, x1, y0, y1 = extent
        width = x1 - x0
        if width <= 0:
            return
        # 选择好看的刻度
        chosen = 1.0
        for tick in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 50, 100]:
            if tick <= width * 0.25:
                chosen = tick
            else:
                break
        mid_lat = (y0 + y1) / 2
        km = chosen * 111.32 * abs(np.cos(np.radians(mid_lat)))
        bar_x = x0 + width * 0.04
        bar_y = y0 + (y1 - y0) * 0.04
        ax.plot([bar_x, bar_x + chosen], [bar_y, bar_y],
                color="black", linewidth=2, solid_capstyle="butt", zorder=5)
        ax.plot([bar_x, bar_x], [bar_y - (y1-y0)*0.008, bar_y + (y1-y0)*0.008],
                color="black", linewidth=2, zorder=5)
        ax.plot([bar_x + chosen, bar_x + chosen], [bar_y - (y1-y0)*0.008, bar_y + (y1-y0)*0.008],
                color="black", linewidth=2, zorder=5)
        label = f"{chosen:g}°"
        if km >= 1:
            label += f" ({km:.0f} km)"
        ax.text(bar_x + chosen / 2, bar_y + (y1 - y0) * 0.025, label,
                ha="center", va="bottom", fontsize=8, color="black",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.7, edgecolor="none"),
                zorder=6)

    def _edit_labels(self, stt):
        dlg = QDialog(self)
        dlg.setWindowTitle("编辑分类标签")
        dl = QVBoxLayout(dlg)
        det, class_values = detect_categorical(_downsample(self._slice(stt)[0]))
        table = QTableWidget(len(class_values), 2)
        table.setHorizontalHeaderLabels(["值", "名称"])
        for i, v in enumerate(class_values):
            table.setItem(i, 0, QTableWidgetItem(f"{v:g}"))
            table.item(i, 0).setFlags(table.item(i, 0).flags() & ~Qt.ItemIsEditable)
            cur = stt["cat_labels"].get(v, f"类别 {v:g}")
            table.setItem(i, 1, QTableWidgetItem(cur))
        dl.addWidget(table)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        dl.addWidget(bb)
        if dlg.exec() == QDialog.Accepted:
            for i, v in enumerate(class_values):
                stt["cat_labels"][v] = table.item(i, 1).text()
            self._dirty = True
            self.browse_go()

    # ---- 鼠标悬停取值 + 双击重置 ----
    def _on_hover(self, event):
        if event.inaxes != self.browse_view.ax:
            return
        if not hasattr(self, "_hover_arr") or self._hover_arr is None:
            return
        if event.xdata is None or event.ydata is None:
            return
        tr = self._hover_tr
        arr = self._hover_arr
        try:
            inv = ~tr
            col_f = inv.a * event.xdata + inv.b * event.ydata + inv.c
            row_f = inv.d * event.xdata + inv.e * event.ydata + inv.f
            col = int(np.floor(col_f))
            row = int(np.floor(row_f))
        except Exception:
            row = col = -1
        if 0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]:
            if self._hover_rgb is not None:
                r, g, b = (int(x[row, col]) for x in self._hover_rgb)
                self.statusBar().showMessage(
                    f"经度: {event.xdata:.4f}  纬度: {event.ydata:.4f}  行: {row}  列: {col}  "
                    f"R: {r}  G: {g}  B: {b}")
            else:
                val = arr[row, col]
                self.statusBar().showMessage(
                    f"经度: {event.xdata:.4f}  纬度: {event.ydata:.4f}  行: {row}  列: {col}  值: {val:.6g}")
        else:
            self.statusBar().showMessage(
                f"经度: {event.xdata:.4f}  纬度: {event.ydata:.4f}  (范围外)")

    def _on_browse_click(self, event):
        if event.inaxes != self.browse_view.ax:
            return
        if event.dblclick and hasattr(self, "_browse_full_extent") and self._browse_full_extent:
            self.browse_view.ax.set_xlim(self._browse_full_extent[0], self._browse_full_extent[1])
            self.browse_view.ax.set_ylim(self._browse_full_extent[2], self._browse_full_extent[3])
            self.browse_view.canvas.draw_idle()

    # ---- 快捷键：平移/缩放/重置/切色图 ----
    def keyPressEvent(self, event):
        key = event.key()
        mods = event.modifiers()
        # 地图操作快捷键（仅浏览 tab 且有图）
        if (self.tabs.currentIndex() == 0
                and hasattr(self, "_browse_full_extent") and self._browse_full_extent
                and mods == Qt.NoModifier):
            ax = self.browse_view.ax
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            dx = (x1 - x0) * 0.15
            dy = (y1 - y0) * 0.15
            if key == Qt.Key_Left:
                ax.set_xlim(x0 - dx, x1 - dx); self.browse_view.canvas.draw_idle(); return
            elif key == Qt.Key_Right:
                ax.set_xlim(x0 + dx, x1 + dx); self.browse_view.canvas.draw_idle(); return
            elif key == Qt.Key_Up:
                ax.set_ylim(y0 + dy, y1 + dy); self.browse_view.canvas.draw_idle(); return
            elif key == Qt.Key_Down:
                ax.set_ylim(y0 - dy, y1 - dy); self.browse_view.canvas.draw_idle(); return
            elif key in (Qt.Key_Plus, Qt.Key_Equal):
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                ax.set_xlim(cx - dx * 1.7, cx + dx * 1.7)
                ax.set_ylim(cy - dy * 1.7, cy + dy * 1.7)
                self.browse_view.canvas.draw_idle(); return
            elif key == Qt.Key_Minus:
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                ax.set_xlim(cx - dx * 3, cx + dx * 3)
                ax.set_ylim(cy - dy * 3, cy + dy * 3)
                self.browse_view.canvas.draw_idle(); return
            elif key == Qt.Key_Escape:
                e = self._browse_full_extent
                ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3])
                self.browse_view.canvas.draw_idle(); return
            # 数字键 1-9 快速切色图
            elif Qt.Key_1 <= key <= Qt.Key_9:
                idx = key - Qt.Key_1
                if idx < len(COMMON_COLORMAPS) and self.browse_state:
                    self._set_browse("colormap", COMMON_COLORMAPS[idx])
                return
        # Ctrl+I 反转色图
        if mods == Qt.ControlModifier and key == Qt.Key_I:
            self._toggle_cmap_reverse()
            return
        super().keyPressEvent(event)

    def _browse_export(self):
        stt = self.browse_state
        if stt is None:
            return
        if self._rgb_active(stt):
            out, _ = QFileDialog.getSaveFileName(
                self, "导出真彩色 GeoTIFF",
                f"{os.path.splitext(stt['name'])[0]}_RGB.tif", "GeoTIFF (*.tif)")
            if not out:
                return
            try:
                (ar, ag, ab), tr, crs, _ = self._read_rgb(stt)
                rgb = _rgb_composite(ar, ag, ab)
                _write_rgb_tif(out, rgb, tr, crs)
                QMessageBox.information(self, "已保存", out)
            except Exception as e:  # noqa: BLE001
                QMessageBox.critical(self, "导出失败", str(e))
            return
        arr, tr, crs, nd = self._slice(stt)
        out, _ = QFileDialog.getSaveFileName(self, "导出 GeoTIFF",
                                             f"{os.path.splitext(stt['name'])[0]}_导出.tif",
                                             "GeoTIFF (*.tif)")
        if not out:
            return
        try:
            processing.write_geotiff(out, arr, tr, crs, nodata=nd)
            QMessageBox.information(self, "已保存", out)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "导出失败", str(e))

    # ---- 叠加（浏览 tab 内勾选） ----
    def _render_overlay(self, visible=None):
        if visible is None:
            visible = [s for s in self.states if s.get("visible", True)]
        if len(visible) < 2:
            return
        aligned = True
        base = visible[0]
        arr0, tr0, crs0, _ = self._slice(base)
        h0, w0 = arr0.shape
        for L in visible[1:]:
            a, tr, crs, _ = self._slice(L)
            same_shape = a.shape == (h0, w0)
            same_tr = (tr is None and tr0 is None) or (tr is not None and tr0 is not None and tr == tr0)
            same_crs = (crs is None and crs0 is None) or (crs is not None and crs0 is not None and crs == crs0)
            if not (same_shape and same_tr and same_crs):
                aligned = False
                break
        if not aligned:
            self.browse_info.setText("图层网格/坐标系不一致，无法叠加（保持单图层显示）。")
            return
        rgba_alpha = []
        for L in visible:
            a, tr, crs, _ = self._slice(L)
            d = _downsample(a)
            det, cv = detect_categorical(d)
            if det:
                rgba = _array_to_rgba(d, L["colormap"], cat_mode=True, class_values=cv)
            else:
                rgba = _array_to_rgba(d, L["colormap"])
            rgba_alpha.append((rgba, L.get("_overlay_alpha", 1.0)))
        dh, dw = _downsample(arr0).shape
        out = _composite_rgba(rgba_alpha, dh, dw)
        extent = _extent(tr0, arr0)
        _restore_ax_position(self.browse_view.ax)
        self.browse_view.ax.clear()
        asp = _geo_aspect(extent, crs0)
        if extent is None:
            self.browse_view.ax.imshow(out, origin="upper", aspect="auto" if asp is None else asp)
        else:
            self.browse_view.ax.imshow(out, extent=extent, origin="upper",
                                       aspect="auto" if asp is None else asp)
        if asp is not None:
            self.browse_view.ax.set_aspect(asp, adjustable="datalim")
        self.browse_view.ax.set_title(f"叠加显示（{len(visible)} 层）")

    # =====================================================================
    # 看分区
    # =====================================================================
    def _build_zone_tab(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # 固定顶行：图层 + 方法（始终可见）
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(4, 2, 4, 2)
        tl.setSpacing(5)
        h = QHBoxLayout()
        h.addWidget(QLabel("图层："))
        self.zone_sel_combo = QComboBox()
        self.zone_sel_combo.currentIndexChanged.connect(self.zone_go)
        h.addWidget(self.zone_sel_combo, 1)
        tl.addLayout(h)
        self.zone_method = QComboBox()
        self.zone_method.addItems(["按变量/波段/时间切换", "按数值阈值重分类分区", "矢量边界叠加"])
        self.zone_method.currentTextChanged.connect(self.zone_go)
        tl.addWidget(self.zone_method)

        # 可折叠参数区（默认折叠，给图像腾空间）
        params = CollapsibleBox("▼ 参数设置（点击展开/折叠）", expanded=False)
        pb = params.body_layout

        g1 = QGroupBox("阈值重分类")
        g1l = QVBoxLayout(g1)
        g1l.addWidget(QLabel("阈值边界（升序，逗号分隔，如 0.2,0.5,0.8）："))
        self.zone_edges = QLineEdit("0.2,0.5,0.8")
        g1l.addWidget(self.zone_edges)
        g1l.addWidget(QLabel("类别名称（逗号分隔，数量 = 边界数+1）："))
        self.zone_names = QLineEdit("低,中,高,极高")
        g1l.addWidget(self.zone_names)
        self.zone_run = QPushButton("运行分区")
        self.zone_run.setObjectName("primary")
        self.zone_run.clicked.connect(self.zone_go)
        g1l.addWidget(self.zone_run)
        pb.addWidget(g1)

        g2 = QGroupBox("矢量边界叠加")
        g2l = QVBoxLayout(g2)
        g2l.addWidget(QLabel("矢量文件（.shp/.geojson/.gpkg）："))
        self.zone_vecpath = QLineEdit("")
        self.zone_vecpath.setPlaceholderText("粘贴或输入矢量文件完整路径")
        g2l.addWidget(self.zone_vecpath)
        pb.addWidget(g2)

        # 图像区
        self.zone_view = MapView("看分区")

        # 垂直 Splitter：上=顶行+参数（可拖），下=图像（占大头）
        topwrap = QWidget()
        twl = QVBoxLayout(topwrap)
        twl.setContentsMargins(0, 0, 0, 0)
        twl.setSpacing(2)
        twl.addWidget(top)
        twl.addWidget(params)

        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(topwrap)
        vsplit.addWidget(self.zone_view)
        vsplit.setStretchFactor(0, 0)
        vsplit.setStretchFactor(1, 1)
        vsplit.setCollapsible(1, False)
        vsplit.setSizes([150, 700])
        root.addWidget(vsplit, 1)
        self.tabs.addTab(w, "🧩 看分区")

    def zone_go(self):
        self.zone_view.ax.clear()
        stt = self._state_at(self.zone_sel_combo)
        if stt is None:
            self.zone_view.draw()
            return
        method = self.zone_method.currentText()
        try:
            arr, tr, crs, nd = self._slice(stt)
        except Exception as e:  # noqa: BLE001
            self.zone_view.draw()
            return
        d = _downsample(arr)
        extent = _extent(tr, arr)
        if method == "按变量/波段/时间切换":
            _imshow_arr(self.zone_view.ax, d, extent, cmap=stt["colormap"],
                        title=f"{stt['name']}｜{self._sel_desc(stt)}", crs=crs)
        elif method == "按数值阈值重分类分区":
            edges = self._parse_floats(self.zone_edges.text(), default=[0.2, 0.5, 0.8])
            names = [x.strip() for x in self.zone_names.text().split(",") if x.strip()]
            if edges:
                cls = reclassify_by_thresholds(arr, edges)
                labels = names if len(names) == len(edges) + 1 else [f"类别{i+1}" for i in range(len(edges)+1)]
                dd = _downsample(cls)
                _imshow_discrete(self.zone_view.ax, dd, labels, extent, "分区结果", crs=crs)
        else:
            self._zone_vector(arr, tr, crs, extent, stt)
        self.zone_view.draw()

    def _zone_vector(self, arr, tr, crs, extent, stt):
        vec_path = self.zone_vecpath.text().strip()
        if not vec_path:
            self.zone_view.ax.set_title("请输入矢量文件路径")
            return
        try:
            import geopandas as gpd
        except Exception:
            self.zone_view.ax.set_title("未安装 geopandas，无法叠加矢量")
            return
        try:
            gdf = gpd.read_file(vec_path)
        except Exception as e:
            self.zone_view.ax.set_title(f"读取矢量失败：{e}")
            return
        d = _downsample(arr)
        _imshow_arr(self.zone_view.ax, d, extent, cmap=stt["colormap"], title="栅格 + 矢量边界", crs=crs)
        for geom in gdf.geometry:
            try:
                if geom.geom_type in ("Polygon", "MultiPolygon"):
                    xs, ys = geom.exterior.coords.xy
                    self.zone_view.ax.plot(list(xs), list(ys), color="red", lw=1.5)
                elif geom.geom_type in ("LineString", "MultiLineString"):
                    xs, ys = geom.coords.xy
                    self.zone_view.ax.plot(list(xs), list(ys), color="red", lw=1.5)
            except Exception:
                continue

    # =====================================================================
    # 像素块分类
    # =====================================================================
    def _build_classify_tab(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # 固定顶行：源图层 + 方法（始终可见）
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(4, 2, 4, 2)
        tl.setSpacing(5)
        h = QHBoxLayout()
        h.addWidget(QLabel("源图层："))
        self.classify_sel_combo = QComboBox()
        self.classify_sel_combo.currentIndexChanged.connect(self.classify_go)
        h.addWidget(self.classify_sel_combo, 1)
        tl.addLayout(h)
        self.classify_method = QComboBox()
        self.classify_method.addItems(["阈值重分类", "矩形 ROI 标注", "非监督 (k-means)"])
        self.classify_method.currentTextChanged.connect(self.classify_go)
        tl.addWidget(self.classify_method)

        # 可折叠参数区（默认折叠）
        params = CollapsibleBox("▼ 参数设置（点击展开/折叠）", expanded=False)
        pb = params.body_layout

        g1 = QGroupBox("阈值重分类")
        g1l = QVBoxLayout(g1)
        self.cls_edges = QLineEdit("0.2,0.5,0.8")
        self.cls_names = QLineEdit("低,中,高,极高")
        self.cls_run = QPushButton("运行阈值分类")
        self.cls_run.setObjectName("primary")
        self.cls_run.clicked.connect(self.classify_go)
        self.cls_export = QPushButton("导出分类结果为 GeoTIFF…")
        self.cls_export.clicked.connect(self._classify_export)
        g1l.addWidget(QLabel("阈值边界（升序，逗号分隔）：")); g1l.addWidget(self.cls_edges)
        g1l.addWidget(QLabel("类别名称（逗号分隔）：")); g1l.addWidget(self.cls_names)
        g1l.addWidget(self.cls_run)
        g1l.addWidget(self.cls_export)
        pb.addWidget(g1)

        g2 = QGroupBox("矩形 ROI 标注")
        g2l = QVBoxLayout(g2)
        self.roi_class_spin = QSpinBox()
        self.roi_class_spin.setRange(1, 30)
        self.roi_class_spin.setValue(1)
        self.roi_class_name = QLineEdit("类别 1")
        self.roi_clear = QPushButton("清空标注")
        self.roi_clear.setObjectName("danger")
        self.roi_clear.clicked.connect(self._roi_clear)
        rh = QHBoxLayout(); rh.addWidget(QLabel("类别号：")); rh.addWidget(self.roi_class_spin)
        rh.addWidget(QLabel("名称：")); rh.addWidget(self.roi_class_name, 1)
        g2l.addLayout(rh)
        g2l.addWidget(QLabel("提示：在下方图上按住拖动出矩形即可标注当前类别"))
        g2l.addWidget(self.roi_clear)
        pb.addWidget(g2)

        g3 = QGroupBox("非监督 k-means")
        g3l = QVBoxLayout(g3)
        self.km_n = QSlider(Qt.Horizontal)
        self.km_n.setRange(2, 12)
        self.km_n.setValue(5)
        self.km_run = QPushButton("运行 k-means 分类")
        self.km_run.setObjectName("primary")
        self.km_run.clicked.connect(self.classify_go)
        kh = QHBoxLayout(); kh.addWidget(QLabel("聚类数 k：")); kh.addWidget(self.km_n, 1)
        self.km_n_val = QLabel("5")
        self.km_n.valueChanged.connect(lambda v: self.km_n_val.setText(str(v)))
        kh.addWidget(self.km_n_val)
        g3l.addLayout(kh)
        g3l.addWidget(self.km_run)
        pb.addWidget(g3)

        self.classify_view = MapView("像素块分类")

        topwrap = QWidget()
        twl = QVBoxLayout(topwrap)
        twl.setContentsMargins(0, 0, 0, 0)
        twl.setSpacing(2)
        twl.addWidget(top)
        twl.addWidget(params)

        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(topwrap)
        vsplit.addWidget(self.classify_view)
        vsplit.setStretchFactor(0, 0)
        vsplit.setStretchFactor(1, 1)
        vsplit.setCollapsible(1, False)
        vsplit.setSizes([150, 700])
        root.addWidget(vsplit, 1)
        self.tabs.addTab(w, "🎨 像素块分类")
        self._classify_sel = None

    def classify_go(self):
        self.classify_view.ax.clear()
        stt = self._state_at(self.classify_sel_combo)
        self._classify_sel = stt
        if stt is None:
            self.classify_view.draw()
            return
        method = self.classify_method.currentText()
        try:
            arr, tr, crs, nd = self._slice(stt)
        except Exception:
            self.classify_view.draw()
            return
        d = _downsample(arr)
        extent = _extent(tr, arr)
        if method == "阈值重分类":
            edges = self._parse_floats(self.cls_edges.text(), default=[0.2, 0.5, 0.8])
            names = [x.strip() for x in self.cls_names.text().split(",") if x.strip()]
            if edges:
                cls = reclassify_by_thresholds(arr, edges)
                labels = names if len(names) == len(edges)+1 else [f"类别{i+1}" for i in range(len(edges)+1)]
                _imshow_discrete(self.classify_view.ax, _downsample(cls), labels, extent, "分类结果", crs=crs)
        elif method == "矩形 ROI 标注":
            self._classify_roi(arr, tr, crs, extent, stt)
            self.classify_view.draw()
            return
        elif method == "非监督 (k-means)":
            n = self.km_n.value()
            cls = kmeans_classify(arr, n_clusters=n)
            labels = [f"类 {i+1}" for i in range(n)]
            _imshow_discrete(self.classify_view.ax, _downsample(cls), labels, extent, f"k-means (k={n})", crs=crs)
        self.classify_view.draw()

    def _classify_roi(self, arr, tr, crs, extent, stt):
        _imshow_arr(self.classify_view.ax, _downsample(arr), extent, cmap=stt["colormap"],
                    title="在图上拖出矩形标注当前类别", colorbar=False, crs=crs)
        cid = self.roi_class_spin.value()
        cname = self.roi_class_name.text().strip() or f"类别{cid}"
        self.roi["class_names"][cid] = cname
        # 已标注预览
        if self.roi["boxes"]:
            masks = [roi_to_class_mask(arr.shape, boxes, c, tr, nodata=0)
                     for c, boxes in self.roi["boxes"].items()]
            merged = merge_class_masks(masks, nodata=0)
            labels = [self.roi["class_names"].get(c, f"类别{c}") for c in sorted(self.roi["boxes"].keys())]
            _imshow_discrete(self.classify_view.ax, _downsample(merged), labels, extent, "标注预览", crs=crs)

        def on_select(eclick, erelease):
            x0, y0, x1, y1 = eclick.xdata, eclick.ydata, erelease.xdata, erelease.ydata
            if None in (x0, y0, x1, y1):
                return
            rect = (float(x0), float(y0), float(x1), float(y1))
            cid2 = self.roi_class_spin.value()
            cname2 = self.roi_class_name.text().strip() or f"类别{cid2}"
            self.roi["class_names"][cid2] = cname2
            self.roi["boxes"].setdefault(cid2, []).append(rect)
            self.classify_go()

        if getattr(self, "_roi_selector", None) is not None:
            try:
                self._roi_selector.disconnect_events()
            except Exception:
                pass
        self._roi_selector = RectangleSelector(
            self.classify_view.ax, on_select, useblit=True,
            button=[1], minspanx=2, minspany=2, spancoords="data", interactive=False)
        self.classify_view.draw()

    def _roi_clear(self):
        self.roi["boxes"] = {}
        self.classify_go()

    def _classify_export(self):
        stt = self._classify_sel
        if stt is None:
            return
        method = self.classify_method.currentText()
        try:
            arr, tr, crs, nd = self._slice(stt)
        except Exception:
            return
        out, _ = QFileDialog.getSaveFileName(self, "导出分类结果",
                                             f"{os.path.splitext(stt['name'])[0]}_分类.tif",
                                             "GeoTIFF (*.tif)")
        if not out:
            return
        try:
            if method == "阈值重分类":
                edges = self._parse_floats(self.cls_edges.text(), default=[0.2, 0.5, 0.8])
                names = [x.strip() for x in self.cls_names.text().split(",") if x.strip()]
                cls = reclassify_by_thresholds(arr, edges)
                labels = names if len(names) == len(edges)+1 else [f"类别{i+1}" for i in range(len(edges)+1)]
            elif method == "矩形 ROI 标注":
                if not self.roi["boxes"]:
                    QMessageBox.warning(self, "提示", "尚未标注任何矩形。")
                    return
                masks = [roi_to_class_mask(arr.shape, boxes, c, tr, nodata=0)
                         for c, boxes in self.roi["boxes"].items()]
                cls = merge_class_masks(masks, nodata=0)
                labels = [self.roi["class_names"].get(c, f"类别{c}") for c in sorted(self.roi["boxes"].keys())]
            else:
                n = self.km_n.value()
                cls = kmeans_classify(arr, n_clusters=n)
                labels = [f"类 {i+1}" for i in range(n)]
            export_classification(out, cls, tr, crs, labels, nodata=0)
            QMessageBox.information(self, "已保存", out)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "导出失败", str(e))

    # =====================================================================
    # 坐标系与配准
    # =====================================================================
    def _build_crs_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        g0 = QGroupBox("各图层坐标系")
        g0l = QVBoxLayout(g0)
        self.crs_table = QTableWidget(0, 2)
        self.crs_table.setHorizontalHeaderLabels(["图层", "坐标系"])
        self.crs_table.horizontalHeader().setStretchLastSection(True)
        g0l.addWidget(self.crs_table)
        self.crs_info = QLabel("")
        self.crs_info.setWordWrap(True)
        g0l.addWidget(self.crs_info)
        layout.addWidget(g0)

        g1 = QGroupBox("统一重投影并导出")
        g1l = QVBoxLayout(g1)
        h = QHBoxLayout()
        h.addWidget(QLabel("目标 EPSG："))
        self.crs_target = QLineEdit("4326")
        self.crs_target.setToolTip("例如 4326(WGS84) / 3857(Web墨卡托) / 32649(UTM 49N)")
        h.addWidget(self.crs_target, 1)
        g1l.addLayout(h)
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("输出目录："))
        self.crs_outdir = QLineEdit("")
        self.crs_outdir.setPlaceholderText("选择一个文件夹存放重投影结果")
        h2.addWidget(self.crs_outdir, 1)
        self.crs_outbtn = QPushButton("浏览…")
        self.crs_outbtn.clicked.connect(self._pick_dir)
        h2.addWidget(self.crs_outbtn)
        g1l.addLayout(h2)
        self.crs_run = QPushButton("重投影并导出（所有图层 → 同一坐标系）")
        self.crs_run.setObjectName("primary")
        self.crs_run.clicked.connect(self._crs_run)
        g1l.addWidget(self.crs_run)
        layout.addWidget(g1)

        # 网格对齐：HDF/TIF 经纬度不一致时，将一个对齐到另一个的网格
        g2 = QGroupBox("网格对齐（HDF / TIF 经纬度对齐）")
        g2l = QVBoxLayout(g2)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("源图层（被重采样）："))
        self.align_src_combo = QComboBox()
        r1.addWidget(self.align_src_combo, 1)
        r1.addWidget(QLabel("参考图层（目标网格）："))
        self.align_ref_combo = QComboBox()
        r1.addWidget(self.align_ref_combo, 1)
        g2l.addLayout(r1)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("重采样："))
        self.align_method = QComboBox()
        self.align_method.addItems(["bilinear", "nearest"])
        r2.addWidget(self.align_method)
        r2.addWidget(QLabel("输出文件："))
        self.align_out = QLineEdit("")
        self.align_out.setPlaceholderText("选择 .tif 输出路径")
        r2.addWidget(self.align_out, 1)
        self.align_outbtn = QPushButton("浏览…")
        self.align_outbtn.clicked.connect(self._pick_align_out)
        r2.addWidget(self.align_outbtn)
        g2l.addLayout(r2)
        self.align_btn = QPushButton("对齐并导出")
        self.align_btn.setObjectName("primary")
        self.align_btn.clicked.connect(self._align_go)
        g2l.addWidget(self.align_btn)
        self.align_info = QLabel("将源图层重采样到参考图层的 transform/CRS/尺寸，输出 GeoTIFF。")
        self.align_info.setWordWrap(True)
        self.align_info.setStyleSheet("color:#8a9099; font-size:12px;")
        g2l.addWidget(self.align_info)
        layout.addWidget(g2)

        layout.addStretch(1)
        self.tabs.addTab(w, "🌐 坐标系与配准")
        self.crs_table.itemSelectionChanged.connect(lambda: None)

    def _refresh_crs_tab(self):
        self.crs_table.setRowCount(len(self.states))
        rows = []
        for i, s in enumerate(self.states):
            self.crs_table.setItem(i, 0, QTableWidgetItem(s["name"]))
            self.crs_table.setItem(i, 1, QTableWidgetItem(s["crs_label"]))
            rows.append(s["crs_label"])
        labels = set(rows)
        if len(self.states) == 0:
            self.crs_info.setText("尚未加载任何数据。")
        elif len(labels) <= 1:
            self.crs_info.setText("✅ 所有图层坐标系一致，可直接叠加/对比。")
        else:
            self.crs_info.setText("⚠️ 坐标系不一致：已在不同标签页分屏显示；可在此统一重投影。")

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if d:
            self.crs_outdir.setText(d)

    def _crs_run(self):
        if not self.states:
            return
        out_dir = self.crs_outdir.text().strip()
        if not out_dir or not os.path.isdir(out_dir):
            QMessageBox.warning(self, "提示", "请先选择有效的输出目录。")
            return
        target = self.crs_target.text().strip()
        msgs = []
        for s in self.states:
            out_name = f"reproj_{os.path.splitext(s['name'])[0]}.tif"
            out_path = os.path.join(out_dir, out_name)
            try:
                reproject_slice(s["layer"], s["sel"], target, out_path)
                msgs.append(f"✅ {s['name']} -> {out_path}")
            except Exception as e:  # noqa: BLE001
                msgs.append(f"❌ {s['name']} 失败：{e}")
        QMessageBox.information(self, "重投影结果", "\n".join(msgs))

    def _pick_align_out(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "选择对齐输出文件", "", "GeoTIFF (*.tif);;所有文件 (*.*)")
        if path:
            self.align_out.setText(path)

    def _align_go(self):
        src_idx = self.align_src_combo.currentIndex()
        ref_idx = self.align_ref_combo.currentIndex()
        if src_idx < 0 or ref_idx < 0:
            QMessageBox.warning(self, "提示", "请选择源图层和参考图层。")
            return
        if src_idx == ref_idx:
            QMessageBox.warning(self, "提示", "源图层和参考图层不能相同。")
            return
        out = self.align_out.text().strip()
        if not out:
            QMessageBox.warning(self, "提示", "请选择输出文件路径。")
            return
        stt_src = self.states[src_idx]
        stt_ref = self.states[ref_idx]
        try:
            arr_src, tr_src, crs_src, nd_src = self._slice(stt_src)
            arr_ref, tr_ref, crs_ref, nd_ref = self._slice(stt_ref)
        except Exception as e:
            QMessageBox.critical(self, "读取失败", str(e))
            return
        if crs_ref is None:
            QMessageBox.warning(self, "提示", "参考图层无坐标系（CRS=None），无法作为对齐目标。")
            return
        method = self.align_method.currentText()
        try:
            aligned = resample_to_grid(
                arr_src, tr_src, crs_src, arr_ref.shape, tr_ref, crs_ref,
                resampling=method)
        except Exception as e:
            QMessageBox.critical(self, "对齐失败", str(e))
            return
        try:
            write_geotiff(out, aligned, tr_ref, crs_ref, dtype="float32",
                          nodata=np.nan if nd_src is None else nd_src)
        except Exception as e:
            QMessageBox.critical(self, "写出失败", str(e))
            return
        self.align_info.setText(
            f"✅ 已对齐：{stt_src['name']} → {stt_ref['name']} 的网格 "
            f"({arr_ref.shape[1]}×{arr_ref.shape[0]})，输出：{out}")
        QMessageBox.information(self, "对齐完成",
                                f"已导出：{out}\n形状：{arr_ref.shape[1]}×{arr_ref.shape[0]}\n"
                                f"CRS：{crs_ref}")

    # =====================================================================
    # 量测 & 拾取
    # =====================================================================
    def _build_measure_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        h = QHBoxLayout()
        h.addWidget(QLabel("底图图层："))
        self.measure_sel_combo = QComboBox()
        self.measure_sel_combo.currentIndexChanged.connect(self.measure_go)
        h.addWidget(self.measure_sel_combo, 1)
        self.measure_clear = QPushButton("清除测点")
        self.measure_clear.setObjectName("danger")
        self.measure_clear.clicked.connect(self._measure_clear)
        h.addWidget(self.measure_clear)
        layout.addLayout(h)
        self.measure_view = MapView("量测 & 拾取")
        self.measure_view.connect_pick(self._measure_on_click)
        layout.addWidget(self.measure_view, 1)
        self.measure_info = QLabel("💡 在图上点击添加测点：≥2 点显示总距离，≥3 点额外显示面积。")
        self.measure_info.setWordWrap(True)
        self.measure_info.setStyleSheet("color:#9aa7ff; padding:2px;")
        layout.addWidget(self.measure_info)
        self.measure_table = QTableWidget(0, 3)
        self.measure_table.setHorizontalHeaderLabels(["点", "X", "Y"])
        self.measure_table.setMinimumHeight(120)
        layout.addWidget(self.measure_table)
        self.tabs.addTab(w, "📏 量测 & 拾取")
        self.measure_points = []

    def _refresh_measure_combo(self):
        self.measure_sel_combo.blockSignals(True)
        self.measure_sel_combo.clear()
        for s in self.states:
            self.measure_sel_combo.addItem(f"[{s['kind'].upper()}] {s['name']}")
        self.measure_sel_combo.blockSignals(False)

    def _measure_on_click(self, x, y):
        self.measure_points.append((x, y))
        self._measure_render()

    def _measure_clear(self):
        self.measure_points = []
        self._measure_render()

    def _measure_render(self):
        stt = self._state_at(self.measure_sel_combo)
        if stt is None:
            self.measure_view.ax.clear()
            self.measure_view.draw()
            return
        arr, tr, crs, nd = self._slice(stt)
        d = _downsample(arr)
        extent = _extent(tr, arr)
        _imshow_arr(self.measure_view.ax, d, extent, cmap=stt["colormap"],
                    title=f"{stt['name']}｜点击拾取/量测", colorbar=False, crs=crs)
        pts = self.measure_points
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            self.measure_view.ax.plot(xs, ys, color="red", lw=2, marker="o", ms=6)
            if len(pts) >= 3:
                self.measure_view.ax.plot([pts[0][0], pts[-1][0]], [pts[0][1], pts[-1][1]],
                                          color="red", lw=2)
            length = _geo_length(pts, crs)
            area = _geo_area(pts, crs) if len(pts) >= 3 else 0.0
            info = f"📏 总距离：{_fmt_length(length)}"
            if len(pts) >= 3:
                info += f"　｜　📐 面积：{_fmt_area(area)}"
            if tr is None:
                info += "\n（坐标系无投影信息，距离按像素单位）"
            self.measure_info.setText(info)
            self._measure_table(pts)
        else:
            self.measure_info.setText("在图上点击添加测点。")
        self.measure_view.draw()

    def _measure_table(self, pts):
        cols = ["点", "X", "Y"] + [s["name"] for s in self.states]
        self.measure_table.setColumnCount(len(cols))
        self.measure_table.setHorizontalHeaderLabels(cols)
        self.measure_table.setRowCount(len(pts))
        for k, (x, y) in enumerate(pts):
            self.measure_table.setItem(k, 0, QTableWidgetItem(str(k + 1)))
            self.measure_table.setItem(k, 1, QTableWidgetItem(f"{x:.5f}"))
            self.measure_table.setItem(k, 2, QTableWidgetItem(f"{y:.5f}"))
            for j, s in enumerate(self.states):
                a2, tr2, crs2, _ = self._slice(s)
                v = _value_at(a2, tr2, x, y)
                self.measure_table.setItem(k, 3 + j, QTableWidgetItem("—" if v is None else f"{v:.4g}"))

    def measure_go(self):
        self.measure_points = []
        self._measure_render()

    # =====================================================================
    # 时间动画
    # =====================================================================
    def _build_anim_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        h = QHBoxLayout()
        h.addWidget(QLabel("NC 图层："))
        self.anim_sel_combo = QComboBox()
        self.anim_sel_combo.currentIndexChanged.connect(self._anim_layer_changed)
        h.addWidget(self.anim_sel_combo, 1)
        h.addWidget(QLabel("变量："))
        self.anim_var_combo = QComboBox()
        self.anim_var_combo.currentTextChanged.connect(self._anim_var_changed)
        h.addWidget(self.anim_var_combo, 1)
        layout.addLayout(h)
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("帧间隔(ms)："))
        self.anim_dur = QSlider(Qt.Horizontal)
        self.anim_dur.setRange(50, 1000)
        self.anim_dur.setValue(250)
        h2.addWidget(self.anim_dur, 1)
        self.anim_play = QPushButton("▶ 播放")
        self.anim_play.clicked.connect(self._anim_play)
        h2.addWidget(self.anim_play)
        self.anim_export = QPushButton("导出 GIF...")
        self.anim_export.clicked.connect(self._anim_export_gif)
        h2.addWidget(self.anim_export)
        layout.addLayout(h2)
        self.anim_slider = QSlider(Qt.Horizontal)
        self.anim_slider.valueChanged.connect(self._anim_slider_changed)
        layout.addWidget(self.anim_slider)
        self.anim_label = QLabel("")
        layout.addWidget(self.anim_label)
        # 进度条：NC 逐帧预读较耗时，给用户可见的加载反馈
        self.anim_progress = QProgressBar()
        self.anim_progress.setVisible(False)
        self.anim_progress.setTextVisible(True)
        layout.addWidget(self.anim_progress)
        self.anim_view = MapView("时间动画", with_toolbar=True)
        layout.addWidget(self.anim_view, 1)
        self.tabs.addTab(w, "⏱️ 时间动画")
        self.anim_timer = QTimer()
        self.anim_timer.timeout.connect(self._anim_tick)
        self.anim_idxs = []
        self.anim_frame = 0

    def _refresh_anim_combo(self):
        self.anim_sel_combo.blockSignals(True)
        self.anim_sel_combo.clear()
        nc_states = [s for s in self.states if s["kind"] == "nc"]
        any_with_time = False
        for s in nc_states:
            n = len(s.get("time_labels") or [])
            if n:
                any_with_time = True
                self.anim_sel_combo.addItem(f"[NC] {s['name']}  （{n} 个时间步）")
        if not any_with_time:
            # 明确告诉用户为什么没有可选项，而不是留个空框
            if not self.states:
                self.anim_sel_combo.addItem("（尚未加载任何图层）")
            elif not nc_states:
                self.anim_sel_combo.addItem("（未检测到 NetCDF .nc 图层）")
            else:
                self.anim_sel_combo.addItem("（已加载的 NC 未识别出时间维）")
        self.anim_sel_combo.blockSignals(False)

        # 空工程时也显示占位提示，避免下拉完全空白
        if not self.states and self.anim_sel_combo.count() == 0:
            self.anim_sel_combo.blockSignals(True)
            self.anim_sel_combo.addItem("（尚未加载任何图层）")
            self.anim_sel_combo.blockSignals(False)

        # 同步提示到标签，避免下拉为空时用户完全不知道原因
        if any_with_time:
            self.anim_label.setText("就绪：选择一个 NC 图层，点播放或拖动下方滑块。")
        else:
            if not self.states:
                self.anim_label.setText("尚未加载任何图层。请先拖入或打开一个带时间维的 .nc 文件。")
            elif not nc_states:
                self.anim_label.setText("当前没有 NetCDF(.nc) 图层。时间动画仅支持带时间维的 NC 文件。")
            else:
                names = ", ".join(s["name"] for s in nc_states)
                self.anim_label.setText(
                    f"已加载 NC（{names}）但未识别出时间维。请确认该文件含 time/日期类维度。")

        # 有可选项时自动选中第一个，让动画直接可用
        if any_with_time and self.anim_sel_combo.count() > 0:
            self.anim_sel_combo.blockSignals(True)
            self.anim_sel_combo.setCurrentIndex(0)
            self.anim_sel_combo.blockSignals(False)
        self._refresh_anim_var_combo()

    def _anim_nc_states(self):
        return [s for s in self.states if s["kind"] == "nc" and s.get("time_labels")]

    def _anim_current_state(self):
        nc_states = self._anim_nc_states()
        idx = self.anim_sel_combo.currentIndex()
        if 0 <= idx < len(nc_states):
            return nc_states[idx]
        return None

    def _refresh_anim_var_combo(self):
        """根据当前选中的 NC 图层，填充可选变量。"""
        self.anim_var_combo.blockSignals(True)
        self.anim_var_combo.clear()
        stt = self._anim_current_state()
        if stt is not None:
            self.anim_var_combo.addItems(stt.get("variables", []))
            cur = stt["sel"].get("variable")
            if cur in stt.get("variables", []):
                self.anim_var_combo.setCurrentText(cur)
        self.anim_var_combo.blockSignals(False)

    def _anim_layer_changed(self, idx):
        self._refresh_anim_var_combo()
        self.anim_go()

    def _anim_var_changed(self, var):
        stt = self._anim_current_state()
        if stt is None or not var:
            return
        stt["sel"]["variable"] = var
        stt["sel"]["extra"] = {}
        self.anim_go()

    def anim_go(self):
        self.anim_timer.stop()
        self.anim_play.setText("▶ 播放")
        stt = self._anim_current_state()
        if stt is None:
            self.anim_view.ax.clear()
            self.anim_view.draw()
            self.anim_progress.setVisible(False)
            self.anim_label.setText("需要加载带时间维的 NetCDF 图层。")
            return
        # 应用当前选中的变量
        var = self.anim_var_combo.currentText()
        if var and var in stt.get("variables", []):
            stt["sel"]["variable"] = var
        tlabels = stt["time_labels"]
        max_frames = 120
        step_t = max(1, (len(tlabels) + max_frames - 1) // max_frames)
        idxs = list(range(0, len(tlabels), step_t))
        if idxs[-1] != len(tlabels) - 1:
            idxs.append(len(tlabels) - 1)
        self.anim_idxs = idxs
        self.anim_stt = stt
        # 预读各帧（降采样）+ 全局 min/max。逐帧读 NC 较耗时，给进度条 + 逐帧刷新界面
        self.anim_frames = []
        gmin, gmax = np.inf, -np.inf
        n = len(idxs)
        self.anim_progress.setVisible(True)
        self.anim_progress.setRange(0, n)
        self.anim_progress.setValue(0)
        self.anim_label.setText(f"正在加载 {n} 帧…")
        QApplication.processEvents()
        try:
            for k, t in enumerate(idxs):
                a, tr, crs, _ = self._read_nc_time(stt, t)
                d = _downsample(a)
                f = d[np.isfinite(d)]
                if f.size:
                    gmin = min(gmin, float(np.nanmin(f)))
                    gmax = max(gmax, float(np.nanmax(f)))
                self.anim_frames.append((d, tr, crs, _extent(tr, a)))
                self.anim_progress.setValue(k + 1)
                self.anim_label.setText(f"正在加载 {k + 1}/{n} 帧…")
                QApplication.processEvents()
        finally:
            self.anim_progress.setVisible(False)
        if not np.isfinite(gmin):
            gmin, gmax = 0.0, 1.0
        if gmax <= gmin:
            gmax = gmin + 1e-9
        self.anim_gmin, self.anim_gmax = gmin, gmax
        self.anim_slider.setRange(0, len(idxs) - 1)
        self.anim_slider.setValue(0)
        self.anim_frame = 0
        self._anim_render()

    def _read_nc_time(self, stt, t):
        sel = dict(stt["sel"])
        sel["t"] = t
        return read_slice(stt["layer"], sel)

    def _anim_render(self):
        if not self.anim_frames:
            return
        d, tr, crs, extent = self.anim_frames[self.anim_frame]
        t = self.anim_idxs[self.anim_frame]
        var = self.anim_stt["sel"].get("variable")
        vname = f"{var}｜" if var else ""
        title = f"{self.anim_stt['name']}｜{vname}{self.anim_stt['time_labels'][t]}"
        _imshow_arr(self.anim_view.ax, d, extent, vmin=self.anim_gmin, vmax=self.anim_gmax,
                    cmap=self.anim_stt["colormap"], title=title, colorbar=False, crs=crs)
        self.anim_view.draw()
        self.anim_label.setText(f"帧 {self.anim_frame+1}/{len(self.anim_idxs)} ｜ {self.anim_stt['time_labels'][t]}")

    def _anim_slider_changed(self, v):
        if v != self.anim_frame:
            self.anim_frame = v
            self._anim_render()

    def _anim_play(self):
        if not self.anim_frames:
            return
        if self.anim_timer.isActive():
            self.anim_timer.stop()
            self.anim_play.setText("▶ 播放")
        else:
            self.anim_play.setText("⏸ 暂停")
            self.anim_timer.start(self.anim_dur.value())

    def _anim_tick(self):
        self.anim_frame = (self.anim_frame + 1) % len(self.anim_idxs)
        self.anim_slider.setValue(self.anim_frame)
        self._anim_render()

    def _anim_export_gif(self):
        stt = getattr(self, "anim_stt", None)
        if stt is None or not self.anim_idxs:
            return
        out, _ = QFileDialog.getSaveFileName(self, "导出 GIF",
                                             f"{os.path.splitext(stt['name'])[0]}_动画.gif",
                                             "GIF (*.gif)")
        if not out:
            return
        frames = []
        dur = max(50, self.anim_dur.value())
        for t in self.anim_idxs:
            a, tr, crs, _ = self._read_nc_time(stt, t)
            d = _downsample(a, max_size=480)
            f = d[np.isfinite(d)]
            lo = float(np.nanpercentile(f, 2)) if f.size else 0.0
            hi = float(np.nanpercentile(f, 98)) if f.size else 1.0
            if hi <= lo:
                hi = lo + 1e-9
            cmap = _mpl_cmap(stt["colormap"])
            rgb = cmap(Normalize(vmin=lo, vmax=hi)(np.ma.masked_invalid(d)))
            rgb = (rgb * 255).astype(np.uint8)
            im = Image.fromarray(rgb[..., :3]).convert("RGB")
            frames.append(im)
        try:
            frames[0].save(out, save_all=True, append_images=frames[1:], duration=dur, loop=0)
            QMessageBox.information(self, "已保存", out)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "导出失败", str(e))

    # =====================================================================
    # 栅格计算器
    # =====================================================================
    def _build_calc_tab(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # 图层选择
        row = QHBoxLayout()
        row.addWidget(QLabel("图层 A："))
        self.calc_a_combo = QComboBox()
        row.addWidget(self.calc_a_combo, 1)
        self.calc_use_b = QCheckBox("使用图层 B")
        self.calc_use_b.setChecked(True)
        row.addWidget(self.calc_use_b)
        row.addWidget(QLabel("图层 B："))
        self.calc_b_combo = QComboBox()
        row.addWidget(self.calc_b_combo, 1)
        root.addLayout(row)

        # 表达式
        root.addWidget(QLabel("表达式（变量 A、B；可用 np.log/np.sqrt 等）："))
        self.calc_expr = QLineEdit("A - B")
        self.calc_expr.setPlaceholderText("例如：A - B、(A-B)/(A+B)、A * 0.1、np.log(A)")
        root.addWidget(self.calc_expr)

        # 常用表达式快捷按钮
        presets = QHBoxLayout()
        for txt in ["A - B", "A + B", "A * B", "(A-B)/(A+B)", "A * 0.1", "np.log(A)"]:
            btn = QPushButton(txt)
            btn.setFlat(True)
            btn.clicked.connect(lambda checked, t=txt: self.calc_expr.setText(t))
            presets.addWidget(btn)
        presets.addStretch()
        root.addLayout(presets)

        # 结果名称 + 计算按钮
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("结果名称："))
        self.calc_name = QLineEdit("calc_result")
        row2.addWidget(self.calc_name, 1)
        self.calc_btn = QPushButton("计算并加入图层")
        self.calc_btn.clicked.connect(self._calc_go)
        row2.addWidget(self.calc_btn)
        root.addLayout(row2)

        self.calc_info = QLabel("")
        self.calc_info.setWordWrap(True)
        self.calc_info.setStyleSheet("color:#8a9099; font-size:12px;")
        root.addWidget(self.calc_info)

        root.addStretch()
        self.tabs.addTab(w, "栅格计算")

    def _calc_go(self):
        a_idx = self.calc_a_combo.currentIndex()
        if a_idx < 0 or a_idx >= len(self.states):
            self.calc_info.setText("请先加载图层。")
            return
        expr = self.calc_expr.text().strip()
        if not expr:
            self.calc_info.setText("表达式不能为空。")
            return

        stt_a = self.states[a_idx]
        try:
            arr_a, tr_a, crs_a, nd_a = self._slice(stt_a)
        except Exception as e:
            self.calc_info.setText(f"读取图层 A 失败：{e}")
            return

        namespace = {"A": arr_a, "np": np, "__builtins__": {}}
        align_note = ""
        if self.calc_use_b.isChecked():
            b_idx = self.calc_b_combo.currentIndex()
            if b_idx < 0 or b_idx >= len(self.states):
                self.calc_info.setText("请选择图层 B，或取消勾选。")
                return
            stt_b = self.states[b_idx]
            try:
                arr_b, tr_b, crs_b, nd_b = self._slice(stt_b)
            except Exception as e:
                self.calc_info.setText(f"读取图层 B 失败：{e}")
                return
            # B 与 A 网格不一致时自动重采样对齐到 A
            if (arr_b.shape != arr_a.shape or tr_b != tr_a or
                    (crs_b is not None and crs_a is not None and crs_b != crs_a)):
                try:
                    arr_b = resample_to_grid(
                        arr_b, tr_b, crs_b, arr_a.shape, tr_a, crs_a)
                    align_note = "（B 已自动对齐到 A 的网格）"
                except Exception as e:
                    self.calc_info.setText(f"B 对齐到 A 失败：{e}")
                    return
            namespace["B"] = arr_b

        try:
            result = eval(expr, namespace, {})
        except Exception as e:
            self.calc_info.setText(f"表达式错误：{type(e).__name__}: {e}")
            return

        result = np.asarray(result, dtype=np.float32)
        if result.shape != arr_a.shape:
            self.calc_info.setText(
                f"结果形状 {result.shape} 与 A {arr_a.shape} 不一致，请检查表达式。")
            return

        name = self.calc_name.text().strip() or "calc_result"
        tmp = os.path.join(tempfile.gettempdir(), f"_gv_calc_{int(time.time()*1000)}.tif")
        try:
            write_geotiff(tmp, result, tr_a, crs_a, dtype="float32",
                          nodata=np.nan if nd_a is None else nd_a)
        except Exception as e:
            self.calc_info.setText(f"写出失败：{e}")
            return
        _RESULT_TEMPS.add(tmp)
        self.add_layer(tmp, display_name=name, computed=True)
        self.calc_info.setText(
            f"计算完成：{name}，shape={result.shape}{align_note}，已加入图层列表。")

    # =====================================================================
    # 矢量裁剪
    # =====================================================================
    def _build_clip_tab(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        row = QHBoxLayout()
        row.addWidget(QLabel("待裁剪图层："))
        self.clip_src_combo = QComboBox()
        row.addWidget(self.clip_src_combo, 1)
        root.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("矢量边界："))
        self.clip_vec = QLineEdit("")
        self.clip_vec.setPlaceholderText("选择 .shp / .geojson / .gpkg")
        row2.addWidget(self.clip_vec, 1)
        self.clip_vecbtn = QPushButton("浏览…")
        self.clip_vecbtn.clicked.connect(self._pick_clip_vec)
        row2.addWidget(self.clip_vecbtn)
        root.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("模式："))
        self.clip_mode = QComboBox()
        self.clip_mode.addItems(["保留矢量范围内", "保留矢量范围外（掩膜取反）"])
        row3.addWidget(self.clip_mode)
        row3.addStretch()
        root.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("输出文件："))
        self.clip_out = QLineEdit("")
        self.clip_out.setPlaceholderText("选择 .tif 输出路径")
        row4.addWidget(self.clip_out, 1)
        self.clip_outbtn = QPushButton("浏览…")
        self.clip_outbtn.clicked.connect(self._pick_clip_out)
        row4.addWidget(self.clip_outbtn)
        root.addLayout(row4)

        self.clip_btn = QPushButton("裁剪并导出")
        self.clip_btn.setObjectName("primary")
        self.clip_btn.clicked.connect(self._clip_go)
        root.addWidget(self.clip_btn)

        self.clip_info = QLabel("用矢量边界裁剪栅格，输出 GeoTIFF。矢量坐标系自动转换到源图层坐标系。")
        self.clip_info.setWordWrap(True)
        self.clip_info.setStyleSheet("color:#8a9099; font-size:12px;")
        root.addWidget(self.clip_info)
        root.addStretch()
        self.tabs.addTab(w, "裁剪与掩膜")

    def _pick_clip_vec(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择矢量边界", "",
            "矢量文件 (*.shp *.geojson *.gpkg *.json);;所有文件 (*.*)")
        if path:
            self.clip_vec.setText(path)

    def _pick_clip_out(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "选择裁剪输出文件", "", "GeoTIFF (*.tif);;所有文件 (*.*)")
        if path:
            self.clip_out.setText(path)

    def _clip_go(self):
        import geopandas as gpd
        import rasterio.mask

        src_idx = self.clip_src_combo.currentIndex()
        if src_idx < 0 or src_idx >= len(self.states):
            QMessageBox.warning(self, "提示", "请选择待裁剪图层。")
            return
        vec_path = self.clip_vec.text().strip()
        if not vec_path or not os.path.isfile(vec_path):
            QMessageBox.warning(self, "提示", "请选择有效的矢量边界文件。")
            return
        out = self.clip_out.text().strip()
        if not out:
            QMessageBox.warning(self, "提示", "请选择输出文件路径。")
            return
        stt = self.states[src_idx]
        try:
            arr, tr, crs, nd = self._slice(stt)
        except Exception as e:
            QMessageBox.critical(self, "读取失败", str(e))
            return
        if crs is None:
            QMessageBox.warning(self, "提示", "源图层无坐标系（CRS=None），无法裁剪。")
            return
        try:
            gdf = gpd.read_file(vec_path)
        except Exception as e:
            QMessageBox.critical(self, "矢量读取失败", str(e))
            return
        if gdf.empty:
            QMessageBox.warning(self, "提示", "矢量文件为空。")
            return
        if gdf.crs is not None:
            try:
                gdf = gdf.to_crs(crs)
            except Exception as e:
                QMessageBox.critical(self, "坐标系转换失败", str(e))
                return
        shapes = [geom for geom in gdf.geometry if geom is not None and not geom.is_empty]
        if not shapes:
            QMessageBox.warning(self, "提示", "矢量文件无有效几何。")
            return
        invert = self.clip_mode.currentIndex() == 1
        # 源数组写出临时 TIF，再用 rasterio.mask 裁剪
        tmp = os.path.join(tempfile.gettempdir(), f"_gv_clip_{int(time.time()*1000)}.tif")
        try:
            write_geotiff(tmp, arr, tr, crs, dtype=str(arr.dtype),
                          nodata=np.nan if nd is None else nd)
            with rasterio.open(tmp) as src:
                out_image, out_transform = rasterio.mask.mask(
                    src, shapes, crop=True, invert=invert,
                    nodata=np.nan if nd is None else nd)
                out_meta = src.meta.copy()
                out_meta.update({
                    "driver": "GTiff",
                    "height": out_image.shape[1],
                    "width": out_image.shape[2],
                    "transform": out_transform,
                })
            with rasterio.open(out, "w", **out_meta) as dst:
                dst.write(out_image)
        except Exception as e:
            QMessageBox.critical(self, "裁剪失败", str(e))
            return
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except (PermissionError, OSError):
                    pass
        self.clip_info.setText(
            f"✅ 裁剪完成：{out_image.shape[2]}×{out_image.shape[1]}，输出：{out}")
        QMessageBox.information(self, "裁剪完成",
                                f"已导出：{out}\n形状：{out_image.shape[2]}×{out_image.shape[1]}")

    # =====================================================================
    # 时间序列统计
    # =====================================================================
    def _build_ts_tab(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        root.addWidget(QLabel("文件列表（按时间顺序排列，每个文件取一个切片）："))
        self.ts_list = QListWidget()
        self.ts_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.ts_list.setMinimumHeight(120)
        root.addWidget(self.ts_list, 1)

        btns = QHBoxLayout()
        add_btn = QPushButton("添加文件…")
        add_btn.clicked.connect(self._ts_add_files)
        btns.addWidget(add_btn)
        rm_btn = QPushButton("移除选中")
        rm_btn.clicked.connect(self._ts_remove_selected)
        btns.addWidget(rm_btn)
        up_btn = QPushButton("上移")
        up_btn.clicked.connect(lambda: self._ts_move(-1))
        btns.addWidget(up_btn)
        down_btn = QPushButton("下移")
        down_btn.clicked.connect(lambda: self._ts_move(1))
        btns.addWidget(down_btn)
        btns.addStretch()
        root.addLayout(btns)

        row = QHBoxLayout()
        row.addWidget(QLabel("聚合方法："))
        self.ts_method = QComboBox()
        self.ts_method.addItems(["mean", "max", "min", "std"])
        row.addWidget(self.ts_method)
        row.addWidget(QLabel("结果名称："))
        self.ts_name = QLineEdit("ts_result")
        row.addWidget(self.ts_name, 1)
        root.addLayout(row)

        self.ts_btn = QPushButton("计算并加入图层")
        self.ts_btn.setObjectName("primary")
        self.ts_btn.clicked.connect(self._ts_go)
        root.addWidget(self.ts_btn)

        self.ts_info = QLabel("添加多个文件（如 12 个月的 GLASS LAI HDF），按时间排序后聚合。网格不一致时自动对齐到第一个文件。")
        self.ts_info.setWordWrap(True)
        self.ts_info.setStyleSheet("color:#8a9099; font-size:12px;")
        root.addWidget(self.ts_info)
        self.tabs.addTab(w, "时间序列")

    def _ts_add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "添加数据文件", "",
            "栅格文件 (*.tif *.tiff *.hdf *.h5 *.nc *.grb);;所有文件 (*.*)")
        for f in files:
            self.ts_list.addItem(f)

    def _ts_remove_selected(self):
        for item in self.ts_list.selectedItems():
            self.ts_list.takeItem(self.ts_list.row(item))

    def _ts_move(self, delta):
        row = self.ts_list.currentRow()
        if row < 0:
            return
        new_row = row + delta
        if new_row < 0 or new_row >= self.ts_list.count():
            return
        item = self.ts_list.takeItem(row)
        self.ts_list.insertItem(new_row, item)
        self.ts_list.setCurrentRow(new_row)

    def _ts_go(self):
        files = [self.ts_list.item(i).text() for i in range(self.ts_list.count())]
        if len(files) < 2:
            QMessageBox.warning(self, "提示", "至少需要 2 个文件。")
            return
        method = self.ts_method.currentText()
        # 读取第一个文件作为参考网格
        try:
            ref_layer = open_layer(files[0])
            ref_stt = self._make_state(ref_layer)
            ref_arr, ref_tr, ref_crs, ref_nd = self._slice(ref_stt)
        except Exception as e:
            QMessageBox.critical(self, "读取失败", f"{files[0]}：{e}")
            return
        arrays = [ref_arr.astype(np.float32)]
        errors = []
        for f in files[1:]:
            try:
                layer = open_layer(f)
                stt = self._make_state(layer)
                arr, tr, crs, nd = self._slice(stt)
                if (arr.shape != ref_arr.shape or tr != ref_tr or
                        (crs is not None and ref_crs is not None and crs != ref_crs)):
                    arr = resample_to_grid(
                        arr, tr, crs, ref_arr.shape, ref_tr, ref_crs)
                arrays.append(arr.astype(np.float32))
            except Exception as e:
                errors.append(f"{os.path.basename(f)}：{e}")
        if len(arrays) < 2:
            QMessageBox.warning(self, "提示", f"有效文件不足 2 个。\n" + "\n".join(errors))
            return
        stack = np.stack(arrays, axis=0)
        try:
            with np.errstate(all="ignore"):
                if method == "mean":
                    result = np.nanmean(stack, axis=0)
                elif method == "max":
                    result = np.nanmax(stack, axis=0)
                elif method == "min":
                    result = np.nanmin(stack, axis=0)
                elif method == "std":
                    result = np.nanstd(stack, axis=0)
                else:
                    result = np.nanmean(stack, axis=0)
        except Exception as e:
            QMessageBox.critical(self, "聚合失败", str(e))
            return
        name = self.ts_name.text().strip() or "ts_result"
        tmp = os.path.join(tempfile.gettempdir(), f"_gv_ts_{int(time.time()*1000)}.tif")
        try:
            write_geotiff(tmp, result, ref_tr, ref_crs, dtype="float32",
                          nodata=np.nan if ref_nd is None else ref_nd)
        except Exception as e:
            QMessageBox.critical(self, "写出失败", str(e))
            return
        _RESULT_TEMPS.add(tmp)
        self.add_layer(tmp, display_name=name, computed=True)
        msg = f"计算完成：{name}，{method} of {len(arrays)} 文件，shape={result.shape}"
        if errors:
            msg += "\n\n以下文件跳过：\n" + "\n".join(errors)
        self.ts_info.setText(msg)
        QMessageBox.information(self, "时间序列统计", msg)

    # =====================================================================
    # NC 切片导出（任意变量 + 时间范围 → TIF 批量 / NC 子集）
    # =====================================================================
    def _build_ncslice_tab(self):
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        row = QHBoxLayout()
        row.addWidget(QLabel("NC 图层："))
        self.ncslice_layer = QComboBox()
        self.ncslice_layer.currentIndexChanged.connect(self._ncslice_refresh_vars)
        row.addWidget(self.ncslice_layer, 1)
        root.addLayout(row)

        # 变量多选
        root.addWidget(QLabel("变量（可多选，Ctrl/Shift）："))
        self.ncslice_var_list = QListWidget()
        self.ncslice_var_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.ncslice_var_list.setMaximumHeight(100)
        self.ncslice_var_list.itemSelectionChanged.connect(self._ncslice_refresh_dims)
        root.addWidget(self.ncslice_var_list)

        # 维度范围容器（动态生成）
        root.addWidget(QLabel("维度范围："))
        self.ncslice_dim_widget = QWidget()
        self.ncslice_dim_layout = QVBoxLayout(self.ncslice_dim_widget)
        self.ncslice_dim_layout.setContentsMargins(0, 0, 0, 0)
        self.ncslice_dim_layout.setSpacing(4)
        self._ncslice_dim_controls = {}  # {dim: (all_chk, start_spin, end_spin)}
        root.addWidget(self.ncslice_dim_widget)

        # 格式 + 输出
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("格式："))
        self.ncslice_format = QComboBox()
        self.ncslice_format.addItems(["TIF（每变量每时间步一个文件）", "NC（多变量子集单文件）"])
        self.ncslice_format.currentIndexChanged.connect(self._ncslice_toggle_format)
        row3.addWidget(self.ncslice_format, 1)
        root.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("输出："))
        self.ncslice_out = QLineEdit("")
        self.ncslice_out.setPlaceholderText("TIF 选目录，NC 选文件")
        row4.addWidget(self.ncslice_out, 1)
        self.ncslice_outbtn = QPushButton("浏览…")
        self.ncslice_outbtn.clicked.connect(self._ncslice_pick_out)
        row4.addWidget(self.ncslice_outbtn)
        root.addLayout(row4)

        self.ncslice_btn = QPushButton("导出")
        self.ncslice_btn.setObjectName("primary")
        self.ncslice_btn.clicked.connect(self._ncslice_go)
        root.addWidget(self.ncslice_btn)

        self.ncslice_info = QLabel("")
        self.ncslice_info.setWordWrap(True)
        self.ncslice_info.setStyleSheet("color:#8a9099; font-size:12px;")
        root.addWidget(self.ncslice_info)
        root.addStretch()
        self.tabs.addTab(w, "NC 切片导出")

    def _ncslice_refresh_vars(self):
        """图层变化时刷新变量列表。"""
        self.ncslice_var_list.blockSignals(True)
        self.ncslice_var_list.clear()
        idx = self.ncslice_layer.currentIndex()
        if 0 <= idx < len(self.states) and self.states[idx]["kind"] == "nc":
            layer = self.states[idx]["layer"]
            for v in layer.variables:
                self.ncslice_var_list.addItem(v)
            self.ncslice_var_list.selectAll()
        self.ncslice_var_list.blockSignals(False)
        self._ncslice_refresh_dims()

    def _ncslice_refresh_dims(self):
        """根据选中变量的维度交集，动态生成维度范围控件。"""
        # 清空旧控件
        while self.ncslice_dim_layout.count():
            item = self.ncslice_dim_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._ncslice_dim_controls = {}

        idx = self.ncslice_layer.currentIndex()
        if not (0 <= idx < len(self.states)):
            return
        stt = self.states[idx]
        if stt["kind"] != "nc":
            return
        layer = stt["layer"]
        selected = [i.text() for i in self.ncslice_var_list.selectedItems()]
        if not selected:
            return
        # 取所有选中变量的非空间维度并集
        all_dims = []
        for v in selected:
            for d in layer._ds[v].dims:
                if d not in (layer.lat_name, layer.lon_name) and d not in all_dims:
                    all_dims.append(d)
        ds = layer._ds
        for dim in all_dims:
            n = int(ds.sizes.get(dim, 1))
            line = QHBoxLayout()
            line.addWidget(QLabel(f"{dim}："))
            all_chk = QCheckBox("全部")
            all_chk.setChecked(True)
            line.addWidget(all_chk)
            line.addWidget(QLabel("起始："))
            s0 = QSpinBox()
            s0.setRange(0, max(n - 1, 0))
            s0.setValue(0)
            s0.setEnabled(False)
            line.addWidget(s0)
            line.addWidget(QLabel("结束："))
            s1 = QSpinBox()
            s1.setRange(0, max(n - 1, 0))
            s1.setValue(max(n - 1, 0))
            s1.setEnabled(False)
            line.addWidget(s1)
            # 显示坐标值标签
            coord_label = QLabel("")
            coord_label.setStyleSheet("color:#8a9099; font-size:11px;")
            line.addWidget(coord_label, 1)
            all_chk.toggled.connect(lambda c, sp0=s0, sp1=s1: (sp0.setEnabled(not c), sp1.setEnabled(not c)))
            s0.valueChanged.connect(lambda v, sp=s0, lbl=coord_label: self._ncslice_dim_label(dim, sp, lbl))
            s1.valueChanged.connect(lambda v, sp=s1, lbl=coord_label: self._ncslice_dim_label(dim, sp, lbl))
            self._ncslice_dim_controls[dim] = (all_chk, s0, s1)
            wrap = QWidget()
            wrap.setLayout(line)
            self.ncslice_dim_layout.addWidget(wrap)

    def _ncslice_dim_label(self, dim, spin, label):
        """显示维度坐标值。"""
        idx = self.ncslice_layer.currentIndex()
        if not (0 <= idx < len(self.states)):
            return
        layer = self.states[idx]["layer"]
        try:
            vals = layer._ds[dim].values
            v = spin.value()
            if v < len(vals):
                label.setText(str(vals[v])[:30])
        except Exception:
            pass

    def _ncslice_toggle_format(self, fmt_idx):
        self.ncslice_out.setPlaceholderText(
            "TIF 选目录" if fmt_idx == 0 else "NC 选文件 (.nc)")

    def _ncslice_pick_out(self):
        if self.ncslice_format.currentIndex() == 0:
            d = QFileDialog.getExistingDirectory(self, "选择输出目录")
            if d:
                self.ncslice_out.setText(d)
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, "输出 NC 文件", "", "NetCDF (*.nc);;所有文件 (*.*)")
            if path:
                self.ncslice_out.setText(path)

    def _ncslice_collect_dim_slices(self, layer):
        """收集每个维度的 slice 对象。"""
        slices = {}
        for dim, (all_chk, s0, s1) in self._ncslice_dim_controls.items():
            if all_chk.isChecked():
                continue  # 不切片，保留全部
            a = min(s0.value(), s1.value())
            b = max(s0.value(), s1.value())
            slices[dim] = slice(a, b + 1)
        return slices

    def _ncslice_go(self):
        import xarray as xr

        idx = self.ncslice_layer.currentIndex()
        if idx < 0 or idx >= len(self.states):
            QMessageBox.warning(self, "提示", "请选择 NC 图层。")
            return
        stt = self.states[idx]
        if stt["kind"] != "nc":
            QMessageBox.warning(self, "提示", "选中的图层不是 NC 文件。")
            return
        layer = stt["layer"]
        selected_vars = [i.text() for i in self.ncslice_var_list.selectedItems()]
        if not selected_vars:
            QMessageBox.warning(self, "提示", "请至少选择一个变量。")
            return
        out = self.ncslice_out.text().strip()
        if not out:
            QMessageBox.warning(self, "提示", "请选择输出路径。")
            return

        dim_slices = self._ncslice_collect_dim_slices(layer)
        fmt = self.ncslice_format.currentIndex()

        try:
            if fmt == 0:
                # TIF 批量导出：每变量 × 每时间步
                if not os.path.isdir(out):
                    QMessageBox.warning(self, "提示", "TIF 导出需要选择一个目录。")
                    return
                count = 0
                for var in selected_vars:
                    da = layer._ds[var]
                    # 应用维度切片
                    sel = {d: s for d, s in dim_slices.items() if d in da.dims}
                    if sel:
                        da = da.isel(sel)
                    # 逐时间步导出
                    if layer.time_name and layer.time_name in da.dims:
                        times = da[layer.time_name].values
                        for ti, tv in enumerate(times):
                            arr2d = da.isel({layer.time_name: ti})
                            # 去掉剩余非空间维（取第0个）
                            extra_2d = {d: 0 for d in arr2d.dims
                                        if d not in (layer.lat_name, layer.lon_name)}
                            if extra_2d:
                                arr2d = arr2d.isel(extra_2d)
                            arr = arr2d.values.astype(np.float32)
                            tr = layer._grid_transform(
                                arr2d[layer.lat_name].values,
                                arr2d[layer.lon_name].values)
                            tlabel = layer._fmt_time(tv) if hasattr(layer, "_fmt_time") else str(tv)
                            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in tlabel)
                            fname = f"{var}_{safe}.tif"
                            write_geotiff(os.path.join(out, fname), arr, tr, layer.crs,
                                          dtype="float32", nodata=np.nan)
                            count += 1
                    else:
                        # 无时间维，直接导出单张
                        extra_2d = {d: 0 for d in da.dims
                                    if d not in (layer.lat_name, layer.lon_name)}
                        if extra_2d:
                            da = da.isel(extra_2d)
                        arr = da.values.astype(np.float32)
                        tr = layer._grid_transform(
                            da[layer.lat_name].values, da[layer.lon_name].values)
                        write_geotiff(os.path.join(out, f"{var}.tif"), arr, tr, layer.crs,
                                      dtype="float32", nodata=np.nan)
                        count += 1
                self.ncslice_info.setText(f"✅ 已导出 {count} 个 TIF 到：{out}")
                QMessageBox.information(self, "导出完成", f"已导出 {count} 个 TIF 文件到：\n{out}")
            else:
                # NC 多变量子集导出
                ds = layer._ds
                data_vars = {}
                for var in selected_vars:
                    da = ds[var]
                    sel = {d: s for d, s in dim_slices.items() if d in da.dims}
                    if sel:
                        da = da.isel(sel)
                    data_vars[var] = da
                out_ds = xr.Dataset(data_vars)
                out_dir = os.path.dirname(out)
                if out_dir and not os.path.isdir(out_dir):
                    os.makedirs(out_dir, exist_ok=True)
                out_ds.to_netcdf(out)
                dims_info = ", ".join(f"{d}={n}" for d, n in out_ds.sizes.items())
                self.ncslice_info.setText(
                    f"✅ 已导出 NC 子集：{out}\n变量 {len(selected_vars)} 个，维度：{dims_info}")
                QMessageBox.information(self, "导出完成",
                                        f"已导出：{out}\n变量：{', '.join(selected_vars)}\n维度：{dims_info}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))
            self.ncslice_info.setText(f"❌ 导出失败：{e}")

    # =====================================================================
    # 卷帘对比
    # =====================================================================
    def _build_swipe_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("底图 A："))
        self.swipe_a = QComboBox()
        ctrl.addWidget(self.swipe_a, 1)
        ctrl.addWidget(QLabel("上层 B："))
        self.swipe_b = QComboBox()
        ctrl.addWidget(self.swipe_b, 1)
        self.swipe_go = QPushButton("开始对比")
        self.swipe_go.clicked.connect(self._swipe_go)
        ctrl.addWidget(self.swipe_go)
        layout.addLayout(ctrl)
        self.swipe_info = QLabel("选择两个网格一致的图层，拖动白色竖线卷帘对比（左 A / 右 B）。")
        self.swipe_info.setStyleSheet("color:#8a9099;font-size:12px;")
        layout.addWidget(self.swipe_info)
        self.swipe_view = MapView("卷帘对比")
        layout.addWidget(self.swipe_view, 1)
        self.tabs.addTab(w, "🪟 卷帘对比")
        self.swipe_view.canvas.mpl_connect('button_press_event', self._swipe_press)
        self.swipe_view.canvas.mpl_connect('motion_notify_event', self._swipe_motion)
        self.swipe_view.canvas.mpl_connect('button_release_event', self._swipe_release)
        self._swipe_dragging = False
        self._swipe_x = None
        self._swipe_im_b = None
        self._swipe_clip = None
        self._swipe_line = None
        self._swipe_extent = None

    def _swipe_go(self):
        idx_a = self.swipe_a.currentIndex()
        idx_b = self.swipe_b.currentIndex()
        if idx_a < 0 or idx_b < 0:
            self.swipe_info.setText("请选择两个图层。")
            return
        if idx_a == idx_b:
            self.swipe_info.setText("A 和 B 不能是同一个图层。")
            return
        sa = self.states[idx_a]
        sb = self.states[idx_b]
        arr_a, tr_a, crs_a, _ = self._slice(sa)
        arr_b, tr_b, crs_b, _ = self._slice(sb)
        if arr_a.shape != arr_b.shape or tr_a != tr_b or crs_a != crs_b:
            self.swipe_info.setText("❌ 网格/坐标系不一致，请先在「坐标系与配准」做网格对齐。")
            return
        d_a = _downsample(arr_a)
        d_b = _downsample(arr_b)
        extent = _extent(tr_a, arr_a)
        self._swipe_extent = extent
        ax = self.swipe_view.ax
        _restore_ax_position(ax)
        ax.clear()
        asp = _geo_aspect(extent, crs_a)
        ax.imshow(d_a, extent=extent, origin="upper", cmap=sa["colormap"],
                  aspect="auto" if asp is None else asp)
        if asp is not None:
            ax.set_aspect(asp, adjustable="datalim")
        self._swipe_x = (extent[0] + extent[1]) / 2
        from matplotlib.patches import Rectangle
        self._swipe_clip = Rectangle((self._swipe_x, extent[2]),
                                      extent[1] - self._swipe_x,
                                      extent[3] - extent[2],
                                      transform=ax.transData)
        self._swipe_im_b = ax.imshow(d_b, extent=extent, origin="upper", cmap=sb["colormap"],
                                      aspect="auto" if asp is None else asp)
        self._swipe_im_b.set_clip_path(self._swipe_clip)
        self._swipe_line = ax.axvline(self._swipe_x, color='white', linewidth=1.5, alpha=0.9)
        ax.set_title(f"卷帘：左 {sa['name']} ／ 右 {sb['name']}")
        self.swipe_view.draw()
        self.swipe_info.setText("拖动白色竖线：左为底图 A，右为上层 B。")

    def _swipe_press(self, event):
        if event.inaxes != self.swipe_view.ax or self._swipe_x is None or self._swipe_extent is None:
            return
        w = self._swipe_extent[1] - self._swipe_extent[0]
        if abs(event.xdata - self._swipe_x) < w * 0.03:
            self._swipe_dragging = True

    def _swipe_motion(self, event):
        if not self._swipe_dragging or event.inaxes != self.swipe_view.ax or self._swipe_extent is None:
            return
        x = max(self._swipe_extent[0], min(event.xdata, self._swipe_extent[1]))
        self._swipe_x = x
        if self._swipe_clip:
            self._swipe_clip.set_x(x)
            self._swipe_clip.set_width(max(self._swipe_extent[1] - x, 0.0))
            self._swipe_im_b.set_clip_path(self._swipe_clip)
        if self._swipe_line:
            self._swipe_line.set_xdata([x, x])
        self.swipe_view.canvas.draw_idle()

    def _swipe_release(self, event):
        self._swipe_dragging = False

    # =====================================================================
    # 剖面线
    # =====================================================================
    def _build_transect_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("图层："))
        self.transect_layer = QComboBox()
        ctrl.addWidget(self.transect_layer, 1)
        self.transect_pick_btn = QPushButton("取起点/终点")
        self.transect_pick_btn.setCheckable(True)
        self.transect_pick_btn.clicked.connect(self._transect_toggle_pick)
        ctrl.addWidget(self.transect_pick_btn)
        self.transect_clear_btn = QPushButton("清除")
        self.transect_clear_btn.clicked.connect(self._transect_clear)
        ctrl.addWidget(self.transect_clear_btn)
        layout.addLayout(ctrl)
        self.transect_info = QLabel("选择图层，点「取起点/终点」，在图上依次点击两点。")
        self.transect_info.setStyleSheet("color:#8a9099;font-size:12px;")
        layout.addWidget(self.transect_info)
        self.transect_map = MapView("剖面位置")
        layout.addWidget(self.transect_map, 2)
        self.transect_plot = MapView("剖面数值")
        layout.addWidget(self.transect_plot, 1)
        self.tabs.addTab(w, "📈 剖面线")
        self.transect_map.canvas.mpl_connect('button_press_event', self._transect_click)
        self._transect_picking = False
        self._transect_points = []
        self._transect_line = None

    def _transect_toggle_pick(self):
        self._transect_picking = self.transect_pick_btn.isChecked()
        if self._transect_picking:
            self._transect_points = []
            self._transect_show_map()
            self.transect_info.setText("在图上点击起点，再点击终点。")

    def _transect_clear(self):
        self._transect_points = []
        self._transect_picking = False
        self.transect_pick_btn.setChecked(False)
        self._transect_line = None
        self.transect_plot.ax.clear()
        self.transect_plot.draw()
        self._transect_show_map()
        self.transect_info.setText("已清除。")

    def _transect_show_map(self):
        idx = self.transect_layer.currentIndex()
        if idx < 0:
            return
        stt = self.states[idx]
        arr, tr, crs, _ = self._slice(stt)
        d = _downsample(arr)
        extent = _extent(tr, arr)
        ax = self.transect_map.ax
        _restore_ax_position(ax)
        ax.clear()
        asp = _geo_aspect(extent, crs)
        det, cv = detect_categorical(d)
        if det:
            _imshow_categorical(ax, d, cv,
                                [stt["cat_labels"].get(v, f"类别 {v:g}") for v in cv],
                                extent, title=stt["name"], crs=crs)
        else:
            vmin = None if stt.get("auto_stretch", True) else stt.get("vmin")
            vmax = None if stt.get("auto_stretch", True) else stt.get("vmax")
            _imshow_arr(ax, d, extent, vmin=vmin, vmax=vmax,
                        cmap=stt["colormap"], title=stt["name"], crs=crs)
        # 重画已有点/线
        for i, (px, py) in enumerate(self._transect_points):
            ax.plot(px, py, 'ro', markersize=6)
        if self._transect_line is not None and len(self._transect_points) == 2:
            (x0, y0), (x1, y1) = self._transect_points
            self._transect_line, = ax.plot([x0, x1], [y0, y1], 'r-', linewidth=2)
        self.transect_map.draw()

    def _transect_click(self, event):
        if not self._transect_picking or event.inaxes != self.transect_map.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        self._transect_points.append((event.xdata, event.ydata))
        if len(self._transect_points) == 1:
            self.transect_info.setText(f"起点：({event.xdata:.3f}, {event.ydata:.3f})，请点击终点。")
            self.transect_map.ax.plot(event.xdata, event.ydata, 'ro', markersize=6)
            self.transect_map.draw()
        elif len(self._transect_points) == 2:
            self._transect_picking = False
            self.transect_pick_btn.setChecked(False)
            self._draw_transect()

    def _draw_transect(self):
        idx = self.transect_layer.currentIndex()
        if idx < 0 or len(self._transect_points) < 2:
            return
        stt = self.states[idx]
        arr, tr, crs, _ = self._slice(stt)
        (x0, y0), (x1, y1) = self._transect_points
        ax = self.transect_map.ax
        if self._transect_line is not None:
            try:
                self._transect_line.remove()
            except Exception:
                pass
        self._transect_line, = ax.plot([x0, x1], [y0, y1], 'r-', linewidth=2, zorder=5)
        ax.plot(x0, y0, 'ro', markersize=6, zorder=5)
        ax.plot(x1, y1, 'ro', markersize=6, zorder=5)
        self.transect_map.draw()

        N = 500
        is_geo = bool(crs is not None and getattr(crs, "is_geographic", False))
        if is_geo:
            # 地理坐标系：沿测地线（椭球面）等分，距离用 pyproj.Geod 计算（米）
            pts = np.asarray(_GEOD.npts(x0, y0, x1, y1, N - 2), dtype=float)
            xs = np.concatenate([[x0], pts[:, 0], [x1]])
            ys = np.concatenate([[y0], pts[:, 1], [y1]])
            seg = _GEOD.inv(xs[:-1], ys[:-1], xs[1:], ys[1:])[2]
            dist_m = np.concatenate([[0.0], np.cumsum(seg)])
        else:
            xs = np.linspace(x0, x1, N)
            ys = np.linspace(y0, y1, N)
            # 投影坐标系按平面欧氏距离（米）；无 CRS 的图片/像素坐标按像元计
            dist_m = np.linspace(0.0, math.hypot(x1 - x0, y1 - y0), N)

        # 逆仿射取像元：包含旋转项（tr 带 b/d 旋转时也正确）
        if tr is None:
            # 无地理参考的图层（如无 grid metadata 的 HDF）：图上就是像素坐标
            cols = np.floor(xs).astype(int)
            rows = np.floor(ys).astype(int)
        else:
            try:
                inv = ~tr
                cols_f = inv.a * xs + inv.b * ys + inv.c
                rows_f = inv.d * xs + inv.e * ys + inv.f
                cols = np.floor(cols_f).astype(int)
                rows = np.floor(rows_f).astype(int)
            except Exception:
                cols = np.rint((xs - tr.c) / tr.a).astype(int)
                rows = np.rint((ys - tr.f) / tr.e).astype(int)
        values = np.full(N, np.nan, dtype=np.float64)
        ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
        values[ok] = arr[rows[ok], cols[ok]]

        if crs is None:
            x_plot = dist_m
            xlabel = "距离（像元）"
            unit = "像元"
        else:
            x_plot = dist_m / 1000.0
            xlabel = "距离（km）"
            unit = "km"
        pax = self.transect_plot.ax
        pax.clear()
        pax.plot(x_plot, values, 'b-', linewidth=1)
        pax.set_xlabel(xlabel)
        pax.set_ylabel("像元值")
        pax.set_title(f"剖面：{stt['name']}")
        pax.grid(True, alpha=0.3)
        self.transect_plot.draw()
        valid = values[np.isfinite(values)]
        total = float(x_plot[-1]) if len(x_plot) else 0.0
        if len(valid):
            self.transect_info.setText(
                f"剖面 {N} 点 ｜ 长度 {total:.3f} {unit} ｜ "
                f"min={np.nanmin(values):.4g} max={np.nanmax(values):.4g} "
                f"mean={np.nanmean(values):.4g}")
        else:
            self.transect_info.setText(
                f"剖面 {N} 点 ｜ 长度 {total:.3f} {unit} ｜ 线上无有效像元")

    # =====================================================================
    # 使用说明
    # =====================================================================
    def _build_help_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(False)
        tb.setHtml(self._help_html())
        layout.addWidget(tb)
        self.tabs.addTab(w, "📖 使用说明")

    def _help_html(self):
        return """
<h2>地学遥感数据查看器 · 使用说明</h2>
<p>本软件是一个<b>本地 Windows 桌面程序</b>（非浏览器网页），用于替代 GIS 完成日常的地学/遥感/
气象数据查看与基础处理，全中文界面。</p>

<h3>一、支持的数据</h3>
<table border=1 cellspacing=0 cellpadding=4>
<tr><th>类型</th><th>扩展名</th><th>说明</th></tr>
<tr><td>栅格影像</td><td>.tif/.tiff</td><td>GeoTIFF，支持多波段</td></tr>
<tr><td>NetCDF</td><td>.nc</td><td>自动识别变量、时间维、经纬度；可切换变量+时间步</td></tr>
<tr><td>HDF</td><td>.hdf/.h4/.h5/.hdf5/.he5</td><td>HDF4 经 pyhdf、HDF5 经 h5py 读取子数据集(SDS)</td></tr>
<tr><td>普通图片</td><td>.png/.jpg/.jpeg/.bmp</td><td>按灰度单通道读取，用像素坐标显示</td></tr>
</table>

<h3>二、主要功能（左侧分组导航）</h3>
<ol>
<li><b>浏览</b>：自动渲染影像，切换波段/变量/时间步/SDS，调整色图与拉伸；多波段 TIF 支持 R/G/B
真彩色合成（各通道 2–98% 拉伸，可导出 3 波段 uint8 GeoTIFF）；自动识别分类（唯一值）图并支持逐类改名；
可勾选“叠加显示”做多图层透明度混合。</li>
<li><b>看分区</b>：阈值重分类分区；或叠加矢量边界（shp/geojson/gpkg）。</li>
<li><b>像素块分类</b>：阈值重分类 / 矩形 ROI 标注（在图上拖矩形）/ 非监督 k-means；结果可导出 GeoTIFF。</li>
<li><b>坐标系与配准</b>：检测各图层坐标系；不一致时可统一重投影/网格对齐到目标 EPSG 并批量导出。</li>
<li><b>量测 &amp; 拾取</b>：在图上点击取点，自动计算测地线距离与面积（地理系）或平面距离（投影系）；
并生成“多点 × 多图层”数值对比表。</li>
<li><b>时间动画</b>：加载带时间维的 NC，可切换变量，逐帧播放并支持导出 GIF。</li>
<li><b>栅格计算</b>：用表达式做波段/图层运算（A、B 与 np.log 等），网格不一致时自动把 B 对齐到 A；
结果按所填“结果名称”加入图层列表。</li>
<li><b>裁剪与掩膜</b>：用矢量范围裁剪栅格（范围内/范围外），输出 GeoTIFF。</li>
<li><b>时间序列</b>：多个文件按序聚合（mean/max/min/std），结果按所填名称加入图层列表。</li>
<li><b>NC 切片导出</b>：按变量与维度范围批量导出 TIF 或多变量子集 NC。</li>
<li><b>卷帘对比</b>：两个同网格图层拖动竖线卷帘对比。</li>
<li><b>剖面线</b>：在图上点起点/终点，沿测地线（地理系）或直线（投影系）采样，距离轴以 km 显示（无坐标系图片按像元）。</li>
<li><b>使用说明</b>：本页。</li>
</ol>

<h3>三、界面技巧与工程</h3>
<ul>
<li>地图画布：<b>滚轮以光标为中心缩放</b>；工具栏可平移/框选缩放/保存图片；方向键平移、+/− 缩放、Esc 重置、Ctrl+I 反转色图、数字键 1–9 切色图；双击重置视图。</li>
<li>鼠标悬停状态栏显示坐标/行列号/像元值（RGB 模式显示 R/G/B）。</li>
<li>工程保存（Ctrl+S）为 .gvproj：栅格计算/时间序列产生的临时计算图层会自动导出到工程旁的
<code>&lt;工程名&gt;_data/</code> 目录，重开工程仍可加载；下次启动自动恢复上次工程。</li>
</ul>

<h3>四、如何打开文件</h3>
<ul>
<li>菜单「文件 → 打开文件…」，或左侧「＋ 打开文件」；</li>
<li><b>直接把文件/图片拖入窗口</b>（支持多选拖入）；</li>
<li>左侧“图层”列表可切换/移除/清空。</li>
</ul>

<h3>五、提示</h3>
<ul>
<li>超大影像自动下采样显示以保证流畅，导出时仍是原始分辨率；</li>
<li>HDF4 读取依赖 pyhdf，矢量叠加依赖 geopandas；</li>
<li>本版为本地窗口程序，内存占用随打开文件而增；大文件建议用「打开文件」直接读取，
无需上传缓冲。</li>
</ul>
"""

    # =====================================================================
    # 通用辅助
    # =====================================================================
    def _state_at(self, combo):
        idx = combo.currentIndex()
        if 0 <= idx < len(self.states):
            return self.states[idx]
        return None

    def _sel_desc(self, stt):
        s = stt["sel"]
        if stt["kind"] == "tif":
            return f"波段 {s.get('band')}"
        if stt["kind"] == "nc":
            t = s.get("t")
            tl = stt.get("time_labels", [])
            ts = tl[t] if (t is not None and tl) else "—"
            extra = s.get("extra") or {}
            ex = " ".join(f"{k}={v}" for k, v in extra.items())
            return f"变量 {s.get('variable')} · 时间 {ts} {ex}".strip()
        if stt["kind"] == "hdf":
            return f"SDS {s.get('sds')}"
        return ""

    @staticmethod
    def _parse_floats(text, default):
        try:
            return [float(x) for x in text.split(",") if x.strip() != ""]
        except Exception:
            return default

    # tab 切换时刷新相关 tab
    def _on_tab_changed(self, idx):
        # 同步左侧导航栏选中
        if hasattr(self, "_nav_to_tab"):
            for nav_row, tab_idx in self._nav_to_tab.items():
                if tab_idx == idx:
                    self.nav_list.blockSignals(True)
                    self.nav_list.setCurrentRow(nav_row)
                    self.nav_list.blockSignals(False)
                    break
        if idx == 1:
            self.zone_go()
        elif idx == 2:
            self.classify_go()
        elif idx == 3:
            self._refresh_crs_tab()
        elif idx == 4:
            self.measure_go()
        elif idx == 5:
            self.anim_go()

def _downsample(arr, max_size=1200):
    """显示前下采样（与 Streamlit 端一致）。"""
    h, w = arr.shape
    scale = max(1, int(np.ceil(max(h, w) / max_size)))
    return arr[::scale, ::scale] if scale > 1 else arr


def _preload_backends():
    """后台预加载重格式库，避免首次打开 NC/HDF 文件时卡顿。

    xarray / netCDF4 / h5py / pyhdf 的 import（尤其 xarray）在冷启动时可占
    0.5~3 秒；窗口显示后立即在后台线程完成，用户首次打开文件时不再等待。
    """
    for name in ("xarray", "netCDF4", "h5py"):
        try:
            __import__(name)
        except Exception:
            pass
    try:
        from pyhdf.SD import SD  # noqa: F401
    except Exception:
        pass


def main():
    # pythonw 无控制台启动时 sys.stdout 为 None，print 会抛异常；重定向到日志文件
    if sys.stdout is None or sys.stderr is None:
        _log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "geoviewer_qt_run.log")
        try:
            _lf = open(_log_path, "a", encoding="utf-8", buffering=1)
            if sys.stdout is None:
                sys.stdout = _lf
            if sys.stderr is None:
                sys.stderr = _lf
            print(f"\n=== GeoViewer started at {datetime.now().isoformat(timespec='seconds')} ===")
        except Exception:
            pass
    try:
        app = QApplication(sys.argv)
        # 显式设置默认字体，消除 Qt 的 "QFont::setPointSize: Point size <= 0" 警告
        app.setFont(QFont("Microsoft YaHei", 9))
        win = MainWindow()
        win.show()
        # 启动后恢复上次保存的工程（静默，不弹提示框；失败不影响启动）
        try:
            win._auto_restore_project()
        except Exception:
            pass
        # 后台预加载 NC/HDF 后端库（导入失败不影响主流程）
        threading.Thread(target=_preload_backends, daemon=True).start()
        sys.exit(app.exec())
    except Exception:  # noqa: BLE001
        import traceback
        tb = traceback.format_exc()
        try:
            if QApplication.instance() is not None:
                QMessageBox.critical(None, "启动失败", tb)
        except Exception:
            pass
        log = os.path.join(os.environ.get("TEMP", "."), "geoviewer_qt_error.log")
        try:
            with open(log, "w", encoding="utf-8") as f:
                f.write(tb)
        except Exception:
            pass
        print("启动失败:\n" + tb, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
