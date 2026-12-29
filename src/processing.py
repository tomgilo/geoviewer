# -*- coding: utf-8 -*-
"""处理模块：坐标系统一重投影、像素块分类、GeoTIFF 写出。"""

from __future__ import annotations

import os
import tempfile
import numpy as np
import rasterio
from rasterio.crs import CRS

from .loaders import read_slice, _to_crs, crs_label


def resample_to_grid(arr, src_transform, src_crs, dst_shape, dst_transform, dst_crs,
                     resampling="bilinear"):
    """将数组重采样到目标网格（重投影 + 重采样）。

    用于栅格计算器（B 对齐到 A）和坐标对齐（源对齐到参考）。
    src_crs 为 None 时假设与 dst_crs 相同坐标系，仅做仿射重采样。
    """
    from rasterio.warp import reproject as rio_reproject, Resampling

    method = Resampling.nearest if resampling == "nearest" else Resampling.bilinear
    dst = np.empty(dst_shape, dtype=np.float32)
    rio_reproject(
        source=arr, destination=dst,
        src_transform=src_transform, src_crs=src_crs,
        dst_transform=dst_transform, dst_crs=dst_crs,
        resampling=method,
    )
    return dst


def detect_categorical(arr: np.ndarray, max_classes: int = 96, max_ratio: float = 0.1):
    """判断数组是否为「唯一值 / 分类」图（如土地利用、植被类型）。

    判定依据（全部满足才视为分类图）：
      1. 有限值中不同取值个数 n <= max_classes；
      2. n 与有效像元数之比 < max_ratio（连续值图每个像素几乎都不同，比值≈1）；
      3. 取值整体为整数型（含 1.0/2.0 这类浮点整数）；
      4. n >= 2（单值图无分类意义）。

    返回 (is_categorical: bool, class_values: list[float])。
    class_values 为升序去重后的唯一值列表（供配色与标签使用）。
    """
    a = np.asarray(arr, dtype=np.float32)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return False, []
    uniq = np.unique(finite)
    n = int(uniq.size)
    if n < 2 or n > max_classes:
        return False, []
    if n / finite.size >= max_ratio:
        return False, []
    # 整数型判定：与取整后差值极小
    if not np.allclose(uniq, np.round(uniq), atol=1e-6):
        return False, []
    return True, [float(v) for v in uniq]


# ---------------------------------------------------------------------------
# 通用写出 / 读取
# ---------------------------------------------------------------------------
def write_geotiff(out_path, arr, transform, crs, dtype="float32", nodata=None):
    """把 2D 数组写出为 GeoTIFF。"""
    arr = np.asarray(arr)
    profile = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width": arr.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr.astype(np.float32 if dtype == "float32" else dtype), 1)
    return out_path


def _slice_to_tif(layer, sel, tmp_path):
    """把图层当前选择切片写成临时 GeoTIFF，返回 (tmp_path)。"""
    arr, transform, crs, nodata = read_slice(layer, sel)
    dtype = "float32"
    if layer.kind == "tif":
        dtype = layer.dtype
    write_geotiff(tmp_path, arr, transform, crs, dtype=dtype, nodata=nodata)
    return tmp_path, crs


# ---------------------------------------------------------------------------
# 坐标系一致性检测
# ---------------------------------------------------------------------------
def crs_summary(layers_with_sel):
    """输入 [(layer, sel), ...]，返回 {all_same, common, items:[{name,crs,label}]}。"""
    items = []
    crs_set = []
    for layer, sel in layers_with_sel:
        _, _, crs, _ = read_slice(layer, sel)
        crs = _to_crs(crs)
        items.append({"name": layer.name, "crs": crs, "label": crs_label(crs)})
        crs_set.append(crs_label(crs))
    all_same = len(set(crs_set)) <= 1
    return {"all_same": all_same, "items": items, "crs_set": sorted(set(crs_set))}


def reproject_slice(layer, sel, target_crs, out_path):
    """把图层当前切片重投影到 target_crs 并写入 out_path（GeoTIFF）。

    直接用 rasterio.warp，不经过 rioxarray——后者对某些自定义 WKT（如 Clarke 1866
    未知基准面）会把 rio.crs 读成 None，导致重投影报 "CRS is invalid: None"。
    """
    from rasterio.warp import calculate_default_transform, reproject as rio_reproject, Resampling
    from rasterio.transform import array_bounds

    target_crs = _to_crs(target_crs)
    if target_crs is None:
        raise ValueError(f"目标 CRS 无效：{target_crs}（请输入 EPSG 编号，如 4326）")
    arr, transform, src_crs, nodata = read_slice(layer, sel)
    if src_crs is None:
        raise ValueError(
            "源图层无坐标系（CRS 为 None），无法重投影。"
            "HDF 等无坐标数据需先在元数据中解析或手动指定 CRS。"
        )
    if transform is None:
        raise ValueError("源图层无地理变换（transform 为 None），无法重投影。")

    bounds = array_bounds(arr.shape[0], arr.shape[1], transform)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, target_crs, arr.shape[1], arr.shape[0], *bounds,
    )
    dtype = str(arr.dtype)
    profile = {
        "driver": "GTiff",
        "height": dst_h,
        "width": dst_w,
        "count": 1,
        "dtype": dtype,
        "crs": target_crs,
        "transform": dst_transform,
        "nodata": nodata,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        rio_reproject(
            source=arr,
            destination=rasterio.band(dst, 1),
            src_transform=transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=target_crs,
            resampling=Resampling.nearest,
        )
    return out_path


# ---------------------------------------------------------------------------
# 像素块分类
# ---------------------------------------------------------------------------
def reclassify_by_thresholds(arr, edges, nodata=np.nan):
    """按阈值边界把连续值重分类为整数类别。

    edges : 递增的边界列表，例如 [0.2, 0.5, 0.8]
            类别 1 = (<=edges[0])，类别 2 = (edges[0], edges[1]]，……，类别 n+1 = (>edges[-1])
    返回：与 arr 同形的整数类别数组（0 表示缺失/未分类）。
    """
    arr = np.asarray(arr, dtype=np.float32)
    out = np.zeros(arr.shape, dtype=np.int16)
    valid = np.isfinite(arr)
    classes = np.digitize(arr, edges) + 1  # 1..len(edges)+1
    out = np.where(valid, classes.astype(np.int16), 0)
    return out


def roi_to_class_mask(shape, boxes, class_id, transform, nodata=0):
    """根据矩形 ROI 生成类别掩膜。

    boxes : [(x0, y0, x1, y1), ...]，坐标为数据坐标（经度/纬度或投影坐标）。
            若 transform 为 None，则视为像素行列坐标。
    class_id : 该批矩形赋予的类别号。
    返回：整数类别数组，背景为 nodata（默认 0）。
    """
    h, w = shape
    mask = np.full((h, w), nodata, dtype=np.int16)

    def to_px(coord, origin, res):
        return int(round((coord - origin) / res))

    if transform is not None:
        a, e, c, f = transform.a, transform.e, transform.c, transform.f
    else:
        a = e = 1.0
        c = f = 0.0
    for (x0, y0, x1, y1) in boxes:
        c0 = max(0, min(to_px(x0, c, a), w - 1))
        c1 = max(0, min(to_px(x1, c, a), w - 1))
        # 行：y 由北向南递减（e<0），统一用同一换算
        r0 = max(0, min(to_px(y0, f, e), h - 1))
        r1 = max(0, min(to_px(y1, f, e), h - 1))
        rmin, rmax = min(r0, r1), max(r0, r1)
        cmin, cmax = min(c0, c1), max(c0, c1)
        mask[rmin:rmax + 1, cmin:cmax + 1] = class_id
    return mask


def merge_class_masks(masks, nodata=0):
    """合并多批 ROI 掩膜（后写入的类别覆盖先前的）。"""
    out = np.full(masks[0].shape, nodata, dtype=np.int16)
    for m in masks:
        valid = m != nodata
        out[valid] = m[valid]
    return out


def kmeans_classify(arr, n_clusters=5, sample_frac=0.2, random_state=42):
    """非监督 k-means 像素分类。"""
    from sklearn.cluster import KMeans

    arr = np.asarray(arr, dtype=np.float32)
    valid = np.isfinite(arr)
    vals = arr[valid].reshape(-1, 1)
    if vals.size == 0:
        return np.full(arr.shape, 0, dtype=np.int16)
    n_samples = max(min(vals.shape[0], 200000), n_clusters * 10)
    rng = np.random.default_rng(random_state)
    idx = rng.choice(vals.shape[0], size=n_samples, replace=False)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    km.fit(vals[idx])
    labels = km.predict(vals)
    out = np.full(arr.shape, 0, dtype=np.int16)
    out[valid] = (labels + 1).astype(np.int16)  # 类别 1..n
    return out


def export_classification(out_path, class_arr, transform, crs, class_names,
                          nodata=0):
    """导出分类结果为 GeoTIFF（Int16 + 颜色表）。"""
    import rasterio
    from rasterio.enums import Compression

    profile = {
        "driver": "GTiff",
        "height": class_arr.shape[0],
        "width": class_arr.shape[1],
        "count": 1,
        "dtype": "int16",
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "deflate",
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(class_arr.astype(np.int16), 1)
        # 写入类别名称（以 TIFF 标签形式附带说明，供 GIS 识别）
        dst.update_tags(**{f"CLASS_{i}": name for i, name in enumerate(class_names)})
    return out_path
