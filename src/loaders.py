# -*- coding: utf-8 -*-
"""统一的多格式地学数据读取模块。

支持格式：
  - GeoTIFF / TIFF (.tif/.tiff)：rasterio
  - NetCDF (.nc)：xarray（自动识别变量、时间维、经纬度）
  - HDF4 / HDF5 / HDF-EOS (.hdf/.h4/.h5/.hdf5/.he5)：pyhdf / h5py

每个图层对象提供统一的 ``read_2d(**sel)`` 接口，返回
``(array, transform, crs, nodata)``，方便上层统一渲染与处理。
"""

from __future__ import annotations

import atexit
import os
import shutil
import hashlib
import tempfile
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.crs import CRS


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _to_crs(obj) -> "CRS | None":
    """把 rasterio/rio CRS 对象或字符串安全地转成 rasterio.CRS。

    注意：rasterio 的 CRS.from_user_input("4326") 会把纯数字字符串当 WKT 解析并失败，
    因此纯数字字符串先走 from_epsg。
    """
    if obj is None:
        return None
    try:
        if isinstance(obj, CRS):
            return obj
        if isinstance(obj, str):
            s = obj.strip()
            if s.isdigit():
                return CRS.from_epsg(int(s))
        return CRS.from_user_input(obj)
    except Exception:
        return None


def _epsg_of(crs: "CRS | None") -> "int | None":
    if crs is None:
        return None
    try:
        return crs.to_epsg()
    except Exception:
        return None


def crs_label(crs: "CRS | None") -> str:
    """给人看的 CRS 描述。"""
    if crs is None:
        return "未定义（无坐标参考）"
    epsg = _epsg_of(crs)
    if epsg:
        return f"EPSG:{epsg}"
    # 无 EPSG 的自定义 / 未收录基准：不要把整段 WKT 塞进标题和图层面板，取简短名称
    name = ""
    try:
        from pyproj import CRS as _PjCRS
        name = _PjCRS.from_wkt(crs.to_wkt()).name or ""
    except Exception:
        name = ""
    kind = "地理坐标系" if getattr(crs, "is_geographic", False) else "投影坐标系"
    if name:
        short = name if len(name) <= 28 else name[:27] + "…"
        return f"自定义{kind}（{short}，无 EPSG）"
    return f"自定义{kind}（无 EPSG）"


# ---------------------------------------------------------------------------
# GeoTIFF 图层
# ---------------------------------------------------------------------------
class TifLayer:
    kind = "tif"

    def __init__(self, path: str):
        self.path = path
        self.name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        with rasterio.open(path) as src:
            self.crs = src.crs
            self.epsg = _epsg_of(src.crs)
            self.width = src.width
            self.height = src.height
            self.count = src.count
            self.dtype = src.dtypes[0]
            self.nodata = src.nodata
            self.bounds = src.bounds
            self.transform = src.transform
            self.bands = list(range(1, src.count + 1))
            self.driver = src.driver
        self.meta = {
            "波段数": self.count,
            "数据类型": self.dtype,
            "nodata": self.nodata,
            "范围": f"({self.bounds.left:.4f}, {self.bounds.bottom:.4f}, "
                    f"{self.bounds.right:.4f}, {self.bounds.top:.4f})",
            "分辨率": f"{self.transform.a:.6f} x {abs(self.transform.e):.6f}",
            "驱动": self.driver,
        }

    def read_2d(self, band: int = 1):
        with rasterio.open(self.path) as src:
            # 先转 float32 再填 NaN：整型栅格（uint8/int16 等）的掩膜数组不能直接 fill nan
            arr = src.read(band, masked=True).astype(np.float32).filled(np.nan)
        return arr, self.transform, self.crs, self.nodata

    def to_raster(self, out_path, array, dtype=None, nodata=None):
        """把数组按本图层坐标系写出为 GeoTIFF。"""
        profile = {
            "driver": "GTiff",
            "height": array.shape[0],
            "width": array.shape[1],
            "count": 1,
            "dtype": dtype or self.dtype,
            "crs": self.crs,
            "transform": self.transform,
            "nodata": nodata if nodata is not None else self.nodata,
        }
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(array.astype(profile["dtype"]), 1)
        return out_path


# ---------------------------------------------------------------------------
# NetCDF 图层
# ---------------------------------------------------------------------------
_LAT_NAMES = ("lat", "latitude", "y", "Y", "XLAT", "south_north")
_LON_NAMES = ("lon", "longitude", "x", "X", "XLONG", "west_east")
_TIME_NAMES = ("time", "Time", "T", "t", "valid_time", "forecast_time", "date", "Date", "TIME")


def _find_dim(names, dims):
    # 先精确匹配（大小写敏感），再不区分大小写兜底
    for n in names:
        if n in dims:
            return n
    lower = {d.lower(): d for d in dims}
    for n in names:
        d = lower.get(n.lower())
        if d is not None:
            return d
    return None


class NcLayer:
    kind = "nc"

    def __init__(self, path: str):
        import xarray as xr

        self.path = path
        self.name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        self._ds = xr.open_dataset(path)
        dims = dict(self._ds.sizes)
        self.lat_name = _find_dim(_LAT_NAMES, dims)
        self.lon_name = _find_dim(_LON_NAMES, dims)
        self.time_name = _find_dim(_TIME_NAMES, dims)

        # 可绘制的变量：至少含两个空间维
        self.variables = []
        for v in self._ds.data_vars:
            vd = list(self._ds[v].dims)
            spatial = sum(1 for d in vd if d in (self.lat_name, self.lon_name))
            if spatial >= 2:
                self.variables.append(str(v))
        self.variables.sort()

        # CRS：若存在经纬度坐标，默认地理坐标系 EPSG:4326
        self.crs = CRS.from_epsg(4326) if (self.lat_name and self.lon_name) else None
        self.epsg = _epsg_of(self.crs)

        # 时间坐标标签：惰性计算（首次访问才格式化），避免打开大时间维文件时无谓开销
        self._time_labels = None

        # 记录每个变量的额外维度（如 level、成员等）
        self.extra_dims = {}
        for v in self.variables:
            vd = [d for d in self._ds[v].dims
                  if d not in (self.lat_name, self.lon_name, self.time_name)]
            self.extra_dims[v] = vd

        self.meta = {
            "变量数": len(self.variables),
            "时间步数": self._ds.sizes.get(self.time_name, 0),
            "空间维度": f"lat={self.lat_name}, lon={self.lon_name}",
            "坐标参考": crs_label(self.crs),
        }

    @property
    def time_labels(self):
        """时间坐标标签（易读字符串，去掉 numpy 原生纳秒尾缀）。

        惰性计算：仅首次访问时才格式化全部时间坐标。
        """
        if self._time_labels is None:
            if self.time_name:
                try:
                    self._time_labels = [self._fmt_time(t)
                                         for t in self._ds[self.time_name].values]
                except Exception:
                    self._time_labels = []
            else:
                self._time_labels = []
        return self._time_labels

    @staticmethod
    def _fmt_time(tv):
        """把单个时间坐标值格式化为易读字符串。失败则退回原始字符串。"""
        try:
            import pandas as pd
            ts = pd.Timestamp(tv)
            if pd.isna(ts):
                return str(tv)
            if (ts.hour, ts.minute, ts.second, ts.microsecond) == (0, 0, 0, 0):
                return ts.strftime("%Y-%m-%d")
            return ts.strftime("%Y-%m-%d %H:%M")
        except Exception:
            s = str(tv)
            return s[:19] if "T" in s else s

    def _grid_transform(self, lat, lon):
        nrow, ncol = len(lat), len(lon)
        res_x = float((lon[-1] - lon[0]) / (ncol - 1)) if ncol > 1 else 1.0
        res_y = float((lat[-1] - lat[0]) / (nrow - 1)) if nrow > 1 else 1.0
        west = float(lon[0]) - res_x / 2
        east = float(lon[-1]) + res_x / 2
        # lat 通常北大南小，north 取较大值
        north = float(max(lat[0], lat[-1])) + abs(res_y) / 2
        south = float(min(lat[0], lat[-1])) - abs(res_y) / 2
        return from_bounds(west, south, east, north, ncol, nrow)

    def read_2d(self, variable: str, t: "int | None" = None,
                extra: "dict | None" = None):
        da = self._ds[variable]
        sel = {}
        if self.time_name and self.time_name in da.dims and t is not None:
            sel[self.time_name] = t
        if extra:
            for d, i in extra.items():
                if d in da.dims:
                    sel[d] = i
        if sel:
            da = da.isel(sel)
        # 去掉剩余非空间维度
        for d in list(da.dims):
            if d not in (self.lat_name, self.lon_name):
                da = da.isel({d: 0})
        arr = da.transpose(self.lat_name, self.lon_name).values.astype(np.float32)
        # 填补缺失
        if np.issubdtype(da.dtype, np.floating):
            arr = np.where(np.isfinite(arr), arr, np.nan)
        else:
            fv = da.encoding.get("_FillValue", None)
            if fv is not None:
                arr = np.where(arr == fv, np.nan, arr)
        lat = np.asarray(self._ds[self.lat_name].values, dtype=np.float64)
        lon = np.asarray(self._ds[self.lon_name].values, dtype=np.float64)
        if lat.ndim == 1 and lon.ndim == 1:
            # 统一到“北在上、西在左”。_grid_transform 始终按北在上构建 transform，
            # 而 CMIP 等 NC 的纬度多为升序（第 0 行在南），不翻转会导致图面南北颠倒、
            # 取点/剖面/配准全部错位。经度降序同理（早期数据常见 180→-180 排列）。
            if lat.size > 1 and lat[0] < lat[-1]:
                arr = np.ascontiguousarray(arr[::-1, :])
            if lon.size > 1 and lon[0] > lon[-1]:
                arr = np.ascontiguousarray(arr[:, ::-1])
            transform = self._grid_transform(np.sort(lat), np.sort(lon))
        else:
            transform = self._grid_transform(lat, lon)
        nodata = np.nan
        return arr, transform, self.crs, nodata

    def to_raster(self, out_path, array, transform, crs, dtype="float32", nodata=np.nan):
        profile = {
            "driver": "GTiff",
            "height": array.shape[0],
            "width": array.shape[1],
            "count": 1,
            "dtype": dtype,
            "crs": crs,
            "transform": transform,
            "nodata": nodata,
        }
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(array.astype(np.float32), 1)
        return out_path


# ---------------------------------------------------------------------------
# HDF 图层（HDF4 via pyhdf，HDF5 via h5py）
# ---------------------------------------------------------------------------
def _parse_hdfeos_grid(struct_meta: str):
    """从 HDF-EOS ``StructMetadata.0`` 解析 Grid 的投影与地理范围。

    返回列表，每个元素含 name/projection/ul/lr/xdim/ydim。
    目前仅消费 GCTP_GEO（地理经纬度）网格；其他投影返回 None（调用方回退到无坐标）。
    """
    import re

    grids = []
    # 逐个 GRID_n 块提取（到下一个 GRID 或 GridStructure 结束为止）
    for block in re.finditer(
        r"GROUP=GRID_\d+\s*(.*?)(?=\n\s*GROUP=GRID_|\nEND_GROUP=GridStructure|\Z)",
        struct_meta, re.DOTALL,
    ):
        text = block.group(1)
        name_m = re.search(r'GridName="([^"]+)"', text)
        proj_m = re.search(r"Projection=(\w+)", text)
        ul_m = re.search(r"UpperLeftPointMtrs=\(([-\d.]+),([-\d.]+)\)", text)
        lr_m = re.search(r"LowerRightMtrs=\(([-\d.]+),([-\d.]+)\)", text)
        xdim_m = re.search(r"XDim=(\d+)", text)
        ydim_m = re.search(r"YDim=(\d+)", text)
        if not (proj_m and ul_m and lr_m):
            continue
        grids.append({
            "name": name_m.group(1) if name_m else None,
            "projection": proj_m.group(1),
            "ul": (float(ul_m.group(1)), float(ul_m.group(2))),
            "lr": (float(lr_m.group(1)), float(lr_m.group(2))),
            "xdim": int(xdim_m.group(1)) if xdim_m else None,
            "ydim": int(ydim_m.group(1)) if ydim_m else None,
        })
    return grids


def _hdfeos_geo_transform(grid: dict):
    """GCTP_GEO 网格 → (transform, crs)。

    HDF-EOS GEO 投影的坐标单位是「度 × 10^6」（UpperLeftPointMtrs 里的 Mtrs 是
    历史命名，GEO 下实际为微度）。CRS 取 EPSG:4326（地理经纬度）。
    """
    ul_x, ul_y = grid["ul"]
    lr_x, lr_y = grid["lr"]
    xdim = grid["xdim"] or 1
    ydim = grid["ydim"] or 1
    # 除以 1e6 还原为度
    ul_x /= 1e6
    ul_y /= 1e6
    lr_x /= 1e6
    lr_y /= 1e6
    res_x = (lr_x - ul_x) / xdim if xdim > 1 else 1.0
    res_y = (ul_y - lr_y) / ydim if ydim > 1 else 1.0
    transform = from_bounds(ul_x, lr_y, lr_x, ul_y, xdim, ydim)
    crs = CRS.from_epsg(4326)
    return transform, crs


class HdfLayer:
    kind = "hdf"

    def __init__(self, path: str):
        self.path = path
        self.name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        self.is_hdf4 = path.lower().endswith((".hdf", ".h4", ".hdf4"))
        self.sds_list = []
        self._meta_extra = {}
        self.crs = None
        self.epsg = None
        self.transform = None
        self.nodata = None

        if self.is_hdf4:
            self._init_hdf4()
        else:
            self._init_hdf5()

        self.meta = {
            "子数据集数": len(self.sds_list),
            "类型": "HDF4 (pyhdf)" if self.is_hdf4 else "HDF5 (h5py)",
            "坐标参考": crs_label(self.crs),
            **self._meta_extra,
        }

    # ---- HDF4 ----
    def _init_hdf4(self):
        from pyhdf.SD import SD, SDC

        # _ascii_path 的哈希基于原始路径，_open_named 已把 self.path 改回原始路径，
        # 因此两处对同一文件算出同一 ASCII 副本（按大小去重，不会重复拷贝）。
        sd = SD(_ascii_path(self.path), SDC.READ)
        datasets = sd.datasets()
        self.sds_list = sorted(datasets.keys())
        # 尝试解析 HDF-EOS 网格投影元数据（常见 GLASS/MODIS 产品）
        try:
            attrs = sd.attributes()
            struct_meta = attrs.get("StructMetadata.0", "")
            if struct_meta:
                grids = _parse_hdfeos_grid(struct_meta)
                for g in grids:
                    if g["projection"] == "GCTP_GEO":
                        self.transform, self.crs = _hdfeos_geo_transform(g)
                        self.epsg = _epsg_of(self.crs)
                        self._meta_extra["网格"] = g.get("name") or "GEO"
                        self._meta_extra["分辨率"] = (
                            f"{abs(self.transform.a):.4f}° x "
                            f"{abs(self.transform.e):.4f}°"
                        )
                        break
        except Exception:
            pass
        sd.end()

    def _read_sds_hdf4(self, name):
        from pyhdf.SD import SD, SDC

        sd = SD(_ascii_path(self.path), SDC.READ)
        sds = sd.select(name)
        data = sds.get()
        attrs = sds.attributes()
        sd.end()
        arr = np.array(data, dtype=np.float64)
        # 应用缩放（GLASS 等常见）
        scale = attrs.get("scale_factor", attrs.get("scale", 1.0))
        offset = attrs.get("add_offset", attrs.get("offset", 0.0))
        fill = attrs.get("_FillValue", attrs.get("fill_value", None))
        if scale not in (1.0, None):
            arr = arr * scale
        if offset not in (0.0, None):
            arr = arr + offset
        if fill is not None:
            arr = np.where(arr == fill, np.nan, arr)
        # 把极大异常值（如 9999）视为缺失
        arr = np.where(np.abs(arr) > 1e20, np.nan, arr)
        return arr.astype(np.float32), attrs

    # ---- HDF5 ----
    def _init_hdf5(self):
        import h5py

        with h5py.File(_ascii_path(self.path), "r") as f:
            def walk(name, obj):
                if isinstance(obj, h5py.Dataset):
                    self.sds_list.append(name)
            f.visititems(walk)
        self.sds_list.sort()

    def _read_sds_hdf5(self, name):
        import h5py

        with h5py.File(_ascii_path(self.path), "r") as f:
            ds = f[name]
            data = ds[()]
            attrs = {k: ds.attrs[k] for k in ds.attrs}
        arr = np.array(data, dtype=np.float64)
        scale = attrs.get("scale_factor", attrs.get("scale", 1.0))
        offset = attrs.get("add_offset", attrs.get("offset", 0.0))
        fill = attrs.get("_FillValue", attrs.get("fill_value", None))
        if scale not in (1.0, None):
            arr = arr * scale
        if offset not in (0.0, None):
            arr = arr + offset
        if fill is not None:
            arr = np.where(arr == fill, np.nan, arr)
        arr = np.where(np.abs(arr) > 1e20, np.nan, arr)
        return arr.astype(np.float32), attrs

    def read_2d(self, sds: str):
        if self.is_hdf4:
            arr, attrs = self._read_sds_hdf4(sds)
        else:
            arr, attrs = self._read_sds_hdf5(sds)
        # 去除多余维度
        while arr.ndim > 2:
            arr = arr[0]
        if arr.ndim == 1:
            # 一维数据无法成像
            raise ValueError(f"数据集 {sds} 为一维，无法作为影像显示。")
        # 行优先：若宽 > 高 且更像 (x,y)，转置为 (row,col)
        if arr.shape[0] < arr.shape[1] and "YDim" not in attrs:
            # 保持原样，由用户判断
            pass
        nodata = self.nodata
        return arr.astype(np.float32), self.transform, self.crs, nodata

    def to_raster(self, out_path, array, dtype="float32", nodata=np.nan):
        # HDF 若无坐标系，则写出为带仿射（像素坐标）的 GTiff，便于后续手动配准
        h, w = array.shape
        transform = self.transform or from_bounds(0, h, w, 0, w, h)
        crs = self.crs or CRS.from_epsg(4326)
        profile = {
            "driver": "GTiff",
            "height": h,
            "width": w,
            "count": 1,
            "dtype": dtype,
            "crs": crs,
            "transform": transform,
            "nodata": nodata,
        }
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(array.astype(np.float32), 1)
        return out_path


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 普通图片图层（拖入 PNG/JPG/BMP 等非地理影像）
# ---------------------------------------------------------------------------
_IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


class SimpleImageLayer:
    """用 PIL 读取的普通栅格图片（无坐标参考），按单通道灰度处理。

    kind 设为 "tif" 以复用带/变量选择之外的渲染与分类 UI 路径（只有波段 1）。
    transform 为像素坐标的恒等仿射，CRS 为 None（量测显示为像素单位）。
    """

    kind = "tif"

    def __init__(self, path: str):
        from PIL import Image

        self.path = path
        self.name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        img = Image.open(path)
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            # 多通道：转灰度（亮度），与 matplotlib 一致
            if arr.shape[2] >= 3:
                arr = np.dot(arr[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.float32)
            else:
                arr = arr[..., 0]
        self._arr = arr
        h, w = self._arr.shape
        self.transform = from_bounds(0, h, w, 0, w, h)
        self.crs = None
        self.epsg = None
        self.width = w
        self.height = h
        self.bands = [1]
        self.dtype = "float32"
        self.nodata = None
        self.bounds = None
        self.driver = "PIL"
        self.meta = {
            "类型": f"图片 ({img.mode})",
            "尺寸": f"{w} x {h}",
            "坐标参考": "未定义（像素坐标）",
        }

    def read_2d(self, band: int = 1):
        return self._arr, self.transform, self.crs, self.nodata

    def to_raster(self, out_path, array, dtype=None, nodata=None):
        profile = {
            "driver": "GTiff",
            "height": array.shape[0],
            "width": array.shape[1],
            "count": 1,
            "dtype": dtype or self.dtype,
            "crs": self.crs,
            "transform": self.transform,
            "nodata": nodata,
        }
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(array.astype(np.float32), 1)
        return out_path


_ASCII_COPIES = set()  # 本进程创建过的临时副本，进程退出时统一清理


def _short_ascii_path(path: str):
    """取 Windows 8.3 短路径（纯 ASCII）。

    仅当所在卷启用了 8.3 短名生成时有效；否则返回 None（调用方回退到复制）。
    """
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(path, buf, 1024)
        if n and n < 1024:
            short = buf.value
            if short and short != path and all(ord(c) < 128 for c in short):
                return short
    except Exception:
        pass
    return None


def _ascii_path(path: str):
    """Windows 下 netCDF4 / HDF4 / HDF5 的 C 库不支持中文（非 ASCII）路径，
    会报 FileNotFoundError。若路径含非 ASCII 字符，优先取 8.3 短路径；
    短路径不可用（卷未启用 8.3）时复制到 ASCII 临时目录再返回副本路径，
    副本在本进程退出时自动清理。
    TIF 由 rasterio/GDAL 处理（已支持中文路径），无需复制。
    """
    abs_path = os.path.abspath(path)
    if all(ord(c) < 128 for c in abs_path):
        return path
    short = _short_ascii_path(abs_path)
    if short:
        return short
    ext = os.path.splitext(path)[1] or ""
    digest = hashlib.md5(path.encode("utf-8")).hexdigest()[:16]
    tmp = os.path.join(tempfile.gettempdir(), f"_geo_ascii_{digest}{ext}")
    # 源文件更新（大小或 mtime 变化）时刷新副本；copy2 保留源 mtime，可比对
    if (not os.path.exists(tmp)
            or os.path.getsize(tmp) != os.path.getsize(path)
            or os.path.getmtime(tmp) < os.path.getmtime(path)):
        shutil.copy2(path, tmp)
    # 无论新建还是复用旧副本，都纳入退出清理（被占用时删除失败则忽略）
    _ASCII_COPIES.add(tmp)
    return tmp


@atexit.register
def _cleanup_ascii_copies():
    """进程退出时删除本进程创建的临时副本。

    被其他进程占用时删除会抛 OSError，静默忽略（多实例共享副本时安全）。
    """
    for p in list(_ASCII_COPIES):
        try:
            os.remove(p)
        except OSError:
            pass


def _open_named(layer_cls, path, kind_hint=""):
    """实例化图层类，但传入 ASCII 副本路径（若原路径含非 ASCII），并保留原始名称/路径。"""
    real_path = path
    open_path = _ascii_path(path)
    layer = layer_cls(open_path)
    layer.path = real_path
    layer.name = real_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return layer


def open_layer(path: str):
    """根据扩展名打开对应格式的图层。"""
    low = path.lower()
    if low.endswith((".tif", ".tiff")):
        return TifLayer(path)
    if low.endswith(".nc"):
        return _open_named(NcLayer, path)
    if low.endswith((".hdf", ".h4", ".hdf4", ".h5", ".hdf5", ".he5")):
        return _open_named(HdfLayer, path)
    if low.endswith(_IMG_EXTS):
        return SimpleImageLayer(path)
    raise ValueError(f"不支持的文件类型：{path}")


def read_slice(layer, sel: "dict | None" = None) -> tuple:
    """统一读取 2D 切片。sel 键随格式不同：
      tif: {'band': int}
      nc:  {'variable': str, 't': int|None, 'extra': {dim: idx}}
      hdf: {'sds': str}
    """
    sel = sel or {}
    if layer.kind == "tif":
        return layer.read_2d(band=sel.get("band", 1))
    if layer.kind == "nc":
        return layer.read_2d(
            variable=sel["variable"],
            t=sel.get("t"),
            extra=sel.get("extra"),
        )
    if layer.kind == "hdf":
        return layer.read_2d(sds=sel["sds"])
    raise ValueError("未知图层类型")
