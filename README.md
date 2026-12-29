# GeoViewer

基于 PySide6（Qt）的本地桌面地学遥感数据查看器。程序以独立窗口运行，不启动 Web 服务、不占用端口、运行时不访问网络，面向 GeoTIFF、NetCDF、HDF4/HDF5、常规图片及矢量边界的浏览、分析与导出。

## 核心功能

- **多格式栅格浏览**：单波段色图与 2%–98% 自动拉伸、直方图交互调整、多波段 TIF 的 R/G/B 真彩色合成、分类图自动识别与自定义标签、多图层叠加与矢量边界叠加。
- **空间分析**：阈值重分类、矩形 ROI 标注、非监督 k-means 分类、栅格计算、矢量裁剪与掩膜、多文件时间序列聚合、卷帘对比、剖面线采样。
- **时间与维度处理**：NetCDF 变量/时间/额外维度下拉切换、时间动画与 GIF 导出、NC 多变量切片导出（TIF 或 NC）。
- **坐标系与配准**：图层 CRS 一致性检查、批量统一重投影、图层间网格对齐（双线性/最近邻）。
- **量测与拾取**：测地线距离与椭球面面积、投影平面距离与面积、多图层同步像元值拾取。
- **工程与主题**：`.gvproj` 工程保存/加载、深/浅色主题切换、快捷键与右键图层管理。

## 支持的数据格式

| 类型 | 扩展名 | 读取库 | 说明 |
|---|---|---|---|
| GeoTIFF | `.tif` `.tiff` | rasterio | 单/多波段，8/16/32 位整型与浮点；nodata 统一转为 NaN |
| NetCDF | `.nc` | xarray | 自动识别变量、时间维与额外维度；1D 规则经纬网格，按 EPSG:4326 处理 |
| HDF4 | `.hdf` `.h4` `.hdf4` | pyhdf | 每个 SDS 作为可选切片；支持 HDF-EOS `GCTP_GEO` 网格地理坐标恢复 |
| HDF5 | `.h5` `.hdf5` `.he5` | h5py | 数据集作为 SDS 选择；无 CRS/transform 时按像素坐标显示 |
| 图片 | `.png` `.jpg` `.jpeg` `.bmp` | Pillow | 3 通道以上按亮度权重转灰度；像素坐标，无 CRS |
| 矢量 | `.shp` `.geojson` `.gpkg` | geopandas | 仅用于边界叠加与裁剪，不进入栅格图层列表 |

文件支持直接拖入主窗口；路径含中文时，TIF 可直接读取，NC/HDF 通过系统 8.3 短路径或临时 ASCII 副本打开，并在退出时清理副本。

## 免安装版（Windows）

无需安装 Python 与依赖库：前往 [Releases](https://github.com/tomgilo/geoviewer/releases) 下载 `GeoViewer_v1.0.0_win64.zip`，解压后双击 `GeoViewer.exe` 即可运行。请保持 `GeoViewer.exe` 与同目录的 `_internal` 文件夹在一起，不要单独移动 exe。

## 环境要求与安装

- 操作系统：Windows（仅 Windows，启动脚本依赖 `.bat` / `.vbs`）
- Python：64 位 Python 3.12 / 3.13

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如需完全复现开发时验证过的依赖版本，改用 `requirements.lock.txt`：

```bash
.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

`smoke_data/` 内含 TIF、NC、HDF4、HDF5 样例文件，可用于安装后的功能验证。

## 启动方式

双击 `启动应用_qt.bat`（显示控制台与运行日志）；或双击 `启动应用_无窗口.vbs`（无控制台窗口）。两个脚本均按「本地 `.venv` → 系统 Python」顺序解析解释器：若 `.venv` 不存在，会自动回退到 PATH 中的 Python（此时需已安装 `requirements.txt` 中的依赖）。也可直接执行：

```bash
.venv\Scripts\python.exe app_qt.py
```

运行日志写入 `geoviewer_qt_run.log`；启动异常时写入 `%TEMP%\geoviewer_qt_error.log` 并弹窗提示。

## 目录结构

```
.
├── app_qt.py                  # 主程序（Qt 界面与交互逻辑）
├── src/
│   ├── loaders.py             # 各格式数据读取与维度解析
│   └── processing.py          # 重投影、裁剪、分类、计算等处理模块
├── smoke_data/                # 格式验证样例数据
├── requirements.txt           # Python 依赖清单（兼容 3.12 / 3.13）
├── requirements.lock.txt      # 开发验证过的精确版本锁定清单
├── GeoViewer-说明书.md         # 完整功能与操作说明书
├── 启动应用_qt.bat             # 控制台启动脚本
└── 启动应用_无窗口.vbs         # 无窗口启动脚本
```

## 常用快捷键

| 按键 | 作用 |
|---|---|
| `Ctrl+O` / `Ctrl+S` / `Ctrl+L` | 打开文件 / 保存工程 / 加载工程 |
| `Ctrl+Q` | 退出 |
| `Ctrl+R` / `Esc` | 重置视图（回到全图） |
| `Ctrl+I` | 反转当前色图 |
| 方向键 / `+` `-` | 浏览页平移 / 缩放 |
| `1`–`9` | 浏览页切换色图列表前 9 项 |
| 鼠标滚轮 / 左键双击 | 在鼠标位置缩放 / 回到全图 |

## 主要限制

1. **NetCDF 网格**：仅支持 1D 规则经纬网格；曲线网格（如 WRF 的 2D `XLAT/XLONG`）及 Lambert、Albers 等投影网格按 EPSG:4326 处理，坐标与重投影结果不可靠。
2. **内存占用**：TIF/NC 整幅读入内存后再降采样显示，未采用窗口化读取；超大文件会占用数倍文件大小的内存。
3. **矢量与影像处理**：矢量仅支持叠加与裁剪，不提供属性表与要素编辑；不做指数计算、云掩膜、滤波等影像增强。
4. **表达式安全**：栅格计算使用 Python `eval` 执行表达式，仅适用于可信输入，请勿粘贴来源不明的表达式。
5. **工程数据目录**：保存工程时，计算图层会导出到 `<工程名>_data/`，移动工程时需一并移动该目录。

完整功能说明、参数规则与常见问题处理参见 [GeoViewer-说明书.md](GeoViewer-说明书.md)。
