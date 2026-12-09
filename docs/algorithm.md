# 高光去除算法原理与工程实现

## 1. 文档口径

- **读者**：混合读者。先用通俗语言说明算法做什么，再给出与代码一致的数学描述。
- **用途**：项目内部技术存档，用于理解算法流程、参数含义、实现边界与性能口径。
- **范围**：以当前仓库代码和实际测量结果为准。论文中的结论只在原文可核对时引用，不作为本项目已实现能力。

| 内容 | 实现状态 | 说明 |
|---|---|---|
| CPU 算法主流程 | 已实现 | `src/SpecularHighlightRemoval/SpecularHighlightRemoval.cpp`，CMake 目标 `SpecularHighlightRemoval` 可编译运行 |
| 高光区域修补（inpaint） | 已实现 | `HighlightRefinement`，主程序默认启用 |
| CUDA 核函数与独立 benchmark | 已实现 | `tests/benchmark_cuda.cu` + `tests/benchmark.cpp`，直接调用仓库中的 `.cu` 核函数 |
| 类内 GPU 分支（`cv::gpu::GpuMat`） | 待验收 | 依赖 OpenCV 2.x 的 `cv::gpu`，本机 OpenCV 4.14 已移除该模块，未编译验证 |
| GPU 侧均值/极值归约 | 后续规划 | benchmark 当前用 device→host 回读后在 CPU 上完成归约 |

---

## 2. 问题定义

单张图像中某个像素的颜色可以看作两部分叠加：物体自身的**漫反射**成分与光源在表面的**镜面反射**高光。算法要解决的问题是：在没有额外光照设备、没有多帧输入的情况下，把高光从原图中分离出来，得到更接近物体本身颜色的漫反射图。

算法建立在两个关键假设上：

1. **二色反射模型**：像素颜色由漫反射与镜面反射线性叠加。
2. **镜面高光近似为白色**：高光对各颜色通道产生近似相同的增量，因此可以用一个灰度值表示并从各通道中同时减去。

第二条假设是后续“减去同一个强度值”的基础。若高光带有强烈颜色，算法效果会下降。

---

## 3. 算法流程

整体流程如下（流程中的变量名与代码保持一致）：

```mermaid
flowchart TD
    A[输入 BGR 图像] --> B[逐像素计算 min / max / range]
    B --> C[计算 min 通道均值 meanMin]
    C --> D[生成掩码 mask: min > meanMin]
    D --> E[计算伪色度 minChromaticity / maxChromaticity]
    E --> F[在二维色度空间做 3 类聚类]
    F --> G[每个聚类估计一个强度比 ratio]
    G --> H[分离镜面分量与漫反射分量]
    H --> I[用高光分量生成掩码并 inpaint 修补]
    I --> J[输出漫反射图]
```

### 3.1 最小/最大通道与掩码

对每个像素，取三个颜色通道的最小值和最大值：

$$
\min_c = \min(R, G, B), \quad \max_c = \max(R, G, B), \quad range_c = \max_c - \min_c
$$

然后计算整幅图像最小通道的均值 `meanMin`，并生成掩码：

$$
mask_c =
\begin{cases}
1, & \min_c > meanMin \\
0, & \text{其他}
\end{cases}
$$

掩码的作用是排除暗背景和接近黑色的区域。算法只在 `mask=1` 的像素上继续处理。

### 3.2 伪色度计算

对每个 `mask=1` 的像素，先构造一组“补偿后”的通道值：

$$
R' = R - \min_c + meanMin
$$

$$
G' = G - \min_c + meanMin
$$

$$
B' = B - \min_c + meanMin
$$

再归一化得到伪色度：

$$
r = \frac{R'}{R' + G' + B'}, \quad
g = \frac{G'}{R' + G' + B'}, \quad
b = \frac{B'}{R' + G' + B'}
$$

算法只保留其中的最小值和最大值：

$$
\minChr_c = \min(r, g, b), \quad \maxChr_c = \max(r, g, b)
$$

这两个值构成二维特征空间 `(\minChr, \maxChr)`，用于区分不同材质/颜色区域的高光分布。

### 3.3 三簇像素聚类

算法固定把像素分成 3 类。初始中心来自三个极端像素：

- `minChr` 最小的像素；
- `maxChr` 最大的像素；
- `minChr` 最大的像素。

每个像素按欧氏距离被分配到最近的中心：

$$
d_i = (\minChr - c_{i,\min})^2 + (\maxChr - c_{i,\max})^2
$$

随后用各簇像素的均值更新中心，并重新分配一次。这与两轮简化的 k-means 类似，但初始化使用极值点而非随机点，避免随机初始化带来的不稳定。

### 3.4 每个簇估计强度比

对每个簇，只使用 `mask=1` 且 `range > meanMin` 的像素，计算：

$$
ratio_p = \frac{\max_c}{range_c + \varepsilon}
$$

其中 `ε=1e-10` 用于避免除零。

默认使用排序模式：把簇内 `ratio` 排序，取 `thPercent=0.5` 分位点，即中位数作为该簇的最终 `ratio`。

另一种非排序模式先求均值，再用 `alpha`、`beta`、`gamma` 迭代调整：根据高于/低于当前比值的像素比例，按比例上调或下调估计值，最多迭代 `alpha` 次。

### 3.5 分离镜面与漫反射

对每个 `mask=1` 的像素，先计算要减去的灰度强度：

$$
s = round((\max_c - ratio_c \cdot range_c) \times strength)
$$

并限制到 `[0, 255]`。随后逐通道计算：

$$
specular_c = s
$$

$$
diffuse_c = clamp(I_c - s, 0, 255)
$$

若 `mask=0`，像素保持不变。

### 3.6 高光区域修补

原始算法会把高光减去，但残留的暗区仍然可见。本项目的补充步骤是：

1. 将算法输出的镜面分量转为灰度；
2. 用阈值 `80` 生成高光掩码；
3. 用 `cv::inpaint` 的 Telea 方法、半径 `3` 对漫反射图进行修补。

该步骤由 `HighlightRefinement` 完成，目的是让清理后的区域由周围颜色自然填充。

---

## 4. 参数说明

| 参数 | 默认值 | 作用 | 调大/调小的影响 |
|---|---:|---|---|
| `thPercent` | 0.5 | 排序模式下选择 ratio 的分位点 | 降低会选更小的 ratio，改动更强但易留暗斑；提高则更保守 |
| `alpha` | 3 | 非排序模式的最大迭代次数 | 增大可更接近目标比例，但增加计算量 |
| `beta` | 0.51 | 非排序模式的目标比例阈值 | 控制何时停止调整 ratio |
| `gamma` | 0.025 | 非排序模式每次调整步长 | 增大会加快收敛，也可能越过合适值 |
| `strength` | 1.0 | 镜面分量乘数 | 增大会去除更多高光，但可能产生黑斑 |
| inpaint 阈值 | 80 | 生成修补掩码的灰度阈值 | 增大修补更多区域，可能误伤正常颜色 |
| inpaint 半径 | 3 | 修补邻域半径 | 增大可填补更大区域，细节丢失更多 |

需要注意：默认参数来自论文实现和本项目样图调参，不是对所有图像都最优。复杂纹理、彩色高光和强阴影场景可能需要重新调整。

---

## 5. CPU 与 GPU 实现

### 5.1 CPU 实现

CPU 路径由 `SpecularHighlightRemoval.cpp` 实现，逐像素遍历完成各阶段计算，主要复杂度为 `O(N)`，其中 `N` 为像素数。排序模式下还会对簇内 ratio 做 `qsort`，额外增加排序开销。

### 5.2 GPU 实现

仓库中的 CUDA 核函数位于：

- `src/SpecularHighlightRemoval/ColorProcessing.cu`
- `src/SpecularHighlightRemoval/Clustering.cu`

GPU 路径把逐像素计算放到 16×16 线程块中，使用 Thrust 完成计数、归约与排序。当前 benchmark 直接用这些核函数处理原始设备缓冲区，均值、极值位置等归约步骤通过回读到主机后计算。

类内原有的 `cv::gpu::GpuMat` 分支依赖 OpenCV 2.x GPU 模块，未能在 OpenCV 4.14 环境下编译；因此本项目的可运行 GPU 性能数据来自独立 benchmark，而不是主程序的完整 GPU 分支。

### 5.3 文件对应关系

| 文件 | 职责 |
|---|---|
| `src/SpecularHighlightRemoval/SpecularHighlightRemoval.h/.cpp` | 算法类声明与 CPU 实现 |
| `src/SpecularHighlightRemoval/HighlightRefinement.h/.cpp` | 高光区域修补 |
| `src/SpecularHighlightRemoval/ColorProcessing.cu` | 最小值/最大值/色度/比值/分量分离核函数 |
| `src/SpecularHighlightRemoval/Clustering.cu` | 聚类核函数 |
| `tests/tune.cpp` | 参数与阈值对比工具 |
| `tests/benchmark.cpp` / `benchmark_cuda.cu` | CPU/GPU 性能与一致性对比 |

---

## 6. 性能口径与实测结果

本节数据来自 `tests/benchmark.cpp`，统计对象为**算法主流程端到端耗时**：包含图像上传、GPU 核函数、必要的回读与主机侧归约、结果下载；不包含图像文件读写和窗口显示。每组先预热一次，再测量 3 次取平均。

| 分辨率 | CPU (ms) | GPU (ms) | 加速比 | 输出 MAE |
|---|---:|---:|---:|---:|
| 396×321 | 5.01 | 2.08 | 2.41x | 0.00 |
| 1280×720 | 35.21 | 5.24 | 6.72x | 0.00 |
| 1920×1080 | 79.49 | 11.36 | 6.99x | 0.00 |
| 3840×2160 | 290.42 | 36.57 | 7.94x | 0.01 |

测试平台为 RTX 3050 OEM、CUDA 11.8、OpenCV 4.14.0、VS2019 Release。MAE 为 GPU 输出与 CPU 输出的平均绝对像素误差，接近 0 表明两条路径结果一致。

论文摘要报告其 GPU 实现在 4K 分辨率下约需 24 ms，测试硬件与本项目不同，不能直接横向比较。

---

## 7. 适用条件与局限

- 高光需要近似为白色；彩色高光可能无法被正确分离。
- `mask = min > meanMin` 会跳过暗区和暗背景上的高光。
- 固定 3 个聚类，复杂材质或光照分布可能需要更多簇。
- inpaint 参数偏大时会误伤正常颜色，偏小时残留暗斑。
- 算法逐帧独立处理，没有时间一致性，不适合直接处理视频而不加平滑。
- 当前 GPU benchmark 未在类内 GPU 分支中集成，且归约仍有主机回读开销。

---

## 8. 参考

1. Antonio C. S. Souza, Márcio C. F. Macedo, Verônica P. Nascimento, Bruno S. Oliveira. *Real-Time High-Quality Specular Highlight Removal Using Efficient Pixel Clustering*. SIBGRAPI 2018. DOI: [10.1109/SIBGRAPI.2018.00014](https://doi.org/10.1109/SIBGRAPI.2018.00014)
2. 项目源码仓库：`git@github.com:YMZ1998/RealTimeSpecularHighlightRemoval.git`
