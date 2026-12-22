**简体中文** | [English](README_EN.md)

# DiffSynth-Opt：RTX 5060 Ti 16 GB 单卡优化 DiffSynth-Studio（Wan2.1-T2V-1.3B）全栈方案

> **魔搭 AI 公开赛 2027（AIHT2027）**：主选课题 **3.3（Diffusion 模型的计算资源优化）** & 备选课题 **2.1（3D 稀疏注意力 × 动态缓存协同）**
> **基准框架**：`DiffSynth-Studio 2.2.5` ｜ **测试硬件**：单卡 NVIDIA GeForce RTX 5060 Ti 16 GB（Blackwell `sm_120`），PyTorch `2.11.0+cu128`，CUDA `12.8`，Triton `3.9.0`
> **上游已提交修复**：Bug Issue [#1916](https://github.com/modelscope/DiffSynth-Studio/issues/1916) ｜ 修复 PR [#1917](https://github.com/modelscope/DiffSynth-Studio/pull/1917)

---

## 一句话看懂这个项目干了什么

在单张消费级 **RTX 5060 Ti 16 GB** 上跑阿里通义万相视频模型 `Wan2.1-T2V-1.3B`（`480×832`，含 10.6 GB 文本编码器 `UMT5-XXL` + 30 层 DiT + 3D VAE）：

- **挖出并修复了 6 个真实上游 Bug / 性能暗坑**（包括 RTX 50 系原生 FP8 直接崩溃、Windows PyTorch 漏掉 2.47 倍无损 cuDNN 加速核、64 MB 预取阈值导致预取 0 生效等）；
- **无损提速（`S1`）**：只修 SDPA 调度 + 零损算子，端到端从 `102.9 s` 降到 **`67.7 s`**（DiT 快 **`1.66×`**），画质 **`44.12 dB / SSIM 0.9870`**（肉眼无差别）；
- **极限提速（`S4`）**：自研融合 Triton `128×64` 3D 块稀疏注意力核 + Blackwell FP8 + TeaCache，DiT 从 `87.5 s` 压到 **`28.2 s`（`3.10×` 提速）**，端到端仅 **`40.6 s`（`2.53×`）**；
- **极低显存（`S5`）**：2 槽打包锁页双缓冲 + 流式 UMT5，全链路**全局峰值显存从 `10.84 GB` 压到 `2.58 GB`（省 `4.20×`）**，DiT 依然保持 **`3.06×` 提速（`28.6 s`）**——连 **4 GB 显存笔记本**都能跑通 480P 视频生成。

---

## 一、深挖 `DiffSynth-Studio 2.2.5` 源码找到的 6 个真实 Bug 与修复

1. **Windows + Blackwell SDPA 调度漏掉 2.47 倍无损核（`S1` 立省 35 秒）**
   - **现象**：Windows 版 PyTorch 2.11 未内置 FlashAttention，默认 `F.scaled_dot_product_attention` 落到了慢速 `EFFICIENT_ATTENTION`（`21f` 耗时 `28.72 ms`、`81f` 耗时 `344.02 ms`），**完全没有走到 cuDNN 9 Blackwell 加速核（`11.73 ms` / `139.10 ms`，快 `2.45×–2.47×` 且无损）**。
   - **隐蔽坑**：直接传列表 `sdpa_kernel([CUDNN_ATTENTION, EFFICIENT_ATTENTION])` 无效（PyTorch C++ 内部优先级仍会先选慢核），必须独占调用 `sdpa_kernel(SDPBackend.CUDNN_ATTENTION)` 才真正提速。
2. **RTX 50 系 Blackwell (`sm_120`) 开原生 FP8 直接崩溃（已向上游提 PR [#1917](https://github.com/modelscope/DiffSynth-Studio/pull/1917)）**
   - **位置**：`diffsynth/core/vram/layers.py:380–412`
   - **现象**：上游行级缩放 `torch._scaled_mm` 在 RTX 5060 Ti 上直接抛 `RuntimeError: Rowwise scaling is not currently supported on your device`；同时每层前向都在 CPU 新建 `torch.ones(...).to(device)` 触发主机同步，且 `clamp(min=1.0)` 浪费了 FP8 动态范围。
   - **修复**：改为张量级 FP8 缩放 + 显存常驻标量，单层 FFN（`4096×1536 → 8960`）从 `2.433 ms` 降到 **`1.315 ms`（`1.85×`）**，线性层权重显存砍半（省 **`1,327.5 MB`**）。
3. **官方异步预取在 Wan2.1 上 100% 静默失效 + `.to("cpu")` 丢失锁页内存**
   - **位置**：`configs/vram_management_module_maps.py:184`、`core/vram/prefetch.py:134`
   - **现象**：`WanModel` 仍绑旧版无预取包装器；即便换成 `FastAutoWrappedLinear`，默认 `DIFFSYNTH_PREFETCH_MIN_BYTES = 64 MB` 也会静默跳过 `Wan2.1-1.3B` 全部线性层（最大层仅 `27.0 MB`），实测提速 **`0.997×`（零提速）**；且模型卸载 `.to("cuda").to("cpu")` 后 `is_pinned()` 变成 `False`。
   - **修复（`BlockDoubleBufferOffloader`）**：把 30 个结构相同的 `DiTBlock` 各自打包成 1 块 256 字节对齐的连续锁页内存，GPU 上仅常驻 **2 个轮换槽位**（BF16 仅 `177 MB` / FP8 仅 `88.7 MB`），在独立 `copy_stream` 上按 CUDA Event 异步预取，隐藏 **99.25%** 的 PCIe 搬运延迟。
4. **消费卡双精度 RoPE 浪费 + Cross-Attention 缓存指针复用踩坑**
   - **位置**：`models/wan_video_dit.py:74, 93, 170`
   - **修复（`FastWanOps`）**：将消费卡仅有 1/64 算力的 `float64` RoPE 改为 `complex64`、启用融合 `F.rms_norm`，并缓存跨去噪步不变的文本 K/V（规避了 PyTorch 显存池在正负 CFG 之间复用临时 `data_ptr` 导致画质掉到 `13.66 dB` 的坑，最终稳定 `43.23–44.12 dB`）。
5. **LoRA 激活卸载静默省 `0.0 MB`**
   - **位置**：`core/gradient/gradient_checkpoint.py:55–61`
   - **现象**：`save_on_cpu()` 包裹 `checkpoint(..., use_reentrant=False)` 在 `17f / 33f / 49f / 81f` 实测节省显存均为 **`0.0 MB`**（因为非重入 Checkpoint 把边界激活存在 Python 闭包里，不触发 `saved_tensors_hooks`）。
6. **Windows WDDM 显存溢出静默降频抖动**
   - 超出 15.93 GB 物理显存时不报 OOM 而是降到 35 W 走 PCIe 狂换系统内存，通过 `torch.cuda.set_per_process_memory_fraction(0.95, 0)` 锁定硬上限解决。

---

## 二、真实 Wan2.1 3D 注意力稀疏分布审计 + 自研 Triton `128×64` 算子

### 1. 真实注意力图剖析（5 个时间步 × 全部 30 层 = 150 张精确 Softmax 注意力图）

- **时间步规律**：早期构图步（`Step 0`）注意力分散（归一化熵 `0.787`，保留 30% 块覆盖 `75.4%` 注意力质量）；后期纹理步（`Step 24`）**极度稀疏**（熵降至 `0.539`，保留 30% 块覆盖 **`92.20%`** 质量）。
- **层级规律**：**只有第 0 层（Layer 0）是密集异常层**（召回率 `72.8%`），第 1–29 层均高达 **`84.3%–96.7%`**（第 20 层达 `96.73%`）。仅保护第 0 层不做稀疏，就能直接保住 **`+0.090 SSIM`**。
- **路由效果对比**（5 步 × 30 层均值，30% 保留块）：
  - **我们的动态 3D 立方块 Top-K 路由**：**`86.53%`**（距理想 Oracle 上界 `88.33%` 仅差 `1.8%`）
  - 1D 光栅分块 Top-K：`84.97%` ｜ 静态 3D 局部窗口：**`69.83%`**（低 `16.7` 个百分点）

### 2. 自研融合 Triton `128×64` 3D 块稀疏 FlashAttention 核（零 K/V 显存搬运）

`keep=1.0` 满算时相对严格 cuDNN 误差仅 **`1.40e-3 – 2.14e-3`**（数学精确）。

| 视频长度（`480×832`） | Token 数 `S` | 上游默认 SDPA | 严格 cuDNN FMHA（无损） | Triton `128×64` (`keep=50%`) | Triton `128×64` (`keep=35%`) | Triton `128×64` (`keep=25%`) | Triton `128×64` (`keep=20%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **21 帧** | 9,360 | 28.72 ms | **11.73 ms** (`2.45×`) | 10.51 ms (`2.73×`) | 7.94 ms (`3.62×`) | **6.12 ms (`4.69×`)** | **5.20 ms (`5.52×`)** |
| **49 帧** | 20,280 | 132.38 ms | **53.56 ms** (`2.47×`) | 44.84 ms (`2.95×`) | 32.29 ms (`4.10×`) | **24.01 ms (`5.51×`)** | **20.21 ms (`6.55×`)** |
| **81 帧（5 秒）** | 32,760 | 344.02 ms | **139.10 ms** (`2.47×`) | 112.96 ms (`3.05×`) | 80.54 ms (`4.27×`) | **58.78 ms (`5.85×`)** | **48.22 ms (`7.13×`)** |

> 在 5 秒长视频（`81f`）上，`keep=20%` 单层仅 `48.22 ms`，比上游默认 SDPA 快 **`7.13×`**、比 cuDNN FMHA 再快 **`2.88×`**，30 层单步 Self-Attention 从 **`10.32 秒` 压到 `1.45 秒`**。

![3D 注意力稀疏热力图与 Triton 算子缩放](results/fig5_sparse_3d_attention_analysis.png)

---

## 三、全链路端到端消融实测（`Wan2.1-T2V-1.3B`，`480×832`，21 帧，25 步，`seed=42`）

### 1. 全栈叠加帕累托前沿（`cuDNN × Triton 3D 稀疏 × Blackwell FP8 × TeaCache × 2 槽双缓冲`）

| 编号与配置 | 端到端总耗时 (s ↓) | 端到端加速 | DiT 耗时 (s ↓) | DiT 加速 | 全局峰值显存 (GB ↓) | DiT 峰值显存 (GB ↓) | 帧均 PSNR (dB ↑) | 帧均 SSIM (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0` 上游默认基线（Auto SDPA + BF16） | 102.92 | 1.00× | 87.47 | 1.00× | 10.84 | 3.07 | 基准 | 1.0000 |
| **`S1` 无损挡：`cuDNN FMHA + FastOps`** | **67.70** | **1.52×** | **52.58** | **1.66×** | 11.28 | 3.74 | **44.12** | **0.9870** |
| **`S2` 高保真挡：`cuDNN + Blackwell FP8`** | **62.00** | **1.66×** | **48.32** | **1.81×** | 11.28 | 2.54 | **32.06** | **0.9420** |
| `S3` `Triton 3D 稀疏 (35→25%) + FP8` | 57.33 | 1.80× | 44.23 | 1.98× | 11.31 | 2.57 | 24.74 | 0.8403 |
| **`S4` 16 GB 全栈极速：`Triton3D + FP8 + Tea0.08`** | **40.62** | **2.53×** | **28.19** | **3.10×** | 11.31 | 2.64 | 21.55 | 0.8161 |
| **`S5` <3 GB 极低显存全栈：`FP8 双缓冲 + Triton3D + Tea0.08`** | **45.66** | **2.25×** | **28.58** | **3.06×** | **2.58 (`4.20×` ↓)** | **1.19** | 21.20 | 0.8100 |

![全栈帕累托前沿对比](results/fig6_full_stack_3x_frontier.png)
![全栈关键帧视觉对比](results/fig7_sparse_stack_visual_comparison.png)

### 2. 30 层 DiT 硬件账本、低显存流式卸载与 16 GB LoRA 训练边界

- **单步 30 层耗时占比（`S=9,360`）**：3D Self-Attention **`68.51%`**（`1,137.1 ms`）｜ FFN **`21.43%`**（`355.7 ms`）｜ Cross-Attention **`9.21%`**（`152.8 ms`）｜ Norm/Gate **`0.85%`**（`14.2 ms`）。
- **低显存流式卸载对比**（上游旧版 CPU 卸载 `2,140.7 ms`）：
  - 上游 `FastAutoWrappedLinear`（默认 64 MB 阈值）：`2,147.8 ms`（`0/517` 层触发预取，零提速）；
  - **我们的 2 槽 BF16 异步双缓冲**：**`1,615.0 ms`**（比上游卸载快 **`1.33×`**、反超常驻 BF16 **`1.06×`**，DiT 峰值显存压至 **`776 MB`**）；
  - **我们的 2 槽 FP8 异步双缓冲 + Blackwell**：**`1,533.1 ms`**（比上游卸载快 **`1.40×`**，仅比常驻 FP8 `1,529.9 ms` 多 **`3.2 ms` / `0.21%`**，峰值显存 **`768 MB`**）。
- **单卡 16 GB LoRA 微调（`r=16`，`480×832`）显存边界**：
  - 不开 Gradient Checkpointing：`17f / 33f / 49f / 81f` 全线 OOM（>16 GB）；
  - 开启 Gradient Checkpointing：**`17f: 4.34 GB (6.3 s)` ｜ `33f: 5.64 GB (15.4 s)` ｜ `49f: 6.94 GB (28.6 s)` ｜ `81f (5 秒视频): 9.53 GB (69.3 s)`**。

![DiT 子模块账本与流式卸载对比](results/fig1_dit_ledger_and_offload.png)
![单卡 16GB LoRA 训练边界](results/fig2_lora_16gb_boundary.png)

---

## 四、一键复现步骤

```bash
pip install -r requirements.txt
pip install triton-windows  # Windows 跑融合 Triton 3D 稀疏核需要；Linux 已内置

# 1. 无需下载大模型权重，20 秒内跑通 6-Block 真实维度单元测试
python tests/test_unit_wan_opt.py

# 2. Phase 1：30 层 DiT 硬件账本 + 6 种流式卸载对比 + 16 GB LoRA 训练边界
python benchmark_wan_3_3.py --phase dit_offload_and_lora

# 3. Phase 2：BF16 / FP8 / TeaCache / 2 槽双缓冲全链路消融
python benchmark_wan_3_3.py --phase full_e2e --num_frames 21 --num_steps 25 --seed 42

# 4. Phase 3：真实 30 层 × 5 步注意力稀疏审计 + Triton 3D 稀疏全栈压测
python analyze_3d_attention_sparsity.py
python benchmark_sparse_3d_e2e.py

# 5. 根据保存的 JSON 日志一键重绘全部 7 张高清对比图
python plot_results.py
```

---

## 五、仓库目录说明

- `diffsynth_opt/sparse_attention.py` — 严格 `cuDNN 9 FMHA` 调度器、3D 时空块映射、融合 `@triton.jit` `128×64` 3D 块稀疏 FlashAttention 核与自适应调度控制器。
- `diffsynth_opt/optimizations.py` — `BlackwellTensorwiseFP8Linear`、`BlockDoubleBufferOffloader`、`FastWanOps`、`audit_vram_wrappers`。
- `diffsynth_opt/profiler.py` — 基于 CUDA Event 的细粒度耗时/显存账本与帧均 PSNR/SSIM 评测工具。
- `analyze_3d_attention_sparsity.py` — 真实预训练 Wan2.1 150 张注意力图稀疏分布剖析脚本。
- `benchmark_sparse_3d_e2e.py` — Phase 3 `21f/49f/81f` 算子缩放 + 全栈 `S0–S5` 端到端压测脚本。
- `benchmark_wan_3_3.py` — Phase 1（30 层 DiT 卸载 + 16 GB LoRA 边界）与 Phase 2 压测入口。
- `plot_results.py` — 自动生成 `fig1`–`fig7` 高清实测图。
- `results/` — 4 份原始 JSON 实测日志与全部 7 张高清对比图。
