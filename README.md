# ComfyUI MOSS Ref Fast — 架构原理、排障记录与使用说明

单节点支持 **MOSS-Image（Base / SFT，INT8 ConvRot / BF16，fused / unfused QKV）** 的高速角色/服装/画风参考适配器，兼容 **8 步 `moss_base_8step_dmd2` Turbo（`cfg=1.0`）** 与 **20–28 步标准 CFG 采样**。

节点自动识别并支持三种权重格式：
1. **`moss-asym-dual/1`（MOSS Ref Fast v2，主力推荐）**：双流分离 LoRA + 共享 Softmax + 非重叠移位 RoPE + 零目标侧 FFN 开销（权重前缀 `moss_ref_fast_v2_*`，位于 `models/loras/moss/`）。
2. **`TA`（SnapRefMoss 分离 Softmax 格式）**：兼容 `snapref_moss_*` 权重（位于 `models/snapref_moss/`），支持多参考图 `image_1..4` 与遮罩。
3. **旧版 `asym`（单套共享 LoRA 格式）**：向后兼容旧版 `moss_ref_adapter_*` 权重。

## 示例 · Samples

<table>
  <tr>
    <td align="center" width="50%"><a href="samples/01-music.webp"><img src="samples/01-music.webp" width="360"></a></td>
    <td align="center" width="50%"><a href="samples/02-cafe.webp"><img src="samples/02-cafe.webp" width="360"></a></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="samples/03-street-fashion.webp"><img src="samples/03-street-fashion.webp" width="360"></a></td>
    <td align="center" width="50%"><a href="samples/04-gaming-home.webp"><img src="samples/04-gaming-home.webp" width="360"></a></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="samples/05-studio-goggles.webp"><img src="samples/05-studio-goggles.webp" width="360"></a></td>
    <td align="center" width="50%"><a href="samples/06-pov-high-angle.webp"><img src="samples/06-pov-high-angle.webp" width="360"></a></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="samples/07-stage-idol.webp"><img src="samples/07-stage-idol.webp" width="360"></a></td>
    <td align="center" width="50%"><a href="samples/08-studio-twintails.webp"><img src="samples/08-studio-twintails.webp" width="360"></a></td>
  </tr>
</table>

<sub>8 张预览图（2×2 / 1×4），均已内嵌 ComfyUI 工作流（拖进 ComfyUI 可读取）。</sub>


## 权重 · Weights

权重不在 GitHub，在 Hugging Face：[dawn6666/ComfyUI-MOSS-Ref-Fast](https://huggingface.co/dawn6666/ComfyUI-MOSS-Ref-Fast)

```bash
hf download dawn6666/ComfyUI-MOSS-Ref-Fast lora/moss_ref_fast_v2_r64_ep02_best_step006500_loss43969.safetensors --local-dir .
```

下载后放到 `ComfyUI/models/loras/moss/`。


---

## 一、为什么旧版单套共享 `asym` 在 MOSS 上不生效？（四大底层代码与架构根因）

在将 **Anima Ref Fast** 的共享 Softmax 路线迁移到 **MOSS-Image (5B)** 时，直接套用单套全层共享 LoRA 会出现**“完全不参考输入图，反而炼成固定画风（如赛博紧身衣）LoRA”**的现象；而沿用 **SnapRefMoss (`TA`)** 直接微调 A/B 非对齐数据又会出现**肢体错乱率偏高**。经逐行审计代码与模型激活统计，查实四个根本原因：

### 1. MOSS 单流 MMDiT 结构 + FFN 第 42/1356 号 25× 巨幅异常偏置通道劫持
- **结构差异**：Anima (`MiniTrainDIT`) 的 `self_attn`（纯图像）、`cross_attn`（文本）和 `mlp` 是物理分离的；而 **MOSS-Image 是单流 MMDiT**，`[图像 token, 文本 token]` 拼接在同一序列过同一套 `qkv, o, ffn_up_gate, ffn_down`。
- **异常通道劫持**：MOSS 第 11–41 层的残差流与 FFN 输入存在未配平的巨幅偏置通道（尤其是 **42 号与 1356 号通道，激活幅度是中位数的 11–26 倍**，且在所有 token 上近似常数偏置）。
- **后果**：若像旧版 `moss_asym` 那样把**同一套 LoRA** 同时挂在参考流与目标流的全部 6 个线性层（目标侧 FFN 占 80%+ 参数量），普通 AdamW 下 `up` 矩阵 **80%–90% 的梯度都会变成经由 42 号通道注入的近秩-1 全局风格偏移**。模型无需读取 `ref_kv`，单靠改写目标侧 FFN 就能把训练集高频画风（如赛博紧身衣）硬背下来降低 MSE loss。
- **v2 解决方案（融合 SDXL Ref Fast + SnapRefMoss 优点）**：
  - **`ref` 流与 `tgt` 流彻底拆成两套独立 LoRA**：
    - `ref` 流（`t=0` 干净参考图编码，仅运行 1 次并缓存）：拥有完整的 42 层 `(q, k, v, o, ffn_up_gate, ffn_down)` LoRA + 独立 `t=0` 时间调制偏移向量 `role` + 空间不变 `r` 轴键偏置 `r_kbias`，充分提取角色五官、发型、服装与材质。
    - `tgt` 流（`t=σ` 去噪步）：**仅在图像 token `[:hw]` 的注意力投影 `(q, k, v, o)` 上挂 LoRA**，**目标侧 FFN（`ffn_up_gate` / `ffn_down`）与文本 token `[hw:]` 100% 冻结不动**！
  - **三重收益**：
    1. 物理上封死“目标侧 FFN 背诵训练集画风”的捷径，迫使外观信息只能从 `ref_kv` 注意力读取；
    2. 去噪每一步的 FFN 100% 走 ComfyUI 原生 INT8 ConvRot 融合 `situ` 算子，**零 FFN LoRA 开销**，也不与 `moss_base_8step_dmd2` Turbo LoRA 争抢 FFN 权重；
    3. 依然采用 **`[K_self, K_ref]` 共享单个 Softmax**（无需像 `TA` 那样每层跑第二次独立注意力并硬加结果），兼顾更快速度与自然肢体解剖结构。

### 2. LoRA 主权重误用 `bfloat16` + 普通 `AdamW` 导致微更新下溢丢失
- **根因**：旧训练脚本中 `LoRAPair` 的可训练参数 `A, B` 直接声明为 `torch.bfloat16`。`A` 经 Kaiming 初始化后幅值约 `0.018`，在 BF16（仅 7 位尾数）下 1 ULP 步长高达 `1.22e-4`。`AdamW` 在 `lr = 5e-5 ~ 1e-4` 下的正常通道更新直接低于 0.5 ULP 被舍入归零（`ΔA = 0`），只有巨幅异常通道能推动权重。
- **v2 解决方案**：所有可训练 LoRA 主权重全部改为 **`float32` Master Weights**（前向低秩乘法转 BF16，存盘导出 BF16），并采用 **`BatchedMuon`（Newton-Schulz 五步正交化优化器）** 更新全部 840 个二维矩阵（将梯度能量均匀铺开到 ~3 倍有效秩方向，彻底压制 42 号通道秩-1 偏置），搭配零显存占用的 CPU FP32 EMA 影子权重平滑输出。

### 3. RoPE 空间坐标重叠（`offset_h = 0`）——既阻碍共享 Softmax 跨姿态参考，也引发 `TA` 肢体错乱
- **根因**：ComfyUI 原生 `MOSSImage.rope`（面向像素级对齐的局部编辑/上色设计）将参考图 `(rh, rw)` 与目标图 `(h, w)` **居中叠放在同一个 `(0, 0)` 坐标原点上**（且 MOSS Base 预训练时 `r` 轴恒为 0）。在角色/服装 A/B 非对齐数据集中，参考图与目标图姿势、构图完全不同：
  - 在 **`TA`（独立 Softmax 强行相加）** 下，重叠的 `(h, w)` 会把参考图同坐标 `(y, x)` 的肢体硬拽到目标图上，造成多手多脚与肢体扭曲；
  - 在 **共享 Softmax (`[K_self, K_ref]`)** 下，同坐标 `(y, x)` 内容冲突、异坐标 `(y', x')` 又受 RoPE 空间距离衰减拼不过 `K_self(y, x)`，导致共享注意力直接压死 `K_ref`。
- **v2 解决方案（非重叠移位 RoPE + 0.1ms 动态双轴旋转缓存）**：
  - 对齐 `Anima Ref Fast`（`offset_h = 1.0 * H + jitter`）与 `moss_image_charref` 的思路，将参考图 `h` 轴严格移到目标图网格下方：
    `h_shift = 0.5 * (H + rH) + h_gap`（默认 `h_gap = 4.0`，训练时叠加 `0..8` 随机抖动），确保**任意横竖长宽比组合下参考图与目标图绝不共享任何 `(h, w)` 位置**，强迫注意力只做跨位置语义特征（脸/发色/服装/风格）检索。
  - 利用 RoPE 旋转可分解性 `R(p + Δ) = R(Δ) R(p)`，参考图自注意力完全不受平移常量影响：ComfyUI 推理端**依然只调用一次 `dm.preprocess_refs` 缓存 `ref_kv`**，当提示词长度 `text_len` 或输出高度 `H` 变化时，仅需 **0.1 ms** 在缓存的 `K_ref` 上旋转 `(f, h)` 频率对即可复用，零重编码。

### 4. Caption Dropout 空提示词误匹配与文本捷径
- **根因**：数据集中无 0 字节空文本，旧预处理漏编真 `""` 向量，训练器 `v.shape[0] <= 16` 误将最短标注（`cyber_nsfw_144.txt` 的 `"nude"`）当作空提示词；且 `caption_dropout = 0.1` 过低，90% 步数存在平均 277 字符的详细外貌/服装文本捷径。
- **v2 解决方案**：在 `contexts.safetensors` 中显式编码校验真 `""` 空提示词（key = `"__empty__"`，形状 `(10, 4096)`），并将训练 `caption_dropout` 提升至 **`0.5`（50% 步数纯靠参考图还原角色与服装）**，配合 `--bucket-chunk 32` 分桶乱序消除 WDDM 显存碎片。

---

## 二、三种路线直观对比汇总

| 维度 | `MOSS Ref Fast v2` (`moss-asym-dual/1`) | 旧版 `moss_asym` / `MOSS Ref Adapter` | `SnapRefMoss` (`TA`) |
|---|---|---|---|
| 注意力融合 | `[K_self, K_ref]` **共享单次 Softmax**（Flash/Sage 直通） | `[K_self, K_ref]` 共享单次 Softmax | 原生自注意力 + **额外第二次参考 Softmax** 按 `lam` 相加 |
| LoRA 拆分 | **`ref` 全层 + `tgt` 仅图像 `(q,k,v,o)` 分离** | 单套全层共享（含目标 FFN 与文本） | `read` 全层 + `draw` 仅图像 `(q,o)` 分离 |
| 目标侧 FFN | **100% 冻结原生 INT8 融合 `situ`**（绝不背画风） | 挂有 LoRA（易被 42 号通道劫持成画风 LoRA） | 100% 冻结原生 INT8 融合 `situ` |
| 参考图 RoPE | **`h` 轴整体下移出目标网格 + 动态旋转缓存** | 与目标图重叠在 `(0, 0)` | 与目标图重叠在 `(0, 0)` |
| 换姿势肢体稳定性 | **高**（共享 Softmax + 非重叠坐标，无同位置拉扯） | 参考失效 | 微调非对齐数据后肢体错误率偏高 |
| `cfg=1.0` Turbo 兼容 | **原生兼容 `moss_base_8step_dmd2`（8 步 `cfg=1.0`）** | 退化为静态画风偏移 | 兼容 |

---

## 三、ComfyUI 节点参数与工作流指南

- **节点名称**：搜索 **`MOSS Ref Fast`**（分类：`MOSS Ref Fast`）
- **权重位置**：
  - `v2` (`moss-asym-dual/1`)：`D:\ComfyUI-aki-v3\ComfyUI\models\loras\moss\moss_ref_fast_v2_*.safetensors`（下拉框显示为 `loras/moss/...`）
  - `TA` (`snapref-moss/1`)：`D:\ComfyUI-aki-v3\ComfyUI\models\snapref_moss\*.safetensors`

| 参数 | 默认值 | 说明 |
|---|---|---|
| `model` | 必填 | MOSS-Image Base / SFT 模型（可直接接在 `moss_base_8step_dmd2` Turbo LoRA 之后） |
| `vae` | 必填 | `flux2-vae_small.safetensors` 或 `moss-image-sft-vae.safetensors` |
| `image_1` | 必填 | 参考图（角色 / 服装 / 表情 / 画风） |
| `adapter` | 必填 | 选择 `loras/moss/moss_ref_fast_v2_r64_*.safetensors`（节点自动识别 v2 / TA / 旧版格式） |
| `strength` | `1.0` | 参考强度（`0` = 完全退回原生底模，`1.0` = 训练标准强度） |
| `fidelity` | `1.0` | `cfg > 1` 时的负向分支策略：`1.0` = 仅正向分支读参考（CFG 同步放大参考）；`< 1.0` = 正负分支均读参考（`cfg = 1.0` Turbo 工作流下正分支始终全量读取，无需调整） |
| `ref_end` | `1.0` | 前多少比例去噪步启用参考（例如 `0.75~0.85` 可在最后 1–2 步退回纯原生高频细节并提速） |
| `ref_megapixels` | `0.5` | 参考图编码像素面积上限（保持原比例、16 对齐；本批 `0.59 MP` 训练推荐 `0.5 ~ 0.6`） |
| `cache_ref_kv` | `True` | 跨 Queue 缓存参考 K/V（改提示词、种子、甚至改输出分辨率均无需重编参考图） |

### 推荐连接顺序（8 步 DMD2 Turbo `cfg=1.0` 工作流）
`UNETLoader (moss_image_base_int8_convrot)` ➔ `LoraLoaderModelOnly (moss_base_8step_dmd2, strength=1.0)` ➔ **`MOSS Ref Fast`** ➔ `KSampler (steps=8, cfg=1.0, euler, simple)`

---

## 四、训练与断点续训命令（`v2` 双流 + `BatchedMuon`）

### 1. 从零启动训练（例如先跑 500 步暂停实测）
```bat
D:\ComfyUI-aki-v3\python\python.exe E:\mossRef\train_moss_asym.py ^
  --prep "E:\mossRef\prep_768" ^
  --out "E:\mossRef\runs\moss_ref_fast_v2_r64_5ep" ^
  --export-dir "D:\ComfyUI-aki-v3\ComfyUI\models\loras\moss" ^
  --base "D:\ComfyUI-aki-v3\ComfyUI\models\diffusion_models\moss_image_base_int8_convrot.safetensors" ^
  --rank 64 --alpha 64 --epochs 5 --lr 1e-4 --warmup 100 --min-lr-ratio 0.15 ^
  --caption-dropout 0.5 --h-gap 4.0 --h-jitter 8 --bucket-chunk 32 ^
  --checkpoint-blocks 39 --compile --ema-decay 0.995 ^
  --log-every 25 --save-every 500 --stop-at-step 500 ^
  --name-prefix moss_ref_fast_v2_r64
```

### 2. 从 `state_latest.pt` 无损接续跑完 5 Epochs
去掉 `--stop-at-step`（或设为 `0`），加上 `--resume`：
```bat
D:\ComfyUI-aki-v3\python\python.exe E:\mossRef\train_moss_asym.py ^
  --prep "E:\mossRef\prep_768" ^
  --out "E:\mossRef\runs\moss_ref_fast_v2_r64_5ep" ^
  --resume "E:\mossRef\runs\moss_ref_fast_v2_r64_5ep\state_latest.pt" ^
  --export-dir "D:\ComfyUI-aki-v3\ComfyUI\models\loras\moss" ^
  --base "D:\ComfyUI-aki-v3\ComfyUI\models\diffusion_models\moss_image_base_int8_convrot.safetensors" ^
  --rank 64 --alpha 64 --epochs 5 --lr 1e-4 --warmup 100 --min-lr-ratio 0.15 ^
  --caption-dropout 0.5 --h-gap 4.0 --h-jitter 8 --bucket-chunk 32 ^
  --checkpoint-blocks 39 --compile --ema-decay 0.995 ^
  --log-every 25 --save-every 500 ^
  --name-prefix moss_ref_fast_v2_r64
```
- **存盘策略**：每 500 步自动更新 `state_latest.pt`，每个 Epoch 在 `models/loras/moss/` 保留 **1 个最低滚动 loss 的 `epNN_best`** 与 **1 个最新步数的 `epNN_latest`**。
- **实时监控面板**：`http://127.0.0.1:8225`
