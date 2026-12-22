# ComfyUI MOSS Ref Fast — 架构原理、排障记录与使用说明

> **High-consistency MOSS quick reference: supports photorealistic and anime styles, texture replication, and 8-step acceleration.**
> **To hell with having thousands of character LoRAs!**
>
> **高一致性的 MOSS 快速参考，支持写实、动漫、纹理复刻，8 步加速。**
> **让几千个角色 LoRA 见鬼去！**

单节点支持 **MOSS-Image（Base / SFT，INT8 ConvRot / BF16，fused / unfused QKV）** 的高速角色/服装/画风参考适配器，兼容 **8 步 `moss_base_8step_dmd2` Turbo（`cfg=1.0`）** 与 **20–28 步标准 CFG 采样**。

节点自动识别并支持两种权重格式：
1. **`moss-asym-dual/1`（MOSS Ref Fast v2，主力推荐）**：双流分离 LoRA + 共享 Softmax + 非重叠移位 RoPE + 零目标侧 FFN 开销（权重前缀 `moss_ref_fast_v2_*`，位于 `models/loras/moss/`）。
2. **`TA`（SnapRefMoss 分离 Softmax 格式）**：兼容 `snapref_moss_*` 权重（位于 `models/snapref_moss/`），支持多参考图 `image_1..4` 与遮罩。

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

## 一、两种路线直观对比汇总

| 维度 | `MOSS Ref Fast v2` (`moss-asym-dual/1`) | `SnapRefMoss` (`TA`) |
|---|---|---|
| 注意力融合 | `[K_self, K_ref]` **共享单次 Softmax**（Flash/Sage 直通） | 原生自注意力 + **额外第二次参考 Softmax** 按 `lam` 相加 |
| LoRA 拆分 | **`ref` 全层 + `tgt` 仅图像 `(q,k,v,o)` 分离** | `read` 全层 + `draw` 仅图像 `(q,o)` 分离 |
| 目标侧 FFN | **100% 冻结原生 INT8 融合 `situ`**（绝不背画风） | 100% 冻结原生 INT8 融合 `situ` |
| 参考图 RoPE | **`h` 轴整体下移出目标网格 + 动态旋转缓存** | 与目标图重叠在 `(0, 0)` |
| 换姿势肢体稳定性 | **高**（共享 Softmax + 非重叠坐标，无同位置拉扯） | 微调非对齐数据后肢体错误率偏高 |
| `cfg=1.0` Turbo 兼容 | **原生兼容 `moss_base_8step_dmd2`（8 步 `cfg=1.0`）** | 兼容 |

---

## 二、ComfyUI 节点参数与工作流指南

- **节点名称**：搜索 **`MOSS Ref Fast`**（分类：`MOSS Ref Fast`）
- **权重位置**：
  - `v2` (`moss-asym-dual/1`)：`D:\ComfyUI-aki-v3\ComfyUI\models\loras\moss\moss_ref_fast_v2_*.safetensors`（下拉框显示为 `loras/moss/...`）
  - `TA` (`snapref-moss/1`)：`D:\ComfyUI-aki-v3\ComfyUI\models\snapref_moss\*.safetensors`

| 参数 | 默认值 | 说明 |
|---|---|---|
| `model` | 必填 | MOSS-Image Base / SFT 模型（可直接接在 `moss_base_8step_dmd2` Turbo LoRA 之后） |
| `vae` | 必填 | `flux2-vae_small.safetensors` 或 `moss-image-sft-vae.safetensors` |
| `image_1` | 必填 | 参考图（角色 / 服装 / 表情 / 画风） |
| `adapter` | 必填 | 选择 `loras/moss/moss_ref_fast_v2_r64_*.safetensors`（节点自动识别 v2 / TA 格式） |
| `strength` | `1.0` | 参考强度（`0` = 完全退回原生底模，`1.0` = 训练标准强度） |
| `fidelity` | `1.0` | `cfg > 1` 时的负向分支策略：`1.0` = 仅正向分支读参考（CFG 同步放大参考）；`< 1.0` = 正负分支均读参考（`cfg = 1.0` Turbo 工作流下正分支始终全量读取，无需调整） |
| `ref_end` | `1.0` | 前多少比例去噪步启用参考（例如 `0.75~0.85` 可在最后 1–2 步退回纯原生高频细节并提速） |
| `ref_megapixels` | `0.5` | 参考图编码像素面积上限（保持原比例、16 对齐；本批 `0.59 MP` 训练推荐 `0.5 ~ 0.6`） |
| `cache_ref_kv` | `True` | 跨 Queue 缓存参考 K/V（改提示词、种子、甚至改输出分辨率均无需重编参考图） |

### 推荐连接顺序（8 步 DMD2 Turbo `cfg=1.0` 工作流）
`UNETLoader (moss_image_base_int8_convrot)` ➔ `LoraLoaderModelOnly (moss_base_8step_dmd2, strength=1.0)` ➔ **`MOSS Ref Fast`** ➔ `KSampler (steps=8, cfg=1.0, euler, simple)`

---

## 三、训练与断点续训命令（`v2` 双流 + `BatchedMuon`）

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
