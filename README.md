# ComfyUI MOSS Ref Fast

> **High-consistency MOSS quick reference: supports photorealistic and anime styles, texture replication, and 8-step acceleration.**
> **To hell with having thousands of character LoRAs!**
>
> **高一致性的 MOSS 快速参考，支持写实、动漫、纹理复刻，8 步加速。**
> **让几千个角色 LoRA 见鬼去！**

## 示例 · Samples

<table>
  <tr>
    <td align="center" width="24%"><a href="samples/01-furry-window.webp"><img src="samples/01-furry-window.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/02-furry-hands-on-hips.webp"><img src="samples/02-furry-hands-on-hips.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/03-anime-hoodie-smile.webp"><img src="samples/03-anime-hoodie-smile.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/04-blonde-portrait.webp"><img src="samples/04-blonde-portrait.webp" width="230"></a></td>
  </tr>
  <tr>
    <td align="center" width="24%"><a href="samples/05-party-hood-cosplay.webp"><img src="samples/05-party-hood-cosplay.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/06-art-studio-cosplay.webp"><img src="samples/06-art-studio-cosplay.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/07-horned-furry-crossed.webp"><img src="samples/07-horned-furry-crossed.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/08-horned-furry-close.webp"><img src="samples/08-horned-furry-close.webp" width="230"></a></td>
  </tr>
  <tr>
    <td align="center" width="24%"><a href="samples/09-sailor-anime.webp"><img src="samples/09-sailor-anime.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/10-anime-warrior.webp"><img src="samples/10-anime-warrior.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/11-selfie-strip.webp"><img src="samples/11-selfie-strip.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/12-travel-strip.webp"><img src="samples/12-travel-strip.webp" width="230"></a></td>
  </tr>
  <tr>
    <td align="center" width="24%"><a href="samples/13-music-strip.webp"><img src="samples/13-music-strip.webp" width="230"></a></td>
    <td align="center" width="24%"><a href="samples/14-robot-izakaya-strip.webp"><img src="samples/14-robot-izakaya-strip.webp" width="230"></a></td>
    <td width="24%"></td>
    <td width="24%"></td>
  </tr>
</table>

<sub>前 10 张为 2×2，左上角是参考原图（标 `原图 · Reference`），其余为生成结果；后 4 张为 1×4，四格均为生成结果。全部内嵌 ComfyUI 工作流（拖进 ComfyUI 可读取）。</sub>

## 权重 · Weights

权重不在 GitHub，在 Hugging Face：[dawn6666/ComfyUI-MOSS-Ref-Fast](https://huggingface.co/dawn6666/ComfyUI-MOSS-Ref-Fast)

```bash
# 最新（step 21000）
hf download dawn6666/ComfyUI-MOSS-Ref-Fast lora/moss_ref_fast_v2_r64_ep06_latest_step021000_loss50781.safetensors --local-dir .
# 早一版（ep02 best, step 6500）
hf download dawn6666/ComfyUI-MOSS-Ref-Fast lora/moss_ref_fast_v2_r64_ep02_best_step006500_loss43969.safetensors --local-dir .
```

下载后放到 `ComfyUI/models/loras/moss/`。


---

## 使用指南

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
| `strength` | `1.0` | 参考强度（`0` = 完全退回原生底模，`1.0` = 标准强度） |
| `fidelity` | `1.0` | `cfg > 1` 时的负向分支策略：`1.0` = 仅正向分支读参考（CFG 同步放大参考）；`< 1.0` = 正负分支均读参考（`cfg = 1.0` Turbo 工作流下正分支始终全量读取，无需调整） |
| `ref_end` | `1.0` | 前多少比例去噪步启用参考（例如 `0.75~0.85` 可在最后 1–2 步退回纯原生高频细节并提速） |
| `ref_megapixels` | `0.5` | 参考图编码像素面积上限（保持原比例、16 对齐，推荐 `0.5 ~ 0.6`） |
| `cache_ref_kv` | `True` | 跨 Queue 缓存参考 K/V（改提示词、种子、甚至改输出分辨率均无需重编参考图） |

### 推荐连接顺序（8 步 DMD2 Turbo `cfg=1.0` 工作流）
`UNETLoader (moss_image_base_int8_convrot)` ➔ `LoraLoaderModelOnly (moss_base_8step_dmd2, strength=1.0)` ➔ **`MOSS Ref Fast`** ➔ `KSampler (steps=8, cfg=1.0, euler, simple)`
