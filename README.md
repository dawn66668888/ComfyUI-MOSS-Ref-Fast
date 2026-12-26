# ComfyUI MOSS Ref Fast

> **High-consistency MOSS quick reference: supports photorealistic and anime styles, texture replication, and 8-step acceleration.**
> **To hell with having thousands of character LoRAs!**
>
> **高一致性的 MOSS 快速参考，支持写实、动漫、纹理复刻，8 步加速。**
> **让几千个角色 LoRA 见鬼去！**

## 示例 · Samples

<p align="center"><a href="samples/00-overview-20in1.webp"><img src="samples/00-overview-20in1.webp" width="860"></a></p>

<table>
  <tr>
    <td align="center" width="19%"><a href="samples/01-seaside-dusk.webp"><img src="samples/01-seaside-dusk.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/02-sunset-terrace.webp"><img src="samples/02-sunset-terrace.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/03-green-studio.webp"><img src="samples/03-green-studio.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/04-underwater-weightless.webp"><img src="samples/04-underwater-weightless.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/05-sheer-curtain-light.webp"><img src="samples/05-sheer-curtain-light.webp" width="190"></a></td>
  </tr>
  <tr>
    <td align="center" width="19%"><a href="samples/06-convenience-store-dusk.webp"><img src="samples/06-convenience-store-dusk.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/07-prank-caught.webp"><img src="samples/07-prank-caught.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/08-autumn-ginkgo.webp"><img src="samples/08-autumn-ginkgo.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/09-gesture-closeup.webp"><img src="samples/09-gesture-closeup.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/10-pink-studio.webp"><img src="samples/10-pink-studio.webp" width="190"></a></td>
  </tr>
  <tr>
    <td align="center" width="19%"><a href="samples/11-warm-streetlights.webp"><img src="samples/11-warm-streetlights.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/12-white-studio.webp"><img src="samples/12-white-studio.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/13-yellow-studio.webp"><img src="samples/13-yellow-studio.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/14-dusk-rooftop.webp"><img src="samples/14-dusk-rooftop.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/15-backlit-sunset.webp"><img src="samples/15-backlit-sunset.webp" width="190"></a></td>
  </tr>
  <tr>
    <td align="center" width="19%"><a href="samples/16-green-studio-2.webp"><img src="samples/16-green-studio-2.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/17-glass-corridor.webp"><img src="samples/17-glass-corridor.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/18-yellow-studio-2.webp"><img src="samples/18-yellow-studio-2.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/19-sheer-curtain-light-2.webp"><img src="samples/19-sheer-curtain-light-2.webp" width="190"></a></td>
    <td align="center" width="19%"><a href="samples/20-study-lamp.webp"><img src="samples/20-study-lamp.webp" width="190"></a></td>
  </tr>
</table>

<sub>最上面是 20 组合集速览，下面 20 张是单独的 2×2 示例——每张左格是参考原图（标 `参考图 · Reference`），右格是生成结果（标 `效果图 · Output`）。全部内嵌 ComfyUI 工作流（拖进 ComfyUI 可读取）。</sub>

## 权重 · Weights

权重不在 GitHub，在 Hugging Face：[dawn6666/ComfyUI-MOSS-Ref-Fast](https://huggingface.co/dawn6666/ComfyUI-MOSS-Ref-Fast)

```bash
# 最新（ep11 best, step 44810）
hf download dawn6666/ComfyUI-MOSS-Ref-Fast lora/moss_ref_fast_v2_r64_ep11_best_step044810_loss43050.safetensors --local-dir .
# ep06（step 21000）
hf download dawn6666/ComfyUI-MOSS-Ref-Fast lora/moss_ref_fast_v2_r64_ep06_latest_step021000_loss50781.safetensors --local-dir .
# 早一版（ep02 best, step 6500）
hf download dawn6666/ComfyUI-MOSS-Ref-Fast lora/moss_ref_fast_v2_r64_ep02_best_step006500_loss43969.safetensors --local-dir .
```

下载后放到 `ComfyUI/models/loras/moss/`。


---

## 使用指南 · Usage

> **The reference LoRA is trained on the base model — please use the base model.** The SFT version may cause
> obvious inconsistencies in facial features.
>
> Have other questions? Feel free to share reference/output images (where allowed) and I will test them.
>
> **参考模型是基于 base 训练的，请使用 base 模型**，因为 SFT 版本可能会导致面部特征出现明显的不一致。
>
> 如果您还有其他疑问，欢迎（在允许的情况下）分享相关图片，我将为您进行测试。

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
