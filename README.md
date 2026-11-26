# NumPy 图像编码器 · OpenCLIP ViT-B-32

使用课程提供的固定视觉参数，以 NumPy 实现图像编码器前向计算。预处理后的输入为 float32 `[B,3,224,224]`，12 层 Transformer 的内部序列为 `[B,50,768]`，最终输出是 float32 `[B,512]`，每张图对应一个单位长度特征向量。

## 环境与数据

- 使用 Python 3.9 或更高版本。编码器使用 NumPy，预处理使用 Pillow，imageio 供课堂示例使用。
- 从课程平台的项目一学生版附件获取 `weights/image_encoder.npz`、`assets/reference_outputs.npz`、`assets/images.json` 和 `assets/images/`，保持相对目录结构。来源和校验信息见 `weights/manifest.json`、`assets/manifest.json` 和 `SOURCE-MANIFEST.json`。权重与参考数组从课程附件补齐即可，提交仓库排除这两个大文件。
- 参数固定，推理在 CPU 上运行。参考数组仅由 `check.py` 读取。

## 运行

```bash
python -m pip install -r requirements.txt
python check.py --stage all
python run.py --output output_tokens.npz
python run.py --images assets/images/image_02.jpg assets/images/image_01.jpg --output my_tokens.npz
python numpy_homework.py
python numpy_homework.py NP-M2
```

`run.py` 将输入顺序写入 `ids`，并在 `output_tokens` 中保存对应向量。可用 `np.load("output_tokens.npz", allow_pickle=False)` 读取。自定义图片可重复传入，也可从其他目录以脚本的绝对路径启动。只运行某一个数值检查时，将 `all` 改为 `assets`、`preprocess`、`patches`、`tokens`、`block0`、`last_tokens`、`output` 或 `batch`。

## 代码结构

| 文件 | 职责 |
| --- | --- |
| `image_encoder.py` | 提取 49 个补丁，构造 CLS 和位置嵌入，执行多头注意力与 12 层 Transformer，投影并归一化输出 |
| `preprocess_image.py`、`helpers.py` | 课程提供的预处理、LayerNorm、GELU、注意力系数和单位向量计算 |
| `runtime.py`、`run.py`、`check.py` | 加载素材、运行推理和逐阶段对照参考结果 |
| `numpy_homework.py` | 题目 PDF 的 8 道基础题及 4 道中等题，运行时打印计算结果 |
| [实验报告](report-project1/project1-report.pdf) | 学校模板最终版，含方法、复现步骤、阶段误差、边界验证和问题分析 |

课堂里的小型 Transformer 示例可用 `python transformer_steps.py` 运行。复用到最终项目时，将 `image_encoder.py` 和 `helpers.py` 一起复制到最终项目的 `clip.py` 和 `text_encoder.py` 旁，使用最终项目提供的完整图文参数。相关接口保留了文本端所需的可选因果掩码。
