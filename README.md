# [AAAI 2026] Laytrol: Preserving Pretrained Knowledge in Layout Control for Multimodal Diffusion Transformers

![Generated Image Example](assets/visual.png)

<br>
<a href="https://arxiv.org/pdf/2511.07934"><img src="https://img.shields.io/static/v1?label=Paper&message=2511.07934&color=red&logo=arxiv"></a>
<a href="https://huggingface.co/HHHHStar/Laytrol"><img src="https://img.shields.io/badge/🤗_HuggingFace-Model-ffbd45.svg" alt="HuggingFace"></a>

## Introduction
This is a [Pytorch](https://pytorch.org) implementation of **Laytrol**, a layout control model for the Diffusion Transformer **FLUX**, enabling the training process to largely retain the strong generative capacity of the pretrained base model.

![Overview of Laytrol](assets/network.png)

## Requirements
```bash
conda create -n laytrol python=3.11 -y
conda activate laytrol
# install dependencies
pip install -r requirements.txt
```

## Usage

### Run the inference code
1. Complete the configuration file with layout inputs (e.g., assets/example.json).

2. Run:
```bash
python sample.py [OPTIONS]
```

3. Parameters:

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--config_path` | str | `assets/example.json` | Path to the configuration JSON file containing prompt and layout settings. |
| `--transformer_path` | str | `HHHHStar/Laytrol` | Model identifier or local path for the transformer model. |
| `--output_dir` | str | `images/examples` | Directory to save the generated images. |
| `--device` | str | `cuda:0` | Computing device to use (e.g., `cuda:0`, `cuda:1`, `cpu`). |
| `--image_per_prompt` | int | `1` | Number of images to generate per input prompt. |
| `--no_center_object_ids` | flag | - | Disable object-level RoPE (Relative Positional Encoding) when set. |
| `--layout_step_ratio` | float | `0.7` | Ratio of layout-guided denoising steps to total denoising steps. Values closer to 1.0 enforce stricter layout control. |

### Run interactive web UI (Gradio) code
Launch the interactive Gradio interface for real-time layout design and image generation:
```bash
python gradio_app.py
```
The web interface will be available at `http://localhost:7860/`

#### Option 1: Use Preset Examples
1. Scroll to the bottom of the page and click any example in **Examples**
2. All fields (global prompt, local prompts, bounding boxes) will be automatically filled
3. Click **Generate** to create the image

#### Option 2: Custom Design

**Step 1: Enter Prompts**
- **Global Prompt**: Describe the overall scene
- **Local Prompts**: Add descriptions for each object/region

**Step 2: Define Layout (Choose One)**

*Method A - Manual Drawing*
- Click and drag on the canvas to draw bounding boxes
- Each box is automatically assigned a different color for easy identification
- Click **Reset the Canvas** to start over

*Method B - Input Coordinates*
- Enter coordinates directly in the **Bounding Boxes** table
- Coordinates range from 0-1 (normalized)
- Format: `[x1, y1, x2, y2]`

**Step 3: Adjust Parameters (Optional)**
- In **Advanced Settings**, modify the following:
  - **Seed**: Control randomness for reproducible results
  - **Guidance Scale**: How strictly the model follows the prompts (0-10)
  - **Number of Inference Steps**: Quality vs. speed trade-off (5-50)
  - **Layout Step Ratio**: Balance between layout control and creative freedom (0.0-1.0)

**Step 4: Generate Image**
- Click **Generate** to start generation
- View the bounding box visualization on the left and final result on the right

## Ackownledgement
This repo benefits from [diffusers](https://github.com/huggingface/diffusers), [FLUX](https://github.com/black-forest-labs/flux), and [CreatiLayout](https://github.com/HuiZhang0812/CreatiLayout). Thanks for their excellent works.

## Contact
If you have any question about this project, please contact sidahuang2001@gmail.com.

## Citation

If you find the code useful for your research, please consider citing our work:

```
@inproceedings{Laytrol,
  title={Laytrol: Preserving Pretrained Knowledge in Layout Control for Multimodal Diffusion Transformers}, 
  author={Sida Huang and Siqi Huang and Ping Luo and Hongyuan Zhang},
  year={2025},
  archivePrefix={arXiv},
  eprint={2511.07934},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2511.07934}, 
}
```
