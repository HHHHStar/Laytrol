import os
import sys
import json
import time
import argparse

import torch
from PIL import Image, ImageDraw, ImageFont

from model.pipeline_flux_laytrol import LayoutControlFluxPipeline
from model.transformer_flux_laytrol import LayoutFluxTransformer2DModel
from tqdm import tqdm


def denormalize_bbox(image, bbox_norm):
    width, height = image.size
    x0, y0, x1, y1 = bbox_norm
    return (int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height))


def draw_boxes(image, boxes, local_prompts, font_path="Arial.ttf"):
    white_image = Image.new("RGB", image.size, "white")
    white_draw = ImageDraw.Draw(white_image)

    try:
        font = ImageFont.truetype(font_path, 20)
    except:
        font = ImageFont.load_default(size=20)

    rectangle_color_list = [
        (201, 132, 132),  # red
        (206, 129, 82),   # orange
        (193, 165, 123),  # yellow
        (120, 166, 73),   # green
        (106, 156, 137),  # cyan
        (109, 147, 180),  # blue
        (133, 134, 200),  # purple
        (124, 136, 148),  # gray
    ]
    
    for i, (box, local_prompt) in enumerate(zip(boxes, local_prompts)):
        denorm_box = denormalize_bbox(image, box)
        color = rectangle_color_list[i % len(rectangle_color_list)]
        white_draw.rectangle(
            denorm_box,
            outline=color,
            width=5
        )

    for i, (box, local_prompt) in enumerate(zip(boxes, local_prompts)):
        denorm_box = denormalize_bbox(image, box)
        color = rectangle_color_list[i % len(rectangle_color_list)]

        text_x = denorm_box[0] + 6  
        text_y = denorm_box[1] + 6
        white_draw.text((text_x, text_y), local_prompt, fill="black", font=font)

    return white_image

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="assets/example.json", help="Path to config JSON file")
    parser.add_argument("--transformer_path", type=str, default="HHHHStar/Laytrol")
    parser.add_argument("--output_dir", type=str, default="images/examples")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--image_per_prompt", type=int, default=1)
    parser.add_argument("--no_center_object_ids", action="store_true", help="Whether to disable object-level RoPE.")
    parser.add_argument("--layout_step_ratio", type=float, default=0.7, help="Ratio of layout steps to total steps")
    args = parser.parse_args()

    flux_model_path = "black-forest-labs/FLUX.1-dev"
    config_path = args.config_path
    transformer_path = args.transformer_path
    output_dir = args.output_dir
    device = args.device
    image_per_prompt = args.image_per_prompt
    center_object_ids = not args.no_center_object_ids
    height = 512
    width = 512
    guidance_scale=3.5
    num_inference_steps=30
    max_sequence_length=128
    max_obj_seq_length=16

    layout_step_ratio = args.layout_step_ratio

    # load model
    print("Loading pipeline components...")
    t0 = time.time()
    transformer = LayoutFluxTransformer2DModel.from_pretrained(transformer_path, torch_dtype=torch.bfloat16)
    pipe = LayoutControlFluxPipeline.from_pretrained(flux_model_path, torch_dtype=torch.bfloat16, transformer=transformer).to(device)
    print(f"Pipeline ready in {time.time() - t0:.2f}s")

    # process config file
    with open(config_path, "r") as f:
        configs = json.load(f)

    if not isinstance(configs, list):
        configs = [configs]

    os.makedirs(output_dir, exist_ok=True)

    for idx, config in tqdm(enumerate(configs)):
        prompt = config["prompt"]
        local_prompts = config["local_prompts"]
        boxes = config["boxes"]
        seed = config["seed"]
        image_dir = os.path.join(output_dir, f"{prompt[:200]}")
        os.makedirs(image_dir, exist_ok=True)

        for n in range(image_per_prompt):
            seed_n = seed + n
            generator = torch.Generator("cpu").manual_seed(seed_n)
            image = pipe(
                prompt_2=prompt,
                obj_prompt=local_prompts,
                box=boxes,
                height=height,
                width=width,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                max_sequence_length=max_sequence_length,
                max_obj_seq_length=max_obj_seq_length,
                generator=generator,
                center_object_ids=center_object_ids,
                layout_step_ratio=layout_step_ratio,
            ).images[0]

            white_boxes = draw_boxes(image.copy(), boxes, local_prompts)
            img_name = f"{seed_n}.png"
            white_box_img_name = f"{seed_n}_box.png"

            image.save(os.path.join(image_dir, img_name))
            white_boxes.save(os.path.join(image_dir, white_box_img_name))
