import gradio as gr
import torch
from model.pipeline_flux_laytrol import LayoutControlFluxPipeline
from model.transformer_flux_laytrol import LayoutFluxTransformer2DModel
from PIL import Image, ImageDraw, ImageFont
from gradio_image_annotation import image_annotator
import os
import pandas as pd
import json

flux_model_path = "black-forest-labs/FLUX.1-dev"
transformer_path = "HHHHStar/Laytrol"

transformer = LayoutFluxTransformer2DModel.from_pretrained(
    transformer_path, torch_dtype=torch.bfloat16
)

pipe = LayoutControlFluxPipeline.from_pretrained(
    flux_model_path, torch_dtype=torch.bfloat16, transformer=transformer
).to("cuda")

print("Pipeline is loaded.")

def denormalize_bbox(image, bbox_norm):
    width, height = image.size
    x0, y0, x1, y1 = bbox_norm
    return (int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height))

def normalize_bbox(image, bbox_pixel):
    width, height = image.size
    x0, y0, x1, y1 = bbox_pixel
    return [x0 / width, y0 / height, x1 / width, y1 / height]

def extract_boxes_from_annotation(ann_data, image_size=(512, 512)):
    """
    Extract bounding boxes from image_annotator returned data.
    
    Expected ann_data format from image_annotator:
    {
        "image": PIL_Image or filepath,
        "boxes": [
            {"xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2, "label": "...", "color": (r,g,b)},
            ...
        ]
    }
    """
    if ann_data is None or not isinstance(ann_data, dict):
        return []
    
    boxes = ann_data.get("boxes", [])
    if not boxes:
        return []
    
    # Reverse to chronological order
    boxes = boxes[::-1]
    
    norm_boxes = []
    
    # Convert pixel coordinates to normalized 0-1 range
    for box in boxes:
        xmin = box.get("xmin", 0)
        ymin = box.get("ymin", 0)
        xmax = box.get("xmax", 0)
        ymax = box.get("ymax", 0)
        
        # Normalize to 0-1 range
        norm_box = [
            xmin / image_size[0],
            ymin / image_size[1],
            xmax / image_size[0],
            ymax / image_size[1]
        ]
        norm_boxes.append(norm_box)
    
    return norm_boxes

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
        white_draw.rectangle(denorm_box, outline=color, width=5)

    for i, (box, local_prompt) in enumerate(zip(boxes, local_prompts)):
        denorm_box = denormalize_bbox(image, box)
        color = rectangle_color_list[i % len(rectangle_color_list)]
        text_x = denorm_box[0] + 6  
        text_y = denorm_box[1] + 6
        white_draw.text((text_x, text_y), local_prompt, fill="black", font=font)

    return white_image

def create_blank_canvas():
    """Create 512x512 white canvas"""
    blank_image = Image.new("RGB", (512, 512), "white")
    return {
        "image": blank_image,
        "boxes": []
    }

def annotation_change(ann_data):
    """Process annotation change and update boxes dataframe"""
    boxes = extract_boxes_from_annotation(ann_data)
    df = pd.DataFrame(boxes, columns=["x1", "y1", "x2", "y2"])
    return df

def process_image_and_text(
    prompt,
    local_prompts_list: pd.DataFrame,
    boxes: pd.DataFrame,
    seed: int = 0,
    randomize_seed: bool = False,
    guidance_scale: float = 3.5,
    num_inference_steps: int = 30,
    layout_step_ratio: float = 0.7,
):
    if randomize_seed:
        seed = torch.randint(0, 1000, (1,)).item()

    height = 512
    width = 512

    # Convert dataframes to lists
    local_prompts = local_prompts_list.values.tolist()
    local_prompts = [item[0] for item in local_prompts]
    boxes_list = boxes.astype(float).values.tolist()

    generator = torch.Generator("cpu").manual_seed(seed)
    img = pipe(
        prompt_2=prompt,
        obj_prompt=local_prompts,
        box=boxes_list,
        height=height,
        width=width,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        max_sequence_length=128,
        max_obj_seq_length=16,
        generator=generator,
        center_object_ids=True,
        layout_step_ratio=layout_step_ratio,
    ).images[0]

    white_box_img = draw_boxes(
        img, boxes_list, local_prompts
    )

    image_dir = os.path.join("images/gradio", f"{prompt[:200]}")
    os.makedirs(image_dir, exist_ok=True)
    config_data = {
        "prompt": prompt,
        "local_prompts": local_prompts,
        "boxes": boxes_list,
        "seed": seed,
    }
    config_path = os.path.join(image_dir, f"{seed}.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, ensure_ascii=False, indent=4)

    os.makedirs(image_dir, exist_ok=True)
    img_name = f"{seed}.png"
    white_box_img_name = f"{seed}_box.png"

    img.save(os.path.join(image_dir, img_name))
    white_box_img.save(os.path.join(image_dir, white_box_img_name))

    return white_box_img, img

def get_samples():
    with open("assets/example.json", "r", encoding="utf-8") as f:
        example_list = json.load(f)
    return [
        [
            example["prompt"],
            [[caption] for caption in example["local_prompts"]],
            example["boxes"],
            example.get("seed", 0)
        ]
        for example in example_list
    ]

with gr.Blocks() as demo:
    gr.Markdown("# Layout-to-Image Generation with Laytrol")
    gr.Markdown(
        "Provide a global prompt and specify the position and local prompt of each entity. Alternatively, you can choose from the existing examples."
    )
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(lines=2, label="Global Prompt", placeholder="Describe the image...")
            local_prompts_list = gr.Dataframe(
                headers=["Local Prompts"],
                label="Local Prompts",
                interactive=True,
            )

        with gr.Column():      
            boxes = gr.Dataframe(
                headers=["x1", "y1", "x2", "y2"],
                label="Bounding Boxes (normalized 0-1)",
                interactive=True,
            )

        with gr.Column():
            gr.Markdown("**Draw boxes**: Click and drag on the canvas to draw bounding boxes.")
            
            canvas = image_annotator(
                value=create_blank_canvas(),
                label="Box Drawing Canvas",
            )

            gr.Button("Reset the Canvas", scale=1).click(
                fn=create_blank_canvas, 
                outputs=canvas
            )
            
        # Bind annotation change event
        canvas.change(fn=annotation_change, inputs=canvas, outputs=boxes)

    with gr.Row():
        with gr.Accordion("Advanced Settings", open=False):
            seed = gr.Slider(0, 1000, step=1, label="Seed", value=0)
            randomize_seed = gr.Checkbox(label="Randomize seed", value=False)
            guidance_scale = gr.Slider(
                0, 10, step=0.5, label="Guidance Scale", value=3.5
            )
            num_inference_steps = gr.Slider(
                5, 50, step=1, label="Number of inference steps", value=30
            )
            layout_step_ratio = gr.Slider(
                0.0, 1.0, step=0.1, label="Layout Step Ratio", value=0.7
            )

    with gr.Row():
        with gr.Column():
            bbox_visualization_img = gr.Image(
                type="pil", label="Bounding Box Visualization"
            )

        with gr.Column():
            output_image = gr.Image(type="pil", label="Generated Image")

    with gr.Row():
        gr.Button("Generate").click(
            fn=process_image_and_text,
            inputs=[
                prompt,
                local_prompts_list,
                boxes,
                seed,
                randomize_seed,
                guidance_scale,
                num_inference_steps,
                layout_step_ratio,
            ],
            outputs=[bbox_visualization_img, output_image],
        )

    gr.Examples(
        examples=get_samples(),
        inputs=[
            prompt, 
            local_prompts_list, 
            boxes, 
            seed
        ],
    )


if __name__ == "__main__":
    demo.launch()