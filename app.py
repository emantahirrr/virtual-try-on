import os
import cv2
import gradio as gr
import numpy as np
import random
import tempfile
import fal_client
from PIL import Image
import io
import requests

MAX_SEED = 999999

def tryon_with_falai(person_img, garment_img, seed, randomize_seed):
    """Call fal.ai IDM-VTON API"""
    if person_img is None or garment_img is None:
        gr.Warning("Please upload both images")
        return None, None, "Empty image"
    
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    
    # Set API key (replace with your actual key from https://fal.ai/dashboard/keys)
    os.environ['FAL_KEY'] = 'a9825709-be8c-435f-be3b-bd57a8675223:5013af8266e347dc7475fe8ea6b2ad39'
    
    try:
        print("Processing images...")
        
        # Convert numpy arrays to PIL Images and save temporarily
        person_pil = Image.fromarray(person_img)
        garment_pil = Image.fromarray(garment_img)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as person_file:
            person_pil.save(person_file.name, 'JPEG')
            person_path = person_file.name
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as garment_file:
            garment_pil.save(garment_file.name, 'JPEG')
            garment_path = garment_file.name
        
        print("Uploading images to fal.ai...")
        
        # Upload images to fal.ai
        person_url = fal_client.upload_file(person_path)
        garment_url = fal_client.upload_file(garment_path)
        
        print("Sending request to fal.ai API...")
        
        # Try the Kolors virtual try-on model on fal.ai
        try:
            result = fal_client.subscribe(
                "fal-ai/kolors-virtual-try-on",
                arguments={
                    "person_image_url": person_url,
                    "garment_image_url": garment_url,
                    "seed": seed,
                    "num_inference_steps": 50
                }
            )
        except Exception as e1:
            print(f"Kolors model failed: {e1}, trying IDM-VTON...")
            # Fallback to IDM-VTON
            result = fal_client.subscribe(
                "fal-ai/idm-vton",
                arguments={
                    "human_image_url": person_url,
                    "garment_image_url": garment_url,
                    "description": "A model wearing the garment",
                    "seed": seed,
                    "num_inference_steps": 30,
                    "guidance_scale": 2.0
                }
            )
        
        # Clean up temp files
        try:
            os.remove(person_path)
            os.remove(garment_path)
        except:
            pass
        
        print("Processing result...")
        
        # Download the result image
        if result and 'image' in result and 'url' in result['image']:
            image_url = result['image']['url']
            response = requests.get(image_url)
            result_img = Image.open(io.BytesIO(response.content))
            result_img = np.array(result_img)
            return result_img, seed, "Success"
        else:
            return None, seed, "Failed to get result"
            
    except Exception as err:
        error_msg = f"Error: {str(err)}"
        print(error_msg)
        gr.Warning(error_msg)
        return None, seed, error_msg

example_path = os.path.join(os.path.dirname(__file__), 'assets')

garm_list = os.listdir(os.path.join(example_path, "cloth"))
garm_list_path = [os.path.join(example_path, "cloth", garm) for garm in garm_list]

human_list = os.listdir(os.path.join(example_path, "human"))
human_list_path = [os.path.join(example_path, "human", human) for human in human_list]

css = """
#col-left {
    margin: 0 auto;
    max-width: 430px;
}
#col-mid {
    margin: 0 auto;
    max-width: 430px;
}
#col-right {
    margin: 0 auto;
    max-width: 430px;
}
#col-showcase {
    margin: 0 auto;
    max-width: 1100px;
}
#button {
    color: blue;
}
"""

def load_description(fp):
    with open(fp, 'r', encoding='utf-8') as f:
        content = f.read()
    return content

with gr.Blocks() as Tryon:
    gr.HTML(load_description("assets/title.md"))
    
    with gr.Row():
        with gr.Column(elem_id="col-left"):
            gr.HTML("""
            <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
                <div>Step 1. Upload a person image ⬇️</div>
            </div>
            """)
        with gr.Column(elem_id="col-mid"):
            gr.HTML("""
            <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
                <div>Step 2. Upload a garment image ⬇️</div>
            </div>
            """)
        with gr.Column(elem_id="col-right"):
            gr.HTML("""
            <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
                <div>Step 3. Press "Run" to get try-on results</div>
            </div>
            """)
    
    with gr.Row():
        with gr.Column(elem_id="col-left"):
            imgs = gr.Image(label="Person image", sources='upload', type="numpy")
            example = gr.Examples(
                inputs=imgs,
                examples_per_page=12,
                examples=human_list_path
            )
        with gr.Column(elem_id="col-mid"):
            garm_img = gr.Image(label="Garment image", sources='upload', type="numpy")
            example = gr.Examples(
                inputs=garm_img,
                examples_per_page=12,
                examples=garm_list_path
            )
        with gr.Column(elem_id="col-right"):
            image_out = gr.Image(label="Result")
            with gr.Row():
                seed = gr.Slider(
                    label="Seed",
                    minimum=0,
                    maximum=MAX_SEED,
                    step=1,
                    value=0,
                )
                randomize_seed = gr.Checkbox(label="Random seed", value=True)
            with gr.Row():
                seed_used = gr.Number(label="Seed used")
                result_info = gr.Text(label="Response")
            test_button = gr.Button(value="Run", elem_id="button")

    test_button.click(
        fn=tryon_with_falai, 
        inputs=[imgs, garm_img, seed, randomize_seed], 
        outputs=[image_out, seed_used, result_info]
    )

    with gr.Column(elem_id="col-showcase"):
        gr.HTML("""
        <div style="display: flex; justify-content: center; align-items: center; text-align: center; font-size: 20px;">
            <div>Virtual try-on examples in pairs of person and garment images</div>
        </div>
        """)
        show_case = gr.Examples(
            examples=[
                ["assets/examples/model2.png", "assets/examples/garment2.png", "assets/examples/result2.png"],
                ["assets/examples/model3.png", "assets/examples/garment3.png", "assets/examples/result3.png"],
                ["assets/examples/model1.png", "assets/examples/garment1.png", "assets/examples/result1.png"],
            ],
            inputs=[imgs, garm_img, image_out],
            label=None
        )

Tryon.queue().launch(css=css)


