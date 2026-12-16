from langchain_core.tools import tool
import requests
import json
import time
from pathlib import Path

from IPython.display import Image, display
import random

from prompts import OBJECT_PART_GENERATION_PROMPT, PROMPT_ENHANCEMENT_SYSTEM_PROMPT

SHOW_PREVIEWS = True
COMFY_URL = "http://192.168.178.23:8188"
COMPLETION_TIMEOUT = 1000
COMPLETION_POLL_INTERVAL = 1.0
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_IMAGE_PATH = (
    PROJECT_ROOT / "comfyUI_workflows" / "image_flux2_text_to_image_9b.json"
)
WORKFLOW_OBJECT_PATH = (
    PROJECT_ROOT / "comfyUI_workflows" / "pixal3d_trellis2_image_to_model.json"
)

@tool
def generation_tool(prompt: str, feedback: str | None = None):
    """
    Generate 3d model for given prompt
    :param prompt: the precise description of model that will be generated
    :param feedback: correction from the verifier for a rejected component
    :return: the path of the generated 3d model
    """
    # Check the connection to local models

    response = requests.get(f"{COMFY_URL}/system_stats")
    if response.status_code != 200:
        print(response)
        return

    ### 1) Prompt to image

    image_path = _generate_image_from_text(prompt, feedback)
    print("Image saved to:", image_path)
    ### 2) Image to 3d model
    return _generate_3d_object_from_image(image_path)
    # mesh_path = utils.generate_3d_object_from_image(image_path)
    # Result can be tested as following
    # mesh = trimesh.load(mesh_path)
    # mesh.show()



### Helper functions

def _wait_for_completion(prompt_id, timeout=None, poll_interval=None):
    """
    Busy waiting for Comfy UI queue to finish generation
    :param prompt_id: id of image in queue
    :param timeout: time to wait for completion
    :param poll_interval: time between requests
    :return:
    """
    timeout = COMPLETION_TIMEOUT if timeout is None else timeout
    poll_interval = COMPLETION_POLL_INTERVAL if poll_interval is None else poll_interval
    start = time.time()

    while time.time() - start < timeout:
        r = requests.get(f"{COMFY_URL}/history/{prompt_id}")
        r.raise_for_status()
        history = r.json()

        # When image is generated, it appears in queue
        if prompt_id in history:
            item = history[prompt_id]

            status = item.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {status}")

            return item

        time.sleep(poll_interval)

    raise TimeoutError(f"Prompt {prompt_id} did not finish in {timeout} seconds")


def _extract_image_info(history_item, save_node_id="9"):
    """
    Extract image info from history item
    save_node_id = ID of SaveImage node in comfy config.
    9 for current workflow
    """
    outputs = history_item.get("outputs", {})
    if save_node_id not in outputs:
        raise KeyError(f"Node {save_node_id} not found in outputs: {list(outputs.keys())}")

    node_output = outputs[save_node_id]
    images = node_output.get("images", [])

    if not images:
        raise ValueError("No images returned by SaveImage node")

    return images[0]  # take first image


def _download_file(file_info, output_path="generated.png"):
    """
    Downloads generated data
    image_info looks like that:
    {
        'filename': 'Flux2-Klein_00001_.png',
        'subfolder': '',
        'type': 'output'
    }
    """
    r = requests.get(f"{COMFY_URL}/view", params=file_info)
    r.raise_for_status()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(r.content)

    return output_path

def _generate_image_from_text(prompt, feedback=None):
    """
    Generates image from comfy UI for given text prompt
    :param prompt: text describing the image that should be generated
    :return: path to generated image
    """

    image_prompt = OBJECT_PART_GENERATION_PROMPT.format(part=prompt.strip())
    if feedback and feedback.strip():
        image_prompt += ("\nCorrect these visible features of the standalone component from the "
                         f"previous attempt: {feedback.strip()}")
    with open(WORKFLOW_IMAGE_PATH, "r", encoding="utf-8") as f:
        workflow = json.load(f)
        workflow["75:74"]["inputs"]["text"] = image_prompt
        workflow["75:73"]["inputs"]["noise_seed"] = random.randint(0, 2**32 - 1) # for random
    response = requests.post(
    f"{COMFY_URL}/prompt",
    json={"prompt": workflow}
    )
    # fetch and download generated image from ComfyUI queue
    response.raise_for_status()
    prompt_id = response.json()["prompt_id"]
    history_item = _wait_for_completion(prompt_id)
    image_info = _extract_image_info(history_item, save_node_id="9")
    image_path = _download_file(image_info, output_path="../generated_images/prompt.png")
    if SHOW_PREVIEWS:
        display(Image(filename=str(image_path)))
    return image_path

def _upload_image(image_path):
    """
    Uploads the image to ComfyUI directory
    :param image_path:
    :return: image info
    """
    image_path = Path(image_path)

    with open(image_path, "rb") as f:
        response = requests.post(
            f"{COMFY_URL}/upload/image",
            files={"image": (image_path.name, f)},
            data={"type": "input", "overwrite": "false"}
        )

    response.raise_for_status()

    return response.json()

def _generate_3d_object_from_image(image_path):
    """
    Generates 3d object from image
    :param image_path: path to image
    :return: path to generated 3d object
    """
    # upload image to comfyUI
    image_info = _upload_image(image_path)
    print("Sending input image to server:", image_path)
    print("Uploaded image:", image_info)

    # prepare pixal3d workflow to input
    with open(WORKFLOW_OBJECT_PATH, "r", encoding="utf-8") as f:
        workflow = json.load(f)
    workflow["122"]["inputs"]["image"] = image_info["name"]
    response = requests.post(
        f"{COMFY_URL}/prompt",
        json={"prompt": workflow}
    )

    # send request to generate 3d model from image and store model
    response.raise_for_status()
    prompt_id = response.json()["prompt_id"]
    history_item = _wait_for_completion(prompt_id)
    model_info = history_item["outputs"]["322"]["3d"][0]
    model_path = _download_file(
        model_info,
        "../generated_models/" + model_info["filename"]
    )
    return model_path
