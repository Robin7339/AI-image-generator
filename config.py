"""
Configuration settings for AI Image Generator
OPTIMIZED FOR GPU DEPLOYMENT
"""

# Model Configuration
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
REFINER_ID = "stabilityai/stable-diffusion-xl-refiner-1.0"
USE_REFINER = False  # Set to True for even higher quality (adds ~15s)

# Generation Defaults - OPTIMIZED FOR GPU
DEFAULT_WIDTH = 1024  # Full SDXL resolution
DEFAULT_HEIGHT = 1024
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_NUM_STEPS = 30  # Optimal quality for GPU
DEFAULT_REFINER_STEPS = 20

# Quality Validation
MIN_QUALITY_SCORE = 0.25  # Minimum CLIP score to accept
MAX_RETRIES = 2  # Can afford more retries with GPU speed

# Style Presets
STYLE_PRESETS = {
    "None": {
        "prompt_suffix": "",
        "negative_prompt": "blurry, distorted, deformed, low quality, watermark"
    },
    "Photorealistic": {
        "prompt_suffix": "photorealistic, 8k uhd, dslr, soft lighting, high quality, film grain, Fujifilm XT3",
        "negative_prompt": "painting, drawing, illustration, cartoon, anime, blurry, distorted, deformed, low quality, watermark, text, logo, signature"
    },
    "Digital Art": {
        "prompt_suffix": "concept art, digital painting, artstation, highly detailed, vibrant colors, dramatic lighting, trending on artstation",
        "negative_prompt": "photorealistic, photograph, blurry, low quality, watermark, text, logo, signature, deformed"
    },
    "Anime": {
        "prompt_suffix": "anime style, highly detailed, vibrant colors, studio anime, key visual, sharp focus, professional",
        "negative_prompt": "photorealistic, 3d render, blurry, low quality, watermark, text, western cartoon, deformed, bad anatomy"
    },
    "Cinematic": {
        "prompt_suffix": "cinematic lighting, dramatic atmosphere, film grain, epic composition, movie still, professional cinematography, 35mm film",
        "negative_prompt": "amateur, snapshot, blurry, low quality, watermark, text, logo, oversaturated"
    },
    "Oil Painting": {
        "prompt_suffix": "oil painting, classical art style, painterly, brushstrokes, fine art, museum quality, masterpiece",
        "negative_prompt": "photograph, digital art, 3d render, blurry, low quality, watermark, text, modern"
    },
    "3D Render": {
        "prompt_suffix": "3d render, octane render, ray tracing, unreal engine 5, highly detailed, professional 3d, volumetric lighting",
        "negative_prompt": "2d, flat, painting, sketch, blurry, low quality, watermark, text, logo, deformed"
    },
    "Portrait": {
        "prompt_suffix": "portrait photography, professional lighting, sharp focus, detailed face, professional headshot, 85mm lens, bokeh",
        "negative_prompt": "full body, landscape, blurry, low quality, watermark, text, bad anatomy, extra fingers, deformed face"
    }
}

# Aspect Ratios - OPTIMIZED FOR GPU (full SDXL resolution)
ASPECT_RATIOS = {
    "Square (1:1)": (1024, 1024),  # Full SDXL resolution
    "Portrait (3:4)": (896, 1152),  # Standard portrait
    "Landscape (4:3)": (1152, 896),  # Standard landscape
    "Wide (16:9)": (1344, 768),  # Widescreen
    "Ultrawide (21:9)": (1536, 640)  # Ultra-wide cinematic
}

# Negative Prompt Base
BASE_NEGATIVE_PROMPT = "blurry, distorted, deformed, disfigured, low quality, watermark, text, logo, signature, username, bad anatomy, extra limbs, extra fingers, missing limbs, cropped, worst quality, low resolution"
