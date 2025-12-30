<h1 align="center">AI Avatar - Generate avatar for users</h1>

## Introduction
This project builds a Harry Potter–style avatar system by combining diffusion-based portrait generation, face embedding search, and face swapping. It uses Stable Diffusion + LoRA to generate themed portraits, InsightFace to extract face embeddings, Qdrant for fast vector search, and roop for face swap and enhancement.

<p align="center">
<img src="assets/pipeline_inference.png" width="100%"/><br/>
<i>Pipeline of inference</i>
</p>

## Demo
<p align="center">
<img src="assets/demo_result.png" width="70%"/><br/>
<i>Sample output</i>
</p>

## Documentation
<details open>
<summary><b>1. Installation</b></summary>

Clone the repository and install dependencies in a [**Python>=3.9.0**](https://www.python.org/) environment. Ensure you have [**PyTorch>=1.8**](https://pytorch.org/get-started/locally/) installed.

```bash
# Clone the repository
git clone https://github.com/TrinhKhaii/AIAvatar.git

# Navigate to the cloned directory
cd AIAvatar

# Install required packages
pip install -r requirements.txt
```

<details open>
<summary><b>2. Models and Assets</b></summary>

Place your diffusion checkpoints and LoRA weights in the configured paths, for example:

- models/checkpoint/majicmixRealistic_v7.safetensors
- models/lora/HP_lora_weights.safetensors

The Harry Potter–style LoRA was retrained using a custom dataset curated from publicly available Harry Potter imagery collected by myself.
</details>

<br>

<details open>
<summary><b>3. Inference Usage</b></summary>

```bash
# 1. Start Qdrant
chmod +x start_docker_db.sh
./start_docker_db.sh

# 2. Build face vector database (generates portraits + embeddings)
python build_db.py

# 3. Run main flow (find best match + face swap)
python main.py
```
</details>

## Roadmap & Future Improvements

- Build a web UI for uploading user images and previewing results.
- Retrain additional LoRA weights to support more diverse styles.
- Improve the roop swap so the user’s face blends naturally into the generated image, not like a pasted photo.

## References
[1] [Face swap ROOP](https://github.com/s0md3v/roop)  
[2] [Denoising Diffusion Probabilistic Models](https://arxiv.org/pdf/2006.11239)  
[3] [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/pdf/2302.05543)  
