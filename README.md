# [\[AAAI 2027\] ElasticTTT: Prior-Preserving Test-Time Tuning for Video Editing](https://arxiv.org/abs/2607.21529)

<div align="center">
Yueyi Liu<sup>1*</sup>, Chi Zhang<sup>1*</sup>, Sen Cui<sup>2</sup>, Miao Liu<sup>1†</sup> <br>

<sup>1</sup> College of AI, Tsinghua University &emsp; <sup>2</sup> Beijing Academy of Artificial Intelligence <br>
(* Equal contribution, † Corresponding author)<br>

</div>

## 🎦 Introduction
TL;DR: ElasticTTT is a prior-preserving test-time tuning (TTT) framework for text-driven video editing on pretrained video diffusion models. It mitigates *Prior Collapse* and rescues generative elasticity via Target Distribution Regularization (TDR), Contrastive Classifier-Free Guidance (Contrastive CFG), and Asynchronous Noise Scheduling (Async-NS).

<div align="center">
<img src="assets/overview.jpg" width="90%"/>
<br>
Overview of the ElasticTTT Framework
</div>

Standard Test-Time Tuning (TTT) adapts a pretrained video diffusion model to a single source video, creating a fundamental mismatch between the distribution-mapping nature of generative models and zero-variance single-point optimization. This mismatch triggers **Prior Collapse**, which manifests as two failure modes: **Conditioning Collapse** (where the model overfits to the source video and ignores target editing prompts) and **Spatial Entanglement** (where edits leak across spatial regions and corrupt unedited backgrounds).

To address these issues, **ElasticTTT** introduces three complementary mechanisms:
- **Target Distribution Regularization (TDR):** Perturbs the optimization target with controlled Gaussian regularization noise ($\sigma_{\text{reg}}$) during LoRA test-time tuning to escape sharp memorization minima and preserve the generative prior.
- **Contrastive Classifier-Free Guidance (Contrastive CFG):** Employs tri-directional guidance during sampling to steer generation toward the target editing prompt ($\lambda_1$) while actively repelling source-attractor biases ($\lambda_2$).
- **Asynchronous Noise Scheduling (Async-NS):** Uses semantic editing masks generated automatically via Qwen3-VL, Grounding-DINO, and SAM 2.1 to assign distinct noise regimes to edited foreground regions ($T_e$) and preserved background regions ($T_p$), maintaining background fidelity and motion consistency.

<div align="center">
<img src="assets/qualitative.jpg" width="90%"/>
<br>
Visual comparison of ElasticTTT against baseline TTT across background editing, color editing, subject editing, and object addition.
</div>

## Easy Use

### Requirements
- Linux
- Python 3.10 or later
- CUDA GPU with BF16 support
- Conda

### Installation
Clone this repository and install the dependencies in a Conda environment:
```bash
git clone https://github.com/yueyi-liu-2008/ElasticTTT.git
cd ElasticTTT

conda create -n elasticttt python=3.10 -y
conda activate elasticttt

pip install -e .
pip install -r requirements-ttt.txt
```

## Dataset
Our evaluation benchmark dataset—containing **125 text-video pairs** across five editing task categories (**subject editing**, **background editing**, **subject addition**, **color adjustment**, and **general editing**)—is publicly available on [Hugging Face](https://huggingface.co/datasets/liuyueyi-8/ElasticTTT-video-editing-dataset).

Download the dataset into a local directory (e.g., `./data/test_datasets/`). Video paths listed in `datasets.csv` are resolved relative to `--dataset_root`.

## Local Inference

### 💼 Preparation
1. **Base Video Diffusion Model:**
   By default, ElasticTTT uses `Wan-AI/Wan2.1-T2V-1.3B` (configured via `model_id_with_origin_paths` in `train_mllm_ti2v.yaml` and `train_mllm_ti2v_2.yaml`), and also supports `Wan-AI/Wan2.2-TI2V-5B`, `Wan-AI/Wan2.1-T2V-14B`, and `Wan-AI/Wan2.2-T2V-A14B`.
   - To download checkpoints automatically from Hugging Face, set `export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface`.
   - If you already have checkpoints downloaded locally, set `export DIFFSYNTH_SKIP_DOWNLOAD=true`.

2. **Semantic Mask Models:**
   Semantic editing masks are generated automatically using Qwen3-VL, Grounding-DINO, and SAM 2.1 (configured in `configs/semantic_mask_config.yaml`). Download the corresponding checkpoints and place them under `./models/semantic/`:
   - `Qwen/Qwen3-VL-32B-Instruct` → `./models/semantic/Qwen3-VL-32B-Instruct`
   - `IDEA-Research/grounding-dino-tiny` → `./models/semantic/grounding-dino-tiny`
   - SAM 2.1 checkpoint (`sam2.1_hiera_large.pt`) → `./models/semantic/sam2.1_hiera_large.pt`

3. **Environment Variables:**
   ```bash
   export PYTHONPATH="$PWD"
   export SAM2_REPO="$PWD/third_party/sam2_repo"
   export PYTORCH_ALLOC_CONF=expandable_segments:True
   # Optional: skip auto-download when all checkpoints are already local
   # export DIFFSYNTH_SKIP_DOWNLOAD=true
   ```

### ✨ Usage

#### Configuration Files
- `train_mllm_ti2v.yaml` / `train_mllm_ti2v_2.yaml`: Base model, LoRA TTT (`lora_rank: 128`, `learning_rate: 3e-5`), TDR (`target_noise_scale: 0.2`), Contrastive CFG (`guidance_scale: 6`, `source_cfg_scale: 2`), and Async-NS (`reference_fg_init_strength: 0.97`, `reference_bg_init_strength: 0.55`) settings.
- `configs/semantic_mask_config.yaml`: Qwen3-VL, Grounding-DINO, and SAM 2.1 settings.

#### Run ElasticTTT Training & Editing on a Dataset
```bash
accelerate launch \
  examples/wanvideo/model_training/train_ttt_cfg_edit.py \
  --config train_mllm_ti2v.yaml \
  --output_path ./outputs \
  --dataset_csv ./data/test_datasets/datasets.csv \
  --dataset_root ./data/test_datasets \
  --semantic_mask_config configs/semantic_mask_config.yaml \
  --sweep_train_steps 100 \
  --sweep_learning_rates 3e-5
```
> **Tips:**
> - Use `--sweep_train_steps 70` for faster test-time tuning, or pass comma-separated values (e.g., `70,100`) to sweep multiple step counts.
> - Pass `--semantic_mask_cache_dir ./outputs/mask_cache` to reuse pre-computed semantic masks across runs.
> - Pass `--grounding_phrases "object1,object2"` to specify target editing regions manually and skip the VLM step.
> - Pass `--inference_only` together with `--lora_checkpoint <path>` to run editing inference using a previously tuned LoRA checkpoint.

#### Standalone Semantic Video Mask Generation
To generate and visualize per-frame semantic editing masks independently:
```bash
python semantic_video_mask.py --config configs/semantic_mask_config.yaml
```

## 🙏 Acknowledgements
Part of the code is developed based on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [Wan2.1 / Wan2.2](https://github.com/Wan-Video/Wan2.2), [SAM 2](https://github.com/facebookresearch/sam2), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), and [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). We would like to thank the authors for their contributions to the community.

## 📭 Contact
If you have any comments or questions, feel free to open an issue in this [GitHub repository](https://github.com/yueyi-liu-2008/ElasticTTT/issues).

## 📖 BibTex
If you find ElasticTTT useful for your research, please consider citing our paper:
```bibtex
@inproceedings{liu2027elasticttt,
  title={ElasticTTT: Prior-Preserving Test-Time Tuning for Video Editing},
  author={Liu, Yueyi and Zhang, Chi and Cui, Sen and Liu, Miao},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
