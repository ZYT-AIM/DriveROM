<h1 align="center">DriveROM: Controllable Autoregressive Driving Video Generation with Read-Only Memory</h1>

<h3 align="center">Jiaxin Wei, Jiancheng Wang, Xiong Wei, Boni Hu, Haoming Huang, Dongzhuo Wang, Wei Bi, Kaixuan Wang and Xiaozhi Chen</h3>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.48156">Paper</a> | <a href="https://youtu.be/_lkEG_uyf38">Video</a> | <a href="https://zyt-aim.github.io/DriveROM.github.io/">Project Page</a> | <a href="https://huggingface.co/collections/ZYT-AI/driverom">Model</a>
</h3>

<p align="center">
  <a href="">
    <img src="./media/teaser.gif" alt="teaser" width="100%">
  </a>
</p>

<p align="center"> TL;DR: DriveROM treats a recorded driving log as read-only memory and autoregressively generates the same scene along a new trajectory in only 4 steps, turning a single log into a closed-loop field test. </p>

Abstract: *Closed-loop simulation requires timely visual feedback for planned maneuvers, whereas a recorded driving log can only provide a specific viewpoint. Therefore, we study log-conditioned driving video generation as a rendering component. Given an initial frame, a posed log video, and a query trajectory, a model should be able to autoregressively generate the recorded place from the requested viewpoints. Most existing video generators either imagine a plausible scene, or re-render a source video from explicitly reconstructed geometry. In this work, we present DriveROM, which treats the recording as fixed, read-only memory. Camera pose signals enter the generator at two scales, with absolute extrinsics and relative ego-motion increments canonicalized to a shared coordinate frame. Asymmetric attention preserves one-way information flow from the log to the target frames, and the same asymmetry carries over to a key--value cache for a 4-step frame-wise autoregressive rollout. Extensive experiments on real driving videos demonstrate that DriveROM achieves the best PSNR and trajectory accuracy among the evaluated methods while remaining competitive in perceptual quality. Our quantitative protocol measures the same-scene trajectory continuation, complemented by qualitative trajectory queries that diverge from the recorded path.*

## News
- **Coming Soon:** Release model weights for comparison branches.
- **[2026-12-31]**: Released the paper and the code of DriveROM.

## Setup

Tested with Python 3.12 and CUDA 12.9.

```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
pip install -e . --no-deps
```

Download [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and point `MODEL` in the inference script at that directory. Inference needs the DiT shards, `models_t5_umt5-xxl-enc-bf16.pth`, `Wan2.2_VAE.pth`, and `google/umt5-xxl/`.

## Inference
Download the DiT model weights [here](https://huggingface.co/collections/ZYT-AI/driverom). Use the 4-step autoregressive model from stage3. Note that stage1 is the bidirectional teacher (50 steps) and is the slower alternative.

Edit `CHECKPOINT` and `MODEL` at the top of the inference script. Example clips are in `examples/`, where `seg001` is the context clip and `seg002` is the clip to generate.

```bash
python driverom/stage3/inference.py
# or use the 50-step bidirectional model
python driverom/stage1/inference.py
```

## Comparison branches

`recammaster` and `hydra` branches are stage1 reimplementations of [ReCamMaster](https://github.com/KlingAIResearch/ReCamMaster) and [HyDRA](https://github.com/H-EmbodVis/HyDRA) on this framework and data. Check out the corresponding branch, set `CHECKPOINT` in `driverom/stage1/inference.py`, and run the same stage1 script.

```bash
git checkout recammaster
python driverom/stage1/inference.py

git checkout hydra
python driverom/stage1/inference.py
```

## Data Preparation

```
DATA_ROOT/
├── metadata.csv
├── videos/
│   ├── sceneA_seg000.mp4
│   └── sceneA_seg001.mp4
├── camera_poses/
│   ├── sceneA_seg000.json
│   └── sceneA_seg001.json
└── parquet_data/
    ├── sample_index.jsonl
    ├── anchor.pt
    ├── negative.pt
    └── videos/
        ├── sceneA_seg000.parquet
        └── sceneA_seg001.parquet
```

`metadata.csv` columns are `video`, `camera_poses`, and `prompt`, where recorded paths are relative to `DATA_ROOT`.

#### Camera pose JSON:

```json
{
  "c2ws": [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
  "intrinsics": [fx, fy, cx, cy],
  "original_height": 1080,
  "original_width": 1920
}
```

`c2ws` has shape `[num_frames, 4, 4]` (camera-to-world). `intrinsics` is `[fx, fy, cx, cy]` in pixels, or `[num_frames, 4]`. `original_height` and `original_width` are the original resolution.

Each parquet file under `parquet_data/videos` is one clip. `sample_index.jsonl` stores one `{"video", "parquet"}` record per clip. `anchor.pt` and `negative.pt` are the precomputed prompt embeddings.

## Training

Preprocess the clips, encode the anchor and negative prompts, then train stage1, stage2, and stage3 in that order. Edit the `/path/to/...` placeholders in each shell script before launching.

```bash
bash driverom/preprocess/preprocess.sh
python -m driverom.preprocess.encode_prompt \
  --model_paths '["/path/to/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth"]' \
  --tokenizer_path /path/to/Wan2.2-TI2V-5B/google/umt5-xxl/ \
  --output /path/to/data/parquet_data

bash driverom/stage1/train.sh
bash driverom/stage2/train.sh
bash driverom/stage3/train.sh
```

Stage1 trains the bidirectional teacher. Stage2 is autoregressive teacher forcing, initialized from the stage1 checkpoint. Stage3 is 4-step asymmetric distribution matching, where the student is initialized from stage2, and the teacher and critic are initialized from stage1.

## Citation
If you find our work useful, please cite us:

```bibtex
@misc{wei2026driverom,
        title={DriveROM: Controllable Autoregressive Driving Video Generation with Read-Only Memory}, 
        author={Jiaxin Wei and Jiancheng Wang and Xiong Wei and Boni Hu and Haoming Huang and Dongzhuo Wang and Wei Bi and Kaixuan Wang and Xiaozhi Chen},
        year={2026},
        eprint={2612.48156},
        archivePrefix={arXiv},
        primaryClass={cs.CV},
        url={https://arxiv.org/abs/2612.48156}, 
}
```

## License

The original DriveROM code is licensed under the [Apache License 2.0](./LICENSE). Third-party components and model weights remain subject to their respective licenses.

## Acknowledgements

This work was conducted during an internship at ZYT.

We thank the authors and contributors of the following open-source projects for making their work available to the community.

- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) for the diffusion training and inference framework.
- [Wan2.2](https://github.com/Wan-Video/Wan2.2) for the underlying video generation model.
- [ReCamMaster](https://github.com/KlingAIResearch/ReCamMaster) for its camera-controlled generative rendering approach.
- [HyDRA](https://github.com/H-EmbodVis/HyDRA) for its work on hybrid memory in video world models.
