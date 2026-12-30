#!/bin/bash
# DriveROM Stage2 AR teacher-forcing training.

NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
GPUS_PER_NODE=$(nvidia-smi --list-gpus | wc -l)
NUM_PROCESSES=$((GPUS_PER_NODE * NNODES))

echo "NNODES=$NNODES, NODE_RANK=$NODE_RANK, MASTER_ADDR=$MASTER_ADDR, MASTER_PORT=$MASTER_PORT, GPUS_PER_NODE=$GPUS_PER_NODE, NUM_PROCESSES=$NUM_PROCESSES"

accelerate launch \
  --config_file driverom/configs/accelerate_config.yaml \
  --num_machines $NNODES \
  --num_processes $NUM_PROCESSES \
  --machine_rank $NODE_RANK \
  --main_process_ip $MASTER_ADDR \
  --main_process_port $MASTER_PORT \
  --deepspeed_multinode_launcher standard \
  driverom/stage2/train.py \
  --dataset_base_path /path/to/data \
  --cache_index_path /path/to/data/parquet_data/sample_index.jsonl \
  --data_file_keys "video,camera_poses" \
  --height 480 \
  --width 832 \
  --dataset_repeat 1 \
  --model_paths '[
      [
        "/path/to/model/Wan2.2-TI2V-5B/diffusion_pytorch_model-00001-of-00003.safetensors",
        "/path/to/model/Wan2.2-TI2V-5B/diffusion_pytorch_model-00002-of-00003.safetensors",
        "/path/to/model/Wan2.2-TI2V-5B/diffusion_pytorch_model-00003-of-00003.safetensors"
      ]
  ]' \
  --tokenizer_path "/path/to/model/Wan2.2-TI2V-5B/google/umt5-xxl/" \
  --pretrained_path "/path/to/ckpt/stage1/step-xxx.safetensors" \
  --learning_rate 1e-5 \
  --num_epochs 10000 \
  --save_steps 500 \
  --resume \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "/path/to/ckpt/stage2" \
  --trainable_models "dit" \
  --extra_inputs "input_image,camera_poses,context_video,context_camera_poses" \
  --suffix_dropout_prob 0.1 \
  --anchor_embedding_path /path/to/data/parquet_data/anchor.pt \
  --task "sft:train" \
  --top_k 5 \
  --window_size 3 \
  --num_frame_per_block 1 \
  --error_recycling \
  --er_context_inject_prob 0.9 \
  --er_latent_inject_prob 0.9 \
  --er_noise_inject_prob 0.01 \
  --er_clean_prob 0.2
