#!/bin/bash
# DriveROM Stage3: asymmetric DMD.
# Student init = stage2 causal EMA; teacher/critic = stage1 bidirectional.

NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
GPUS_PER_NODE=$(nvidia-smi --list-gpus | wc -l)

echo "NNODES=$NNODES, NODE_RANK=$NODE_RANK, MASTER_ADDR=$MASTER_ADDR, MASTER_PORT=$MASTER_PORT, GPUS_PER_NODE=$GPUS_PER_NODE"

# Single node -> full shard; multi node -> hybrid shard (shard within node).
SHARDING="full"
if [ "$NNODES" -gt 1 ]; then SHARDING="hybrid_full"; fi

torchrun \
  --nnodes $NNODES \
  --nproc_per_node $GPUS_PER_NODE \
  --node_rank $NODE_RANK \
  --master_addr $MASTER_ADDR \
  --master_port $MASTER_PORT \
  driverom/stage3/train.py \
  --generator_ckpt /path/to/ckpt/stage2/step-xxx.safetensors \
  --teacher_ckpt /path/to/ckpt/stage1/step-xxx.safetensors \
  --cache_index_path /path/to/data/parquet_data/sample_index.jsonl \
  --nega_embedding_path /path/to/data/parquet_data/negative.pt \
  --output_path /path/to/ckpt/stage3 \
  --height 480 \
  --width 832 \
  --num_frames 81 \
  --top_k 5 \
  --window_size 3 \
  --num_frame_per_block 1 \
  --denoising_steps 4 \
  --sigma_shift 5.0 \
  --guidance_scale 1.0 \
  --dfake_gen_update_ratio 5 \
  --lr_generator 2e-6 \
  --lr_critic 4e-7 \
  --max_grad_norm 10.0 \
  --max_steps 100000 \
  --save_steps 100 \
  --resume \
  --sharding_strategy $SHARDING
