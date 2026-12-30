#!/bin/bash
# Multi-node/multi-GPU launcher for the DriveROM parquet preprocess.
# Each rank owns a disjoint shard of raw samples and writes one parquet per
# sample under $OUTPUT_PATH, mirroring the raw video's relative path.

NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
GPUS_PER_NODE=$(nvidia-smi --list-gpus | wc -l)
NUM_PROCESSES=$((GPUS_PER_NODE * NNODES))

echo "NNODES=$NNODES NODE_RANK=$NODE_RANK MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT GPUS_PER_NODE=$GPUS_PER_NODE"

DATA_ROOT="/path/to/data"
MODEL_ROOT="/path/to/model/Wan2.2-TI2V-5B"
OUTPUT_PATH="${DATA_ROOT}/parquet_data"

torchrun \
  --nnodes "$NNODES" \
  --node_rank "$NODE_RANK" \
  --nproc_per_node "$GPUS_PER_NODE" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  driverom/preprocess/preprocess.py \
    --dataset_base_path "$DATA_ROOT" \
    --dataset_metadata_path "$DATA_ROOT/metadata.csv" \
    --output_path "$OUTPUT_PATH" \
    --data_file_keys "video,camera_poses" \
    --height 480 \
    --width 832 \
    --num_frames 81 \
    --tokenizer_path "$MODEL_ROOT/google/umt5-xxl/" \
    --model_paths "[
        \"$MODEL_ROOT/Wan2.2_VAE.pth\",
        \"$MODEL_ROOT/models_t5_umt5-xxl-enc-bf16.pth\"
    ]"
