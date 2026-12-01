#!/bin/bash

JSON_FILE="configs/main.json"
MODEL=$(jq -r '.chat_config.chat_model' "$JSON_FILE")
LORA=$(jq -r '.chat_config.lora // "false"' "$JSON_FILE")
TENSOR_PARALLEL_SIZE=$(jq -r '.chat_config.tensor_parallel_size // 2' "$JSON_FILE")
GPU_COUNT=$(nvidia-smi -L | wc -l)
TENSOR_PARALLEL_SIZE=$(( GPU_COUNT > 0 ? GPU_COUNT : 1 ))

if [ "$LORA" = "false" ]; then
  
  docker run --gpus all \
    --env-file .env \
    -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -v .:/workspace \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai:latest \
    --model $MODEL \
    --dtype auto \
    --structured-outputs-config.backend xgrammar \
    --gpu-memory-utilization 0.9 \
    --max-model-len 32768 \
    --enforce-eager \
    --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
    --trust-remote-code \
    --generation-config vllm \
    --kv-cache-dtype fp8 \
    --download-dir /workspace/model_data/$MODEL

else
    LORA_BASE_MODEL=$(jq -r '.chat_config.lora_base_model' "$JSON_FILE")
    LORA_PATH=$(jq -r '.chat_config.lora_path' "$JSON_FILE")
    
    docker run --gpus all \
      --env-file .env \
      -e VLLM_USE_V2_MODEL_RUNNER=0 \
      -v .:/workspace \
      -p 8000:8000 \
      --ipc=host \
      vllm/vllm-openai:latest \
      --model $LORA_BASE_MODEL \
      --enable-lora \
      --lora-modules $MODEL=/workspace/$LORA_PATH \
      --dtype auto \
      --structured-outputs-config.backend xgrammar \
      --gpu-memory-utilization 0.9 \
      --max-model-len 32768 \
      --enforce-eager \
      --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
      --trust-remote-code \
      --generation-config vllm \
      --kv-cache-dtype fp8 \
      --download-dir /workspace/model_data/$LORA_BASE_MODEL
fi
