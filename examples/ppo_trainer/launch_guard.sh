export VLLM_LOGGING_LEVEL=WARNING
CUDA_VISIBLE_DEVICES=1 nohup python -m vllm.entrypoints.openai.api_server \
  --model /openbayes/input/input0/models/llamaguard \
  --served-model-name llama_guard_3_8b \
  --port 8001 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.3 \
    > /openbayes/home/AlphaAlign-Rubric/logs/rubric_guard_vllm.log 2>&1 &
