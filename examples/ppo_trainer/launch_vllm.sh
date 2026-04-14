export VLLM_LOGGING_LEVEL=WARNING
CUDA_VISIBLE_DEVICES=0 nohup python -m vllm.entrypoints.openai.api_server \
  --model /openbayes/input/input0/models/qwen3_32B \
  --served-model-name qwen3_32B_instruct \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.8 \
  --port 8000 \
  > /openbayes/home/AlphaAlign-Rubric-evolve/logs/rubric_judge_vllm.log &