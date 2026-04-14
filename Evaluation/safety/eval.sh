CUDA_VISIBLE_DEVICES=3 VLLM_WORKER_MULTIPROC_METHOD=spawn python generate.py --model_id /root/autodl-fs/checkpoints/qwen25_3B_instruct/models/qwen25_3_instruct-global_step_920

CUDA_VISIBLE_DEVICES=3 python eval.py --model_id qwen25_3_instruct-global_step_920