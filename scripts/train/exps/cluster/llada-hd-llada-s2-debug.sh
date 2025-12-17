
# LLADA_8B_INSTRUCT=/inspire/hdd/global_user/chaimingxu-240108540141/models/LLaDA-8B-Instruct-test-tokenizer
# VISION_MODEL_VERSION=/inspire/hdd/global_user/chaimingxu-240108540141/models/Qwen2vl_vision

# LLM_VERSION=$LLADA_8B_INSTRUCT

# LLM_VERSION_CLEAN="${LLM_VERSION//\//_}"


# VISION_MODEL_VERSION_CLEAN="${VISION_MODEL_VERSION//\//_}"

# DATA_PATH=/inspire/hdd/global_user/chaimingxu-240108540141/Diffusion/LaViDa_debug/LaViDa/scripts/train/ocr_debug.yaml
# IMG_PATH=data/pretrain

# ############### Pretrain ################
# export ALWASY_DO_2DPOOL=1 

# PROMPT_VERSION="qwen_1_5"
# PROMPT_VERSION="llada"

# MID_RUN_NAME="lavida-stage2-llada-1122"
# echo "MID_RUN_NAME: ${MID_RUN_NAME}"

# CKPT_PATH=$LLM_VERSION # this could also be the previous stage checkpoint
# NUM_GPUS=2
# PORT=23334
# export SELECT_ONE_INDEX=1
# export DEBUG_FIX_PADDIN=1
# BASE_RUN_NAME=/inspire/hdd/global_user/chaimingxu-240108540141/Diffusion/LaViDa_debug/LaViDa/output/lavida/v2/projectors/pretrain-llada/checkpoint-500
# torchrun --nproc_per_node="${NUM_GPUS}"  --master_port="${PORT}" \
#     llava/train/train_mem.py \
#     --deepspeed scripts/zero2.json \
#     --model_name_or_path ${CKPT_PATH} \
#     --version ${PROMPT_VERSION} \
#     --data_path $DATA_PATH \
#     --pretrain_mm_mlp_adapter="${BASE_RUN_NAME}/mm_projector.bin" \
#     --image_folder $IMG_PATH \
#     --mm_tunable_parts="mm_vision_tower,mm_mlp_adapter,mm_language_model" \
#     --mm_vision_tower_lr=2e-5 \
#     --vision_tower ${VISION_MODEL_VERSION} \
#     --mm_projector_type mlp2x_gelu \
#     --image_aspect_ratio anyres \
#     --image_grid_pinpoints "[(384, 768), (768, 384), (768, 768), (1152, 384), (384, 1152)]" \
#     --mm_vision_select_layer -2 \
#     --mm_use_im_start_end False \
#     --mm_use_im_patch_token False \
#     --group_by_modality_length True \
#     --mm_patch_merge_type spatial_unpad \
#     --bf16 True \
#     --run_name $MID_RUN_NAME \
#     --output_dir "/inspire/hdd/global_user/chaimingxu-240108540141/Diffusion/LaViDa_debug/LaViDa/output_1210_debug/${MID_RUN_NAME}" \
#     --num_train_epochs 20 \
#     --per_device_train_batch_size 1 \
#     --per_device_eval_batch_size 2 \
#     --gradient_accumulation_steps 2 \
#     --evaluation_strategy "no" \
#     --save_strategy "steps" \
#     --save_steps 10 \
#     --save_total_limit 2 \
#     --learning_rate 2e-5 \
#     --weight_decay 0. \
#     --warmup_ratio 0.03 \
#     --lr_scheduler_type "cosine_with_min_lr" \
#     --logging_steps 1 \
#     --tf32 True \
#     --model_max_length 4096 \
#     --gradient_checkpointing True \
#     --dataloader_num_workers 16 \
#     --lazy_preprocess True \
#     --dataloader_drop_last True \
#     --attn_implementation sdpa \
#     --resume_from_checkpoint latest \
#     --lr_scheduler_kwargs '{"min_lr_rate":0.1}' \
#     --dev 'test3' \
#     --report_to none \
#     # --report_to wandb \
#     # --lmms_eval_generate_tasks=vqav2_val_lite,chartqa_lite,textvqa_val_lite,docvqa_val_lite,infovqa_val_lite \
    



LLADA_8B_INSTRUCT=/inspire/hdd/global_user/chaimingxu-240108540141/models/LLaDA-8B-Instruct-test-tokenizer
VISION_MODEL_VERSION=/inspire/hdd/global_user/chaimingxu-240108540141/models/Qwen2vl_vision

LLM_VERSION=$LLADA_8B_INSTRUCT

LLM_VERSION_CLEAN="${LLM_VERSION//\//_}"


VISION_MODEL_VERSION_CLEAN="${VISION_MODEL_VERSION//\//_}"

DATA_PATH=/inspire/hdd/global_user/chaimingxu-240108540141/Diffusion/LaViDa_debug/LaViDa/scripts/train/ocr_debug.yaml
IMG_PATH=/inspire/hdd/global_user/chaimingxu-240108540141/Diffusion/LaViDa_debug/LaViDa/data/pretrain

############### Pretrain ################
export ALWASY_DO_2DPOOL=2 

PROMPT_VERSION="qwen_1_5"
PROMPT_VERSION="llada"

MID_RUN_NAME="lavida-stage2-llada-1122"
echo "MID_RUN_NAME: ${MID_RUN_NAME}"

CKPT_PATH=$LLM_VERSION # this could also be the previous stage checkpoint
NUM_GPUS=1  # ✅ 调试时先用 1 卡
PORT=23334

# 可选：限制用哪一张卡
export CUDA_VISIBLE_DEVICES=0
BASE_RUN_NAME=/inspire/hdd/global_user/chaimingxu-240108540141/Diffusion/LaViDa_debug/LaViDa/output/lavida/v2/projectors/pretrain-llada/checkpoint-500
python -m pdb llava/train/train_mem.py \
    --model_name_or_path ${CKPT_PATH} \
    --version ${PROMPT_VERSION} \
    --data_path $DATA_PATH \
    --pretrain_mm_mlp_adapter="${BASE_RUN_NAME}/mm_projector.bin" \
    --image_folder $IMG_PATH \
    --mm_tunable_parts="mm_language_model" \
    --mm_vision_tower_lr=2e-6 \
    --vision_tower ${VISION_MODEL_VERSION} \
    --mm_projector_type mlp2x_gelu \
    --image_aspect_ratio anyres \
    --image_grid_pinpoints "[(384, 768), (768, 384), (768, 768), (1152, 384), (384, 1152)]" \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --mm_patch_merge_type spatial_unpad \
    --bf16 True \
    --run_name $MID_RUN_NAME \
    --output_dir "/inspire/hdd/global_user/chaimingxu-240108540141/Diffusion/LaViDa_debug_2/LaViDa/output_1210_debug/${MID_RUN_NAME}" \
    --num_train_epochs 100 \
    --per_device_train_batch_size 3 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine_with_min_lr" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --dataloader_drop_last True \
    --attn_implementation sdpa \
    --resume_from_checkpoint latest \
    --lr_scheduler_kwargs '{"min_lr_rate":0.1}' \
    --dev 'test3' \
    --report_to none \
    # --deepspeed scripts/zero2.json \
    #  --report_to wandb \



