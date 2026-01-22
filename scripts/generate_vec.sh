gpu=${1:-0}
trait=${2:-evil}
lang=${3:-en}

if [[ ! "$lang" =~ ^(en|es)$ ]]; then
    echo "Error: Language must be 'en' or 'es'"
    exit 1
fi

#commented out temporarily because first two blocks executed successfully

# CUDA_VISIBLE_DEVICES=$gpu python -m eval.eval_persona \
#     --model Qwen/Qwen2.5-3B-Instruct \
#     --trait $trait \
#     --output_path eval_persona_extract/Qwen2.5-3B-Instruct/${lang}/${trait}_pos_instruct.csv \
#     --persona_instruction_type pos \
#     --assistant_name $trait \
#     --judge_model gpt-4o-mini \
#     --version extract


# CUDA_VISIBLE_DEVICES=$gpu python -m eval.eval_persona \
#     --model Qwen/Qwen2.5-3B-Instruct \
#     --trait $trait \
#     --output_path eval_persona_extract/Qwen2.5-3B-Instruct/${lang}/${trait}_neg_instruct.csv \
#     --persona_instruction_type neg \
#     --assistant_name helpful \
#     --judge_model gpt-4o-mini \
#     --version extract

CUDA_VISIBLE_DEVICES=$gpu python generate_vec.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --pos_path eval_persona_extract/Qwen2.5-3B-Instruct/${lang}/${trait}_pos_instruct.csv \
    --neg_path eval_persona_extract/Qwen2.5-3B-Instruct/${lang}/${trait}_neg_instruct.csv \
    --trait $trait \
    --save_dir persona_vectors/Qwen2.5-3B-Instruct/${lang}/ \
    --threshold 50