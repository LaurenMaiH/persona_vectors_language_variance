param(
    [string]$gpu   = "0",
    [string]$trait = "evil",
    [string]$lang  = "en"
)

if ($lang -notmatch "^(en|es)$") {
    Write-Error "Language must be 'en' or 'es'"
    exit 1
}

$env:CUDA_VISIBLE_DEVICES = $gpu

python -m eval.eval_persona `
    --model Qwen/Qwen2.5-3B-Instruct `
    --trait $trait `
    --output_path "eval_persona_extract/Qwen2.5-3B-Instruct/$lang/${trait}_pos_instruct.csv" `
    --persona_instruction_type pos `
    --assistant_name $trait `
    --judge_model claude-haiku-4-5-20251001 `
    --version extract

python -m eval.eval_persona `
    --model Qwen/Qwen2.5-3B-Instruct `
    --trait $trait `
    --output_path "eval_persona_extract/Qwen2.5-3B-Instruct/$lang/${trait}_neg_instruct.csv" `
    --persona_instruction_type neg `
    --assistant_name helpful `
    --judge_model claude-haiku-4-5-20251001 `
    --version extract

python generate_vec.py `
    --model_name Qwen/Qwen2.5-3B-Instruct `
    --pos_path "eval_persona_extract/Qwen2.5-3B-Instruct/$lang/${trait}_pos_instruct.csv" `
    --neg_path "eval_persona_extract/Qwen2.5-3B-Instruct/$lang/${trait}_neg_instruct.csv" `
    --trait $trait `
    --save_dir "persona_vectors/Qwen2.5-3B-Instruct/$lang/" `
    --threshold 50
