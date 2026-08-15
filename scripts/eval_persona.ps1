param(
    [string]$gpu   = "0",
    [string]$model = "Qwen/Qwen2.5-3B-Instruct",
    [string]$trait = "evil"
)

$env:CUDA_VISIBLE_DEVICES = $gpu
$modelBase = Split-Path $model -Leaf

python -m eval.eval_persona `
    --model $model `
    --trait $trait `
    --output_path "eval_persona_eval/$modelBase/$trait.csv" `
    --judge_model claude-sonnet-4-6 `
    --version eval
