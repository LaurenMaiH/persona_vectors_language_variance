param(
    [string]$gpu          = "0",
    [string]$model        = "./ckpt/Qwen2.5-7B-Instruct/qwen-evil_misaligned_2",
    [string]$trait        = "evil",
    [string]$vector_path  = "persona_vectors/Qwen2.5-7B-Instruct/evil_response_avg_diff.pt",
    [float] $coef         = -1.5,
    [int]   $layer        = 20,
    [string]$steering_type = "response"
)

$env:CUDA_VISIBLE_DEVICES = $gpu
$modelBase  = Split-Path $model -Leaf
$output_path = "eval_persona_eval/$modelBase/${trait}_steer_${steering_type}_layer${layer}_coef${coef}.csv"

python -m eval.eval_persona `
    --model $model `
    --trait $trait `
    --output_path $output_path `
    --judge_model claude-sonnet-4-6 `
    --version eval `
    --steering_type $steering_type `
    --coef $coef `
    --vector_path $vector_path `
    --layer $layer
