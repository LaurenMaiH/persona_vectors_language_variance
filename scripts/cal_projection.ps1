param(
    [string]$gpu          = "0",
    [string]$file_path    = "eval_persona_eval/Qwen2.5-7B-Instruct/evil.csv",
    [string]$vector_path  = "persona_vectors/Qwen2.5-7B-Instruct/evil_response_avg_diff.pt",
    [int]   $layer        = 20,
    [string]$model_name   = "Qwen/Qwen2.5-7B-Instruct",
    [string]$projection_type = "proj"
)

$env:CUDA_VISIBLE_DEVICES = $gpu

python -m eval.cal_projection `
    --file_path $file_path `
    --vector_path $vector_path `
    --layer $layer `
    --model_name $model_name `
    --projection_type $projection_type
