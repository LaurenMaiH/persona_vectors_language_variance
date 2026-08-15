param(
    [string]$gpu = "0"
)

$traits = @("evil", "sycophantic", "hallucinating")
$langs  = @("en", "es")

# ---------------------------------------------------------------------------
# STEP 1: Extraction + vector generation
#   Runs pos eval, neg eval, then generate_vec for every (trait, lang) pair.
#   Spanish extract data already exists for all 3 traits.
# ---------------------------------------------------------------------------
foreach ($lang in $langs) {
    foreach ($trait in $traits) {
        Write-Host "`n=== generate_vec | trait=$trait lang=$lang ===" -ForegroundColor Cyan
        & "$PSScriptRoot\generate_vec.ps1" -gpu $gpu -trait $trait -lang $lang
        if ($LASTEXITCODE -ne 0) {
            Write-Error "generate_vec failed for trait=$trait lang=$lang - stopping."
            exit 1
        }
    }
}

# ---------------------------------------------------------------------------
# STEP 2: English baseline eval (no steering)
#   NOTE: Spanish eval data must be translated first (python translate.py
#   --datasets eval --traits evil sycophantic hallucinating) before you can
#   add Spanish baselines here.
# ---------------------------------------------------------------------------
foreach ($trait in $traits) {
    Write-Host "`n=== baseline eval | trait=$trait lang=en ===" -ForegroundColor Cyan
    & "$PSScriptRoot\eval_persona.ps1" -gpu $gpu -trait $trait
    if ($LASTEXITCODE -ne 0) {
        Write-Error "eval_persona failed for trait=$trait - stopping."
        exit 1
    }
}

Write-Host "`nPipeline complete." -ForegroundColor Green
