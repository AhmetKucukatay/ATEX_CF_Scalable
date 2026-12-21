# Re-runs every BA-SHAPES experiment of branch staged-local-cf with the corrected
# BA-SHAPES orbit table (dataset\orbit\BAShapes_orbit_df.csv), then recomputes every
# BA-SHAPES output in analysis\out. Cora results are not touched.
# Run from the repository root:  powershell -ExecutionPolicy Bypass -File analysis\rerun_BA_corrected_orbits.ps1

$s = "counterfactual_explanation_subgraph\ACExplainer_subgraph\acexplainer_subgraph.py"
$P = "profiling\results_BA-SHAPES_50n_seed104_seq_t1_"
$O = "analysis\out"

$env:ATEX_DATA = "BA-SHAPES"
$env:ATEX_NODES = "50"
$env:ATEX_MODE = "sequential"
$env:ATEX_SEQ_THREADS = "1"
Remove-Item Env:ATEX_NLOCAL, Env:ATEX_LINK -ErrorAction SilentlyContinue   # defaults: 20 and 0.5

# ---- 1. explainer runs (same tags as before, so every script and the report keep their file names)
$runs = @(
    @{cand = "attack";       tag = "r1"},                # original ATEX-CF
    @{cand = "staged";       tag = "staged_r2"},         # LF-ATEX
    @{cand = "attack_exact"; tag = "abl_attack_exact"},  # ablation A
    @{cand = "local_only";   tag = "abl_local_only"},    # ablation B
    @{cand = "joint";        tag = "abl_joint"},         # ablation C
    @{cand = "local";        tag = "local_r1"}           # ablation D
)
New-Item -ItemType Directory -Force profiling\logs | Out-Null
foreach ($r in $runs) {
    $env:ATEX_CAND = $r.cand
    $env:ATEX_TAG = $r.tag
    Write-Host "$(Get-Date -Format HH:mm:ss) run BA-SHAPES $($r.tag)"
    python $s *> "profiling\logs\BA-SHAPES_seq_t1_$($r.tag).log"
    if (-not (Test-Path "$P$($r.tag).json")) { Write-Host "  MISSING $P$($r.tag).json - see the log"; exit 1 }
}
Remove-Item Env:ATEX_CAND, Env:ATEX_TAG -ErrorAction SilentlyContinue

# ---- 2. analysis outputs
Write-Host "$(Get-Date -Format HH:mm:ss) paper metrics"
python analysis\paper_metrics.py --data BA-SHAPES --results "${P}r1.json" "${P}staged_r2.json" "${P}abl_attack_exact.json" "${P}abl_local_only.json" "${P}abl_joint.json" | Out-File "$O\paper_metrics_BA.txt" -Encoding utf8

Write-Host "$(Get-Date -Format HH:mm:ss) addition reach"
python analysis\addition_reach.py --data BA-SHAPES --results "${P}r1.json" | Out-File "$O\addition_reach_BA.txt" -Encoding utf8

foreach ($t in @("r1", "staged_r2", "abl_attack_exact", "abl_local_only", "abl_joint", "local_r1")) {
    Write-Host "$(Get-Date -Format HH:mm:ss) edge diagnostics $t"
    python analysis\cf_edge_plausibility.py --data BA-SHAPES --results "${P}$t.json" | Out-File "$O\edgeplaus_BA_$t.txt" -Encoding utf8
}

Write-Host "$(Get-Date -Format HH:mm:ss) success sets"
python analysis\success_sets.py "${P}staged_r2.json" "${P}abl_attack_exact.json" "${P}abl_local_only.json" "${P}abl_joint.json" | Out-File "$O\success_sets_BA.txt" -Encoding utf8

foreach ($seed in 0, 1, 2) {
    Write-Host "$(Get-Date -Format HH:mm:ss) calibration + MMD, seed $seed"
    python analysis\plausibility_eval.py --data BA-SHAPES --results "${P}r1.json" "${P}staged_r2.json" --common --ref same --seed $seed | Out-File "$O\plaus_eval_BA_seed$seed.txt" -Encoding utf8
}

Write-Host "$(Get-Date -Format HH:mm:ss) GAE"
python analysis\plausibility_learned.py --data BA-SHAPES --results "${P}r1.json" "${P}abl_attack_exact.json" "${P}abl_local_only.json" "${P}abl_joint.json" "${P}staged_r2.json" | Out-File "$O\gae_BA.txt" -Encoding utf8

Write-Host "$(Get-Date -Format HH:mm:ss) done"
