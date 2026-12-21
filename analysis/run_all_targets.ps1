# Runs the original ATEX-CF and LF-ATEX on ALL targets the code selects (seed 104),
# on Cora and BA-SHAPES, as four parallel processes (one thread each), then computes
# the outputs used in the report. Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File analysis\run_all_targets.ps1

$root = (Get-Location).Path
$py = "$root\.venv\Scripts\python.exe"
$s = "counterfactual_explanation_subgraph\ACExplainer_subgraph\acexplainer_subgraph.py"
$O = "analysis\out"
New-Item -ItemType Directory -Force profiling\logs | Out-Null

$runs = @(
    @{data = "cora";      cand = "attack"; tag = "all_r1"},
    @{data = "cora";      cand = "staged"; tag = "all_staged"},
    @{data = "BA-SHAPES"; cand = "attack"; tag = "all_r1"},
    @{data = "BA-SHAPES"; cand = "staged"; tag = "all_staged"}
)
$jobs = @()
foreach ($r in $runs) {
    Write-Host "$(Get-Date -Format HH:mm:ss) start $($r.data) $($r.tag)"
    $jobs += Start-Job -ArgumentList $root, $py, $s, $r.data, $r.cand, $r.tag -ScriptBlock {
        param($root, $py, $s, $data, $cand, $tag)
        Set-Location $root
        $env:ATEX_DATA = $data
        $env:ATEX_CAND = $cand
        $env:ATEX_TAG = $tag
        $env:ATEX_NODES = "100000"
        $env:ATEX_MODE = "sequential"
        $env:ATEX_SEQ_THREADS = "1"
        & $py $s *> "profiling\logs\$($data)_seq_t1_$tag.log"
    }
}
while (($jobs | Where-Object { $_.State -eq "Running" }).Count -gt 0) {
    $left = ($jobs | Where-Object { $_.State -eq "Running" }).Count
    Write-Host "$(Get-Date -Format HH:mm:ss) running: $left of 4"
    Start-Sleep -Seconds 120
}
$jobs | Remove-Job

foreach ($d in @(@{data = "cora"; short = "cora"}, @{data = "BA-SHAPES"; short = "BA"})) {
    $r1 = Get-ChildItem "profiling\results_$($d.data)_*n_seed104_seq_t1_all_r1.json" | Select-Object -First 1
    $st = Get-ChildItem "profiling\results_$($d.data)_*n_seed104_seq_t1_all_staged.json" | Select-Object -First 1
    if (-not $r1 -or -not $st) { Write-Host "MISSING results for $($d.data) - see profiling\logs"; exit 1 }
    Write-Host "$(Get-Date -Format HH:mm:ss) $($d.data): $($r1.Name)"
    & $py analysis\paper_metrics.py --data $d.data --results $r1.FullName $st.FullName | Out-File "$O\paper_metrics_$($d.short)_all.txt" -Encoding utf8
    & $py analysis\addition_reach.py --data $d.data --results $r1.FullName | Out-File "$O\addition_reach_$($d.short)_all.txt" -Encoding utf8
    & $py analysis\cf_edge_plausibility.py --data $d.data --results $r1.FullName | Out-File "$O\edgeplaus_$($d.short)_all_r1.txt" -Encoding utf8
    & $py analysis\cf_edge_plausibility.py --data $d.data --results $st.FullName | Out-File "$O\edgeplaus_$($d.short)_all_staged.txt" -Encoding utf8
    & $py analysis\plausibility_learned.py --data $d.data --results $r1.FullName $st.FullName | Out-File "$O\gae_$($d.short)_all.txt" -Encoding utf8
}
Write-Host "$(Get-Date -Format HH:mm:ss) done"
