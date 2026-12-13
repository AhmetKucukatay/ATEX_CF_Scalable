$s = "counterfactual_explanation_subgraph\ACExplainer_subgraph\acexplainer_subgraph.py"
New-Item -ItemType Directory -Force profiling\logs | Out-Null
$env:ATEX_NODES = "50"
$configs = @(
    @{mode = "sequential"; threads = "1"},
    @{mode = "sequential"; threads = "0"},
    @{mode = "parallel"; workers = "1"; sched = "dynamic"},
    @{mode = "parallel"; workers = "2"; sched = "dynamic"},
    @{mode = "parallel"; workers = "4"; sched = "dynamic"},
    @{mode = "parallel"; workers = "8"; sched = "dynamic"},
    @{mode = "parallel"; workers = "16"; sched = "dynamic"},
    @{mode = "parallel"; workers = "4"; sched = "static"}
)
foreach ($data in @("cora", "BA-SHAPES")) {
    $env:ATEX_DATA = $data
    foreach ($tag in @("r1", "r2", "r3")) {
        $env:ATEX_TAG = $tag
        foreach ($c in $configs) {
            $env:ATEX_MODE = $c.mode
            if ($c.mode -eq "sequential") {
                $env:ATEX_SEQ_THREADS = $c.threads
                $name = "${data}_seq_t$($c.threads)_$tag"
            } else {
                $env:ATEX_WORKERS = $c.workers
                $env:ATEX_SCHED = $c.sched
                $name = "${data}_$($c.sched)_$($c.workers)w_$tag"
            }
            Write-Host "$(Get-Date -Format HH:mm:ss) running $name"
            python $s *> "profiling\logs\$name.log"
        }
    }
}
Write-Host "$(Get-Date -Format HH:mm:ss) done"