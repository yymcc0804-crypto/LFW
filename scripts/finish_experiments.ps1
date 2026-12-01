param([Parameter(Mandatory)][string]$DocumentPython)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$projectPython = '.\.venv\Scripts\python.exe'

function Invoke-PythonStep {
    param([string]$Interpreter, [string[]]$Arguments)
    & $Interpreter @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $($Arguments -join ' ')" }
}

Invoke-PythonStep $projectPython @('-X', 'utf8', '-u', 'run_experiments.py',
    '--manifest', 'outputs/paired/dataset_manifest.csv')
Invoke-PythonStep $projectPython @('-X', 'utf8', 'plot_training_diagnostics.py')
Invoke-PythonStep $projectPython @('-X', 'utf8', 'plot_experiment_results.py')
Invoke-PythonStep $projectPython @('-X', 'utf8', 'plot_verification_failures.py')
Invoke-PythonStep $DocumentPython @('-X', 'utf8', 'generate_thesis.py')
