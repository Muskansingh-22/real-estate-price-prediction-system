Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

python -m ml_pipeline.train
python -m ml_pipeline.evaluate