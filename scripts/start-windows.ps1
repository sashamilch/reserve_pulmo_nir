$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$distribution = 'Ubuntu-24.04'
if (!(Test-Path -LiteralPath 'models/SHA256SUMS')) {
    throw 'Missing models/SHA256SUMS. Download both weights and SHA256SUMS as described in README.md.'
}
wsl.exe -d $distribution -- bash -c 'cd models && sha256sum -c SHA256SUMS'
if ($LASTEXITCODE) {throw 'Model verification failed.'}
if (Test-Path -LiteralPath 'images.tar') {
    wsl.exe -d $distribution -- docker load -i images.tar
    if ($LASTEXITCODE) {throw 'Docker image import failed.'}
    wsl.exe -d $distribution -- docker compose up -d --no-build --wait
} else {
    wsl.exe -d $distribution -- docker compose up -d --build --wait
}
if ($LASTEXITCODE) {throw 'Docker Compose failed. Check WSL, Docker and available disk space.'}
Start-Process 'http://127.0.0.1:8501'
