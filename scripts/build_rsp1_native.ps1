param(
    [Parameter(Mandatory)][string]$SourceRoot,
    [string]$BuildDirectory = '',
    [string]$CMake = ''
)
$ErrorActionPreference = 'Stop'
if (-not $BuildDirectory) { $BuildDirectory = Join-Path $SourceRoot 'build-mingw' }
if (-not $CMake) { $CMake = (Get-Command cmake.exe -ErrorAction Stop).Source }
$cachePath = Join-Path $BuildDirectory 'CMakeCache.txt'
if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) {
    throw 'Configure the external rsp1_capture project with its build_mingw.ps1 first.'
}
$compilerLine = Get-Content -LiteralPath $cachePath | Where-Object { $_ -match '^CMAKE_CXX_COMPILER:[^=]+=' } | Select-Object -First 1
$compilerPath = $compilerLine -replace '^[^=]+=',''
if (-not (Test-Path -LiteralPath $compilerPath -PathType Leaf)) { throw 'Configured C++ compiler is missing.' }
$originalPath = $env:PATH
try {
    $env:PATH = (Split-Path -Parent $compilerPath) + ';' + $env:PATH
    & $CMake --build $BuildDirectory --target rsp1_capture rsp1_integrator
    if ($LASTEXITCODE -ne 0) { throw "Native build failed: $LASTEXITCODE" }
} finally { $env:PATH = $originalPath }
$vendor = Join-Path (Split-Path -Parent $PSScriptRoot) 'vendor'
New-Item -ItemType Directory -Force -Path $vendor | Out-Null
foreach ($name in @('rsp1_capture.exe','rsp1_integrator.dll')) {
    Copy-Item -LiteralPath (Join-Path $BuildDirectory $name) -Destination (Join-Path $vendor $name) -Force
    Get-FileHash -LiteralPath (Join-Path $vendor $name) -Algorithm SHA256
}
