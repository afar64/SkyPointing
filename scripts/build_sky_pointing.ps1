[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$KStarsRuntime,
    [Parameter(Mandatory)][string]$Survey,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$ConfigFrom
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = (Resolve-Path -LiteralPath $KStarsRuntime).ProviderPath
$surveyPath = (Resolve-Path -LiteralPath $Survey).ProviderPath
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
foreach ($file in @('kstars.exe', 'dbus-daemon.exe', 'dbus-send.exe')) {
    if (-not (Test-Path -LiteralPath (Join-Path $runtime "bin\$file") -PathType Leaf)) { throw "Missing $file in KStars runtime" }
}
if (-not (Test-Path -LiteralPath (Join-Path $surveyPath 'Norder3\Allsky.jpg') -PathType Leaf)) { throw 'Missing DSS all-sky data' }
if (Test-Path -LiteralPath $out) { throw 'Choose a new output directory; no existing package will be overwritten.' }
$stamp = [DateTime]::Now.ToString('yyyyMMdd_HHmmss_fff')
$build = Join-Path $root "work\sky_pointing_build_$stamp"
New-Item -ItemType Directory -Path $build,$out | Out-Null

$texture = Join-Path $out 'DSS2_J2000.jpg'
py -3.12 (Join-Path $PSScriptRoot 'build_dss_texture.py') (Join-Path $surveyPath 'Norder3\Allsky.jpg') $texture
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $texture -PathType Leaf)) { throw 'DSS texture build failed' }

$previous = $env:RTL_SDR_OBSERVATORY_BUILD
try {
    $env:RTL_SDR_OBSERVATORY_BUILD = '1'
    py -3.12 -m PyInstaller --workpath $build --distpath $out (Join-Path $PSScriptRoot 'RTL_SDR_Spectrum.spec')
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }
} finally {
    $env:RTL_SDR_OBSERVATORY_BUILD = $previous
}
Copy-Item -LiteralPath $runtime -Destination (Join-Path $out 'KStars') -Recurse
Copy-Item -LiteralPath $surveyPath -Destination (Join-Path $out 'DSS2_Color') -Recurse
Copy-Item -LiteralPath (Join-Path $root 'docs\sky_pointing.md') -Destination (Join-Path $out '使用说明.md')

if ($ConfigFrom) {
    $config = Get-Content -LiteralPath (Join-Path $ConfigFrom 'star_ptz.json') -Raw -Encoding utf8 | ConvertFrom-Json
    # PS 5.1 has no ConvertFrom-Json -AsHashtable; remove properties through
    # PSObject so the same packaging path works on Windows PowerShell and pwsh.
    foreach ($field in @('solar_scan_job','observation_queue','observation_queue_job')) {
        $config.PSObject.Properties.Remove($field)
    }
    $config.schedules = @()
    # Windows PowerShell 5.1 accepts UTF8 here (with a BOM); the JSON reader
    # already accepts it and pwsh continues to read the same file.
    $config | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath (Join-Path $out 'star_ptz.json') -Encoding UTF8
    $settings = Join-Path $ConfigFrom 'source_settings.json'
    if (Test-Path -LiteralPath $settings -PathType Leaf) { Copy-Item -LiteralPath $settings -Destination $out }
}
Write-Output (Join-Path $out 'SkyPointing.exe')
