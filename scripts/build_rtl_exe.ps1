$ErrorActionPreference = "Stop"

# Build the one-file EXE from scripts\RTL_SDR_Spectrum.spec, self-test it
# without hardware, then assemble release\ and the distributable ZIP.
# Run from anywhere:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_rtl_exe.ps1

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location -LiteralPath $root

$build = Join-Path $root "build"
$dist = Join-Path $root "dist"
$release = Join-Path $root "release"
$spec = Join-Path $root "scripts\RTL_SDR_Spectrum.spec"

$pytestPassed = $false
for ($attempt = 1; $attempt -le 3; $attempt++) {
    python -m pytest -q
    if ($LASTEXITCODE -eq 0) { $pytestPassed = $true; break }
    # Tk-window tests intermittently fail (GDI/Tcl resource pressure after
    # many roots in one pytest process) and always pass standalone.  A real
    # regression fails every attempt; a flake usually clears by attempt 3.
    Write-Host "pytest gate attempt $attempt failed; retrying after 5 s"
    Start-Sleep -Seconds 5
}
if (-not $pytestPassed) { throw "Tests failed three attempts; not building." }

python -m PyInstaller --noconfirm --clean --workpath $build --distpath $dist $spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }
$exe = Join-Path $dist "RTL_SDR_Spectrum.exe"

# Hardware-free check that the excluded packages did not break the app.
$selftest = Join-Path $build "selftest.json"
Remove-Item -LiteralPath $selftest -Force -ErrorAction SilentlyContinue
$env:RTL_SDR_SELFTEST = $selftest
$proc = Start-Process -FilePath $exe -PassThru -Wait
Remove-Item Env:\RTL_SDR_SELFTEST
if (-not (Test-Path -LiteralPath $selftest)) { throw "Self-test wrote no result." }
$result = Get-Content -LiteralPath $selftest -Raw -Encoding UTF8 | ConvertFrom-Json
if ($proc.ExitCode -ne 0 -or -not $result.ok) {
    Get-Content -LiteralPath $selftest -Encoding UTF8 | Write-Host
    throw "Frozen self-test failed."
}
Write-Host ("Self-test OK: {0} FFT frames, {1} MS/s, {2} FPS" -f $result.steps.fft_frames, $result.steps.rate_msps, $result.steps.display_fps)

# release\ holds what a user double-clicks; settings and captures written
# there at runtime are not touched by a rebuild.
New-Item -ItemType Directory -Force -Path $release | Out-Null
Copy-Item -LiteralPath $exe -Destination (Join-Path $release "RTL_SDR_Spectrum.exe") -Force
Copy-Item -LiteralPath (Join-Path $root "docs\usage.md") -Destination (Join-Path $release "usage.md") -Force

# The ZIP carries the EXE plus the complete source tree, so a recipient can
# modify and rebuild.  Whole folders are copied, so new modules are included
# without editing a file list here.
$stage = Join-Path $build "zip_stage"
Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
$sourceStage = Join-Path $stage "source"
New-Item -ItemType Directory -Force -Path $sourceStage | Out-Null
Copy-Item -LiteralPath (Join-Path $release "RTL_SDR_Spectrum.exe") -Destination $stage
Copy-Item -LiteralPath (Join-Path $release "usage.md") -Destination $stage
foreach ($folder in @("src", "tests", "scripts", "vendor", "docs")) {
    Copy-Item -LiteralPath (Join-Path $root $folder) -Destination $sourceStage -Recurse
}
foreach ($file in @("README.md", "CONTEXT.md", "pytest.ini", "pyproject.toml", "uv.lock", "global.json", ".gitignore")) {
    $path = Join-Path $root $file
    if (Test-Path -LiteralPath $path) { Copy-Item -LiteralPath $path -Destination $sourceStage }
}
Get-ChildItem -LiteralPath $sourceStage -Recurse -Directory -Filter "__pycache__" |
    Remove-Item -Recurse -Force

$zip = Join-Path $release "RTL_SDR_Spectrum.zip"
# A freshly copied EXE is often held open for a moment (antivirus scan);
# retry instead of failing the whole build.
for ($try = 1; ; $try++) {
    Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
    try {
        Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip -CompressionLevel Optimal -ErrorAction Stop
        break
    } catch {
        if ($try -ge 6) { throw }
        Write-Host "ZIP attempt $try failed ($($_.Exception.Message)); retrying"
        Start-Sleep -Seconds 5
    }
}

"EXE: {0} ({1:N1} MB)" -f (Join-Path $release "RTL_SDR_Spectrum.exe"), ((Get-Item $exe).Length / 1MB)
"ZIP: {0} ({1:N1} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)
