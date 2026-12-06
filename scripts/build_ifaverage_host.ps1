param([string]$PluginDirectory, [string]$OutputDirectory)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if(-not $PluginDirectory){$PluginDirectory=Join-Path $root 'vendor/ifaverage_host'}
$plugin=(Resolve-Path -LiteralPath $PluginDirectory).Path
foreach($name in @('SDRSharp.Average.dll','SDRSharp.Common.dll','SDRSharp.Radio.dll','SDRSharp.PanView.dll')){
    if(-not(Test-Path -LiteralPath (Join-Path $plugin $name))){throw "Missing reference: $name"}
}
$dotnet=(Get-Command dotnet -ErrorAction Stop).Source
$task=Join-Path $root ('work/ifaverage_host_build_'+[DateTime]::Now.ToString('yyyyMMdd_HHmmss_fff'))
$stage=Join-Path $task 'host'
$pluginStage=Join-Path $task 'plugin'
& $dotnet build (Join-Path $root 'src/ifaverage_plugin_source/SDRSharp.Average.csproj') -c Release "-p:PluginReferences=$plugin" "-p:BaseIntermediateOutputPath=$task/plugin_obj/" -o $pluginStage
if($LASTEXITCODE -ne 0){throw "Plugin build failed: $LASTEXITCODE"}
foreach($name in @('SDRSharp.Common.dll','SDRSharp.Radio.dll','SDRSharp.PanView.dll')){
    Copy-Item -LiteralPath (Join-Path $plugin $name) -Destination $pluginStage
}
$plugin=$pluginStage
& $dotnet build (Join-Path $root 'src/ifaverage_host/IFAverageHost.csproj') -c Release "-p:PluginDirectory=$plugin" "-p:BaseIntermediateOutputPath=$task/obj/" -o $stage
if($LASTEXITCODE -ne 0){throw "Host build failed: $LASTEXITCODE"}
$destination=if($OutputDirectory){
    $path=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
    if(Test-Path -LiteralPath $path){throw 'Choose a new host output directory.'}
    $path
}else{Join-Path $root 'vendor/ifaverage_host'}
New-Item -ItemType Directory -Force -Path $destination | Out-Null
Get-ChildItem -LiteralPath $stage -File | ForEach-Object {Copy-Item -LiteralPath $_.FullName -Destination $destination}
Write-Output $destination
