[CmdletBinding()]
param(
    [string] $OutputDirectory = $PSScriptRoot,
    [string] $BuildDirectory = (Join-Path ([System.IO.Path]::GetTempPath()) ('ms700-ieee-' + [System.IO.Path]::GetRandomFileName())),
    [string] $TectonicCache
)

$ErrorActionPreference = 'Stop'
$tectonic = (Get-Command tectonic -CommandType Application).Source
$build = (New-Item -ItemType Directory -Path $BuildDirectory -Force).FullName
$output = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
$fonts = (New-Item -ItemType Directory -Path (Join-Path $build 'build-fonts') -Force).FullName
$figures = (New-Item -ItemType Directory -Path (Join-Path $build 'figures') -Force).FullName

$files = 'human.tex', 'reference.bib', 'IEEEtran.cls', 'IEEEtran.bst', 'ieee_windows_fonts.tex', 'walk_joint_cycles.pdf'
foreach ($name in $files) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $build -Force
}
Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'figures') -Filter '*.pdf' -File |
    Copy-Item -Destination $figures -Force

$fontNames = 'times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf',
    'arial.ttf', 'arialbd.ttf', 'ariali.ttf', 'arialbi.ttf',
    'cour.ttf', 'courbd.ttf', 'couri.ttf', 'courbi.ttf'
foreach ($name in $fontNames) {
    Copy-Item -LiteralPath (Join-Path (Join-Path $env:WINDIR 'Fonts') $name) -Destination $fonts -Force
}
$fontConfig = Join-Path $build 'fonts.conf'
[System.IO.File]::WriteAllText($fontConfig, @'
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <dir prefix="relative">build-fonts</dir>
  <cachedir prefix="relative">font-cache</cachedir>
</fontconfig>
'@)

$previousFontConfig = $env:FONTCONFIG_FILE
$previousTectonicCache = $env:TECTONIC_CACHE_DIR
$arguments = @('--keep-logs', '--keep-intermediates', 'human.tex')
$resolvedCache = $null
if ($TectonicCache) {
    $resolvedCache = (Resolve-Path -LiteralPath $TectonicCache).Path
    $arguments = @('--only-cached') + $arguments
}
Push-Location -LiteralPath $build
try {
    $env:FONTCONFIG_FILE = $fontConfig
    if ($resolvedCache) {
        $env:TECTONIC_CACHE_DIR = $resolvedCache
    }
    & $tectonic @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Tectonic exited with code $LASTEXITCODE"
    }
    $fontWarnings = Select-String -LiteralPath 'human.log' -Pattern 'LaTeX Font Warning|defaults substituted|Missing character'
    if ($fontWarnings) {
        $fontWarnings | Write-Output
        throw 'The staged IEEE build still has font issues'
    }
    Copy-Item -LiteralPath (Join-Path $build 'human.pdf') -Destination (Join-Path $output 'human.pdf') -Force
    Write-Output "PDF: $(Join-Path $output 'human.pdf')"
}
finally {
    Pop-Location
    $env:FONTCONFIG_FILE = $previousFontConfig
    $env:TECTONIC_CACHE_DIR = $previousTectonicCache
}
