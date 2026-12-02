param(
    [string]$InputDir = "",
    [string]$OutputDir = "",
    [switch]$Recursive
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Error "ffmpeg was not found on PATH. Install ffmpeg or add it to PATH first."
    exit 1
}

if ([string]::IsNullOrWhiteSpace($InputDir)) {
    $InputDir = (Read-Host "Enter folder path containing audio/video files").Trim('"')
}

if (-not (Test-Path -LiteralPath $InputDir -PathType Container)) {
    Write-Error "Folder not found: $InputDir"
    exit 1
}

$resolvedIn = (Resolve-Path -LiteralPath $InputDir).Path
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $resolvedIn "audio_ogg"
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$extensions = @(
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma",
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".ts"
)

$files = if ($Recursive) {
    Get-ChildItem -LiteralPath $resolvedIn -File -Recurse
} else {
    Get-ChildItem -LiteralPath $resolvedIn -File
}

$mediaFiles = $files | Where-Object {
    ($extensions -contains $_.Extension.ToLowerInvariant()) -and
    (-not $_.FullName.StartsWith($OutputDir, [System.StringComparison]::OrdinalIgnoreCase))
}

if (-not $mediaFiles) {
    Write-Host "No supported media files found in $resolvedIn"
    exit 0
}

$converted = 0
$skipped = 0

foreach ($file in $mediaFiles) {
    $relDir = Split-Path -Parent ($file.FullName.Substring($resolvedIn.Length).TrimStart('\', '/'))
    $targetDir = if ($relDir) { Join-Path $OutputDir $relDir } else { $OutputDir }
    New-Item -ItemType Directory -Force -Path $targetDir | Out-Null

    $outPath = Join-Path $targetDir ($file.BaseName + ".ogg")
    if ((Test-Path -LiteralPath $outPath) -and ((Get-Item -LiteralPath $outPath).Length -gt 0)) {
        Write-Host "SKIP (exists): $($file.Name)"
        $skipped++
        continue
    }

    Write-Host "Converting: $($file.Name) -> $(Split-Path -Leaf $outPath)"
    & ffmpeg -y -hide_banner -loglevel error -i $file.FullName -vn -ac 1 -ar 16000 -c:a libopus -b:a 24k $outPath
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Failed to convert: $($file.Name)"
        continue
    }
    $converted++
}

Write-Host ""
Write-Host "Done. Converted: $converted | Skipped: $skipped"
Write-Host "Output folder ready: $OutputDir"
