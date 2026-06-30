param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$VideoDir,

    [Parameter(Mandatory = $false, Position = 1)]
    [string]$OutputDir = "annotations",

    [Parameter(Mandatory = $false, Position = 2)]
    [int]$MaxVideos = 0
)

$ErrorActionPreference = "Stop"

$cmd = @(
    "python",
    ".\\scripts\\folder_to_template_json.py",
    "--video-dir", $VideoDir,
    "--output-dir", $OutputDir,
    "--save-hit-events-csv"
)

if ($MaxVideos -gt 0) {
    $cmd += @("--max-videos", "$MaxVideos")
}

& $cmd[0] $cmd[1..($cmd.Length - 1)]
