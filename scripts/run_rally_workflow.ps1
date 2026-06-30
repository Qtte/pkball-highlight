param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$VideoDir,

    [Parameter(Mandatory = $false, Position = 1)]
    [string]$OutputDir = "rally_json_outputs_compact",

    [Parameter(Mandatory = $false, Position = 2)]
    [int]$MaxVideos = 0,

    [Parameter(Mandatory = $false, Position = 3)]
    [double]$PrePad = 1.0,

    [Parameter(Mandatory = $false, Position = 4)]
    [double]$PostPad = 1.5
)

$ErrorActionPreference = "Stop"

$cmd = @(
    "python",
    ".\\scripts\\folder_to_rallies_json.py",
    "--video-dir", $VideoDir,
    "--output-dir", $OutputDir,
    "--save-hit-events-csv",
    "--save-rallies-csv",
    "--pre-pad-seconds", "$PrePad",
    "--post-pad-seconds", "$PostPad"
)

if ($MaxVideos -gt 0) {
    $cmd += @("--max-videos", "$MaxVideos")
}

& $cmd[0] $cmd[1..($cmd.Length - 1)]


