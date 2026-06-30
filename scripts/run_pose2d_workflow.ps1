param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$VideoDir,

    [Parameter(Mandatory = $true, Position = 1)]
    [string]$PoseConfig,

    [Parameter(Mandatory = $true, Position = 2)]
    [string]$PoseCheckpoint,

    [Parameter(Mandatory = $false, Position = 3)]
    [string]$OutputDir = "trajectory2d_outputs",

    [Parameter(Mandatory = $false, Position = 4)]
    [int]$MaxVideos = 0,

    [Parameter(Mandatory = $false, Position = 5)]
    [string]$Device = "cuda:0",

    [Parameter(Mandatory = $false, Position = 6)]
    [string]$IdAssignMode = "clean_detection"
)

$ErrorActionPreference = "Stop"

$cmd = @(
    "python",
    ".\\scripts\\folder_pose2d_trajectories.py",
    "--video-dir", $VideoDir,
    "--pose-config", $PoseConfig,
    "--pose-checkpoint", $PoseCheckpoint,
    "--output-dir", $OutputDir,
    "--device", $Device,
    "--id-assign-mode", $IdAssignMode
)

if ($MaxVideos -gt 0) {
    $cmd += @("--max-videos", "$MaxVideos")
}

& $cmd[0] $cmd[1..($cmd.Length - 1)]
