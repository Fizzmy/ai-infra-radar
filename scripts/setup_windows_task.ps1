param(
    [string]$RepoDir = "",
    [string]$RunTime = "09:15",
    [switch]$Status,
    [switch]$RunNow,
    [switch]$Remove
)

$ErrorActionPreference = "Stop"

$TaskName = "AIInfraDailyRadar"

if (-not $RepoDir) {
    $RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $RepoDir = (Resolve-Path $RepoDir).Path
}

function Show-TaskStatus {
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if (-not $task) {
        Write-Host "[$TaskName] 未注册" -ForegroundColor Yellow
        return
    }
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    Write-Host "[$TaskName] State=$($task.State) | LastRun=$($info.LastRunTime) | LastResult=$($info.LastTaskResult) | NextRun=$($info.NextRunTime)" -ForegroundColor Cyan
}

if ($Status) {
    Show-TaskStatus
    exit 0
}

if ($Remove) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "已删除计划任务: $TaskName" -ForegroundColor Yellow
    } else {
        Write-Host "计划任务不存在，跳过: $TaskName"
    }
    exit 0
}

function Resolve-Pythonw {
    $cmd = Get-Command pythonw.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $py = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($py) {
        $candidate = Join-Path (Split-Path $py.Source -Parent) "pythonw.exe"
        if (Test-Path $candidate) { return $candidate }
        return $py.Source
    }
    throw "未找到 pythonw.exe 或 python.exe，请先确认 Python 3.9+ 已加入 PATH。"
}

$pythonw = Resolve-Pythonw
$radarScript = Join-Path $RepoDir "radar.py"
if (-not (Test-Path $radarScript)) {
    throw "未找到脚本: $radarScript"
}

$currentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $currentUser -LogonType Interactive -RunLevel Limited

$settingsParams = @{
    AllowStartIfOnBatteries = $true
    DontStopIfGoingOnBatteries = $true
    StartWhenAvailable = $true
    MultipleInstances = "IgnoreNew"
    ExecutionTimeLimit = (New-TimeSpan -Minutes 15)
}
$settings = New-ScheduledTaskSettingsSet @settingsParams

$action = New-ScheduledTaskAction -Execute $pythonw -Argument "`"$radarScript`"" -WorkingDirectory $RepoDir
$trigger = New-ScheduledTaskTrigger -Daily -At $RunTime

$taskParams = @{
    TaskName = $TaskName
    Action = $action
    Trigger = $trigger
    Principal = $principal
    Settings = $settings
    Description = "Daily AI Infra Radar (arXiv + HuggingFace + GitHub)"
    Force = $true
}
Register-ScheduledTask @taskParams | Out-Null

Write-Host "已成功注册 Windows 计划任务：" -ForegroundColor Green
Write-Host "  - Python : $pythonw"
Write-Host "  - Repo   : $RepoDir"
Write-Host "  - Schedule: 每天 $RunTime 自动抓取并推送"
Write-Host ""
Show-TaskStatus

if ($RunNow) {
    Write-Host ""
    Write-Host "正在立即触发一次 $TaskName ..." -ForegroundColor Yellow
    Start-ScheduledTask -TaskName $TaskName
    Start-Sleep -Seconds 3
    Show-TaskStatus
}
