# Keeps NVIDIA clocks near their stock maximum, now and after every restart.
# Without this the driver treats a GPU that shares a model with the CPU as idle and cuts its clocks.
# Usage: GPU_Full_Speed.bat [on|off]
param([ValidateSet('', 'on', 'off')][string]$Mode = '')

$ErrorActionPreference = 'Stop'
$TaskName = 'AI Orchestrator GPU Full Speed'

function Wait-Exit([int]$Code) {
    Read-Host 'Press Enter to close' | Out-Null
    exit $Code
}

# Only admin-writable locations: the startup task runs as SYSTEM, so it must never run a user-writable file
$smi = @("$env:SystemRoot\System32\nvidia-smi.exe", "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $smi) {
    Write-Host '[Error] nvidia-smi was not found. This needs an NVIDIA GPU and driver.'
    Wait-Exit 1
}

if (-not $Mode) {
    Write-Host '  1. Full speed: keep GPU clocks high, also after restarts'
    Write-Host '  2. Default: let the driver manage clocks'
    $Mode = if ((Read-Host 'Choose 1 or 2') -eq '1') { 'on' } else { 'off' }
}

$identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host 'Asking for administrator rights...'
    Start-Process powershell.exe -Verb RunAs -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" $Mode"
    exit 0
}

try {
    $gpus = @(& $smi '--query-gpu=index,clocks.max.graphics,clocks.max.memory' '--format=csv,noheader,nounits' |
        ForEach-Object { , ($_ -split ',\s*') })

    if ($Mode -eq 'off') {
        Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue | Unregister-ScheduledTask -Confirm:$false
        foreach ($g in $gpus) {
            & $smi -i $g[0] -rgc
            & $smi -i $g[0] -rmc
        }
        Write-Host 'Startup task removed; the driver manages clocks again.'
    }
    else {
        $actions = foreach ($g in $gpus) {
            $gpuMin = [int][math]::Floor([int]$g[1] * 0.75)
            $memMin = [int][math]::Floor([int]$g[2] * 0.90)
            New-ScheduledTaskAction -Execute $smi -Argument "-i $($g[0]) -lgc $gpuMin,$($g[1])"
            New-ScheduledTaskAction -Execute $smi -Argument "-i $($g[0]) -lmc $memMin,$($g[2])"
        }
        # Logon covers Windows Fast Startup, which can skip the startup trigger; the event is waking from sleep
        $boot = New-ScheduledTaskTrigger -AtStartup
        $boot.Delay = 'PT15S'
        $wake = New-CimInstance -ClientOnly -CimClass (Get-CimClass MSFT_TaskEventTrigger root/Microsoft/Windows/TaskScheduler)
        $wake.Enabled = $true
        $wake.Subscription = '<QueryList><Query Id="0" Path="System"><Select Path="System">' +
            "*[System[Provider[@Name='Microsoft-Windows-Power-Troubleshooter'] and EventID=1]]</Select></Query></QueryList>"
        $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
            -ExecutionTimeLimit (New-TimeSpan -Minutes 2) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
        $system = New-ScheduledTaskPrincipal -UserId 'S-1-5-18' -LogonType ServiceAccount -RunLevel Highest

        Register-ScheduledTask -TaskName $TaskName -Action $actions -Trigger $boot, (New-ScheduledTaskTrigger -AtLogOn), $wake `
            -Settings $settings -Principal $system -Force `
            -Description 'Keeps NVIDIA clocks high for local AI models. Remove with GPU_Full_Speed.bat off.' | Out-Null

        # Apply through the task itself, so that what runs now is exactly what runs after a restart
        Start-ScheduledTask -TaskName $TaskName
        do { Start-Sleep -Milliseconds 500 } while ((Get-ScheduledTask -TaskName $TaskName).State -eq 'Running')
        Start-Sleep -Seconds 2
        $result = (Get-ScheduledTaskInfo -TaskName $TaskName).LastTaskResult
        if ($result -ne 0) { throw "The startup task returned code $result. Your GPU or driver may not allow locked clocks." }
        Write-Host 'Clocks locked, and they will be locked again after every restart.'
    }
    & $smi '--query-gpu=index,name,clocks.sm,clocks.mem,power.draw,temperature.gpu' '--format=csv'
}
catch {
    Write-Host "[Error] $($_.Exception.Message)"
    Wait-Exit 1
}
Wait-Exit 0
