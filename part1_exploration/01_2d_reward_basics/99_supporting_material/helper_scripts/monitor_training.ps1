param(
    [string]$LogPath = "./train_stdout.log",
    [int]$Step = 5000,
    [int]$Interval = 300,
    [string]$Out = "./monitor_output.log"
)

$prev = 0
$lastReportTime = Get-Date 0

function Get-ProgressFromLog {
    param($text)
    $joined = $text -join "`n"
    $m = [regex]::Matches($joined, "([0-9]{1,3}(?:,[0-9]{3})*)/([0-9]{1,3}(?:,[0-9]{3})*)")
    if ($m.Count -gt 0) {
        $last = $m[$m.Count-1]
        $cur = ($last.Groups[1].Value -replace ',','') -as [int]
        $total = ($last.Groups[2].Value -replace ',','') -as [int]
        return @{cur=$cur; total=$total}
    }
    $m2 = [regex]::Matches($joined, "total_timesteps\D*([0-9,]+)")
    if ($m2.Count -gt 0) {
        $val = ($m2[$m2.Count-1].Groups[1].Value -replace ',','') -as [int]
        return @{cur=$val; total=$null}
    }
    return $null
}

while ($true) {
    try {
        if (-not (Test-Path $LogPath)) {
            Start-Sleep -Seconds 5
            continue
        }
        $text = Get-Content $LogPath -Tail 500
        $prog = Get-ProgressFromLog -text $text
        $now = Get-Date -Format o
        $metrics = ($text | Select-String -Pattern "ep_rew_mean|ep_len_mean|total_timesteps|time_elapsed|iterations|train/|rollout/" -AllMatches | Select-Object -Last 20).ToString()
        if ($prog -ne $null) {
            $cur = $prog.cur
            $total = $prog.total
        } else {
            $cur = 0
            $total = "?"
        }
        $shouldReport = $false
        if ($cur -ge ($prev + $Step)) { $shouldReport = $true }
        if ((Get-Date) -gt $lastReportTime.AddSeconds($Interval)) { $shouldReport = $true }
        if ($shouldReport) {
            $report = "[$now] progress: $cur / $total`nLast metrics:`n" + ($text | Select-String -Pattern "ep_rew_mean|ep_len_mean|total_timesteps|time_elapsed|iterations|train/|rollout/" -AllMatches | Select-Object -Last 20 | ForEach-Object { $_.Line } ) -join "`n"
            Add-Content -Path $Out -Value $report
            Add-Content -Path $Out -Value "-----`n"
            $prev = $cur
            $lastReportTime = Get-Date
        }
    } catch {
        Add-Content -Path $Out -Value "[$(Get-Date -Format o)] monitor error: $_"
    }
    Start-Sleep -Seconds $Interval
}
